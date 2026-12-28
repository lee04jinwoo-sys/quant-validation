from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Optional
import pandas as pd

from qv.gates import (
    GateResult,
    check_g1,
    check_g2,
    check_g3,
    check_g4,
    check_g5,
    check_g6,
)
from qv.holdout import Vault
from qv.ledger import Ledger
from qv.panel import Panel
from qv.robustness import (
    block_bootstrap,
    cost_sensitivity,
    permutation_test,
    run_extra_lag_test,
)
from qv.scoring import compute_quality_score
from qv.strategy import StrategySpec


@dataclass
class ValidationReport:
    gates: dict[str, GateResult]
    robustness: dict[str, Any]
    score: int
    verdict: Literal["APPROVE", "CONDITIONAL", "HOLD", "REJECT"]
    metrics: dict[str, float] = field(default_factory=dict)
    score_details: dict[str, bool] = field(default_factory=dict)
    spec: StrategySpec | None = None
    dev_metrics: dict[str, float] = field(default_factory=dict)
    holdout_metrics: dict[str, float] = field(default_factory=dict)
    # Settings of this run, for the report
    cutoff: str = "2025-10-01"
    n_permutations: int = 1000
    n_bootstrap: int = 1000


def validate(
    spec: StrategySpec,
    panel: Panel,
    ledger: Ledger | None = None,
    vault: Vault | None = None,
    n_permutations: int = 1000,
    n_bootstrap: int = 1000,
) -> ValidationReport:
    """Executes Protocol v3.0 validation pipeline across Gates, Robustness, and Scoring."""
    if ledger is None:
        default_ledger_path = (
            Path(__file__).resolve().parent.parent.parent / "experiments_qv.csv"
        )
        ledger = Ledger(default_ledger_path)

    if vault is None:
        vault = Vault()

    # 1. Split panel into development and holdout
    dev_panel, holdout_panel = vault.split(panel)

    # 2. Run backtest on development panel
    from qv.engine import run_backtest

    dev_res = run_backtest(spec, dev_panel, ledger=ledger, record=True)

    # 3. Evaluate the gates that use the development period only (G3 comes last, see step 6)
    g1 = check_g1(spec, panel)
    g2 = check_g2(spec, dev_panel)
    g4 = check_g4(spec, dev_panel, ledger, dev_res)
    g5 = check_g5(spec, dev_panel, dev_res)
    g6 = check_g6(spec, dev_panel, dev_res)

    # 4. Robustness checks
    perm_p = permutation_test(
        spec, dev_panel, n_permutations=n_permutations, base_result=dev_res
    )
    ci = block_bootstrap(
        dev_res.daily_returns,
        n_bootstrap=n_bootstrap,
        annualization=dev_res.annualization,
    )
    extra_lag_sr = run_extra_lag_test(spec, dev_panel)

    robustness = {
        "permutation_p": perm_p,
        "bootstrap_ci": ci,
        "extra_lag_sharpe": extra_lag_sr,
    }

    # 5. Quality scoring (Protocol Chapter 7)
    measured: dict[str, Any] = {}
    score, score_details = compute_quality_score(
        spec, dev_panel, dev_res, permutation_p=perm_p, measured=measured
    )
    # Numbers for the report only; gates and score do not use the cost curve
    robustness.update(measured, cost_curve=cost_sensitivity(spec, dev_panel))

    # 6. G3 opens the holdout, which works only once per strategy: do it after every other check
    g3 = check_g3(spec, panel, vault, dev_panel, holdout_panel, dev_res)

    gates = {
        "G1": g1,
        "G2": g2,
        "G3": g3,
        "G4": g4,
        "G5": g5,
        "G6": g6,
    }

    # 7. Verdict logic
    # Rule 1: Any FAIL -> REJECT
    has_fail = any(g.status == "FAIL" for g in gates.values())
    if has_fail:
        verdict = "REJECT"
    else:
        # Score preliminary
        if score >= 9:
            preliminary = "APPROVE"
        elif score >= 7:
            preliminary = "CONDITIONAL"
        else:
            preliminary = "HOLD"

        # Rule 2: G1 N/A caps at HOLD
        if gates["G1"].status == "N/A":
            verdict = "HOLD"
        # Rule 3: G3 or G4 N/A caps at CONDITIONAL
        elif gates["G3"].status == "N/A" or gates["G4"].status == "N/A":
            verdict = "CONDITIONAL" if preliminary == "APPROVE" else preliminary
        else:
            verdict = preliminary

    return ValidationReport(
        gates=gates,
        robustness=robustness,
        score=score,
        verdict=verdict,
        metrics=dev_res.metrics,
        score_details=score_details,
        spec=spec,
        dev_metrics=dev_res.metrics,
        cutoff=vault.cutoff,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
    )
