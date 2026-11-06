"""단계 B 인수 테스트 (네트워크 없음). Claude 작성, 수정 금지."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from conftest import make_panel, random_walk, write_strategy

from qv.holdout import Vault
from qv.strategy import load_strategy
from qv.validate import validate

pytestmark = pytest.mark.phase_b

HOLD = "return {a: 1.0 / len(STRATEGY['assets']) for a in STRATEGY['assets']}, state"


def _panel(n=6 * 365, seed=10, **meta):
    return make_panel({"A": random_walk(n, seed), "B": random_walk(n, seed + 1)}, **meta)


def test_vault_marks_second_open_as_contaminated(tmp_path):
    vault = Vault(cutoff="2025-10-01", state_path=tmp_path / "vault.json")
    assert vault.open("s1") is False
    assert vault.open("s1") is True
    assert vault.open("s2") is False


def test_g1_requires_survivorship_safe_assets(tmp_path, tmp_ledger):
    spec = load_strategy(write_strategy(tmp_path, "g1", HOLD, ["A", "B"]))
    vault = Vault(cutoff="2023-06-01", state_path=tmp_path / "v.json")
    safe = validate(spec, _panel(), ledger=tmp_ledger, vault=vault, n_permutations=50, n_bootstrap=50)
    assert safe.gates["G1"].status == "PASS"
    unsafe = validate(spec, _panel(B={"survivorship_safe": False}), ledger=tmp_ledger,
                      vault=Vault(cutoff="2023-06-01", state_path=tmp_path / "v2.json"),
                      n_permutations=50, n_bootstrap=50)
    assert unsafe.gates["G1"].status != "PASS"
    assert unsafe.verdict in ("HOLD", "REJECT")


def test_g3_not_applicable_for_contaminated_asset(tmp_path, tmp_ledger):
    spec = load_strategy(write_strategy(tmp_path, "g3", HOLD, ["A", "B"]))
    rep = validate(spec, _panel(A={"contaminated": True}), ledger=tmp_ledger,
                   vault=Vault(cutoff="2023-06-01", state_path=tmp_path / "v.json"),
                   n_permutations=50, n_bootstrap=50)
    assert rep.gates["G3"].status == "N/A"
    assert "페이퍼" in rep.gates["G3"].reason


def test_short_sample_makes_g3_g4_not_applicable(tmp_path, tmp_ledger):
    spec = load_strategy(write_strategy(tmp_path, "short", HOLD, ["A", "B"]))
    rep = validate(spec, _panel(n=2 * 365), ledger=tmp_ledger,
                   vault=Vault(cutoff="2019-09-01", state_path=tmp_path / "v.json"),
                   n_permutations=50, n_bootstrap=50)
    assert rep.gates["G3"].status == "N/A"
    assert rep.gates["G4"].status == "N/A"


def test_validate_report_structure(tmp_path, tmp_ledger):
    spec = load_strategy(write_strategy(tmp_path, "g2", HOLD, ["A", "B"]))
    rep = validate(spec, _panel(), ledger=tmp_ledger,
                   vault=Vault(cutoff="2023-06-01", state_path=tmp_path / "v.json"),
                   n_permutations=50, n_bootstrap=50)
    assert rep.gates["G2"].status == "PASS"
    assert set(rep.gates) == {"G1", "G2", "G3", "G4", "G5", "G6"}
    assert rep.verdict in ("APPROVE", "CONDITIONAL", "HOLD", "REJECT")


@pytest.mark.slow
def test_random_signals_rarely_pass(tmp_path, tmp_ledger):
    """가격과 무관한 무작위 신호 40개: 거의 다 탈락해야 하고 순열 p값은 고르게 퍼져야 한다."""
    rng = np.random.default_rng(123)
    panel = _panel(n=7 * 365, seed=99)
    passed, pvals = 0, []
    for i in range(40):
        period, phase = int(rng.integers(20, 120)), float(rng.uniform(0, 6.283))
        body = (f"import math\n"
                f"w = 1.0 if math.sin(view.today.toordinal() * 6.283 / {period} + {phase}) > 0 else 0.0\n"
                f"return {{'A': w}}, state")
        spec = load_strategy(write_strategy(tmp_path, f"rnd{i}", body, ["A"]))
        rep = validate(spec, panel, ledger=tmp_ledger,
                       vault=Vault(cutoff="2024-01-01", state_path=tmp_path / f"v{i}.json"),
                       n_permutations=200, n_bootstrap=100)
        passed += rep.verdict in ("APPROVE", "CONDITIONAL")
        pvals.append(rep.robustness["permutation_p"])
    assert passed <= 4
    assert stats.kstest(pvals, "uniform").pvalue > 0.01
