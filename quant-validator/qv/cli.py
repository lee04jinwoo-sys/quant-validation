from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

import pandas as pd

from qv.data import load_panel
from qv.holdout import Vault
from qv.panel import warmup_start
from qv.ledger import Ledger
from qv.report import generate_report_markdown, save_report
from qv.strategy import load_strategy
from qv.validate import validate


WARMUP_OBS = 200        # longest lookback used by built-in baselines (SMA200)
WARMUP_LOAD_DAYS = 600  # calendar days of history loaded before `start` (~400 trading days)


def describe_strategy(strategy_path: Path | str) -> None:
    """Prints a clear, human-readable summary of the strategy."""
    path = Path(strategy_path)
    if not path.exists():
        print(f"[Error] Strategy file not found: {path}", file=sys.stderr)
        sys.exit(1)

    spec = load_strategy(path)
    print("=" * 60)
    print(f"Strategy: {spec.name} (Family: {spec.family})")
    print("=" * 60)
    print(f"- Assets: {', '.join(spec.assets)}")
    print(f"- Baseline: {spec.baseline or 'buy_and_hold'}")
    print(f"- Active Params: {spec.params}")
    print(f"- Param Grid: {spec.param_grid}")
    print(f"- Components (Ablation targets): {spec.components}")
    print("-" * 60)
    print(f"- Hypothesis:\n  {spec.hypothesis}")
    print(f"- Counterparty:\n  {spec.counterparty}")
    print("=" * 60)


def validate_strategy_cli(
    strategy_path: Path | str,
    start: str = "2018-01-01",
    end: str | None = None,
    vault_cutoff: str = "2025-10-01",
    output: str | None = None,
    n_permutations: int = 1000,
    n_bootstrap: int = 1000,
) -> Path:
    """Executes validation and outputs markdown report."""
    strat_file = Path(strategy_path)
    if not strat_file.exists():
        print(f"[Error] Strategy file not found: {strat_file}", file=sys.stderr)
        sys.exit(1)

    spec = load_strategy(strat_file)
    # Load extra history before `start` so moving averages and volatility are warmed up, and score
    # only from the first date on which every asset has WARMUP_OBS observations (and not before `start`).
    load_from = (pd.Timestamp(start) - pd.Timedelta(days=WARMUP_LOAD_DAYS)).strftime("%Y-%m-%d")
    print(f"[QuantValidator] Loading panel for assets {spec.assets} ({load_from} ~ {end or 'latest'}, warm-up included)...")
    panel = load_panel(spec.assets, start=load_from, end=end)
    panel.eval_start = max(pd.Timestamp(start), warmup_start(panel, min_obs=WARMUP_OBS))
    print(f"[QuantValidator] Scored from {panel.eval_start.date()} (every asset has >= {WARMUP_OBS} observations)")

    # Kept beside experiments_qv.csv and in git: deleting the price cache must not reseal a holdout.
    # Records from before 2026-12-28 are in data_cache/ and are merged in.
    vault_path = Path(__file__).resolve().parents[2] / "vault_state.json"
    legacy_vault_path = Path(__file__).resolve().parent.parent / "data_cache" / "vault_state.json"
    vault = Vault(cutoff=vault_cutoff, state_path=vault_path, legacy_path=legacy_vault_path)

    ledger_path = Path(__file__).resolve().parents[2] / "experiments_qv.csv"
    ledger = Ledger(ledger_path)

    print(f"[QuantValidator] Executing validation pipeline...")
    report = validate(
        spec=spec,
        panel=panel,
        ledger=ledger,
        vault=vault,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
    )

    n_trials = ledger.count(spec.family)
    date_tag = datetime.now().strftime("%Y%m%d")
    if output:
        out_path = Path(output)
    else:
        results_dir = Path(__file__).resolve().parents[2] / "results"
        out_path = results_dir / f"{spec.name}_{date_tag}.md"

    save_report(report, panel, out_path, n_trials=n_trials)
    print(f"[QuantValidator] Report generated successfully: {out_path}")
    print("-" * 60)
    print(f"Verdict: {report.verdict} (Score: {report.score}/10)")
    for g_id, g in report.gates.items():
        print(f"  {g_id}: {g.status:4s} - {g.reason}")
    print("-" * 60)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantValidator CLI v1")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # describe
    desc_p = subparsers.add_parser("describe", help="Describe strategy parameters and logic")
    desc_p.add_argument("strategy_file", help="Path to strategy python file")

    # validate
    val_p = subparsers.add_parser("validate", help="Validate strategy against Protocol v3.0")
    val_p.add_argument("strategy_file", help="Path to strategy python file")
    val_p.add_argument("--start", default="2018-01-01", help="Start date (YYYY-MM-DD)")
    val_p.add_argument("--end", default=None, help="End date (YYYY-MM-DD)")
    val_p.add_argument("--vault-cutoff", default="2025-10-01", help="Vault holdout cutoff (YYYY-MM-DD)")
    val_p.add_argument("--output", default=None, help="Output markdown report path")
    val_p.add_argument("--perms", type=int, default=1000, help="Number of circular permutations")
    val_p.add_argument("--boots", type=int, default=1000, help="Number of bootstrap iterations")

    args = parser.parse_args()
    if args.command == "describe":
        describe_strategy(args.strategy_file)
    elif args.command == "validate":
        validate_strategy_cli(
            strategy_path=args.strategy_file,
            start=args.start,
            end=args.end,
            vault_cutoff=args.vault_cutoff,
            output=args.output,
            n_permutations=args.perms,
            n_bootstrap=args.boots,
        )


if __name__ == "__main__":
    main()
