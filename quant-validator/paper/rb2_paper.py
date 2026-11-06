"""RB-2 paper trading: one decision per day, logged with the data that was available at the time.

Rules: results/paper_rb2_criteria.md. The weights come from qv.engine.run_backtest on the same
strategy file the validator scored, so the paper and the backtest share one code path.

Usage:
    python -m paper.rb2_paper --once        # decide for the latest confirmed day (idempotent)
    python -m paper.rb2_paper --reconcile   # re-download data and compare every logged day
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qv.data import load_panel  # noqa: E402
from qv.engine import run_backtest  # noqa: E402
from qv.strategy import load_strategy  # noqa: E402

STRATEGY_PATH = ROOT / "strategies" / "rb2_inverse_vol_trend.py"
BASELINE_PATH = ROOT / "examples" / "sma200_equal_weight.py"
LOG_FILE = ROOT / "paper" / "logs" / "paper_rb2_daily.jsonl"
HISTORY_DAYS = 800          # enough for SMA200 on stock calendars plus the month replay
CRYPTO = ("BTC", "ETH")
WEIGHT_TOL = 1e-9

logger = logging.getLogger("rb2_paper")


def _decision_weights(spec, panel, decision_date: pd.Timestamp) -> dict[str, float]:
    """Weights on decision_date, replaying the strategy from the first day of that month.

    RB-2 keeps state only within a month (base weights set on the month's first decision day),
    so replaying from the month start gives the same weights as a full-history backtest.
    """
    month_start = decision_date.replace(day=1)
    res = run_backtest(spec, panel, start=month_start, end=decision_date, record=False)
    row = res.weights.loc[decision_date]
    return {a: float(row[a]) for a in spec.assets}


def _read_log(log_file: Path) -> list[dict[str, Any]]:
    if not log_file.exists():
        return []
    return [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]


def run_once(
    now_utc: datetime,
    log_file: Path = LOG_FILE,
    loader: Callable[..., Any] = load_panel,
) -> dict[str, Any] | None:
    """Decide for the latest confirmed day and append one log line. Returns None if already decided."""
    decision_date = pd.Timestamp((now_utc.astimezone(timezone.utc) - timedelta(days=1)).date())
    key = decision_date.strftime("%Y-%m-%d")
    if any(e["decision_date"] == key and e["status"] == "OK" for e in _read_log(log_file)):
        logger.info(f"{key} already decided; skipping.")
        return None

    spec = load_strategy(STRATEGY_PATH)
    baseline = load_strategy(BASELINE_PATH)
    start = (decision_date - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    panel = loader(assets=spec.assets, start=start, now_utc=now_utc)

    last_dates = {a: panel.frames[a].index.max().strftime("%Y-%m-%d") for a in spec.assets}
    closes = {a: float(panel.frames[a]["close"].iloc[-1]) for a in spec.assets}
    entry: dict[str, Any] = {
        "decision_date": key,
        "run_utc": now_utc.astimezone(timezone.utc).isoformat(),
        "delay_minutes": int((now_utc - datetime.combine(now_utc.date(), datetime.min.time(), timezone.utc)).total_seconds() // 60) - 30,
        "last_dates": last_dates,
        "closes": closes,
        "strategy_file": str(STRATEGY_PATH.relative_to(ROOT)),
    }

    missing = [a for a in CRYPTO if a in spec.assets and last_dates[a] != key]
    if missing:
        entry.update(status="HOLD_DATA_MISSING", missing=missing, weights=None, baseline_weights=None)
        logger.warning(f"{key}: latest candle missing for {missing}; holding.")
    else:
        entry.update(
            status="OK",
            weights=_decision_weights(spec, panel, decision_date),
            baseline_weights=_decision_weights(baseline, panel, decision_date),
        )
        logger.info(f"{key}: RB-2 weights {entry['weights']}")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def reconcile(
    log_file: Path = LOG_FILE,
    loader: Callable[..., Any] = load_panel,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Recompute every OK decision with freshly loaded data and compare the weights."""
    now_utc = now_utc or datetime.now(timezone.utc)
    entries = [e for e in _read_log(log_file) if e["status"] == "OK"]
    if not entries:
        return []
    spec = load_strategy(STRATEGY_PATH)
    first = pd.Timestamp(entries[0]["decision_date"])
    start = (first - pd.Timedelta(days=HISTORY_DAYS)).strftime("%Y-%m-%d")
    panel = loader(assets=spec.assets, start=start, now_utc=now_utc)

    rows = []
    for e in entries:
        d = pd.Timestamp(e["decision_date"])
        fresh = _decision_weights(spec, panel, d)
        diff = [a for a in spec.assets if abs(fresh[a] - e["weights"][a]) > WEIGHT_TOL]
        rows.append({
            "decision_date": e["decision_date"],
            "status": "MATCH" if not diff else "MISMATCH",
            "diff_assets": diff,
            "logged": e["weights"],
            "recomputed": fresh,
        })
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="RB-2 paper trading")
    p.add_argument("--once", action="store_true", help="decide for the latest confirmed day")
    p.add_argument("--reconcile", action="store_true", help="compare logged weights with fresh data")
    args = p.parse_args()
    if args.once:
        run_once(datetime.now(timezone.utc))
    elif args.reconcile:
        rows = reconcile()
        for r in rows:
            print(r["decision_date"], r["status"], r["diff_assets"])
        bad = sum(r["status"] != "MATCH" for r in rows)
        print(f"{len(rows)} decisions, {bad} mismatches")
    else:
        p.print_help()


if __name__ == "__main__":
    main()
