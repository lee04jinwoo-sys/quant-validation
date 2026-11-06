"""RB-2 페이퍼 봇 테스트 (results/paper_rb2_criteria.md)."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from conftest import make_panel  # noqa: E402
from paper import rb2_paper  # noqa: E402
from qv.engine import run_backtest  # noqa: E402
from qv.strategy import load_strategy  # noqa: E402

UTC = timezone.utc
ASSETS = ["BTC", "ETH", "SPX", "KOSPI", "GOLD"]


def _panel(last_crypto="2026-10-10", seed=0):
    rng = np.random.default_rng(seed)
    frames, overrides = {}, {}
    for a in ASSETS:
        crypto = a in ("BTC", "ETH")
        idx = pd.date_range("2025-01-01", last_crypto if crypto else "2026-10-09", freq="D" if crypto else "B")
        r = rng.normal(0.0005, 0.03 if crypto else 0.01, len(idx))
        frames[a] = pd.DataFrame({"close": 100 * np.exp(np.cumsum(r))}, index=idx)
        overrides[a] = {"calendar": "crypto" if crypto else "nyse", "execution_lag": 0 if crypto else 1, "cost_bps": 5.0}
    return make_panel(frames, **overrides)


@pytest.fixture
def log_file(tmp_path):
    return tmp_path / "paper_rb2_daily.jsonl"


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_logged_weights_equal_full_history_backtest(log_file):
    panel = _panel()
    entry = rb2_paper.run_once(datetime(2026, 10, 11, 0, 30, tzinfo=UTC), log_file, loader=lambda **kw: panel)
    assert entry["status"] == "OK" and entry["decision_date"] == "2026-10-10"
    spec = load_strategy(rb2_paper.STRATEGY_PATH)
    full = run_backtest(spec, panel, record=False).weights.loc["2026-10-10"]
    for a in ASSETS:
        assert entry["weights"][a] == pytest.approx(full[a], abs=1e-12), a


def test_baseline_weights_are_logged_too(log_file):
    panel = _panel()
    entry = rb2_paper.run_once(datetime(2026, 10, 11, 0, 30, tzinfo=UTC), log_file, loader=lambda **kw: panel)
    spec = load_strategy(rb2_paper.BASELINE_PATH)
    full = run_backtest(spec, panel, record=False).weights.loc["2026-10-10"]
    assert entry["baseline_weights"] == pytest.approx(full.to_dict(), abs=1e-12)


def test_second_run_for_same_decision_date_is_skipped(log_file):
    panel = _panel()
    now = datetime(2026, 10, 11, 0, 30, tzinfo=UTC)
    rb2_paper.run_once(now, log_file, loader=lambda **kw: panel)
    assert rb2_paper.run_once(now.replace(hour=6), log_file, loader=lambda **kw: panel) is None
    assert len(_lines(log_file)) == 1


def test_missing_crypto_candle_logs_hold_without_weights(log_file):
    panel = _panel(last_crypto="2026-10-09")                      # 10-10 봉이 없다
    entry = rb2_paper.run_once(datetime(2026, 10, 11, 0, 30, tzinfo=UTC), log_file, loader=lambda **kw: panel)
    assert entry["status"] == "HOLD_DATA_MISSING"
    assert entry["weights"] is None
    assert entry["last_dates"]["BTC"] == "2026-10-09"


def test_hold_is_retried_at_the_second_run(log_file):
    now = datetime(2026, 10, 11, 0, 30, tzinfo=UTC)
    rb2_paper.run_once(now, log_file, loader=lambda **kw: _panel(last_crypto="2026-10-09"))
    entry = rb2_paper.run_once(now.replace(hour=6), log_file, loader=lambda **kw: _panel())
    assert entry["status"] == "OK"                                 # HOLD는 같은 날 다시 시도한다
    assert [x["status"] for x in _lines(log_file)] == ["HOLD_DATA_MISSING", "OK"]


def test_reconcile_matches_and_detects_changed_weights(log_file):
    panel = _panel()
    rb2_paper.run_once(datetime(2026, 10, 11, 0, 30, tzinfo=UTC), log_file, loader=lambda **kw: panel)
    rows = rb2_paper.reconcile(log_file, loader=lambda **kw: panel)
    assert [r["status"] for r in rows] == ["MATCH"]

    lines = _lines(log_file)
    lines[0]["weights"]["BTC"] += 0.01                             # 기록된 비중이 다시 계산한 값과 다르면 잡혀야 한다
    log_file.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    rows = rb2_paper.reconcile(log_file, loader=lambda **kw: panel)
    assert rows[0]["status"] == "MISMATCH"
    assert "BTC" in rows[0]["diff_assets"]
