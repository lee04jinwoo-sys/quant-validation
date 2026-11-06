"""실제 데이터 인수 테스트. Claude 작성, 수정 금지.

실행: pytest -m network
"""

from datetime import datetime, timezone

import pandas as pd
import pytest

from conftest import ROOT, write_strategy

from qv.data import load_panel
from qv.engine import run_backtest
from qv.strategy import load_strategy

pytestmark = [pytest.mark.network, pytest.mark.phase_a]

FROZEN_NOW = datetime(2026, 10, 9, 0, 0, tzinfo=timezone.utc)   # 2026-10-08 봉까지 확정


def test_loaded_panel_has_no_incomplete_candles():
    now = datetime.now(timezone.utc)
    panel = load_panel(["BTC", "ETH", "SPX", "KOSPI", "GOLD"], start="2024-01-01", now_utc=now)
    today_utc = pd.Timestamp(now.date())
    for asset in panel.assets:
        assert panel.frames[asset].index.max() < today_utc, asset
    assert "kimp" in panel.frames["BTC"].columns


# 기존 로직 1 감사 결과 (scripts/audit_candidates_8y.py, 커밋 e56b316, 2018-02-01 ~ 2026-10-08, 회전당 0.04%)
LEGACY = {
    "logic1_b": {"Sharpe": 0.95, "CAGR": 0.383, "MDD": -0.546},
    "logic1_c": {"Sharpe": 1.27, "CAGR": 0.518, "MDD": -0.480},
}


@pytest.mark.parametrize("name", ["logic1_b", "logic1_c"])
def test_reproduces_logic1_legacy_results(name, tmp_ledger):
    panel = load_panel(["BTC"], start="2018-02-01", now_utc=FROZEN_NOW)
    spec = load_strategy(ROOT / "examples" / f"{name}.py")
    res = run_backtest(spec, panel, start="2018-02-01", end="2026-10-08", cost_bps=4.0, ledger=tmp_ledger)
    exp = LEGACY[name]
    assert res.metrics["Sharpe"] == pytest.approx(exp["Sharpe"], abs=0.05)
    assert res.metrics["CAGR"] == pytest.approx(exp["CAGR"], abs=0.03)
    assert res.metrics["MDD"] == pytest.approx(exp["MDD"], abs=0.03)


def test_spx_trend_reduces_drawdown_vs_buy_and_hold(tmp_path, tmp_ledger):
    """널리 알려진 결과: S&P 500 200일선 추세는 보유 대비 최대 낙폭을 크게 줄인다 (1990~2025, USD)."""
    panel = load_panel(["SPX"], start="1989-01-01", end="2025-09-30", now_utc=FROZEN_NOW, currency="USD")
    hold = load_strategy(write_strategy(tmp_path, "spx_hold", "return {'SPX': 1.0}, state", ["SPX"]))
    trend_body = """
c = view.history('SPX', lookback=200)
w = 1.0 if c.count() == 200 and c.iloc[-1] > c.mean() else 0.0
return {'SPX': w}, state
"""
    trend = load_strategy(write_strategy(tmp_path, "spx_trend", trend_body, ["SPX"]))
    kw = dict(start="1990-01-01", end="2025-09-30", ledger=tmp_ledger)
    m_hold = run_backtest(hold, panel, **kw).metrics
    m_trend = run_backtest(trend, panel, **kw).metrics
    assert m_trend["MDD"] - m_hold["MDD"] >= 0.15
    assert m_trend["Sharpe"] >= m_hold["Sharpe"] - 0.15
