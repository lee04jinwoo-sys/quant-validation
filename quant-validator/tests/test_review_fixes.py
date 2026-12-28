"""코드 점검에서 찾은 결함의 회귀 테스트 (2026-12-28)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from conftest import make_panel, random_walk  # noqa: E402

from qv import checks  # noqa: E402
from qv.engine import BacktestResult, run_backtest  # noqa: E402
from qv.strategy import StrategySpec  # noqa: E402


def _spec(signal, assets=("A",), **kw):
    fields = dict(name="s", family="f", hypothesis="h", counterparty="c", assets=list(assets), params={},
                  param_grid={}, baseline="buy_and_hold", components=[], signal=signal)
    fields.update(kw)
    return StrategySpec(**fields)


# ---------------------------------------------------------------- 자르기 검사: NaN 위치도 비교한다
def _weights_engine(weight_of):
    """비중만 계산하는 가짜 엔진. 진짜 엔진은 NaN 비중을 먼저 거부하므로 검사 자체를 따로 본다."""
    def run(spec, panel, record=False, view_cls=None):
        w = weight_of(panel.frames["A"]["close"]).to_frame("A")
        return BacktestResult(w["A"], w, w["A"], {}, 365)
    return run


@pytest.mark.parametrize("weight_of, honest", [
    (lambda c: np.sign(c.pct_change().shift(-1)).clip(lower=0), False),              # 내일 수익률. 마지막 날만 NaN
    (lambda c: (c > c.rolling(200).mean()).astype(float).where(c.expanding().count() >= 200), True),  # 준비 기간 NaN
])
def test_truncation_compares_nan_positions(monkeypatch, weight_of, honest):
    monkeypatch.setattr(checks, "run_backtest", _weights_engine(weight_of))
    result = checks.truncation_test(_spec(None), make_panel({"A": random_walk(600, 5)}))
    assert result.passed is honest
    assert honest or len(result.mismatches) == 20


# ---------------------------------------------------------------- 엔진: 롱온리, 합계 1 이하
@pytest.mark.parametrize("weights", [
    {"A": 1.0, "B": 1.0},                # 레버리지
    {"A": -0.5, "B": 0.5},               # 공매도
    {"A": float("nan"), "B": 0.5},
    {"A": 0.5, "b": 0.5},                # 자산 이름 오타
])
def test_engine_rejects_invalid_weights(weights):
    panel = make_panel({"A": random_walk(50, 1), "B": random_walk(50, 2)})
    with pytest.raises(ValueError):
        run_backtest(_spec(lambda v, p, s: (weights, s), "AB"), panel, record=False)


def test_engine_accepts_rounding_error_and_missing_assets():
    panel = make_panel({a: random_walk(50, i) for i, a in enumerate("ABC")})
    thirds = {a: 1 / 3 + 1e-12 for a in "ABC"}
    res = run_backtest(_spec(lambda v, p, s: (thirds, s), "ABC"), panel, record=False)
    assert (res.weights == 1 / 3 + 1e-12).all().all()               # 값은 바꾸지 않는다
    res = run_backtest(_spec(lambda v, p, s: ({"A": 0.5}, s), "ABC"), panel, record=False)
    assert (res.weights["B"] == 0.0).all()
