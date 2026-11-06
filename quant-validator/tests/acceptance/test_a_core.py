"""단계 A 인수 테스트 (네트워크 없음). Claude 작성, 수정 금지."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, make_panel, random_walk, write_strategy

from qv.data import drop_incomplete
from qv.engine import run_backtest
from qv.metrics import compute_metrics
from qv.strategy import MissingHypothesisError, StrategyLintError, load_strategy
from qv.view import LookaheadError, PointInTimeView
from qv.checks import truncation_test

pytestmark = pytest.mark.phase_a


# ---------------------------------------------------------------- metrics
def test_metrics_mdd_known_path():
    r = pd.Series([0.10, -0.50, 1.00], index=pd.date_range("2020-01-01", periods=3))
    m = compute_metrics(r, annualization=365, rf_annual=0.0)
    assert m["MDD"] == pytest.approx(-0.50, abs=1e-12)


def test_metrics_cagr_and_sharpe_formula():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.001, 0.02, 730), index=pd.date_range("2020-01-01", periods=730))
    m = compute_metrics(r, annualization=365, rf_annual=0.035)
    rf_d = 1.035 ** (1 / 365) - 1
    assert m["Sharpe"] == pytest.approx((r.mean() - rf_d) / r.std(ddof=1) * np.sqrt(365), rel=1e-9)
    assert m["CAGR"] == pytest.approx((1 + r).prod() ** (365 / len(r)) - 1, rel=1e-9)


# ---------------------------------------------------------------- incomplete candles
def _daily(last="2026-10-10"):
    idx = pd.date_range("2026-10-01", last, freq="D")
    return pd.DataFrame({"close": np.arange(len(idx), dtype=float) + 1}, index=idx)


@pytest.mark.parametrize("now, expected_last", [
    (datetime(2026, 10, 10, 4, 39, tzinfo=timezone.utc), "2026-10-09"),   # #005 dry-run 시각
    (datetime(2026, 10, 10, 0, 2, tzinfo=timezone.utc), "2026-10-09"),    # KST 09:02
    (datetime(2026, 10, 9, 23, 59, tzinfo=timezone.utc), "2026-10-08"),
    (datetime(2026, 10, 11, 0, 0, tzinfo=timezone.utc), "2026-10-10"),
])
def test_drop_incomplete(now, expected_last):
    out = drop_incomplete(_daily(), now)
    assert out.index[-1] == pd.Timestamp(expected_last)


# ---------------------------------------------------------------- view
def test_view_hides_future_and_raises():
    panel = make_panel({"A": random_walk(100, 1)})
    today = pd.Timestamp("2018-02-15")
    v = PointInTimeView(panel, today)
    assert v.history("A").index.max() == today
    assert len(v.history("A", lookback=10)) == 10
    with pytest.raises(LookaheadError):
        v.at("A", today + pd.Timedelta(days=1))


# ---------------------------------------------------------------- strategy loading
def test_missing_hypothesis_rejected(tmp_path):
    p = write_strategy(tmp_path, "nohyp", "return {'A': 1.0}, state", ["A"])
    p.write_text(p.read_text().replace('"test hypothesis"', '""'))
    with pytest.raises(MissingHypothesisError):
        load_strategy(p)


@pytest.mark.parametrize("extra", ["import yfinance", "import requests", "x = open('data.csv')",
                                   "import pandas as pd\ndf = pd.read_csv('a.csv')"])
def test_lint_rejects_direct_data_access(tmp_path, extra):
    p = write_strategy(tmp_path, "cheat", "return {'A': 1.0}, state", ["A"], extra=extra)
    with pytest.raises(StrategyLintError):
        load_strategy(p)


@pytest.mark.parametrize("name", ["logic1_b", "logic1_c", "sma200_equal_weight"])
def test_examples_load(name):
    spec = load_strategy(ROOT / "examples" / f"{name}.py")
    assert spec.name == name


# ---------------------------------------------------------------- engine semantics
def _three_day_panel(lag):
    df = pd.DataFrame({"close": [100.0, 110.0, 99.0]}, index=pd.date_range("2020-01-01", periods=3))
    return make_panel({"A": df}, A={"execution_lag": lag, "calendar": "crypto"})


@pytest.mark.parametrize("lag, expected", [(0, [0.10, -0.10]), (1, [0.0, -0.10])])
def test_execution_lag_semantics(tmp_path, tmp_ledger, lag, expected):
    p = write_strategy(tmp_path, "always", "return {'A': 1.0}, state", ["A"])
    res = run_backtest(load_strategy(p), _three_day_panel(lag), cost_bps=0.0, ledger=tmp_ledger)
    r = res.daily_returns
    assert r.loc["2020-01-02"] == pytest.approx(expected[0], abs=1e-12)
    assert r.loc["2020-01-03"] == pytest.approx(expected[1], abs=1e-12)


def test_cost_equals_turnover_times_bps(tmp_path, tmp_ledger):
    idx = pd.date_range("2020-01-01", periods=60)
    flat = make_panel({"A": pd.DataFrame({"close": 100.0}, index=idx)})
    body = "w = 1.0 if view.today.toordinal() % 2 == 0 else 0.0\nreturn {'A': w}, state"
    res = run_backtest(load_strategy(write_strategy(tmp_path, "flip", body, ["A"])), flat,
                       cost_bps=10.0, ledger=tmp_ledger)
    assert res.turnover.sum() > 50
    assert (res.daily_returns <= 1e-15).all()
    assert res.daily_returns.sum() == pytest.approx(-0.001 * res.turnover.sum(), rel=1e-9)


def test_annualization_by_calendar(tmp_path, tmp_ledger):
    p = write_strategy(tmp_path, "hold", "return {'A': 1.0}, state", ["A"])
    crypto = make_panel({"A": random_walk(400, 2)})
    stock = make_panel({"A": random_walk(400, 3, freq="B")})
    assert run_backtest(load_strategy(p), crypto, ledger=tmp_ledger).annualization == 365
    res = run_backtest(load_strategy(p), stock, ledger=tmp_ledger)
    assert res.annualization == 252
    assert res.daily_returns.index.dayofweek.max() <= 4      # 주말 행 없음


def test_ledger_counts_distinct_trials(tmp_path, tmp_ledger):
    """N은 서로 다른 (name, params) 시도의 수다. 같은 설정 재실행은 새 시도가 아니다. (REVIEW #009 B-2)"""
    p = write_strategy(tmp_path, "hold2", "return {'A': 1.0}, state", ["A"])
    spec, panel = load_strategy(p), make_panel({"A": random_walk(100, 4)})
    before = tmp_ledger.count(spec.family)
    run_backtest(spec, panel, ledger=tmp_ledger)
    run_backtest(spec, panel, ledger=tmp_ledger)
    assert tmp_ledger.count(spec.family) == before + 1
    run_backtest(spec, panel, params={"variant": 2}, ledger=tmp_ledger)
    assert tmp_ledger.count(spec.family) == before + 2


# ---------------------------------------------------------------- truncation test (G2)
MOMENTUM_BODY = """
c = view.history('A', lookback=2)
w = 1.0 if len(c) == 2 and c.iloc[-1] > c.iloc[-2] else 0.0
return {'A': w}, state
"""


class LeakyView(PointInTimeView):
    """하루 뒤 데이터까지 보여주는 고장 난 창. 자르기 검사가 반드시 잡아야 한다."""

    def __init__(self, panel, today):
        super().__init__(panel, today + pd.Timedelta(days=1))
        self.today = today


def test_truncation_passes_honest_strategy(tmp_path):
    spec = load_strategy(write_strategy(tmp_path, "mom", MOMENTUM_BODY, ["A"]))
    panel = make_panel({"A": random_walk(500, 5)})
    assert truncation_test(spec, panel, n_cuts=20, seed=0).passed


def test_truncation_catches_leaky_view(tmp_path):
    spec = load_strategy(write_strategy(tmp_path, "mom2", MOMENTUM_BODY, ["A"]))
    panel = make_panel({"A": random_walk(500, 6)})
    result = truncation_test(spec, panel, n_cuts=20, seed=0, view_cls=LeakyView)
    assert not result.passed
    assert len(result.mismatches) > 0
