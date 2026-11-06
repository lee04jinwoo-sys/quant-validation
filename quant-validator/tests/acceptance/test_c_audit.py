"""엔진·채점 점검에서 찾은 결함의 회귀 테스트 (2026-10-10, Claude).

1. 코인+주식 혼합 달력에서 주식의 주말·휴일을 건너뛴 수익(금→월)이 사라졌다.
2. 혼합 달력에서 주식 체결 지연이 거래일이 아니라 달력일로 계산됐다 (금요일 판단 → 토요일 = 금요일 종가 체결).
3. 순열 검정이 엔진과 다른 수익률 계산을 썼다.
4. "알파" 점수가 시장 대비 초과수익이 아니라 수익 자체의 t값이었다.
5. 파라미터 평원: 격자가 없거나 좁아도 통과했다.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel, random_walk, write_strategy

from qv.engine import portfolio_returns, run_backtest
from qv.scoring import compute_quality_score
from qv.strategy import load_strategy

pytestmark = pytest.mark.phase_a


def _mixed(seed=1, lag=0):
    crypto = random_walk(120, seed, start="2020-01-01")                  # 매일
    stock = random_walk(85, seed + 1, start="2020-01-01", freq="B")      # 영업일
    return make_panel({"C": crypto, "S": stock}, S={"execution_lag": lag}), stock


def test_mixed_calendar_buy_and_hold_earns_full_stock_return(tmp_path, tmp_ledger):
    panel, stock = _mixed()
    spec = load_strategy(write_strategy(tmp_path, "hold_s", "return {'S': 1.0}, state", ["C", "S"]))
    res = run_backtest(spec, panel, cost_bps=0.0, ledger=tmp_ledger)
    assert res.annualization == 365
    growth = (1 + res.daily_returns).prod()
    expected = stock["close"].iloc[-1] / stock["close"].iloc[0]
    assert growth == pytest.approx(expected, rel=1e-9)


def _switch_on(tmp_path, name, day):
    body = f"w = 1.0 if view.today >= pd.Timestamp('{day}') else 0.0\nreturn {{'S': w}}, state"
    return load_strategy(write_strategy(tmp_path, name, body, ["C", "S"], extra="import pandas as pd"))


def test_stock_lag_counts_trading_days_on_crypto_calendar(tmp_path, tmp_ledger):
    panel, stock = _mixed(seed=3, lag=1)
    r_s = stock["close"].pct_change()
    # 금요일(2020-01-10) 판단, 지연 1거래일 → 월요일(01-13) 종가 체결 → 화요일 수익부터
    res = run_backtest(_switch_on(tmp_path, "fri", "2020-01-10"), panel, cost_bps=0.0, ledger=tmp_ledger)
    r = res.daily_returns
    assert r.loc["2020-01-11"] == 0.0 and r.loc["2020-01-12"] == 0.0     # 주말
    assert r.loc["2020-01-13"] == 0.0                                     # 월요일 수익(금→월)은 아직 아님
    assert r.loc["2020-01-14"] == pytest.approx(r_s.loc["2020-01-14"], abs=1e-12)


def test_position_carries_over_weekend_into_monday(tmp_path, tmp_ledger):
    panel, stock = _mixed(seed=4, lag=1)
    r_s = stock["close"].pct_change()
    # 목요일(01-09) 판단 → 금요일(01-10) 종가 체결 → 월요일 수익(금→월)을 받아야 한다
    res = run_backtest(_switch_on(tmp_path, "thu", "2020-01-09"), panel, cost_bps=0.0, ledger=tmp_ledger)
    assert res.daily_returns.loc["2020-01-13"] == pytest.approx(r_s.loc["2020-01-13"], abs=1e-12)


def test_portfolio_returns_matches_engine(tmp_path, tmp_ledger):
    """순열 검정은 portfolio_returns를 쓴다. 섞지 않은 비중을 넣으면 엔진과 같아야 한다."""
    panel, _ = _mixed(seed=5, lag=1)
    body = ("c = view.history('C', lookback=5)\n"
            "w = 0.5 if len(c) == 5 and c.iloc[-1] > c.mean() else 0.0\n"
            "return {'C': w, 'S': 0.5 - w / 2}, state")
    spec = load_strategy(write_strategy(tmp_path, "mix", body, ["C", "S"]))
    res = run_backtest(spec, panel, cost_bps=7.0, ledger=tmp_ledger)
    r, turnover = portfolio_returns(res.weights, panel, spec.assets, cost_bps=7.0)
    pd.testing.assert_series_equal(r, res.daily_returns, check_names=False, atol=1e-14)
    pd.testing.assert_series_equal(turnover, res.turnover, check_names=False, atol=1e-14)


def test_alpha_point_is_not_awarded_to_pure_beta(tmp_path, tmp_ledger):
    """오르기만 하는 자산을 그냥 보유하면 수익 t값은 크지만 알파는 0이다."""
    panel = make_panel({"A": random_walk(5 * 365, 8, drift=0.002, vol=0.01)})
    spec = load_strategy(write_strategy(tmp_path, "beta", "return {'A': 1.0}, state", ["A"]))
    res = run_backtest(spec, panel, ledger=tmp_ledger)
    _, details = compute_quality_score(spec, panel, res, permutation_p=1.0)
    assert details["alpha_ok"] is False


def _with_grid(tmp_path, name, params, grid):
    p = write_strategy(tmp_path, name, "return {'A': 1.0}, state", ["A"])
    text = p.read_text().replace('"params": {}', f'"params": {params!r}').replace('"param_grid": {}', f'"param_grid": {grid!r}')
    p.write_text(text)
    return load_strategy(p)


@pytest.mark.parametrize("grid, expected", [
    ({}, False),                      # 파라미터가 있는데 격자가 없음
    ({"n": [19, 20, 21]}, False),     # ±5%: ±25%보다 좁음
    ({"n": [14, 20, 26]}, True),      # ±30%, 성과가 파라미터와 무관하므로 평원
])
def test_plateau_requires_a_wide_enough_grid(tmp_path, tmp_ledger, grid, expected):
    panel = make_panel({"A": random_walk(3 * 365, 9, drift=0.001)})
    spec = _with_grid(tmp_path, f"g{len(grid)}_{expected}", {"n": 20}, grid)
    res = run_backtest(spec, panel, ledger=tmp_ledger)
    _, details = compute_quality_score(spec, panel, res, permutation_p=1.0)
    assert details["plateau_ok"] is expected


# ---------------------------------------------------------------- 준비 기간 (2026-10-10, RB-1 MDD 원인)
from qv.holdout import Vault  # noqa: E402
from qv.panel import Panel, warmup_start  # noqa: E402
from qv.validate import validate  # noqa: E402


def test_backtest_starts_at_panel_eval_start(tmp_path, tmp_ledger):
    df = random_walk(400, 11)
    eval_start = df.index[300]
    panel = make_panel({"A": df})
    panel = Panel(panel.frames, panel.meta, eval_start=eval_start)
    spec = load_strategy(write_strategy(tmp_path, "hold_w", "return {'A': 1.0}, state", ["A"]))
    res = run_backtest(spec, panel, ledger=tmp_ledger)
    assert res.daily_returns.index.min() > eval_start
    assert panel.slice(df.index[350]).eval_start == eval_start


def test_warmup_start_is_when_every_asset_has_enough_history():
    panel, stock = _mixed(seed=12)
    assert warmup_start(panel, min_obs=60) == stock.index[59]      # 영업일 자산이 늦게 채워진다


def test_holdout_panel_keeps_history_for_warmup():
    df = random_walk(800, 13)
    panel = make_panel({"A": df})
    cutoff = df.index[600]
    dev, hold = Vault(cutoff=str(cutoff.date()), state_path=None).split(panel)
    assert dev.frames["A"].index.max() < cutoff                    # DESIGN: 홀드아웃은 cutoff 당일부터
    assert hold.frames["A"].index.min() == df.index[0]             # 홀드아웃에서도 과거 데이터가 보인다
    assert hold.eval_start == cutoff


def test_sample_length_counts_from_eval_start(tmp_path, tmp_ledger):
    df = random_walk(6 * 365, 14)
    panel = make_panel({"A": df})
    panel = Panel(panel.frames, panel.meta, eval_start=df.index[-2 * 365])   # 평가는 마지막 2년뿐
    spec = load_strategy(write_strategy(tmp_path, "short_eval", "return {'A': 1.0}, state", ["A"]))
    rep = validate(spec, panel, ledger=tmp_ledger,
                   vault=Vault(cutoff=str(df.index[-180].date()), state_path=tmp_path / "v.json"),
                   n_permutations=20, n_bootstrap=20)
    assert rep.gates["G3"].status == "N/A"
    assert rep.gates["G4"].status == "N/A"
