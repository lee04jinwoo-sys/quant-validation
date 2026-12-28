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


# ---------------------------------------------------------------- 홀드아웃은 마지막에, 판정할 수 있을 때만 연다
import json  # noqa: E402

from qv import cli, validate as validate_module  # noqa: E402
from qv.holdout import Vault  # noqa: E402
from qv.ledger import Ledger  # noqa: E402
from qv.validate import validate  # noqa: E402


def _hold(view, params, state):
    return {"A": 1.0}, state


def test_too_short_holdout_stays_sealed(tmp_path):
    panel = make_panel({"A": random_walk(1465, 1)})                  # 2018-01-01부터. 홀드아웃은 4일
    for _ in range(2):
        rep = validate(_spec(_hold), panel, ledger=Ledger(tmp_path / "l.csv"),
                       vault=Vault("2022-01-01", tmp_path / "v.json"), n_permutations=10, n_bootstrap=10)
        assert "길이 부족" in rep.gates["G3"].reason                 # 두 번째도 "오염됨"이 아니다
    assert Vault("2022-01-01", tmp_path / "v.json").open("s") is False


def test_holdout_is_opened_after_every_other_check(tmp_path, monkeypatch):
    order = []
    names = ["check_g1", "check_g2", "check_g4", "check_g5", "check_g6", "permutation_test", "block_bootstrap",
             "run_extra_lag_test", "compute_quality_score"]
    for name in names:
        real = getattr(validate_module, name)
        monkeypatch.setattr(validate_module, name, lambda *a, _r=real, _n=name, **k: (order.append(_n), _r(*a, **k))[1])

    class RecordingVault(Vault):
        def open(self, strategy_name):
            order.append("open")
            return super().open(strategy_name)

    rep = validate(_spec(_hold), make_panel({"A": random_walk(2200, 10)}), ledger=Ledger(tmp_path / "l.csv"),
                   vault=RecordingVault("2023-01-01"), n_permutations=10, n_bootstrap=10)
    assert order[-1] == "open" and set(order[:-1]) == set(names)
    assert list(rep.gates) == ["G1", "G2", "G3", "G4", "G5", "G6"]


# ---------------------------------------------------------------- 홀드아웃 열람 기록
@pytest.mark.parametrize("content", ["{", "", "[]", "{}", '{"opened_strategies": {"s": null}}'])
def test_unreadable_vault_state_raises(tmp_path, content):
    path = tmp_path / "v.json"
    path.write_text(content)
    with pytest.raises(RuntimeError):
        Vault(state_path=path)
    assert path.read_text() == content                               # 덮어쓰지 않는다


def test_legacy_vault_records_are_merged_and_survive_cache_deletion(tmp_path):
    new, old = tmp_path / "vault_state.json", tmp_path / "data_cache" / "vault_state.json"
    Vault(state_path=old).open("before_move")
    Vault(state_path=new).open("after_move")
    Vault(state_path=new, legacy_path=old)                           # 합치기만 하고 열지는 않는다
    old.unlink()
    assert json.loads(new.read_text()) == {"opened_strategies": {"after_move": 1, "before_move": 1}}
    vault = Vault(state_path=new, legacy_path=old)
    assert vault.open("before_move") is True and vault.open("after_move") is True and vault.open("other") is False


def test_cli_keeps_vault_state_outside_the_cache(monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    def fake_vault(cutoff, state_path, legacy_path):
        seen.update(state=state_path, legacy=legacy_path)
        raise Stop

    monkeypatch.setattr(cli, "Vault", fake_vault)
    monkeypatch.setattr(cli, "load_panel", lambda *a, **k: make_panel({"A": random_walk(300, 1)}))
    with pytest.raises(Stop):
        cli.validate_strategy_cli(ROOT / "examples" / "logic1_b.py")
    assert seen["state"] == ROOT.parent / "vault_state.json"
    assert seen["legacy"] == ROOT / "data_cache" / "vault_state.json"


# ---------------------------------------------------------------- G6: 구성요소 기여, 베이스라인 이름
from qv.gates import build_baseline_spec, check_g6  # noqa: E402
from qv.robustness import block_bootstrap  # noqa: E402


def _trend(view, params, state):
    """'trend'만 아는 신호: 끄면 매일 보유한다."""
    c = view.history("A", lookback=2)
    on = "trend" in params.get("_disabled", ()) or (len(c) == 2 and c.iloc[-1] > c.iloc[-2])
    return {"A": 1.0 if on else 0.0}, state


def _trending_panel():
    df = random_walk(800, 3)
    r = 0.01 * np.sin(np.arange(800) / 10) + 0.001                    # 추세가 이어지는 가격
    return make_panel({"A": pd.DataFrame({"close": 100 * np.cumprod(1 + r)}, index=df.index)})


@pytest.mark.parametrize("components, status", [([], "PASS"), (["trend"], "PASS"), (["trned"], "FAIL"), (["trend", "trned"], "FAIL")])
def test_g6_component_without_effect_fails(components, status):
    spec, panel = _spec(_trend, components=components), _trending_panel()
    gate = check_g6(spec, panel, run_backtest(spec, panel, record=False))
    assert gate.status == status, gate.reason
    assert status == "PASS" or "trned" in gate.reason


def test_unknown_baseline_raises():
    panel = _trending_panel()
    spec = _spec(_trend, baseline="sma200")
    with pytest.raises(ValueError):
        check_g6(spec, panel, run_backtest(spec, panel, record=False))
    empty = _spec(_trend, baseline="")
    assert check_g6(empty, panel, run_backtest(empty, panel, record=False)).status == "PASS"   # 비워 두면 보유
    for known in ("buy_and_hold", "sma200_binary"):
        assert build_baseline_spec(spec, known).name == f"baseline_{known}"


# ---------------------------------------------------------------- 부트스트랩 블록 길이
def _ar1(phi, n=3000, seed=0):
    e = np.random.default_rng(seed).normal(0, 0.01, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return pd.Series(x, index=pd.date_range("2018-01-01", periods=n))


def test_bootstrap_uses_the_longest_block_when_autocorrelation_does_not_decay():
    lo, hi = block_bootstrap(_ar1(0.99), n_bootstrap=300)
    assert hi - lo > 8                                                # 20일 블록이면 6.1로 너무 좁다


def test_bootstrap_of_ordinary_returns_is_unchanged():
    assert block_bootstrap(_ar1(0.0), n_bootstrap=300) == pytest.approx([-1.5273810703501156, -0.17626994988419875], abs=1e-12)


# ---------------------------------------------------------------- 전략 정적 검사
import ast  # noqa: E402

from qv.strategy import StrategyLintError, _lint_ast, load_strategy  # noqa: E402


@pytest.mark.parametrize("code", [
    "from pandas import read_csv",
    "from pandas import *\nread_csv(name)",
    "import pathlib\npathlib.Path(name).open()",
    "import numpy as np\nnp.load(name)",
    "from numpy import genfromtxt as g",
    "from qv.data import load_panel",
    "from . import helper",
    "import os",
    "import subprocess",
    "__import__(name)",
    "x = '/home/me/prices'",
    "x = '../data/btc'",
    "x = 'C:\\\\data\\\\btc'",
    "x = 'https://example.com/prices'",
    "x = 'btc.csv'",
    "x = f'{name}.parquet'",
])
def test_lint_rejects_data_access(code):
    with pytest.raises(StrategyLintError):
        _lint_ast(ast.parse(code))


def test_lint_accepts_ordinary_strategies():
    _lint_ast(ast.parse('''"""설명: results/rb2_criteria.md 4장, prices.csv 형식 참고"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from datetime import date
HYPOTHESIS = "BTC/ETH 비율과 S&P 500/금, 수익/위험은 A / B로 본다."
UNIT = "KRW/USD"
SEP = "/"
label = f"{1}/{2}"
x = np.log(pd.Series([1.0, 2.0])).rolling(2).mean()
'''))
    for path in [*(ROOT / "examples").glob("*.py"), *(ROOT / "strategies").glob("*.py")]:
        assert load_strategy(path).name == path.stem


# ---------------------------------------------------------------- 결과 문서
from qv.report import generate_report_markdown  # noqa: E402


def _report(tmp_path, cutoff, spec=None, **kw):
    panel = make_panel({"A": random_walk(2200, 10)})                 # 2018-01-01 ~ 2024-01-09
    rep = validate(spec or _spec(_hold), panel, ledger=Ledger(tmp_path / "l.csv"), vault=Vault(cutoff), **kw)
    return rep, generate_report_markdown(rep, panel, git_hash="x")


def test_report_prints_the_settings_of_the_run(tmp_path):
    _, md = _report(tmp_path, "2023-01-01", n_permutations=20, n_bootstrap=30)
    assert "2018-01-01 ~ 2022-12-31" in md
    assert "(Test, OOS): 2023-01-01 ~ 2024-01-09" in md
    assert "20회 비중 원형 이동" in md and "1,000회" not in md


def test_report_without_holdout_data_says_so(tmp_path):
    _, md = _report(tmp_path, "2025-10-01", n_permutations=20, n_bootstrap=20)
    assert "2018-01-01 ~ 2024-01-09" in md
    assert "(Test, OOS): 없음" in md


def _ma(view, params, state):
    c = view.history("A", lookback=params["n"])
    return {"A": 1.0 if c.iloc[-1] >= c.mean() else 0.0}, state


def test_report_shows_measured_numbers_and_lists_what_is_not_checked(tmp_path):
    spec = _spec(_ma, params={"n": 20}, param_grid={"n": [14, 20, 26]})
    rep, md = _report(tmp_path, "2023-01-01", spec, n_permutations=20, n_bootstrap=20)
    rob = rep.robustness
    assert "필수 전 항목" not in md and "일관적인지 검증" not in md
    assert f"CAGR {rob['trimmed']['trimmed_CAGR'] * 100:.1f}% (제거 전 {rep.metrics['CAGR'] * 100:.1f}%)" in md
    assert f"최저 {rob['plateau']['min_grid_sharpe']:.2f} / 최고 {rob['plateau']['optimal_sharpe']:.2f}" in md
    for year, row in rob["subperiods"].items():
        assert f"| {year} | {row['count']} | {row['CAGR'] * 100:.1f}% |" in md
    assert list(rob["cost_curve"]) == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert rob["cost_curve"][1.0]["Sharpe"] == rep.metrics["Sharpe"]
    unchecked = md.split("### 확인하지 않은 항목")[1].split("## 5.")[0]
    for item in ("요일/갭", "용량", "최악 연도", "손익분기"):
        assert item in unchecked


def test_report_without_grid_or_components(tmp_path):
    _, md = _report(tmp_path, "2023-01-01", n_permutations=20, n_bootstrap=20)
    assert "격자 계산 없음 (no parameters)" in md and "구성요소 없음 | 해당 없음" in md
