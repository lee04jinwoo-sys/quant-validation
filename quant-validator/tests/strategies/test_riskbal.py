"""RB 전략 파일이 HYPOTHESIS.md 4장의 정의대로 동작하는지 확인한다 (수익률은 보지 않는다)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "acceptance"))

from conftest import make_panel  # noqa: E402
from qv.strategy import load_strategy  # noqa: E402
from qv.view import PointInTimeView  # noqa: E402

ASSETS = ["BTC", "ETH", "SPX", "KOSPI", "GOLD"]
DAILY_VOL = {"BTC": 0.04, "ETH": 0.05, "SPX": 0.01, "KOSPI": 0.012, "GOLD": 0.008}
ANN = {"BTC": 365, "ETH": 365, "SPX": 252, "KOSPI": 252, "GOLD": 252}


def _panel(trend_down=(), n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    frames = {}
    for i, a in enumerate(ASSETS):
        # 정확한 변동성: 부호만 무작위인 고정 크기 로그수익률 → 표준편차가 DAILY_VOL과 거의 같다
        r = DAILY_VOL[a] * rng.choice([-1.0, 1.0], size=n)
        drift = -0.004 if a in trend_down else 0.004          # 200일선 위/아래를 확실히 가르는 추세
        frames[a] = pd.DataFrame({"close": 100 * np.exp(np.cumsum(r + drift))}, index=idx)
    return make_panel(frames)


def _expected_base():
    inv = {a: 1.0 / (DAILY_VOL[a] * np.sqrt(ANN[a])) for a in ASSETS}
    s = sum(inv.values())
    return {a: v / s for a, v in inv.items()}


def _weights(spec, panel, day, state=None):
    w, st = spec.signal(PointInTimeView(panel, pd.Timestamp(day)), dict(spec.params), state or {})
    return w, st


@pytest.fixture(scope="module")
def rb1():
    return load_strategy(ROOT / "strategies" / "rb1_inverse_vol.py")


@pytest.fixture(scope="module")
def rb2():
    return load_strategy(ROOT / "strategies" / "rb2_inverse_vol_trend.py")


def test_rb1_weights_are_inverse_annualized_vol(rb1):
    w, _ = _weights(rb1, _panel(), "2021-01-01")
    exp = _expected_base()
    for a in ASSETS:
        assert w[a] == pytest.approx(exp[a], rel=0.05), a
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)


def test_rb2_below_trend_share_stays_in_cash(rb2):
    w, _ = _weights(rb2, _panel(trend_down=("ETH",)), "2021-01-01")
    exp = _expected_base()
    assert w["ETH"] == 0.0
    for a in ["BTC", "SPX", "KOSPI", "GOLD"]:
        assert w[a] == pytest.approx(exp[a], rel=0.05), a       # 다른 자산에 재배분하지 않음
    assert sum(w.values()) == pytest.approx(1.0 - exp["ETH"], rel=0.05)


def test_base_weights_only_change_at_month_start(rb1):
    panel = _panel()
    _, st = _weights(rb1, panel, "2021-01-01")
    w_mid, st2 = _weights(rb1, panel, "2021-01-20", st)
    assert w_mid == st["base"]                                    # 월중에는 그대로
    _, st3 = _weights(rb1, panel, "2021-02-01", st2)
    assert st3["month"] == (2021, 2)


def test_asset_without_enough_history_gets_zero(rb1):
    w, _ = _weights(rb1, _panel(n=400), "2020-01-30")             # 60개 관측치 전
    assert all(v == 0.0 for v in w.values())
