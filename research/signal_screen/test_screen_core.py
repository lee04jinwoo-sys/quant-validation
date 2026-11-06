"""screen_core 테스트. 실행: quant-validator/.venv/bin/pytest -q research/signal_screen"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen_core import forward_pairs, holm, shift_test  # noqa: E402


def _ar1(n, phi, rng):
    x = np.zeros(n)
    e = rng.normal(size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_holm_matches_known_example():
    # p = [0.01, 0.04, 0.03, 0.005] → 정렬 [0.005, 0.01, 0.03, 0.04] × [4, 3, 2, 1] → 단조 보정
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_forward_pairs_stay_inside_period():
    idx = pd.date_range("2020-01-01", periods=100, freq="D")
    price = pd.Series(np.arange(1.0, 101.0), index=idx)
    sig = pd.Series(np.arange(100.0), index=idx)
    s, r = forward_pairs(sig, price, start="2020-01-01", end="2020-02-29", h=10)
    assert s.index.max() <= pd.Timestamp("2020-02-19")            # t + 10행 <= 구간 끝
    assert r.loc["2020-02-19"] == pytest.approx(price.loc["2020-02-29"] / price.loc["2020-02-19"] - 1)


def test_planted_signal_is_detected():
    rng = np.random.default_rng(0)
    n, h = 1500, 30
    idx = pd.date_range("2018-01-01", periods=n, freq="D")
    rets = rng.normal(0, 0.03, n)
    price = pd.Series(100 * np.exp(np.cumsum(rets)), index=idx)
    future = pd.Series(np.log(price).shift(-h) - np.log(price), index=idx)
    sig = (future + rng.normal(0, future.std() * 2, n)).ffill()   # 미래 수익률 + 노이즈 → 진짜 신호
    s, r = forward_pairs(sig, price, start=idx[0], end=idx[-1], h=h)
    out = shift_test(s, r, h=h, n_perm=500, rng=np.random.default_rng(1))
    assert out["p_two"] < 0.01


def test_unrelated_persistent_signal_passes_rarely():
    rng = np.random.default_rng(2)
    n, h, hits, trials = 1500, 30, 0, 60
    idx = pd.date_range("2018-01-01", periods=n, freq="D")
    for _ in range(trials):
        price = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.03, n))), index=idx)
        sig = pd.Series(_ar1(n, 0.99, rng), index=idx)              # 아주 천천히 변하지만 가격과 무관
        s, r = forward_pairs(sig, price, start=idx[0], end=idx[-1], h=h)
        hits += shift_test(s, r, h=h, n_perm=300, rng=rng)["p_two"] < 0.05
    assert hits / trials <= 0.15                                    # 명목 5%, 표본 오차 감안
