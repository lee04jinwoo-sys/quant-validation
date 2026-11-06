"""크립토 횡단면 분석 테스트 (PROTOCOL.md 2, 3, 6.3). 합성 데이터만 쓴다.

실행: <pandas가 있는 python> -m unittest research/crypto_xsec/test_analyze.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze as an

D = pd.Timestamp


def panel(n_days=120, symbols=("A", "B"), start="2019-01-01", price=100.0, vol=2e6):
    idx = pd.date_range(start, periods=n_days, freq="D")
    close = pd.DataFrame(price, index=idx, columns=list(symbols))
    qvol = pd.DataFrame(vol, index=idx, columns=list(symbols))
    return close, qvol


class TestHoldingReturn(unittest.TestCase):
    def setUp(self):
        self.close, _ = panel(20)
        self.close.loc[D("2019-01-10"), "A"] = 110.0

    def test_normal_exit(self):
        c = self.close.copy()
        c.loc[D("2019-01-02"), "A"] = 100.0
        c.loc[D("2019-01-09"), "A"] = 120.0
        self.assertAlmostEqual(an.holding_return(c, "A", D("2019-01-02"), D("2019-01-09")), 0.2)

    def test_delisted_uses_last_close_in_window(self):
        c = self.close.copy()
        c.loc[D("2019-01-06"):, "A"] = np.nan
        c.loc[D("2019-01-05"), "A"] = 90.0
        self.assertAlmostEqual(an.holding_return(c, "A", D("2019-01-02"), D("2019-01-09")), -0.1)

    def test_no_close_in_window_is_zero(self):
        c = self.close.copy()
        c.loc[D("2019-01-03"):, "A"] = np.nan
        self.assertEqual(an.holding_return(c, "A", D("2019-01-02"), D("2019-01-09")), 0.0)


class TestUniverse(unittest.TestCase):
    def test_filters(self):
        close, qvol = panel(120, symbols=("OLD", "NEW", "THIN", "NOENTRY"))
        listing = pd.Series({"OLD": D("2019-01-01"), "NEW": D("2019-03-15"),
                             "THIN": D("2019-01-01"), "NOENTRY": D("2019-01-01")})
        qvol["THIN"] = 500_000.0
        t = D("2019-04-01")
        close.loc[t + pd.Timedelta(days=1), "NOENTRY"] = np.nan
        self.assertEqual(an.universe(t, close, qvol, listing), ["OLD"])

    def test_volume_median_ignores_missing_days(self):
        close, qvol = panel(120, symbols=("A",))
        listing = pd.Series({"A": D("2019-01-01")})
        t = D("2019-04-01")
        qvol.loc[t - pd.Timedelta(days=29):t, "A"] = np.nan
        qvol.loc[t, "A"] = 2e6           # 30일 중 하루만 값이 있어도 중위수는 그 값
        self.assertEqual(an.universe(t, close, qvol, listing), ["A"])


class TestSignals(unittest.TestCase):
    def test_formulas(self):
        close, _ = panel(60, symbols=("A",))
        t = D("2019-02-25")
        close["A"] = np.arange(60, dtype=float) + 100   # 매일 +1
        s = an.signals(t, close, ["A"])
        c = lambda d: close.loc[t - pd.Timedelta(days=d), "A"]
        self.assertAlmostEqual(s["MOM1W"]["A"], c(0) / c(7) - 1)
        self.assertAlmostEqual(s["MOM4W"]["A"], c(7) / c(28) - 1)
        self.assertAlmostEqual(s["REV1D"]["A"], c(0) / c(1) - 1)
        lr = np.log(close["A"]).diff().loc[t - pd.Timedelta(days=29):t]
        self.assertAlmostEqual(s["LOWVOL"]["A"], lr.std(ddof=1))

    def test_lowvol_needs_25_returns(self):
        close, _ = panel(60, symbols=("A",))
        t = D("2019-02-25")
        close.loc[t - pd.Timedelta(days=20):t - pd.Timedelta(days=10), "A"] = np.nan
        self.assertNotIn("A", an.signals(t, close, ["A"])["LOWVOL"].dropna().index)


class TestQuintiles(unittest.TestCase):
    def test_spread_and_ties_by_symbol(self):
        syms = [f"S{i:02d}" for i in range(20)]
        sig = pd.Series(range(20), index=syms, dtype=float)
        ret = pd.Series(range(20), index=syms, dtype=float)
        spread, w = an.quintile_spread(sig, ret)
        self.assertAlmostEqual(spread, np.mean(range(16, 20)) - np.mean(range(0, 4)))
        tied = pd.Series(1.0, index=syms)
        _, w2 = an.quintile_spread(tied, ret)
        self.assertEqual(sorted(w2["Q1"].index), syms[:4])    # 동점은 심볼 이름순

    def test_too_few_coins(self):
        syms = [f"S{i}" for i in range(19)]
        self.assertIsNone(an.quintile_spread(pd.Series(1.0, index=syms), pd.Series(0.0, index=syms)))


class TestStats(unittest.TestCase):
    def test_newey_west_lag0_matches_plain_t(self):
        x = np.array([0.1, -0.05, 0.2, 0.0, 0.07, -0.02])
        t = an.newey_west_t(x, lag=0)
        self.assertAlmostEqual(t, x.mean() / math.sqrt(x.var(ddof=0) / len(x)))

    def test_holm(self):
        self.assertEqual([round(p, 4) for p in an.holm([0.01, 0.04, 0.03, 0.2])], [0.04, 0.09, 0.09, 0.2])

    def test_segment_by_exit(self):
        self.assertEqual(an.segment(D("2022-12-31")), "discovery")
        self.assertEqual(an.segment(D("2023-01-03")), "confirmation")
        self.assertIsNone(an.segment(D("2025-10-07")))


class TestCost(unittest.TestCase):
    def test_full_sum_of_weight_changes(self):
        prev = pd.Series({"A": 0.5, "B": 0.5})
        new = pd.Series({"B": 0.5, "C": 0.5})
        self.assertAlmostEqual(an.traded(prev, new), 1.0)        # A 0.5 매도 + C 0.5 매수
        self.assertAlmostEqual(an.traded(None, new), 1.0)        # 첫 주는 0에서 진입


class TestEndToEnd(unittest.TestCase):
    def test_planted_momentum_is_found(self):
        rng = np.random.default_rng(0)
        n_sym, days = 40, 500
        idx = pd.date_range("2019-01-01", periods=days, freq="D")
        syms = [f"C{i:02d}" for i in range(n_sym)]
        drift = np.linspace(-0.004, 0.004, n_sym)        # 강한 코인은 계속 강하다 → 모멘텀
        logp = np.cumsum(drift + rng.normal(0, 0.01, (days, n_sym)), axis=0)
        close = pd.DataFrame(100 * np.exp(logp), index=idx, columns=syms)
        qvol = pd.DataFrame(5e6, index=idx, columns=syms)
        listing = pd.Series(idx[0], index=syms)
        weekly = an.run(close, qvol, listing, last_exit=idx[-1])
        mom = weekly[weekly.signal == "MOM1W"]
        self.assertGreater(len(mom), 50)
        self.assertGreater(an.newey_west_t(mom.spread.to_numpy(), 4), 3)
        self.assertTrue((weekly.spread_net <= weekly.spread + 1e-12).all())


if __name__ == "__main__":
    unittest.main()


class TestSplitGaps(unittest.TestCase):
    def test_gap_of_two_missing_days_starts_new_series(self):
        rows = []
        for d in pd.date_range("2022-05-01", "2022-05-13"):
            rows.append(("LUNAUSDT", d, 1.0, 1e7))
        for d in pd.date_range("2022-05-31", "2022-06-10"):
            rows.append(("LUNAUSDT", d, 8.0, 1e7))
        for d in pd.date_range("2022-05-01", "2022-06-10"):
            if d not in (D("2022-05-05"),):          # 하루 결측은 나누지 않는다
                rows.append(("BTCUSDT", d, 100.0, 1e9))
        df = pd.DataFrame(rows, columns=["symbol", "date", "close", "quote_volume"])
        out = an.split_gaps(df)
        self.assertEqual(sorted(out.symbol.unique()), ["BTCUSDT", "LUNAUSDT", "LUNAUSDT~2"])
        self.assertEqual(out[out.symbol == "LUNAUSDT~2"].date.min(), D("2022-05-31"))
        self.assertEqual(out[out.symbol == "LUNAUSDT"].date.max(), D("2022-05-13"))

    def test_three_day_difference_splits_two_day_does_not(self):
        df = pd.DataFrame({"symbol": "X", "date": [D("2020-01-01"), D("2020-01-03"), D("2020-01-06")],
                           "close": 1.0, "quote_volume": 1.0})
        self.assertEqual(sorted(an.split_gaps(df).symbol.unique()), ["X", "X~2"])
