"""데이터 캐시 회귀 테스트 (2026-10-10).

결함: 캐시가 시작일만 포함하면 영원히 재사용되어 새 데이터가 들어오지 않았고,
캐시를 만든 시점의 진행 중인 봉이 저장되어 다음 날 확정봉처럼 쓰였다.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qv.data as data  # noqa: E402

UTC = timezone.utc


def _fake_yf(end_day):
    calls = []

    def download(ticker, start=None, end=None, progress=False, **kw):
        calls.append(ticker)
        idx = pd.date_range("2024-01-01", end_day, freq="B")
        return pd.DataFrame({"Close": np.linspace(100, 200, len(idx))}, index=idx)

    return download, calls


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    return tmp_path


def test_cache_is_refreshed_on_a_new_utc_day(tmp_cache, monkeypatch):
    dl, calls = _fake_yf("2026-10-09")
    monkeypatch.setattr(data.yf, "download", dl)
    d1 = datetime(2026, 10, 10, 1, 0, tzinfo=UTC)
    data._load_or_fetch_traditional("KOSPI", "^KS11", "2024-01-01", now_utc=d1)
    data._load_or_fetch_traditional("KOSPI", "^KS11", "2024-01-01", now_utc=d1)   # 같은 날: 캐시 사용
    assert len(calls) == 1

    dl2, calls2 = _fake_yf("2026-10-12")
    monkeypatch.setattr(data.yf, "download", dl2)
    d2 = datetime(2026, 10, 13, 0, 10, tzinfo=UTC)                                   # 다음 날: 다시 받는다
    out = data._load_or_fetch_traditional("KOSPI", "^KS11", "2024-01-01", now_utc=d2)
    assert len(calls2) == 1
    assert out.index.max() == pd.Timestamp("2026-10-12")


def test_incomplete_rows_are_never_written_to_cache(tmp_cache, monkeypatch):
    dl, _ = _fake_yf("2026-10-10")                                                   # 10-10 행 포함
    monkeypatch.setattr(data.yf, "download", dl)
    now = datetime(2026, 10, 10, 13, 0, tzinfo=UTC)                                   # 10-10은 아직 진행 중
    data._load_or_fetch_traditional("KOSPI", "^KS11", "2024-01-01", now_utc=now)
    cached = pd.read_parquet(tmp_cache / "KOSPI_KRW.parquet")
    assert cached.index.max() == pd.Timestamp("2026-10-09")


# ---------------------------------------------------------------- 업비트 페이지 받기 (서버에서 2021년부터만 받아진 결함)
class _Resp:
    def __init__(self, status, payload=None):
        self.status_code, self._payload = status, payload or []

    def json(self):
        return self._payload


def _candles(end, n):
    days = pd.date_range(end=end, periods=n, freq="D")[::-1]
    return [{"candle_date_time_utc": d.strftime("%Y-%m-%dT00:00:00"), "trade_price": 100.0 + i} for i, d in enumerate(days)]


class _FakeSession:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return self.script.pop(0)


def test_upbit_rate_limit_is_retried_not_truncated(monkeypatch):
    pages = [_Resp(200, _candles("2026-10-09", 200)), _Resp(429), _Resp(200, _candles("2026-03-22", 200)), _Resp(200, [])]
    sess = _FakeSession(pages)
    monkeypatch.setattr(data.requests, "Session", lambda: sess)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    df = data._fetch_upbit_candles("BTC", "2025-01-01")
    assert len(df) == 400                                            # 429 뒤에도 두 번째 페이지를 받았다


def test_upbit_persistent_error_raises(monkeypatch):
    sess = _FakeSession([_Resp(200, _candles("2026-10-09", 200))] + [_Resp(429)] * 20)
    monkeypatch.setattr(data.requests, "Session", lambda: sess)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        data._fetch_upbit_candles("BTC", "2018-01-01")              # 일부만 돌려주지 말고 실패해야 한다


# ---------------------------------------------------------------- 종료일, 시작일, 다운로드 실패 (2026-12-28)
NOW = datetime(2026, 10, 10, 1, 0, tzinfo=UTC)                     # 토요일. 확정된 마지막 날은 10-09(금)


def _series(start, end, freq="B", lo=100.0, hi=200.0):
    idx = pd.date_range(start, end, freq=freq)
    return pd.Series(np.linspace(lo, hi, len(idx)), index=idx)


@pytest.fixture
def market(tmp_cache, monkeypatch):
    """모든 원천을 가짜 시계열로 바꾼다. 시험에서 market의 값을 바꾸거나 비워 실패를 흉내 낸다."""
    m = {
        "^GSPC": _series("1985-01-02", "2026-10-10"),
        "^KS11": _series("2000-01-04", "2026-10-10"),
        "USDKRW=X": _series("2003-12-01", "2026-10-10", lo=1100, hi=1400),
        "BTC-USD": _series("2014-09-17", "2026-10-10", freq="D"),
        "FRED": _series("1981-04-13", "2026-10-02", lo=700, hi=1350),
        "UPBIT": _series("2017-09-25", "2026-10-09", freq="D", lo=1e5, hi=3e5),
        "calls": [],
    }

    def download(tickers, start=None, end=None, progress=False, **kw):
        m["calls"].append(tickers)
        one = isinstance(tickers, str)
        cols = {t: m[t] for t in ([tickers] if one else tickers)}
        df = pd.DataFrame(cols)
        df = df[df.index >= pd.Timestamp(start)]
        if end is not None:
            df = df[df.index < pd.Timestamp(end)]                 # 야후의 end는 그날을 포함하지 않는다
        return pd.DataFrame({"Close": df.iloc[:, 0]}) if one else pd.concat({"Close": df}, axis=1)

    def upbit(symbol, start):
        m["calls"].append(f"UPBIT-{symbol}")
        s = m["UPBIT"]
        return s[s.index >= pd.Timestamp(start)].to_frame("crypto_krw")

    monkeypatch.setattr(data.yf, "download", download)
    monkeypatch.setattr(data, "_fetch_fred_usdkrw", lambda: m["FRED"])
    monkeypatch.setattr(data, "_fetch_upbit_candles", upbit)
    return m


EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))


def test_run_with_end_date_does_not_truncate_later_runs(market):
    early = data.load_panel(["KOSPI", "SPX", "BTC"], "2018-01-01", end="2020-12-31", now_utc=NOW)
    for a in early.assets:
        assert early.frames[a].index[-1] == pd.Timestamp("2020-12-31"), a   # 종료일 당일까지 포함
    full = data.load_panel(["KOSPI", "SPX", "BTC"], "2018-01-01", now_utc=NOW)
    for a in full.assets:
        assert full.frames[a].index[-1] == pd.Timestamp("2026-10-09"), a
    assert np.isfinite(full.frames["BTC"]["kimp"].iloc[-1])


@pytest.mark.parametrize("asset, start", [("BTC", "2016-05-11"), ("KOSPI", "2018-01-06")])   # 상장 전, 토요일
def test_cache_hits_when_data_begins_after_the_requested_start(market, asset, start):
    first = data.load_panel([asset], start, now_utc=NOW)
    n = len(market["calls"])
    again = data.load_panel([asset], start, now_utc=NOW)
    assert len(market["calls"]) == n
    pd.testing.assert_frame_equal(first.frames[asset], again.frames[asset], check_freq=False)
    data.load_panel([asset], "2015-01-01", now_utc=NOW)            # 더 이른 시작일은 다시 받는다
    assert len(market["calls"]) > n


def test_old_plain_timestamp_stamp_is_a_miss(market, tmp_cache):
    data.load_panel(["KOSPI"], "2018-01-01", now_utc=NOW)
    (tmp_cache / "KOSPI_KRW.fetched").write_text(NOW.isoformat())
    n = len(market["calls"])
    data.load_panel(["KOSPI"], "2018-01-01", now_utc=NOW)
    assert len(market["calls"]) == n + 1


@pytest.mark.parametrize("asset, source, broken", [
    ("KOSPI", "^KS11", EMPTY),
    ("KOSPI", "^KS11", _series("2000-01-04", "2026-09-25")),        # 확정일보다 14일 뒤처짐
    ("SPX", "USDKRW=X", EMPTY),                                     # FRED만 남으면 최근 며칠이 사라진다
    ("SPX", "USDKRW=X", _series("2003-12-01", "2026-10-07")),       # 환율이 자산의 마지막 종가를 덮지 못한다
    ("BTC", "BTC-USD", EMPTY),
    ("BTC", "USDKRW=X", EMPTY),
    ("BTC", "UPBIT", EMPTY),
])
def test_failed_download_raises_and_is_not_cached(market, tmp_cache, asset, source, broken):
    good, market[source] = market[source], broken
    with pytest.raises(RuntimeError):
        data.load_panel([asset], "2018-01-01", now_utc=NOW)
    assert not list(tmp_cache.glob("*.parquet"))
    market[source] = good                                          # 같은 날 다시 실행하면 정상으로 받는다
    assert data.load_panel([asset], "2018-01-01", now_utc=NOW).frames[asset].index[-1] == pd.Timestamp("2026-10-09")


def test_fred_failure_matters_only_before_yahoo_history(market, tmp_cache):
    expected = data.load_panel(["SPX"], "2018-01-01", now_utc=NOW).frames["SPX"]
    for f in tmp_cache.iterdir():
        f.unlink()
    market["FRED"] = EMPTY
    pd.testing.assert_frame_equal(data.load_panel(["SPX"], "2018-01-01", now_utc=NOW).frames["SPX"], expected)
    with pytest.raises(RuntimeError):
        data.load_panel(["SPX"], "1990-01-01", now_utc=NOW)         # 2003년 이전 환율은 FRED뿐이다


def test_cached_fx_without_the_latest_close_is_fetched_again(market):
    market["^GSPC"] = _series("1985-01-02", "2026-10-08")
    market["USDKRW=X"] = _series("2003-12-01", "2026-10-08")
    data.load_panel(["SPX"], "2018-01-01", now_utc=NOW)
    market["GC=F"] = _series("2000-08-30", "2026-10-09")            # 금은 하루 더 새 종가가 있다
    market["USDKRW=X"] = _series("2003-12-01", "2026-10-09")
    assert data.load_panel(["GOLD"], "2018-01-01", now_utc=NOW).frames["GOLD"].index[-1] == pd.Timestamp("2026-10-09")


def test_long_holiday_is_not_an_error(market):
    market["^KS11"] = _series("2000-01-04", "2017-09-29")           # 2017년 추석: 9-29 다음 거래일이 10-10
    now = datetime(2017, 10, 10, 23, 0, tzinfo=UTC)
    assert data.load_panel(["KOSPI"], "2016-01-01", now_utc=now).frames["KOSPI"].index[-1] == pd.Timestamp("2017-09-29")
