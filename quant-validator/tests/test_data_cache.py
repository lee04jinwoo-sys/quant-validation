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
