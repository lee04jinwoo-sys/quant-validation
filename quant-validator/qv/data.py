from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from qv.panel import AssetMeta, Panel

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"


def drop_incomplete(
    df: pd.DataFrame,
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    """Drops incomplete daily candles whose date is >= current UTC date.

    Day D candle is confirmed only when now_utc >= (D + 1) 00:00:00 UTC.
    The latest confirmed date is (now_utc.date() - timedelta(days=1)).
    """
    if df.empty:
        return df

    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    elif now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    cutoff_date = pd.Timestamp(now_utc.date() - timedelta(days=1))
    return df.loc[df.index <= cutoff_date]


def _fetch_upbit_candles(symbol: str, start_date: str) -> pd.DataFrame:
    market = f"KRW-{symbol}"
    url = "https://api.upbit.com/v1/candles/days"
    candles = []
    session = requests.Session()

    to_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    start_dt = pd.to_datetime(start_date)

    # Upbit allows ~10 requests/s. Rate limits and server errors are retried with backoff; if a page
    # still cannot be fetched we raise instead of silently returning a truncated history.
    max_attempts = 8
    while True:
        params = {"market": market, "count": 200, "to": to_date}
        for attempt in range(max_attempts):
            try:
                resp = session.get(url, params=params, timeout=10)
            except Exception as e:  # network error
                last_error = repr(e)
            else:
                if resp.status_code == 200:
                    break
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code != 429 and resp.status_code < 500:
                    raise RuntimeError(f"Upbit {market} candles failed: {last_error}")
            time.sleep(min(0.5 * 2**attempt, 10.0))
        else:
            raise RuntimeError(f"Upbit {market} candles failed after {max_attempts} attempts ({last_error}) "
                               f"at to={to_date}; refusing to return a truncated history")
        data = resp.json()
        if not data:
            break  # reached the listing date
        candles.extend(data)
        earliest_dt = pd.to_datetime(data[-1]["candle_date_time_utc"])
        to_date = earliest_dt.strftime("%Y-%m-%d %H:%M:%S")
        if earliest_dt <= start_dt:
            break
        time.sleep(0.12)

    if not candles:
        return pd.DataFrame(columns=["crypto_krw"])

    df = pd.DataFrame(candles)
    df["date"] = pd.to_datetime(df["candle_date_time_utc"]).dt.date
    df = df.rename(columns={"trade_price": "crypto_krw"})
    df = df[["date", "crypto_krw"]].drop_duplicates(subset=["date"])
    df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df[df.index >= start_dt]


def _fetch_fred_usdkrw() -> pd.Series:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXKOUS"
    try:
        fred = pd.read_csv(url)
        fred["date"] = pd.to_datetime(fred["observation_date"])
        fred["rate"] = pd.to_numeric(fred["DEXKOUS"], errors="coerce")
        s = fred.dropna().set_index("date")["rate"].sort_index()
        return s
    except Exception:
        return pd.Series(dtype=float)


def _now(now_utc: datetime | None) -> datetime:
    return now_utc if now_utc is not None else datetime.now(timezone.utc)


def _read_fresh_cache(cache_file: Path, start: str, now_utc: datetime) -> pd.DataFrame | None:
    """Cached frame if it was fetched on the current UTC day and covers `start`, else None.

    Refreshing once per UTC day is what lets a daily paper run see the newly confirmed candle.
    """
    stamp = cache_file.with_suffix(".fetched")
    if not cache_file.exists() or not stamp.exists():
        return None
    try:
        fetched = datetime.fromisoformat(stamp.read_text().strip())
        if fetched.astimezone(timezone.utc).date() < now_utc.astimezone(timezone.utc).date():
            return None
        df = pd.read_parquet(cache_file)
        return df if len(df) and df.index[0] <= pd.to_datetime(start) else None
    except Exception:
        return None


def _write_cache(df: pd.DataFrame, cache_file: Path, now_utc: datetime) -> pd.DataFrame:
    """Drop rows that were still in progress at fetch time, then write the cache and its fetch stamp."""
    df = drop_incomplete(df, now_utc)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_file)
    cache_file.with_suffix(".fetched").write_text(now_utc.astimezone(timezone.utc).isoformat())
    return df


def _get_usd_krw_series(start: str, end: str | None = None, now_utc: datetime | None = None) -> pd.Series:
    now_utc = _now(now_utc)
    cache_file = CACHE_DIR / "USDKRW_combined.parquet"
    cached = _read_fresh_cache(cache_file, start, now_utc)
    if cached is not None:
        return cached["rate"]

    fred_s = _fetch_fred_usdkrw()
    try:
        yf_df = yf.download("USDKRW=X", start="2003-12-01", progress=False)
        close_col = "Adj Close" if "Adj Close" in yf_df else "Close"
        yf_s = yf_df[close_col]
        if isinstance(yf_s, pd.DataFrame):
            yf_s = yf_s.iloc[:, 0]
        yf_s.index = pd.to_datetime(yf_s.index).tz_localize(None)
    except Exception:
        yf_s = pd.Series(dtype=float)

    # Combine: FRED historical + Yahoo recent
    combined = pd.concat([fred_s, yf_s], axis=0)
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    # Forward fill across calendar days (FX market closes on weekends)
    full_idx = pd.date_range(combined.index[0], combined.index[-1], freq="D")
    combined = combined.reindex(full_idx).ffill().dropna()
    combined.name = "rate"

    return _write_cache(pd.DataFrame({"rate": combined}), cache_file, now_utc)["rate"]


def _load_or_fetch_crypto(symbol: str, start: str, end: str | None = None, now_utc: datetime | None = None) -> pd.DataFrame:
    now_utc = _now(now_utc)
    cache_file = CACHE_DIR / f"{symbol}_KRW.parquet"
    cached = _read_fresh_cache(cache_file, start, now_utc)
    if cached is not None:
        return cached

    upbit_df = _fetch_upbit_candles(symbol, start)
    yf_symbol = f"{symbol}-USD"
    yf_data = yf.download([yf_symbol, "USDKRW=X"], start=start, end=end, progress=False)
    close_df = yf_data["Adj Close"] if "Adj Close" in yf_data else yf_data["Close"]

    crypto_usd = close_df[yf_symbol]
    if isinstance(crypto_usd, pd.DataFrame):
        crypto_usd = crypto_usd.iloc[:, 0]
    usd_krw = close_df["USDKRW=X"]
    if isinstance(usd_krw, pd.DataFrame):
        usd_krw = usd_krw.iloc[:, 0]

    yf_merged = pd.DataFrame({
        "crypto_usd": crypto_usd,
        "usd_krw": usd_krw.ffill(),
    })
    yf_merged.index = pd.to_datetime(yf_merged.index).tz_localize(None)

    # Review #008 B-1: Left join on Upbit to retain KRW close even if Yahoo is missing
    merged = pd.merge(upbit_df, yf_merged, left_index=True, right_index=True, how="left")
    kimp_raw = ((merged["crypto_krw"] / (merged["crypto_usd"] * merged["usd_krw"])) - 1.0) * 100.0
    kimp_smoothed = kimp_raw.rolling(window=7, min_periods=3).mean()

    out = pd.DataFrame({
        "close": merged["crypto_krw"].astype(float),
        "kimp": kimp_smoothed.astype(float),
    }, index=merged.index)
    out = out.dropna(subset=["close"])
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()

    return _write_cache(out, cache_file, now_utc)


def _load_or_fetch_traditional(
    asset: str,
    yf_ticker: str,
    start: str,
    end: str | None = None,
    currency: str = "KRW",
    now_utc: datetime | None = None,
) -> pd.DataFrame:
    now_utc = _now(now_utc)
    cache_file = CACHE_DIR / f"{asset}_{currency}.parquet"
    cached = _read_fresh_cache(cache_file, start, now_utc)
    if cached is not None:
        return cached

    yf_data = yf.download(yf_ticker, start=start, end=end, progress=False)
    close_col = "Adj Close" if "Adj Close" in yf_data else "Close"
    close_s = yf_data[close_col]
    if isinstance(close_s, pd.DataFrame):
        close_s = close_s.iloc[:, 0]
    close_s = close_s.dropna()
    close_s.index = pd.to_datetime(close_s.index).tz_localize(None)

    if currency == "KRW" and asset in ("SPX", "GOLD"):
        fx_s = _get_usd_krw_series(start, end, now_utc=now_utc)
        common_idx = close_s.index.intersection(fx_s.index)
        close_s = close_s.loc[common_idx] * fx_s.loc[common_idx]

    out = pd.DataFrame({"close": close_s.astype(float)}, index=close_s.index)
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()

    return _write_cache(out, cache_file, now_utc)


ASSET_CONFIG: dict[str, dict[str, Any]] = {
    "BTC": {
        "type": "crypto",
        "symbol": "BTC",
        "meta": AssetMeta(
            calendar="crypto",
            currency="KRW",
            source="upbit+yahoo",
            survivorship_safe=True,
            contaminated=True,
            cost_bps=4.0,
            execution_lag=0,
        ),
    },
    "ETH": {
        "type": "crypto",
        "symbol": "ETH",
        "meta": AssetMeta(
            calendar="crypto",
            currency="KRW",
            source="upbit+yahoo",
            survivorship_safe=True,
            contaminated=False,
            cost_bps=5.0,
            execution_lag=0,
        ),
    },
    "SPX": {
        "type": "traditional",
        "yf_ticker": "^GSPC",
        "meta": AssetMeta(
            calendar="nyse",
            currency="KRW",
            source="yahoo",
            survivorship_safe=True,
            contaminated=False,
            cost_bps=5.0,
            execution_lag=1,
        ),
    },
    "KOSPI": {
        "type": "traditional",
        "yf_ticker": "^KS11",
        "meta": AssetMeta(
            calendar="krx",
            currency="KRW",
            source="yahoo",
            survivorship_safe=True,
            contaminated=False,
            cost_bps=5.0,
            execution_lag=1,
        ),
    },
    "GOLD": {
        "type": "traditional",
        "yf_ticker": "GC=F",
        "meta": AssetMeta(
            calendar="comex",
            currency="KRW",
            source="yahoo",
            survivorship_safe=True,
            contaminated=False,
            cost_bps=5.0,
            execution_lag=1,
        ),
    },
}


def load_panel(
    assets: list[str],
    start: str,
    end: str | None = None,
    now_utc: datetime | None = None,
    currency: str = "KRW",
) -> Panel:
    frames: dict[str, pd.DataFrame] = {}
    meta: dict[str, AssetMeta] = {}

    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end) if end is not None else None

    for asset in assets:
        if asset not in ASSET_CONFIG:
            raise ValueError(f"Asset '{asset}' is not recognized in v1 universe.")

        cfg = ASSET_CONFIG[asset]
        if cfg["type"] == "crypto":
            df = _load_or_fetch_crypto(cfg["symbol"], start, end, now_utc=now_utc)
        else:
            df = _load_or_fetch_traditional(
                asset, cfg["yf_ticker"], start, end, currency=currency, now_utc=now_utc
            )

        # Drop incomplete candles
        df = drop_incomplete(df, now_utc)

        # Filter date range
        mask = df.index >= start_dt
        if end_dt is not None:
            mask = mask & (df.index <= end_dt)
        df = df.loc[mask]

        if cfg["type"] == "crypto" and len(df) > 1:
            expected_dates = pd.date_range(df.index[0], df.index[-1], freq="D")
            missing_dates = expected_dates.difference(df.index)
            if len(missing_dates) > 0:
                import logging
                logging.getLogger("QuantValidator").warning(
                    f"Asset {asset} has {len(missing_dates)} missing calendar dates: {missing_dates.strftime('%Y-%m-%d').tolist()[:5]}"
                )

        frames[asset] = df
        asset_meta = AssetMeta(**cfg["meta"].__dict__)
        asset_meta.currency = currency if asset in ("SPX", "GOLD") else asset_meta.currency
        meta[asset] = asset_meta

    return Panel(frames=frames, meta=meta)
