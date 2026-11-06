#!/usr/bin/env python3
"""크립토 횡단면 신호 검정 (PROTOCOL.md 2, 3, 6.3을 그대로 구현한다. 판정 기준은 프로토콜에 있다).

입력: data/daily.csv.gz (fetch_binance.py)
출력: data/weekly_spreads.csv, data/verdict.json, 그리고 표준출력 요약

실행: <pandas가 있는 python> analyze.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DAY = pd.Timedelta(days=1)

START = pd.Timestamp("2019-01-01")
DISCOVERY_END = pd.Timestamp("2022-12-31")
LAST_EXIT = pd.Timestamp("2025-09-30")
MIN_LISTED_DAYS = 60
MIN_MEDIAN_QVOL = 1_000_000.0
MIN_COINS = 20
MIN_LOWVOL_OBS = 25
COST = 0.001          # 편도 10bps
NW_LAG = 4
ALPHA = 0.05
EXPECTED = {"MOM1W": 1, "MOM4W": 1, "REV1D": -1, "LOWVOL": -1}


# --- 패널 --------------------------------------------------------------------------

def split_gaps(df):
    """종가가 2일 이상 연속으로 없으면(날짜 차이 3일 이상) 재개일부터 '<심볼>~2' 같은 다른 시계열로 본다 (6.4)."""
    df = df.sort_values(["symbol", "date"]).copy()
    gap = df.groupby("symbol").date.diff().dt.days
    seg = (gap >= 3).astype(int).groupby(df.symbol).cumsum()
    df["symbol"] = np.where(seg == 0, df.symbol, df.symbol + "~" + (seg + 1).astype(str))
    return df


def load_panel(path):
    df = pd.read_csv(path, parse_dates=["date"])
    df = split_gaps(df.drop_duplicates(["symbol", "date"], keep="last"))
    idx = pd.date_range(df.date.min(), df.date.max(), freq="D")
    close = df.pivot(index="date", columns="symbol", values="close").reindex(idx)
    qvol = df.pivot(index="date", columns="symbol", values="quote_volume").reindex(idx)
    listing = df.groupby("symbol").date.min()
    return close, qvol, listing


def _at(frame, day, cols=None):
    if day not in frame.index:
        return pd.Series(np.nan, index=cols if cols is not None else frame.columns)
    row = frame.loc[day]
    return row if cols is None else row.reindex(cols)


# --- 규칙 (6.3) ---------------------------------------------------------------------

def universe(t, close, qvol, listing):
    listed = listing[listing <= t - MIN_LISTED_DAYS * DAY].index
    cols = [c for c in close.columns if c in set(listed)]
    if not cols:
        return []
    med = qvol.loc[t - 29 * DAY:t, cols].median(skipna=True)
    ok = (med >= MIN_MEDIAN_QVOL) & _at(close, t, cols).notna() & _at(close, t + DAY, cols).notna()
    return sorted(ok[ok].index)


def holding_return(close, sym, entry, exit_):
    p0 = close.at[entry, sym]
    window = close.loc[entry + DAY:exit_, sym].dropna()
    if window.empty:
        return 0.0                       # 보유 기간에 종가가 없으면 진입가로 청산
    return float(window.iloc[-1] / p0 - 1)   # 청산일 종가, 없으면 기간 안 마지막 종가


def signals(t, close, syms):
    c = lambda k: _at(close, t - k * DAY, syms)
    win = close.loc[t - 30 * DAY:t, syms]
    lr = np.log(win).diff().loc[t - 29 * DAY:t]
    lowvol = lr.std(ddof=1).where(lr.count() >= MIN_LOWVOL_OBS)
    return {
        "MOM1W": c(0) / c(7) - 1,
        "MOM4W": c(7) / c(28) - 1,
        "REV1D": c(0) / c(1) - 1,
        "LOWVOL": lowvol,
    }


def quintile_spread(sig, ret):
    sig = sig.dropna()
    if len(sig) < MIN_COINS:
        return None
    order = sorted(sig.index, key=lambda s: (sig[s], s))     # 동점은 심볼 이름순
    n = len(order)
    q = {s: i * 5 // n + 1 for i, s in enumerate(order)}
    weights = {}
    for k in (1, 5):
        members = sorted(s for s, v in q.items() if v == k)
        weights[f"Q{k}"] = pd.Series(1.0 / len(members), index=members)
    spread = float(ret.reindex(weights["Q5"].index).mean() - ret.reindex(weights["Q1"].index).mean())
    return spread, weights


def traded(prev, new):
    if prev is None:
        return float(new.abs().sum())
    allsyms = prev.index.union(new.index)
    return float((new.reindex(allsyms, fill_value=0) - prev.reindex(allsyms, fill_value=0)).abs().sum())


def segment(exit_):
    if exit_ > LAST_EXIT:
        return None
    return "discovery" if exit_ <= DISCOVERY_END else "confirmation"


# --- 통계 ---------------------------------------------------------------------------

def newey_west_t(x, lag=NW_LAG):
    x = np.asarray(x, dtype=float)
    n = len(x)
    e = x - x.mean()
    s = (e @ e) / n
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n
    return float(x.mean() / math.sqrt(s / n))


def p_two(t):
    return math.erfc(abs(t) / math.sqrt(2))


def p_one(t, direction):
    return 0.5 * math.erfc(direction * t / math.sqrt(2))


def holm(pvals):
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


# --- 실행 ---------------------------------------------------------------------------

def run(close, qvol, listing, last_exit=LAST_EXIT, start=START):
    first_monday = start + pd.Timedelta(days=(7 - start.weekday()) % 7)
    rows, prev = [], {name: {"Q1": None, "Q5": None} for name in EXPECTED}
    t = first_monday
    while t + 8 * DAY <= last_exit:
        entry, exit_ = t + DAY, t + 8 * DAY
        syms = universe(t, close, qvol, listing)
        if syms:
            ret = pd.Series({s: holding_return(close, s, entry, exit_) for s in syms})
            for name, sig in signals(t, close, syms).items():
                res = quintile_spread(sig, ret)
                if res is None:
                    continue
                spread, w = res
                cost = COST * (traded(prev[name]["Q5"], w["Q5"]) + traded(prev[name]["Q1"], w["Q1"]))
                prev[name] = w
                rows.append({"signal": name, "date": t, "exit": exit_, "segment": segment(exit_),
                             "n": int(sig.notna().sum()), "spread": spread, "spread_net": spread - cost})
        t += 7 * DAY
    return pd.DataFrame(rows)


def evaluate(weekly):
    out = {}
    disc = weekly[weekly.segment == "discovery"]
    conf = weekly[weekly.segment == "confirmation"]
    names = list(EXPECTED)
    stats = {}
    for name in names:
        x = disc[disc.signal == name].spread.to_numpy()
        t = newey_west_t(x)
        stats[name] = {"weeks": len(x), "mean_weekly": float(x.mean()), "nw_t": t, "p_two": p_two(t),
                       "mean_weekly_net": float(disc[disc.signal == name].spread_net.mean())}
    adj = holm([stats[n]["p_two"] for n in names])
    for name, p_adj in zip(names, adj):
        s = stats[name]
        sign_ok = np.sign(s["mean_weekly"]) == EXPECTED[name]
        s.update({"p_holm": p_adj, "sign_ok": bool(sign_ok), "stage1_pass": bool(p_adj < ALPHA and sign_ok)})
        if s["stage1_pass"]:
            y = conf[conf.signal == name]
            tc = newey_west_t(y.spread.to_numpy())
            pc = p_one(tc, EXPECTED[name])
            s["confirmation"] = {"weeks": len(y), "mean_weekly": float(y.spread.mean()), "nw_t": tc,
                                 "p_one": pc, "mean_weekly_net": float(y.spread_net.mean()),
                                 "stage2_pass": bool(np.sign(y.spread.mean()) == EXPECTED[name] and pc < ALPHA)}
        out[name] = s
    return out


def main():
    close, qvol, listing = load_panel(DATA / "daily.csv.gz")
    weekly = run(close, qvol, listing)
    weekly.to_csv(DATA / "weekly_spreads.csv", index=False)
    verdict = evaluate(weekly)
    universe_sizes = weekly[weekly.signal == "MOM1W"].n
    summary = {"weeks_total": int(weekly.date.nunique()),
               "universe_median": float(universe_sizes.median()), "universe_min": int(universe_sizes.min()),
               "universe_max": int(universe_sizes.max()), "signals": verdict}
    (DATA / "verdict.json").write_text(json.dumps(summary, indent=1, default=float))
    json.dump(summary, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main()
