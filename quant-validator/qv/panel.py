from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional
import pandas as pd


@dataclass
class AssetMeta:
    calendar: str  # "crypto" | "nyse" | "krx" | "comex"
    currency: str = "KRW"  # 원천 통화
    source: str = ""
    survivorship_safe: bool = True  # 지수, BTC, ETH는 True
    proxy_until: date | None = None  # 이 날짜까지는 실제 거래 불가능한 지수 데이터
    contaminated: bool = False  # 과거에 이미 들여다본 자산 (BTC = True)
    cost_bps: float = 10.0  # 회전 1.0당 편도 비용 (수수료 + 슬리피지)
    execution_lag: int = 0  # 0: 신호 낸 그날 종가 체결, 1: 다음 거래일 종가 체결


class Panel:
    """Price frames per asset.

    eval_start: first date whose returns count. Rows before it are warm-up history that
    strategies may read (moving averages, volatility) but that is never scored.
    """

    def __init__(
        self,
        frames: dict[str, pd.DataFrame],
        meta: dict[str, AssetMeta],
        eval_start: pd.Timestamp | None = None,
    ):
        self.frames = frames
        self.meta = meta
        self.assets: list[str] = list(frames.keys())
        self.eval_start = pd.Timestamp(eval_start) if eval_start is not None else None

    def slice(self, end: pd.Timestamp) -> Panel:
        end_ts = pd.Timestamp(end)
        new_frames = {k: v.loc[v.index <= end_ts].copy() for k, v in self.frames.items()}
        return Panel(new_frames, self.meta, eval_start=self.eval_start)

    def eval_span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """(first scored date, last date) across assets."""
        firsts = [df.index[0] for df in self.frames.values() if len(df) > 0]
        lasts = [df.index[-1] for df in self.frames.values() if len(df) > 0]
        start = min(firsts)
        if self.eval_start is not None:
            start = max(start, self.eval_start)
        return start, max(lasts)


def warmup_start(panel: Panel, min_obs: int = 200) -> pd.Timestamp:
    """First date on which every asset has at least min_obs observations."""
    dates = []
    for asset, df in panel.frames.items():
        idx = df["close"].dropna().index
        if len(idx) < min_obs:
            raise ValueError(f"{asset} has only {len(idx)} observations (< {min_obs})")
        dates.append(idx[min_obs - 1])
    return max(dates)
