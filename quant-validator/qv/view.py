from __future__ import annotations

import pandas as pd

from qv.panel import Panel


class LookaheadError(Exception):
    """Raised when point-in-time view accesses data after its current evaluation date."""
    pass


class PointInTimeView:
    def __init__(self, panel: Panel, today: pd.Timestamp):
        self.panel = panel
        self._as_of: pd.Timestamp = pd.Timestamp(today)
        self.today: pd.Timestamp = pd.Timestamp(today)

    def history(
        self,
        asset: str,
        field: str = "close",
        lookback: int | None = None,
    ) -> pd.Series:
        df = self.panel.frames[asset]
        sub = df.loc[df.index <= self._as_of, field]
        if lookback is not None:
            return sub.iloc[-lookback:]
        return sub

    def at(
        self,
        asset: str,
        date: pd.Timestamp,
        field: str = "close",
    ) -> float:
        ts = pd.Timestamp(date)
        if ts > self.today:
            raise LookaheadError(
                f"Lookahead violation: requested {ts} but view today is {self.today}"
            )
        df = self.panel.frames[asset]
        if ts not in df.index:
            raise KeyError(f"Date {ts} not found in panel for asset {asset}")
        val = df.loc[ts, field]
        return float(val)
