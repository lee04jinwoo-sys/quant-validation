from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Type
import numpy as np
import pandas as pd

from qv.ledger import Ledger
from qv.metrics import compute_metrics
from qv.panel import Panel
from qv.strategy import StrategySpec
from qv.view import PointInTimeView

WEIGHT_TOL = 1e-9


@dataclass
class BacktestResult:
    daily_returns: pd.Series  # 비용 차감 후
    weights: pd.DataFrame  # 판단일 기준 목표 비중
    turnover: pd.Series
    metrics: dict[str, float]  # compute_metrics 결과
    annualization: int  # 365 | 252


def _positions_on_trading_days(target: pd.Series, trade_dates: pd.DatetimeIndex, lag: int) -> pd.Series:
    """Weight held after the close of each trading date of one asset.

    A weight decided on date t is executed at the close of the asset's first trading date >= t
    when lag == 0, otherwise at the close of its lag-th trading date strictly after t.
    """
    if lag <= 0:
        exec_idx = trade_dates.searchsorted(target.index, side="left")
    else:
        exec_idx = trade_dates.searchsorted(target.index, side="right") + (lag - 1)
    valid = exec_idx < len(trade_dates)
    executed = pd.Series(target.values[valid], index=exec_idx[valid]).groupby(level=0).last()
    pos = np.full(len(trade_dates), np.nan)
    pos[executed.index.to_numpy()] = executed.to_numpy()
    return pd.Series(pos, index=trade_dates).ffill().fillna(0.0)


def portfolio_returns(
    weights_df: pd.DataFrame,
    panel: Panel,
    assets: list[str],
    cost_bps: float | None = None,
    cost_multiplier: float = 1.0,
    extra_lag: int = 0,
) -> tuple[pd.Series, pd.Series]:
    """Net daily portfolio returns and turnover on the decision calendar (weights_df.index[1:]).

    Each asset is evaluated on its own trading days: close-to-close returns between consecutive
    trading dates (so Friday->Monday moves are kept), execution lag counted in that asset's
    trading days, and the return/cost booked on the trading date itself (0 on other days).
    Cost is charged on the first trading date a new weight earns, as in the legacy backtest.
    """
    eval_dates = weights_df.index
    ret_dates = eval_dates[1:]
    net = pd.Series(0.0, index=ret_dates)
    turnover_total = pd.Series(0.0, index=ret_dates)
    if len(ret_dates) == 0:
        return net, turnover_total

    for a in assets:
        meta = panel.meta[a]
        lag = meta.execution_lag + extra_lag
        rate = ((cost_bps if cost_bps is not None else meta.cost_bps) * cost_multiplier) / 10000.0
        close = panel.frames[a]["close"].dropna()
        asset_ret = close.pct_change()
        in_range = close.index[(close.index >= eval_dates[0]) & (close.index <= eval_dates[-1])]
        if len(in_range) == 0:
            continue
        pos = _positions_on_trading_days(weights_df[a], in_range, lag)
        held = pos.shift(1).fillna(0.0)
        turnover = held.diff().abs()
        turnover.iloc[0] = abs(held.iloc[0])
        contrib = held * asset_ret.reindex(in_range).fillna(0.0) - turnover * rate
        net = net.add(contrib.reindex(ret_dates).fillna(0.0), fill_value=0.0)
        turnover_total = turnover_total.add(turnover.reindex(ret_dates).fillna(0.0), fill_value=0.0)

    return net, turnover_total


def _checked_weights(target_w: dict[str, float], assets: list[str], t: pd.Timestamp) -> dict[str, float]:
    """Target weights for every strategy asset (missing = 0, i.e. cash).

    Long only and no leverage (DESIGN.md ch.1): anything else raises instead of being scored.
    """
    unknown = [a for a in target_w if a not in assets]
    if unknown:
        raise ValueError(f"{t.date()}: signal returned weights for assets not in the strategy: {unknown}")
    row = {a: float(target_w.get(a, 0.0)) for a in assets}
    if not all(np.isfinite(w) and w >= -WEIGHT_TOL for w in row.values()):
        raise ValueError(f"{t.date()}: weights must be finite and >= 0: {row}")
    if sum(row.values()) > 1.0 + WEIGHT_TOL:
        raise ValueError(f"{t.date()}: weights sum to {sum(row.values()):.6f} (> 1): {row}")
    return row


def run_backtest(
    spec: StrategySpec,
    panel: Panel,
    params: dict[str, Any] | None = None,
    start: str | None = None,
    end: str | None = None,
    cost_bps: float | None = None,
    cost_multiplier: float = 1.0,
    extra_lag: int = 0,
    record: bool = True,
    ledger: Ledger | None = None,
    view_cls: Type[PointInTimeView] = PointInTimeView,
) -> BacktestResult:
    strategy_assets = spec.assets
    any_crypto = any(
        panel.meta[a].calendar == "crypto"
        for a in strategy_assets
        if a in panel.meta
    )
    annualization = 365 if any_crypto else 252

    # Collect available dates
    available_indices = [
        panel.frames[a].index for a in strategy_assets if a in panel.frames
    ]
    if not available_indices:
        raise ValueError("None of strategy assets found in panel.")

    if any_crypto:
        min_date = min(idx[0] for idx in available_indices)
        max_date = max(idx[-1] for idx in available_indices)
        eval_dates = pd.date_range(min_date, max_date, freq="D")
    else:
        # Union of trading dates
        all_dates = pd.DatetimeIndex(
            sorted(set.union(*[set(idx) for idx in available_indices]))
        )
        eval_dates = all_dates

    if start is None and panel.eval_start is not None:
        start = panel.eval_start
    if start is not None:
        start_ts = pd.Timestamp(start)
        eval_dates = eval_dates[eval_dates >= start_ts]
    if end is not None:
        end_ts = pd.Timestamp(end)
        eval_dates = eval_dates[eval_dates <= end_ts]

    active_params = dict(spec.params)
    if params is not None:
        active_params.update(params)

    # 1. Target weight generation loop
    state: dict[str, Any] = {}
    target_records: list[dict[str, float]] = []

    for t in eval_dates:
        v = view_cls(panel, t)
        target_w, state = spec.signal(v, active_params, state)
        target_records.append(_checked_weights(target_w, strategy_assets, t))

    weights_df = pd.DataFrame(target_records, index=eval_dates)

    if len(eval_dates) < 2:
        empty_s = pd.Series(dtype=float)
        metrics = compute_metrics(empty_s, annualization=annualization)
        return BacktestResult(
            daily_returns=empty_s,
            weights=weights_df,
            turnover=empty_s,
            metrics=metrics,
            annualization=annualization,
        )

    # 2-3. Execution on each asset's own trading days, then portfolio returns
    daily_returns, turnover_s = portfolio_returns(
        weights_df, panel, strategy_assets,
        cost_bps=cost_bps, cost_multiplier=cost_multiplier, extra_lag=extra_lag,
    )

    metrics = compute_metrics(daily_returns, annualization=annualization)

    if record:
        if ledger is None:
            default_path = (
                Path(__file__).resolve().parent.parent.parent / "experiments_qv.csv"
            )
            ledger = Ledger(default_path)
        ledger.append(spec.family, spec.name, active_params, metrics)

    return BacktestResult(
        daily_returns=daily_returns,
        weights=weights_df,
        turnover=turnover_s,
        metrics=metrics,
        annualization=annualization,
    )
