from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(
    returns: pd.Series,
    annualization: int,
    rf_annual: float = 0.035,
) -> dict[str, float]:
    """Computes standardized performance metrics from a daily return series."""
    r = returns.dropna()
    n = len(r)

    if n == 0:
        return {
            "CAGR": 0.0,
            "Sharpe": 0.0,
            "Sortino": 0.0,
            "MDD": 0.0,
            "Calmar": 0.0,
            "Vol": 0.0,
        }

    rf_d = (1.0 + rf_annual) ** (1.0 / annualization) - 1.0
    r_mean = float(r.mean())
    r_std = float(r.std(ddof=1)) if n > 1 else 0.0

    sharpe = (
        (r_mean - rf_d) / r_std * np.sqrt(annualization)
        if r_std > 0.0
        else 0.0
    )

    cagr = float((1.0 + r).prod() ** (annualization / n) - 1.0)

    equity = (1.0 + r).cumprod()
    peak = equity.cummax()
    drawdown = (equity / peak) - 1.0
    mdd = float(drawdown.min())

    downside = np.minimum(0.0, r - rf_d)
    downside_variance = float(np.mean(downside**2))
    downside_std = np.sqrt(downside_variance) if downside_variance > 0.0 else 0.0

    sortino = (
        (r_mean - rf_d) / downside_std * np.sqrt(annualization)
        if downside_std > 0.0
        else 0.0
    )

    calmar = float(cagr / abs(mdd)) if mdd < 0.0 else 0.0
    vol = float(r_std * np.sqrt(annualization))

    return {
        "CAGR": cagr,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MDD": mdd,
        "Calmar": calmar,
        "Vol": vol,
    }
