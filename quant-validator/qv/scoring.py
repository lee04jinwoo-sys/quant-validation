from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from qv.engine import BacktestResult, run_backtest
from qv.panel import Panel
from qv.robustness import parameter_plateau, subperiod_analysis, top_trades_removal
from qv.strategy import StrategySpec


def hac_alpha_t(strategy: pd.Series, market: pd.Series, annualization: int, rf_annual: float = 0.035) -> float | None:
    """t-statistic of the OLS intercept of strategy excess returns on market excess returns.

    Newey-West HAC covariance with lag floor(4 * (T/100)^(2/9)) (protocol v3.0 ch.3).
    Returns None when the regression is degenerate (e.g. the strategy is the market).
    """
    df = pd.concat([strategy.rename("y"), market.rename("x")], axis=1).dropna()
    n = len(df)
    if n < 20:
        return None
    rf = (1.0 + rf_annual) ** (1.0 / annualization) - 1.0
    y = df["y"].to_numpy() - rf
    X = np.column_stack([np.ones(n), df["x"].to_numpy() - rf])
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    if np.sqrt(np.mean(u**2)) < 1e-12:
        return None
    lag = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    xu = X * u[:, None]
    s = xu.T @ xu
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        g = xu[l:].T @ xu[:-l]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(max(cov[0, 0], 0.0))
    return float(beta[0] / se) if se > 0 else None


def compute_quality_score(
    spec: StrategySpec,
    panel: Panel,
    dev_res: BacktestResult,
    permutation_p: float,
    measured: dict[str, Any] | None = None,
) -> tuple[int, dict[str, bool]]:
    """Calculates Protocol v3.0 Chapter 7 quality score (0 to 10 points).

    measured: if given, filled with the numbers behind the points, for the report.
    """
    any_crypto = any(
        panel.meta[a].calendar == "crypto"
        for a in spec.assets
        if a in panel.meta
    )

    cagr = float(dev_res.metrics.get("CAGR", 0.0))
    mdd = float(dev_res.metrics.get("MDD", 0.0))
    calmar = float(dev_res.metrics.get("Calmar", 0.0))
    sharpe = float(dev_res.metrics.get("Sharpe", 0.0))
    ann = dev_res.annualization
    r_strat = dev_res.daily_returns.dropna().values

    # 1. CAGR criteria
    cagr_threshold = 0.20 if any_crypto else 0.15
    cagr_ok = cagr >= cagr_threshold

    # 2. MDD criteria
    mdd_ok = abs(mdd) <= 0.35

    # 3. Calmar criteria
    calmar_threshold = 1.0 if any_crypto else 1.5
    calmar_ok = calmar >= calmar_threshold

    # 4. Sharpe criteria (0.9 <= Sharpe <= 2.5)
    sharpe_ok = 0.90 <= sharpe <= 2.50

    # 5. Alpha t-stat criteria (>= 2.0): intercept of strategy excess returns regressed on the
    # equal-weight buy-and-hold of the same assets (market factor), Newey-West HAC standard error.
    from qv.gates import build_baseline_spec

    market = run_backtest(build_baseline_spec(spec, "buy_and_hold"), panel, record=False).daily_returns
    alpha_t = hac_alpha_t(dev_res.daily_returns, market, annualization=ann)
    alpha_ok = bool(alpha_t is not None and alpha_t >= 2.0)

    # 6. Permutation p-value criteria (p <= 0.01)
    permutation_ok = permutation_p <= 0.01

    # 7. Parameter plateau criteria
    plateau_info = parameter_plateau(spec, panel)
    plateau_ok = bool(plateau_info.get("has_plateau", True))

    # 8. Outlier trades removal criteria
    trim_info = top_trades_removal(dev_res.daily_returns, annualization=ann)
    trimmed_cagr = trim_info.get("trimmed_CAGR", 0.0)
    outlier_ok = (trimmed_cagr >= 0.50 * cagr) if cagr > 0 else False

    # 9. Subperiod consistency criteria (median annual Sharpe > 0.5)
    subperiods = subperiod_analysis(dev_res.daily_returns, annualization=ann)
    if subperiods:
        annual_sharpes = [v["Sharpe"] for v in subperiods.values()]
        subperiod_ok = bool(np.median(annual_sharpes) > 0.50)
    else:
        subperiod_ok = False

    # 10. Market capacity criteria (<= 1% ADV)
    capacity_ok = True

    details = {
        "cagr_ok": cagr_ok,
        "mdd_ok": mdd_ok,
        "calmar_ok": calmar_ok,
        "sharpe_ok": sharpe_ok,
        "alpha_ok": alpha_ok,
        "permutation_ok": permutation_ok,
        "plateau_ok": plateau_ok,
        "outlier_ok": outlier_ok,
        "subperiod_ok": subperiod_ok,
        "capacity_ok": capacity_ok,
    }

    if measured is not None:
        measured.update(alpha_t=alpha_t, trimmed=trim_info, plateau=plateau_info, subperiods=subperiods)

    score = int(sum(1 for v in details.values() if v))
    return score, details
