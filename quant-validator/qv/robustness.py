from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from qv.engine import BacktestResult, portfolio_returns, run_backtest
from qv.metrics import compute_metrics
from qv.panel import Panel
from qv.strategy import StrategySpec


def permutation_test(
    spec: StrategySpec,
    panel: Panel,
    n_permutations: int = 1000,
    seed: int = 42,
    base_result: BacktestResult | None = None,
) -> float:
    """Calculates circular shift permutation p-value for the strategy.

    Target weights matrix is circularly shifted along the time dimension to preserve
    autocorrelation while breaking synchronization with asset returns.
    """
    if base_result is None:
        base_result = run_backtest(spec, panel, record=False)

    orig_sharpe = float(base_result.metrics.get("Sharpe", 0.0))
    weights_df = base_result.weights
    n_eval = len(weights_df)

    if n_eval < 6 or n_permutations <= 0:
        return 1.0

    rng = np.random.default_rng(seed)
    replace = n_permutations >= n_eval - 1
    shifts = rng.choice(np.arange(1, n_eval), size=n_permutations, replace=replace)

    perm_sharpes = np.empty(n_permutations, dtype=float)
    for k, s in enumerate(shifts):
        # Circularly roll the decided weights in time: keeps the signal's persistence,
        # breaks its timing against returns. Returns go through the same code as the engine.
        rolled = pd.DataFrame(np.roll(weights_df.values, s, axis=0), index=weights_df.index, columns=weights_df.columns)
        net_ret, _ = portfolio_returns(rolled, panel, spec.assets)
        perm_sharpes[k] = compute_metrics(net_ret, annualization=base_result.annualization)["Sharpe"]

    # One-sided p-value: fraction of permutations with Sharpe >= original Sharpe
    count_better = np.sum(perm_sharpes >= orig_sharpe)
    p_val = float((count_better + 1.0) / (n_permutations + 1.0))
    return p_val


def block_bootstrap(
    returns: pd.Series,
    n_bootstrap: int = 1000,
    annualization: int = 365,
    seed: int = 42,
) -> list[float]:
    """Autocorrelation-aware circular block bootstrap for 95% Sharpe confidence interval."""
    r_clean = returns.dropna().values
    n = len(r_clean)
    if n < 20 or np.std(r_clean) < 1e-12:
        return [0.0, 0.0]

    # Compute autocorrelation to determine block size B
    r_centered = r_clean - np.mean(r_clean)
    var = np.var(r_clean)
    block_len = 20

    if var > 1e-12:
        max_lag = min(50, n // 2)
        for lag in range(1, max_lag):
            acf = np.mean(r_centered[:-lag] * r_centered[lag:]) / var
            if abs(acf) <= 0.05 or acf <= 0.0:
                block_len = max(20, lag)
                break
        else:  # still correlated at the longest lag tested
            block_len = max(20, max_lag)

    block_len = min(block_len, n)
    num_blocks = int(np.ceil(n / block_len))

    rng = np.random.default_rng(seed)
    rf_daily = (1.0 + 0.035) ** (1.0 / annualization) - 1.0
    sqrt_ann = np.sqrt(annualization)

    # Pre-sample block starting positions: shape (n_bootstrap, num_blocks)
    start_indices = rng.integers(0, n, size=(n_bootstrap, num_blocks))
    boot_sharpes = np.empty(n_bootstrap, dtype=float)

    for b in range(n_bootstrap):
        # Extract blocks cyclically
        indices = np.empty(num_blocks * block_len, dtype=int)
        for idx_b, start_pos in enumerate(start_indices[b]):
            block_idx = (start_pos + np.arange(block_len)) % n
            indices[idx_b * block_len : (idx_b + 1) * block_len] = block_idx

        sample_r = r_clean[indices[:n]]
        m = np.mean(sample_r)
        s = np.std(sample_r, ddof=1)
        boot_sharpes[b] = ((m - rf_daily) / s * sqrt_ann) if s > 1e-12 else 0.0

    lower, upper = np.percentile(boot_sharpes, [2.5, 97.5])
    return [float(lower), float(upper)]


def run_extra_lag_test(spec: StrategySpec, panel: Panel) -> float:
    """Executes strategy backtest with +1 day execution lag."""
    res = run_backtest(spec, panel, extra_lag=1, record=False)
    return float(res.metrics.get("Sharpe", 0.0))


def top_trades_removal(
    returns: pd.Series,
    annualization: int = 365,
    top_pct: float = 0.01,
) -> dict[str, float]:
    """Replaces top return days with zero to check outlier dependence."""
    r = returns.copy()
    if len(r) == 0:
        return {"trimmed_CAGR": 0.0, "trimmed_Sharpe": 0.0}

    n_trim = max(5, int(np.ceil(len(r) * top_pct)))
    top_indices = r.nlargest(n_trim).index
    r.loc[top_indices] = 0.0

    m = compute_metrics(r, annualization=annualization)
    return {"trimmed_CAGR": float(m["CAGR"]), "trimmed_Sharpe": float(m["Sharpe"])}


def parameter_plateau(
    spec: StrategySpec,
    panel: Panel,
) -> dict[str, Any]:
    """Evaluates parameter grid sensitivity to verify robust plateaus.

    Protocol v3.0 ch.4 asks for a +-30% grid. A strategy with parameters but no grid, or with a
    grid narrower than +-25% of the default value, does not get the plateau point.
    """
    grid = spec.param_grid
    tunable = {k: v for k, v in spec.params.items() if not str(k).startswith("_")}
    if not grid:
        if tunable:
            return {"has_plateau": False, "reason": "parameters without a grid", "grid_results": {}}
        return {"has_plateau": True, "reason": "no parameters", "grid_results": {}}

    for key, values in grid.items():
        default = spec.params.get(key)
        numeric = [v for v in values if isinstance(v, (int, float))]
        if isinstance(default, (int, float)) and default > 0 and numeric:
            if min(numeric) > default * 0.75 or max(numeric) < default * 1.25:
                return {"has_plateau": False, "reason": f"grid for '{key}' narrower than +-25% of {default}",
                        "grid_results": {}}

    import itertools

    keys = list(grid.keys())
    combinations = list(itertools.product(*[grid[k] for k in keys]))

    results = {}
    for comb in combinations:
        params_override = dict(zip(keys, comb))
        res = run_backtest(spec, panel, params=params_override, record=False)
        results[str(params_override)] = float(res.metrics.get("Sharpe", 0.0))

    if not results:
        return {"has_plateau": True, "grid_results": {}}

    sharpes = list(results.values())
    max_sr = max(sharpes)
    min_sr = min(sharpes)
    # Check if neighboring combinations maintain >= 70% of max Sharpe (if positive)
    has_plateau = min_sr >= (0.70 * max_sr) if max_sr > 0 else False

    return {
        "has_plateau": has_plateau,
        "optimal_sharpe": max_sr,
        "min_grid_sharpe": min_sr,
        "grid_results": results,
    }


def cost_sensitivity(
    spec: StrategySpec,
    panel: Panel,
    multipliers: list[float] | None = None,
) -> dict[float, dict[str, float]]:
    """Evaluates strategy metrics across various cost multipliers."""
    if multipliers is None:
        multipliers = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    out = {}
    for mult in multipliers:
        res = run_backtest(spec, panel, cost_multiplier=mult, record=False)
        out[mult] = {
            "CAGR": float(res.metrics.get("CAGR", 0.0)),
            "Sharpe": float(res.metrics.get("Sharpe", 0.0)),
            "MDD": float(res.metrics.get("MDD", 0.0)),
        }
    return out


def subperiod_analysis(
    returns: pd.Series,
    annualization: int = 365,
) -> dict[int, dict[str, float]]:
    """Breaks down strategy performance by calendar year."""
    if len(returns) == 0:
        return {}

    by_year = {}
    for year, y_rets in returns.groupby(returns.index.year):
        if len(y_rets) >= 20:
            m = compute_metrics(y_rets, annualization=annualization)
            by_year[int(year)] = {
                "CAGR": float(m["CAGR"]),
                "Sharpe": float(m["Sharpe"]),
                "MDD": float(m["MDD"]),
                "count": len(y_rets),
            }
    return by_year
