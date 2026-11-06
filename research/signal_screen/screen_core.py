"""Signal screening core (PROTOCOL.md 4장): forward pairs, circular-shift null, Holm correction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_pairs(signal: pd.Series, price: pd.Series, start, end, h: int) -> tuple[pd.Series, pd.Series]:
    """Signal at t and the h-row forward return P[t+h]/P[t]-1, using only rows inside [start, end].

    Rows are counted on the price series' own calendar. Pairs whose t+h falls outside the
    period are dropped, so no return reaches beyond `end`.
    """
    p = price.dropna()
    p = p[(p.index >= pd.Timestamp(start)) & (p.index <= pd.Timestamp(end))]
    fwd = p.shift(-h) / p - 1.0
    s = signal.reindex(p.index)
    df = pd.concat([s.rename("s"), fwd.rename("r")], axis=1).dropna()
    return df["s"], df["r"]


def shift_test(s: pd.Series, r: pd.Series, h: int, n_perm: int = 2000, rng=None, min_shift: int = 180) -> dict:
    """Correlation of s and r against a null built by circularly shifting s.

    The shift keeps the signal's own persistence (and the returns' overlap) but breaks
    their alignment. Shifts are at least max(min_shift, 2h) rows from either end.
    """
    rng = rng or np.random.default_rng(0)
    x, y = s.to_numpy(float), r.to_numpy(float)
    n = len(x)
    r_obs = float(np.corrcoef(x, y)[0, 1])
    lo = max(min_shift, 2 * h)
    if n <= 2 * lo + 1:
        return {"r": r_obs, "p_two": 1.0, "p_neg": 1.0, "p_pos": 1.0, "n": n, "eff_n": n / h, "null_sd": np.nan}
    shifts = rng.integers(lo, n - lo, size=n_perm)
    yc = (y - y.mean()) / y.std()
    null = np.empty(n_perm)
    for k, sh in enumerate(shifts):
        xs = np.roll(x, sh)
        null[k] = np.mean((xs - xs.mean()) / xs.std() * yc)
    return {
        "r": r_obs,
        "p_two": float((np.sum(np.abs(null) >= abs(r_obs)) + 1) / (n_perm + 1)),
        "p_neg": float((np.sum(null <= r_obs) + 1) / (n_perm + 1)),
        "p_pos": float((np.sum(null >= r_obs) + 1) / (n_perm + 1)),
        "n": n,
        "eff_n": n / h,
        "null_sd": float(null.std()),
    }


def holm(pvals) -> list[float]:
    """Holm-Bonferroni adjusted p-values in the original order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
