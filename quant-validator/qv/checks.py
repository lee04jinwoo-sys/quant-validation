from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Type
import numpy as np
import pandas as pd

from qv.engine import run_backtest
from qv.panel import Panel
from qv.strategy import StrategySpec
from qv.view import PointInTimeView


@dataclass
class TruncationResult:
    passed: bool
    mismatches: list[dict[str, Any]]


def truncation_test(
    spec: StrategySpec,
    panel: Panel,
    n_cuts: int = 20,
    seed: int = 0,
    view_cls: Type[PointInTimeView] = PointInTimeView,
) -> TruncationResult:
    """Executes point-in-time truncation audit to verify absence of lookahead leakage.

    Runs strategy on the full panel, then repeatedly slices the panel at random cut dates c
    and re-runs. All target weights on or before c must be 100% identical.
    """
    full_res = run_backtest(spec, panel, record=False, view_cls=view_cls)
    full_weights = full_res.weights

    all_dates = full_weights.index
    total_dates = len(all_dates)

    if total_dates < 10:
        return TruncationResult(passed=True, mismatches=[])

    min_idx = min(20, total_dates // 4)
    max_idx = total_dates - 1
    if max_idx <= min_idx:
        min_idx = 0

    rng = np.random.default_rng(seed)
    candidates = np.arange(min_idx, max_idx)
    num_to_sample = min(n_cuts, len(candidates))
    selected_indices = rng.choice(candidates, size=num_to_sample, replace=False)
    selected_indices.sort()

    mismatches: list[dict[str, Any]] = []

    for idx in selected_indices:
        cut_dt = all_dates[idx]
        sliced_panel = panel.slice(cut_dt)
        cut_res = run_backtest(spec, sliced_panel, record=False, view_cls=view_cls)
        cut_weights = cut_res.weights

        common_idx = cut_weights.index.intersection(full_weights.index)
        sub_cut = cut_weights.loc[common_idx]
        sub_full = full_weights.loc[common_idx]

        # NaN on one side only is a difference too (NaN > 1e-9 is False, so it needs its own check)
        diffs = (sub_cut - sub_full).abs().mask(sub_cut.isna() != sub_full.isna(), np.inf)
        diff = diffs.fillna(0.0).to_numpy().max()
        if diff > 1e-9:
            mismatches.append({
                "cut_date": str(cut_dt),
                "max_diff": float(diff),
                "cut_last_weight": cut_weights.iloc[-1].to_dict(),
                "full_weight_at_cut": full_weights.loc[cut_dt].to_dict(),
            })

    passed = len(mismatches) == 0
    return TruncationResult(passed=passed, mismatches=mismatches)
