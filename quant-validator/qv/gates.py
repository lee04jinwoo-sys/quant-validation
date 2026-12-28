from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional
import numpy as np
import pandas as pd
from scipy import stats

from qv.checks import truncation_test
from qv.engine import BacktestResult, run_backtest
from qv.holdout import Vault
from qv.ledger import Ledger
from qv.panel import Panel
from qv.strategy import StrategySpec


@dataclass
class GateResult:
    status: Literal["PASS", "FAIL", "N/A"]
    reason: str


def check_g1(spec: StrategySpec, panel: Panel) -> GateResult:
    """G1: Survivorship and selection bias audit.

    All strategy assets must be verified survivorship-safe (e.g. index, major crypto).
    """
    unsafe_assets = [
        a for a in spec.assets if not panel.meta.get(a, None) or not panel.meta[a].survivorship_safe
    ]
    if unsafe_assets:
        return GateResult(
            status="N/A",
            reason=f"자산 {unsafe_assets}의 survivorship_safe가 False임 (생존 편향 검증 불가)",
        )
    return GateResult(
        status="PASS",
        reason="전략 자산 전체 survivorship_safe 확인 (지수/메이저 코인)",
    )


def check_g2(spec: StrategySpec, panel: Panel, n_cuts: int = 20) -> GateResult:
    """G2: Point-in-time and lookahead prevention via truncation test."""
    trunc_res = truncation_test(spec, panel, n_cuts=n_cuts, seed=0)
    if trunc_res.passed:
        return GateResult(
            status="PASS",
            reason=f"자르기 검사 {n_cuts}회 일치 통과 (선행 편향 없음)",
        )
    return GateResult(
        status="FAIL",
        reason=f"자르기 검사 불일치 {len(trunc_res.mismatches)}건 발생 (선행 편향 탐지)",
    )


def check_g3(
    spec: StrategySpec,
    panel: Panel,
    vault: Vault,
    dev_panel: Panel,
    holdout_panel: Panel,
    dev_res: BacktestResult,
) -> GateResult:
    """G3: Out-of-sample holdout preservation."""
    # 1. Sample duration check (< 3 years -> N/A)
    min_date, max_date = panel.eval_span()  # warm-up rows before eval_start do not count
    total_days = (max_date - min_date).days
    if total_days < (3 * 365):
        return GateResult(
            status="N/A",
            reason="표본 기간 3년 미만으로 판정 불가 (페이퍼로 대체)",
        )

    # 2. Asset contamination check
    contaminated_assets = [
        a for a in spec.assets if panel.meta.get(a, None) and panel.meta[a].contaminated
    ]
    if contaminated_assets:
        return GateResult(
            status="N/A",
            reason=f"전략 자산 중 오염된 자산({contaminated_assets}) 포함 (페이퍼로 대체)",
        )

    # 3. Holdout length check, before opening: a holdout that is too short to judge stays sealed
    hold_idx = holdout_panel.frames[spec.assets[0]].index
    if (hold_idx >= holdout_panel.eval_start).sum() < 10:
        return GateResult(
            status="N/A",
            reason="홀드아웃 데이터 길이 부족 (페이퍼로 대체)",
        )

    # 4. Vault contamination check (opening record)
    is_contaminated = vault.open(spec.name)
    if is_contaminated:
        return GateResult(
            status="N/A",
            reason="홀드아웃 구간 재열람으로 오염됨 (페이퍼로 대체)",
        )

    # 5. Out-of-sample performance evaluation
    holdout_res = run_backtest(spec, holdout_panel, record=False)
    dev_sr = float(dev_res.metrics.get("Sharpe", 0.0))
    hold_sr = float(holdout_res.metrics.get("Sharpe", 0.0))

    if dev_sr <= 0:
        return GateResult(
            status="FAIL",
            reason=f"개발 구간 Sharpe ({dev_sr:.2f})가 0 이하로 유효성 부재",
        )

    # Criteria: holdout Sharpe preserves >= 50% of dev Sharpe and same sign
    if (hold_sr >= 0.50 * dev_sr) and (np.sign(hold_sr) == np.sign(dev_sr)):
        return GateResult(
            status="PASS",
            reason=f"홀드아웃 Sharpe ({hold_sr:.2f})가 개발 구간 ({dev_sr:.2f})의 50% 이상 유지",
        )
    return GateResult(
        status="FAIL",
        reason=f"홀드아웃 Sharpe ({hold_sr:.2f}) 열화 심각 (개발 구간: {dev_sr:.2f})",
    )


def check_g4(
    spec: StrategySpec,
    panel: Panel,
    ledger: Ledger,
    dev_res: BacktestResult,
) -> GateResult:
    """G4: Multiple testing correction (DSR >= 0.95 or adjusted t >= 3.0)."""
    # Sample duration check (< 3 years -> N/A)
    min_date, max_date = panel.eval_span()  # warm-up rows before eval_start do not count
    total_days = (max_date - min_date).days
    if total_days < (3 * 365):
        return GateResult(
            status="N/A",
            reason="표본 기간 3년 미만으로 판정 불가",
        )

    n_trials = max(1, ledger.count(spec.family))
    r = dev_res.daily_returns.dropna().values
    n_days = len(r)
    ann = dev_res.annualization
    sr = float(dev_res.metrics.get("Sharpe", 0.0))

    if n_days < 20 or np.std(r) < 1e-12:
        return GateResult(status="FAIL", reason="수익률 표본 부족")

    # Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))  # Pearson kurtosis (normal=3)
    sr_d = sr / np.sqrt(ann)

    denom = 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d**2)
    var_sr = (denom / n_days) * ann if denom > 0 else (ann / n_days)
    se_sr = np.sqrt(var_sr)

    euler_gamma = 0.5772156649
    if n_trials > 1:
        z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
        z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
        e_max = se_sr * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)
    else:
        e_max = 0.0

    dsr = float(stats.norm.cdf((sr - e_max) / se_sr)) if se_sr > 1e-12 else 0.0

    # Bonferroni adjusted t-statistic
    t_stat = sr * np.sqrt(n_days / ann)
    p_unadj = 1.0 - stats.norm.cdf(t_stat)
    p_adj = min(1.0, float(n_trials * p_unadj))
    t_adj = float(stats.norm.ppf(1.0 - p_adj)) if p_adj < 1.0 else 0.0

    if dsr >= 0.95 or t_adj >= 3.0 or (n_trials == 1 and t_stat >= 3.0):
        return GateResult(
            status="PASS",
            reason=f"다중검정 통과 (N={n_trials}, DSR={dsr:.3f}, t_adj={t_adj:.2f})",
        )
    return GateResult(
        status="FAIL",
        reason=f"다중검정 미달 (N={n_trials}, DSR={dsr:.3f} < 0.95, t_adj={t_adj:.2f} < 3.0)",
    )


def check_g5(
    spec: StrategySpec,
    panel: Panel,
    dev_res: BacktestResult,
) -> GateResult:
    """G5: Cost stress test (max(2.5x, roundtrip 0.50% cost))."""
    # Find minimum positive cost bps among strategy assets
    positive_costs = [
        panel.meta[a].cost_bps for a in spec.assets if panel.meta.get(a) and panel.meta[a].cost_bps > 0
    ]
    min_cost = min(positive_costs) if positive_costs else 10.0

    # Roundtrip 0.50% corresponds to 25 bps one-way
    mult_for_50bps = 25.0 / min_cost if min_cost > 0 else 2.5
    cost_mult = max(2.5, mult_for_50bps)

    res_stress = run_backtest(spec, panel, cost_multiplier=cost_mult, record=False)
    cum_ret = float((1.0 + res_stress.daily_returns).prod() - 1.0)
    cagr = float(res_stress.metrics.get("CAGR", 0.0))

    if cum_ret > 0 and cagr > 0:
        return GateResult(
            status="PASS",
            reason=f"비용 {cost_mult:.1f}x 스트레스 통과 (순수익 {cum_ret*100:.1f}%, CAGR {cagr*100:.1f}%)",
        )
    return GateResult(
        status="FAIL",
        reason=f"비용 {cost_mult:.1f}x 스트레스 실패 (순수익 {cum_ret*100:.1f}%, CAGR {cagr*100:.1f}%)",
    )


def build_baseline_spec(spec: StrategySpec, kind: str) -> StrategySpec:
    """Built-in baseline over the strategy's assets: 'buy_and_hold' or 'sma200_binary' (equal weight)."""
    assets = spec.assets

    if kind == "sma200_binary":
        def base_signal(view, params, state):
            weights = {}
            for a in assets:
                c = view.history(a, "close", lookback=200)
                on = c.count() >= 50 and c.iloc[-1] > c.mean()
                weights[a] = 1.0 / len(assets) if on else 0.0
            return weights, state
    elif kind == "buy_and_hold":
        def base_signal(view, params, state):
            return {a: 1.0 / len(assets) for a in assets}, state
    else:
        raise ValueError(f"Unknown baseline '{kind}'")

    return StrategySpec(
        name=f"baseline_{kind}",
        family="baseline",
        hypothesis="baseline hypothesis",
        counterparty="baseline counterparty",
        assets=assets,
        params={},
        param_grid={},
        baseline="",
        components=[],
        signal=base_signal,
        raw_dict={},
    )


def check_g6(
    spec: StrategySpec,
    panel: Panel,
    dev_res: BacktestResult,
) -> GateResult:
    """G6: Baseline outperformance and component ablation verification."""
    # 1. Build and run baseline
    base_res = run_backtest(build_baseline_spec(spec, spec.baseline or "buy_and_hold"), panel, record=False)
    strat_sr = float(dev_res.metrics.get("Sharpe", 0.0))
    base_sr = float(base_res.metrics.get("Sharpe", 0.0))

    if strat_sr <= base_sr:
        return GateResult(
            status="FAIL",
            reason=f"베이스라인 ({base_sr:.2f}) 대비 Sharpe 열위 ({strat_sr:.2f})",
        )

    # 2. Check component ablations
    if spec.components:
        for comp in spec.components:
            abl_res = run_backtest(spec, panel, params={"_disabled": [comp]}, record=False)
            abl_sr = float(abl_res.metrics.get("Sharpe", 0.0))
            if abl_sr == strat_sr:  # never triggered, or the signal does not know this name
                return GateResult(
                    status="FAIL",
                    reason=f"구성요소 '{comp}'를 비활성화해도 Sharpe가 {strat_sr:.2f}로 같음 (기여 없음, 이름 오타 여부 확인)",
                )
            if abl_sr > strat_sr:
                return GateResult(
                    status="FAIL",
                    reason=f"구성요소 '{comp}' 비활성화 시 Sharpe ({abl_sr:.2f})가 기존 ({strat_sr:.2f})보다 향상됨",
                )

    if spec.components:
        return GateResult(
            status="PASS",
            reason=f"베이스라인 ({base_sr:.2f}) 대비 우위 (Sharpe {strat_sr:.2f}) 및 구성요소 기여 확인",
        )
    return GateResult(
        status="PASS",
        reason=f"베이스라인 ({base_sr:.2f}) 대비 우위 (Sharpe {strat_sr:.2f}) (구성요소 없음, 베이스라인 대비만 평가)",
    )
