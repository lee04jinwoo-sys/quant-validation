from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
from typing import Any, Dict, Optional
import pandas as pd

from qv.panel import Panel
from qv.validate import ValidationReport


def get_git_commit_hash() -> str:
    """Retrieves current git commit hash, marking uncommitted changes if present."""
    try:
        qv_dir = Path(__file__).resolve().parent.parent
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=qv_dir,
        )
        h = res.stdout.strip()
        status_res = subprocess.run(
            ["git", "status", "--porcelain", "."],
            capture_output=True,
            text=True,
            cwd=qv_dir,
        )
        if status_res.stdout.strip():
            h += " (uncommitted changes)"
        return h
    except Exception:
        return "unknown"


def generate_report_markdown(
    report: ValidationReport,
    panel: Panel,
    git_hash: str | None = None,
    n_trials: int = 1,
) -> str:
    """Formats Protocol v3.0 Chapter 9 validation result document in Markdown."""
    if git_hash is None:
        git_hash = get_git_commit_hash()

    spec = report.spec
    name = spec.name if spec else "strategy"
    family = spec.family if spec else "family"
    hypothesis = spec.hypothesis if spec else "-"
    counterparty = spec.counterparty if spec else "-"
    assets_str = ", ".join(spec.assets) if spec else "-"

    eval_date_str = datetime.now().strftime("%Y-%m-%d")

    # Dates
    data_start = min(df.index[0] for df in panel.frames.values() if len(df) > 0)
    min_date, max_date = panel.eval_span()  # scored period starts at eval_start (after warm-up)
    cutoff_ts = pd.Timestamp(report.cutoff)
    dev_end = min(max_date, cutoff_ts - pd.Timedelta(days=1))
    if max_date >= cutoff_ts:
        holdout_str = f"{cutoff_ts.strftime('%Y-%m-%d')} ~ {max_date.strftime('%Y-%m-%d')}"
    else:
        holdout_str = f"없음 (데이터가 홀드아웃 시작일 {cutoff_ts.strftime('%Y-%m-%d')} 전에 끝남)"

    # Asset note for GOLD
    gold_note = ""
    if "GOLD" in (spec.assets if spec else []):
        gold_note = "\n> [!NOTE]\n> 금 데이터 표기: 금 = 선물 연속물 (`GC=F`), 마감 시각 13:30 ET (실물 ETF 대비 약 0.45%p/년 괴리 및 일별 마감 시각 차이 존재).\n"

    # Gates table
    gate_rows = []
    gate_names = {
        "G1": "생존/선택 편향 (PIT)",
        "G2": "선행 편향 (자르기 검사)",
        "G3": "아웃오브샘플 (OOS 보존)",
        "G4": "다중검정 보정 (DSR / t_adj)",
        "G5": "비용 스트레스 (왕복 0.50% / 2.5x)",
        "G6": "베이스라인 우위 및 Ablation",
    }
    for g_id in ["G1", "G2", "G3", "G4", "G5", "G6"]:
        g = report.gates.get(g_id)
        if g:
            status_badge = f"**{g.status}**"
            gate_rows.append(f"| **{g_id}** | {gate_names.get(g_id, g_id)} | {status_badge} | {g.reason} |")

    gates_table = "\n".join(gate_rows)

    # Metrics
    m = report.metrics
    cagr = m.get("CAGR", 0.0) * 100
    sharpe = m.get("Sharpe", 0.0)
    sortino = m.get("Sortino", 0.0)
    mdd = m.get("MDD", 0.0) * 100
    calmar = m.get("Calmar", 0.0)
    vol = m.get("Vol", 0.0) * 100

    # Robustness
    rob = report.robustness
    perm_p = rob.get("permutation_p", 1.0)
    ci = rob.get("bootstrap_ci", [0.0, 0.0])
    extra_lag_sr = rob.get("extra_lag_sharpe", 0.0)

    trimmed = rob.get("trimmed")
    trimmed_str = f"CAGR {trimmed['trimmed_CAGR'] * 100:.1f}% (제거 전 {cagr:.1f}%)" if trimmed else "-"

    plateau = rob.get("plateau", {})
    if plateau.get("grid_results"):
        plateau_str = (f"격자 {len(plateau['grid_results'])}개 Sharpe 최저 {plateau['min_grid_sharpe']:.2f} / "
                       f"최고 {plateau['optimal_sharpe']:.2f}")
    else:
        plateau_str = f"격자 계산 없음 ({plateau['reason']})" if plateau.get("reason") else "-"

    # Ablation is evaluated inside G6, and only after the strategy has beaten its baseline
    g6 = report.gates.get("G6")
    if spec is None or not spec.components:
        ablation_str, ablation_status = "구성요소 없음", "해당 없음"
    elif g6 and g6.status == "PASS":
        ablation_str, ablation_status = f"{', '.join(spec.components)}: 끄면 Sharpe 하락", "PASS"
    else:
        ablation_str, ablation_status = "G6 근거 참조", "미달 또는 미실시"

    subperiods = rob.get("subperiods") or {}
    subperiod_str = "-"
    yearly_md = ""
    if subperiods:
        median_sr = pd.Series([v["Sharpe"] for v in subperiods.values()]).median()
        worst = min(subperiods, key=lambda y: subperiods[y]["CAGR"])
        subperiod_str = f"중앙값 {median_sr:.2f}, 최악 연도 {worst}년 CAGR {subperiods[worst]['CAGR'] * 100:.1f}%"
        rows = "\n".join(f"| {y} | {v['count']} | {v['CAGR'] * 100:.1f}% | {v['Sharpe']:.2f} | {v['MDD'] * 100:.1f}% |"
                         for y, v in subperiods.items())
        yearly_md = f"""
### 연도별 성과 (관측치 20일 미만인 해는 제외, CAGR은 연환산)

| 연도 | 일수 | CAGR | Sharpe | MDD |
| :---: | ---: | ---: | ---: | ---: |
{rows}
"""

    cost_curve = rob.get("cost_curve") or {}
    cost_md = ""
    if cost_curve:
        rows = "\n".join(f"| {k:g}배 | {v['CAGR'] * 100:.1f}% | {v['Sharpe']:.2f} | {v['MDD'] * 100:.1f}% |"
                         for k, v in cost_curve.items())
        cost_md = f"""
### 비용 곡선 (기본 비용의 배수)

| 비용 | CAGR | Sharpe | MDD |
| :---: | ---: | ---: | ---: |
{rows}
"""

    alpha_t = rob.get("alpha_t")
    alpha_str = f"{alpha_t:.2f}" if alpha_t is not None else "계산 불가"
    ratio_str = f"{sortino / sharpe:.2f}" if sharpe > 0 else "계산 안 함 (Sharpe 0 이하)"

    # Quality score checklist
    sd = report.score_details

    perm_status = "PASS" if perm_p <= 0.01 else "미달 ($p > 0.01$)"
    ci_status = "PASS" if ci[0] > 0 else "하한 $\\le 0$"
    subperiod_status = "중앙값 기준 PASS" if sd.get("subperiod_ok", False) else "미달"
    outlier_status = "PASS" if sd.get("outlier_ok", False) else "미달"
    plateau_status = "PASS" if sd.get("plateau_ok", False) else "미달"
    cost_status = (
        "PASS"
        if (report.gates.get("G5") and report.gates["G5"].status == "PASS")
        else "미달"
    )

    score_items = [
        (sd.get("cagr_ok", False), "1. 순 CAGR 기준 충족"),
        (sd.get("mdd_ok", False), "2. MDD가 리스크 예산 이내"),
        (sd.get("calmar_ok", False), "3. Calmar 기준 충족"),
        (sd.get("sharpe_ok", False), "4. Sharpe 기준 충족 (0.9 ~ 2.5, 상한 경고 미해당)"),
        (sd.get("alpha_ok", False), "5. 알파 $t$-statistic $\\ge 2.0$"),
        (sd.get("permutation_ok", False), f"6. 시그널 순열 검정 $p \\le 0.01$ (실측 $p={perm_p:.4f}$)"),
        (sd.get("plateau_ok", False), "7. 파라미터 평원 확인 (±30%)"),
        (sd.get("outlier_ok", False), "8. 상위 1% 거래 제거 후 CAGR 절반 이상 유지"),
        (sd.get("subperiod_ok", False), "9. 연도별 Sharpe 중앙값 > 0.50"),
        (sd.get("capacity_ok", False), "10. 주문금액 $\\le 1\\%$ ADV"),
    ]
    checklist_md = "\n".join(
        f"- [{'x' if ok else ' '}] {desc}" for ok, desc in score_items
    )

    verdict_badge = {
        "APPROVE": "🟢 **승인 (APPROVE)**",
        "CONDITIONAL": "🟡 **조건부 승인 (CONDITIONAL)**",
        "HOLD": "🟠 **보류 (HOLD)**",
        "REJECT": "🔴 **폐기/재설계 (REJECT)**",
    }.get(report.verdict, report.verdict)

    md = f"""# 전략 검증 결과서: {name}

- **전략명**: `{name}`
- **전략 패밀리**: `{family}`
- **검증 일자**: {eval_date_str}
- **코드 커밋 해시**: `{git_hash}`
- **데이터 기간**:
  - 데이터 전체 (준비 기간 포함): {data_start.strftime('%Y-%m-%d')} ~ {max_date.strftime('%Y-%m-%d')}
  - 개발 구간 (Train, 지표 산출): {min_date.strftime('%Y-%m-%d')} ~ {dev_end.strftime('%Y-%m-%d')}
  - 홀드아웃 구간 (Test, OOS): {holdout_str}
- **프로토콜 버전**: `protocol-v3.0`
- **시도 횟수 (N)**: {n_trials}회 (`experiments_qv.csv` 기준)
- **대상 자산**: {assets_str}
{gold_note}
---

## 1. 가설 및 시장 상대방

- **가설**: {hypothesis}
- **상대방 (누가 손실을 입어주는가)**: {counterparty}

---

## 2. 필수 게이트 (G1 ~ G6) 판정

| 게이트 | 항목 | 판정 | 근거 |
| :---: | :--- | :---: | :--- |
{gates_table}

> **게이트 종합 판정**: **{report.verdict}**

---

## 3. 핵심 성과 지표 (Protocol v3.0 일별 산술 초과수익 기준, 세전)

* 세전 수익률 기준 (금융투자소득세, 배당소득세, 양도소득세 미반영, 프로토콜 v3.0 1장)

| 지표명 | 전략 실측치 | 기준값 (통과 여부) |
| :--- | :---: | :---: |
| **연평균 복리 (CAGR)** | **{cagr:.1f}%** | $\\ge 15.0\\%$ (크립토 $\\ge 20.0\\%$) |
| **최대 낙폭 (MDD)** | **{mdd:.1f}%** | $|MDD| \\le 35.0\\%$ |
| **샤프 지수 (Sharpe)** | **{sharpe:.2f}** | $0.90 \\le Sharpe \\le 2.50$ |
| **소르티노 지수 (Sortino)** | **{sortino:.2f}** | $\\ge 1.30$ |
| **칼마 지수 (Calmar)** | **{calmar:.2f}** | $\\ge 1.00$ (주식 $\\ge 1.50$) |
| **연환산 변동성 (Vol)** | **{vol:.1f}%** | - |

---

## 4. 강건성 검증 (프로토콜 4장 중 이 도구가 계산하는 항목)

| 항목 | 방법 | 실측 결과 | 충족 여부 |
| :--- | :--- | :---: | :---: |
| **시그널 순열 검정** | {report.n_permutations:,}회 비중 원형 이동 (circular shift) | $p = {perm_p:.4f}$ | {perm_status} |
| **블록 부트스트랩** | {report.n_bootstrap:,}회 자기상관 반영 원형 블록 부트스트랩 | Sharpe 95% CI [{ci[0]:.2f}, {ci[1]:.2f}] | {ci_status} |
| **체결 지연 +1일** | `extra_lag=1` 재실행 | Sharpe {extra_lag_sr:.2f} (지연 없음 {sharpe:.2f}) | 기준 없음 (참고) |
| **상위 1% 거래 제거** | 수익 상위 1% (최소 5일) 일별 수익률을 0%로 치환 | {trimmed_str} | {outlier_status} |
| **파라미터 평원** | `param_grid` 격자, 최저가 최고의 70% 이상 | {plateau_str} | {plateau_status} |
| **구성요소 제거** | 구성요소를 하나씩 끄고 재실행 (G6) | {ablation_str} | {ablation_status} |
| **서브기간** | 연도별 Sharpe 중앙값 > 0.50 | {subperiod_str} | {subperiod_status} |
| **비용 스트레스** | 비용 $2.5\\times$ / 편도 25 bps 중 큰 쪽 (G5) | G5 근거 참조 | {cost_status} |
{yearly_md}{cost_md}
### 확인하지 않은 항목

프로토콜 4장과 9장에 있지만 이 도구가 아직 계산하지 않는다. 통과로 읽으면 안 된다.

- **요일/갭 리스크**: 금요일 진입, 공휴일 전후 분리 평가
- **용량**: 주문금액을 입력받지 않아 거래대금 대비 비중을 계산하지 않음 (6장 채점표 10번은 계산 없이 항상 충족으로 표시됨)
- **서브기간의 두 번째 조건**: 최악 연도 손실이 MDD 한도 이내인지
- **거래 순서 셔플**: MDD 경로 분포 (참고용 항목)
- **손익분기 비용**: 비용 곡선만 표시
- **벤치마크, 베이스라인의 전체 지표**: Sharpe만 G6 근거에 표시

---

## 5. 정합성 점검 및 실패 시나리오

1. **정합성 점검** (참고용 수치. 도구가 일관성을 판정하지는 않는다):
   - Sortino / Sharpe 비율: {ratio_str}. 왜도는 계산하지 않아 방향이 맞는지는 확인하지 않음.
   - 알파 $t$-statistic (전략 자산 동일 비중 보유 대비, Newey-West HAC): {alpha_str}
   - 체결을 1일 더 늦추면 Sharpe {sharpe:.2f} → {extra_lag_sr:.2f}
2. **일반적인 약점** (모든 결과서에 같은 문구로 들어가며, 이 전략에서 측정한 결과가 아니다):
   - 장기 횡보장 시 200일선 등락에 따른 휩소(Whipsaw) 비용 누적 리스크.
   - 환율 급변동 및 자산군 간 동조화 상승 시 분산 효과 축소 가능성.

---

## 6. 자가 채점 및 최종 판정

### 2단계 품질 점수: **{report.score} / 10점**
{checklist_md}

### 🎯 최종 판정: {verdict_badge}
- **자본 투입 가이드**:
  - **APPROVE (9~10점)**: 실전 증액 사다리 1단계 적용 (초기 소액 투입 후 4주 모니터링).
  - **CONDITIONAL (7~8점)**: 최소 규모 시험 운용, 결측/오염/표본 지표 집중 관찰.
  - **HOLD (6점 이하)**: 실전 투입 금지, 가설 재설계 또는 페이퍼 트레이딩 관찰.
  - **REJECT**: 즉시 폐기 또는 전면 재설계.
"""
    return md


def save_report(
    report: ValidationReport,
    panel: Panel,
    output_path: Path | str,
    git_hash: str | None = None,
    n_trials: int = 1,
) -> Path:
    """Writes formatted report to disk."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    content = generate_report_markdown(
        report=report,
        panel=panel,
        git_hash=git_hash,
        n_trials=n_trials,
    )
    out_file.write_text(content, encoding="utf-8")
    return out_file
