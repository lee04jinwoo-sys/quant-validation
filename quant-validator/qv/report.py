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

    # Quality score checklist
    sd = report.score_details

    perm_status = "PASS" if perm_p <= 0.01 else "미달 ($p > 0.01$)"
    ci_status = "PASS" if ci[0] > 0 else "하한 $\\le 0$"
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

## 4. 강건성 검증표 (4장 필수 전 항목)

| 항목 | 방법 | 실측 결과 | 충족 여부 |
| :--- | :--- | :---: | :---: |
| **시그널 순열 검정** | {report.n_permutations:,}회 비중 원형 이동 (circular shift) | $p = {perm_p:.4f}$ | {perm_status} |
| **블록 부트스트랩** | 자기상관 반영 원형 블록 부트스트랩 | Sharpe 95% CI [{ci[0]:.2f}, {ci[1]:.2f}] | {ci_status} |
| **체결 지연 +1일** | `extra_lag=1` 재실행 | Sharpe {extra_lag_sr:.2f} | 실시간 체결 민감도 확인 |
| **상위 1% 거래 제거** | 이상치 일별 수익률 0% 치환 | CAGR 절반 이상 유지 여부 | {outlier_status} |
| **파라미터 평원** | `param_grid` 격자 감도 | 인접 조합 $\\ge 70\\%$ 유지 | {plateau_status} |
| **비용 민감도** | 비용 $2.5\\times$ / 편도 25 bps 스트레스 | 순수익 유지 여부 | {cost_status} |

---

## 5. 정합성 점검 및 실패 시나리오

1. **정합성 점검**:
   - Sortino({sortino:.2f})와 Sharpe({sharpe:.2f})의 비율이 수익률 왜도와 일관적인지 검증.
   - 체결 지연 1일 추가 시 Sharpe {extra_lag_sr:.2f}로 변화하여 신호의 슬리피지/체결 지연 저항력을 반영.
2. **알려진 약점 및 실패 시나리오**:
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
