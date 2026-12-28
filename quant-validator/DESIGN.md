# QuantValidator v1 설계

- **작성**: Claude Code (Reviewer), 2026-10-10
- **목적**: 전략 파일 하나를 넣으면 `quant_validation_protocol.md` v3.0에 따라 게이트(G1~G6), 강건성(4장), 채점(7장)을 자동으로 수행하고 결과 문서(9장)와 차트를 만든다.
- **역할 분담**: Gemini가 구현한다. Claude가 인수 테스트(`tests/acceptance/`)를 먼저 작성했다. **인수 테스트를 고쳐서 통과시키는 것은 금지**다. 테스트가 틀렸다고 판단하면 근거와 함께 보고서에서 반박한다.

> **구현 상태 (2026-12-28 확인)**: 단계 A, B는 구현했고 단계 C는 만들지 않았다. 아래에서 *(미구현)* 으로 표시한 것은 계획이며 코드에 없다.
> - `app.py`(Streamlit 화면)와 모든 차트. 결과물은 마크다운 문서 하나뿐이다.
> - `AssetMeta.proxy_until`: 필드만 있고 값을 넣거나 결과서에 표기하는 코드가 없다.
> - `ValidationReport.holdout_metrics`(항상 비어 있음)와 `Ledger.total_runs`(부르는 곳 없음).
> - 강건성 항목 중 용량. 그 밖에 계산하지 않는 프로토콜 항목은 결과서의 "확인하지 않은 항목"에 적힌다.
>
> **이 공개 저장소에 없는 문서**: `quant_validation_protocol.md`는 여기서 [`PROTOCOL.md`](../PROTOCOL.md)다. 코드 주석이 가리키는 `results/paper_rb2_criteria.md`(페이퍼 판정 기준), `research/risk_balance/HYPOTHESIS.md`(RB-1, RB-2 사전 등록)와 `REVIEW #...` 검토 기록은 비공개 저장소에 있다.

---

## 1. 범위 (v1)

| 자산 ID | 내용 | 원천 | 통화 | 달력 |
| :--- | :--- | :--- | :--- | :--- |
| `BTC` | 업비트 KRW-BTC 일봉 + 김프 필드 `kimp` | 업비트 API, 야후 `BTC-USD`, 환율 | KRW | crypto |
| `ETH` | 업비트 KRW-ETH 일봉 + 김프 필드 `kimp` | 업비트 API, 야후 `ETH-USD`, 환율 | KRW | crypto |
| `SPX` | S&P 500 지수 | 야후 `^GSPC` | USD → KRW 환산 | nyse |
| `KOSPI` | 코스피 지수 | 야후 `^KS11` | KRW | krx |
| `GOLD` | 금 선물 연속 | 야후 `GC=F` | USD → KRW 환산 | comex |

- 환율: FRED `DEXKOUS`(장기) + 야후 `USDKRW=X`(최근). 겹치는 구간의 차이를 문서화한다.
- 롱온리, 레버리지 없음. 비중 합 ≤ 1, 나머지는 현금(수익률 0%, 프로토콜 3장).
- 한국 개별 주식, 다종목 횡단면(XSK)은 v1 범위 밖. 단, 자산 목록과 메타데이터는 설정값이므로 엔진을 고치지 않고 추가할 수 있게 만든다.
- 세금은 v1에서 모델링하지 않는다. 결과 문서에 "세전"이라고 표기한다.

---

## 2. 사용 흐름

1. 사용자가 로직을 자연어나 수식으로 AI(Gemini 또는 Claude)에게 준다.
2. AI가 `strategies/<이름>.py` 전략 파일을 작성한다 (형식은 3장).
3. `qv describe strategies/<이름>.py`: 엔진이 전략을 쉬운 말로 요약해서 보여준다 (자산, 판단 시점, 체결 시점, 파라미터, 구성요소). 사용자가 확인한다.
4. `qv validate strategies/<이름>.py`: 전체 검증을 실행하고 `results/<이름>_<YYYYMMDD>.md`와 차트 *(차트는 미구현)* 를 만든다.
5. Streamlit 화면(`app.py`)에서 결과와 채점표를 본다. *(미구현)*

---

## 3. 전략 파일 형식

```python
STRATEGY = {
    "name": "logic1_c",                 # 고유 이름
    "family": "btc_trend_kimp",         # 다중검정 N을 묶는 단위
    "hypothesis": "...",                # 비어 있으면 MissingHypothesisError
    "counterparty": "...",              # 비어 있으면 MissingHypothesisError
    "assets": ["BTC"],
    "params": {"entry": 5.0, "exit": 3.5},
    "param_grid": {"entry": [3.5, 5.0, 6.5], "exit": [2.0, 3.5, 4.5]},
    "baseline": "sma200_binary",        # 내장 베이스라인 이름
    "components": ["kimp_filter"],      # ablation 대상. params["_disabled"]로 꺼짐
}

def signal(view, params, state):
    """view: 그날까지의 확정 데이터만 보이는 창. 반환: (자산별 비중 dict, 다음 state)"""
    ...
    return {"BTC": 1.0}, state
```

- 전략 파일은 데이터를 직접 읽으면 안 된다. **import하기 전에 AST 정적 검사**로 다음을 거부한다 (`StrategyLintError`).
  - `math`, `numpy`, `pandas`, `datetime`, `typing`, `__future__` 이외의 모든 import
  - `open`, `__import__`, `read_*`, `load`, `loadtxt`, `genfromtxt`, `fromfile`, `memmap` 호출이나 import
  - 문자열 전체가 파일 경로, URL, 데이터 파일 이름인 경우
  - 실수로 데이터를 읽는 것을 막는 장치이지 샌드박스가 아니다. 전략 코드는 그대로 실행되므로 남이 쓴 파일은 직접 읽어 보고 돌린다.
- 내장 베이스라인: `buy_and_hold` (전략 자산 동일 비중), `sma200_binary` (자산별 200일선 위면 보유, 동일 비중). 비워 두면 `buy_and_hold`, 모르는 이름은 `ValueError`.

---

## 4. 모듈 구조와 공개 API

인수 테스트가 아래 이름을 그대로 쓴다. 이름과 시그니처를 바꾸지 말 것.

```
quant-validator/
├── qv/
│   ├── panel.py      AssetMeta, Panel
│   ├── data.py       load_panel, drop_incomplete
│   ├── view.py       PointInTimeView, LookaheadError
│   ├── strategy.py   load_strategy, StrategySpec, MissingHypothesisError, StrategyLintError
│   ├── engine.py     run_backtest, BacktestResult
│   ├── metrics.py    compute_metrics
│   ├── checks.py     truncation_test, TruncationResult
│   ├── ledger.py     Ledger
│   ├── holdout.py    Vault
│   ├── gates.py      GateResult, 게이트별 함수
│   ├── robustness.py 4장 항목
│   ├── scoring.py    7장 채점
│   ├── validate.py   validate, ValidationReport
│   ├── report.py     마크다운 (차트는 미구현)
│   └── cli.py        qv describe / qv validate
├── strategies/       사용자 전략
├── examples/         logic1_b.py, logic1_c.py, sma200_equal_weight.py (Claude 작성)
├── tests/acceptance/ 인수 테스트 (Claude 작성, 수정 금지)
├── app.py            Streamlit (미구현)
└── data_cache/       parquet 캐시 (git 제외)
```

### 4-1. `panel.py`
```python
@dataclass
class AssetMeta:
    calendar: str                     # "crypto" | "nyse" | "krx" | "comex"
    currency: str = "KRW"             # 원천 통화
    source: str = ""
    survivorship_safe: bool = True    # 지수, BTC, ETH는 True
    proxy_until: date | None = None   # 이 날짜까지는 실제 거래 불가능한 지수 데이터
    contaminated: bool = False        # 과거에 이미 들여다본 자산 (BTC = True)
    cost_bps: float = 10.0            # 회전 1.0당 편도 비용 (수수료 + 슬리피지)
    execution_lag: int = 0            # 0: 신호 낸 그날 종가 체결, 1: 다음 거래일 종가 체결

class Panel:
    def __init__(self, frames: dict[str, pd.DataFrame], meta: dict[str, AssetMeta]): ...
    # frames[asset]: DatetimeIndex(날짜, tz 없음), 최소 컬럼 "close". BTC/ETH는 "kimp" 포함
    assets: list[str]
    def slice(self, end: pd.Timestamp) -> "Panel": ...   # end 이하 행만 남긴 새 Panel
```

### 4-2. `data.py`
```python
def drop_incomplete(df: pd.DataFrame, now_utc: datetime) -> pd.DataFrame
    # 날짜 D 행은 now_utc >= (D+1) 00:00 UTC 일 때만 확정으로 본다. 그 외 행 제거.
    # (크립토 UTC 일봉에는 정확하고, 주식에는 보수적이다. 모든 자산의 D일 데이터가 KST 09:00에 확정된다)
def load_panel(assets: list[str], start: str, end: str | None = None,
               now_utc: datetime | None = None, currency: str = "KRW") -> Panel
    # 반드시 drop_incomplete를 거친다. 캐시는 data_cache/에 parquet.
```
- 캐시는 그날의 모든 실행이 같이 쓰므로 항상 최신 날짜까지 받는다. `end`는 `load_panel`이 자를 때만 쓴다 (`end` 당일 포함).
- 원천이 비어 있거나 확정일보다 10일 넘게 뒤처지면, 또는 환율이 자산의 마지막 종가를 덮지 못하면 `RuntimeError`를 내고 캐시하지 않는다. FRED만 실패한 경우는 야후 환율 이전(2003-12) 구간이 필요할 때만 오류다.
- 김프 필드는 `bitcoin-kimchi-predictor/analyzer.py`와 같은 정의다: `(업비트 KRW 종가 / (야후 USD 종가 × USDKRW) - 1) × 100`의 **7일 이동평균 (min_periods=3)**.
- 기본 메타: BTC `contaminated=True, cost_bps=4.0, execution_lag=0`, ETH `cost_bps=5.0, execution_lag=0`, SPX/KOSPI/GOLD `execution_lag=1`, 비용은 국내 상장 ETF 기준으로 조사해서 문서화.

### 4-3. `view.py`
```python
class LookaheadError(Exception): ...
class PointInTimeView:
    def __init__(self, panel: Panel, today: pd.Timestamp): ...
    today: pd.Timestamp
    def history(self, asset: str, field: str = "close", lookback: int | None = None) -> pd.Series
        # today 이하의 행만. lookback이 있으면 마지막 lookback개.
    def at(self, asset: str, date: pd.Timestamp, field: str = "close") -> float
        # date > today 이면 LookaheadError
```

### 4-4. `engine.py` 체결 규칙
```python
def run_backtest(spec, panel, params=None, start=None, end=None,
                 cost_bps: float | None = None,     # 모든 자산 비용을 이 값으로 덮어씀
                 cost_multiplier: float = 1.0,
                 extra_lag: int = 0,                 # 강건성 검증용 추가 지연
                 record: bool = True, ledger=None,
                 view_cls=PointInTimeView) -> BacktestResult
```
1. **판단 달력**: 자산 중 크립토가 있으면 달력일(매일), 없으면 자산 거래일의 합집합.
2. 판단일 t마다 `view_cls(panel, t)`를 만들어 `signal`을 호출한다. 비중이 음수, NaN, 합계 1 초과이거나 전략 자산에 없는 이름이면 `ValueError` (1장: 롱온리, 레버리지 없음). 빠진 자산은 현금이다.
3. 자산 a의 비중 w(t)는 `execution_lag(a) + extra_lag` 거래일 뒤의 종가에 체결되고, 그 이후 수익을 번다. lag 0이면 t일 종가에 체결되어 t→t+1 수익을 번다. (크립토는 KST 09:00 마감 직후 판단하므로 lag 0이 현실적이다. 기존 로직 1 백테스트와 같은 규칙이다)
4. 자산이 거래하지 않는 날은 그 자산 수익률 0, 비중 유지.
5. 비용 = 체결된 비중 변화 절대값 × `cost_bps` × `cost_multiplier` / 10,000.
6. 수익률은 KRW 기준. USD 자산은 일별 환율로 환산 (환율 수익 포함).
7. **연환산**: 크립토 포함이면 365 (달력일 시계열), 아니면 252 (거래일 시계열).
8. `record=True`면 `ledger.append(...)`. ledger가 None이면 기본 경로(`Projects/experiments_qv.csv`)를 쓴다. 사람이 쓰는 `Projects/experiments.csv`에는 쓰지 않는다 (REVIEW #009 B-1).
9. `Ledger.count(family)`는 **서로 다른 (name, params) 조합의 수**를 센다. 같은 설정의 재실행은 실행 기록에는 남기되 N에는 더하지 않는다 (REVIEW #009 B-2).

```python
@dataclass
class BacktestResult:
    daily_returns: pd.Series      # 비용 차감 후
    weights: pd.DataFrame         # 판단일 기준 목표 비중
    turnover: pd.Series
    metrics: dict                 # compute_metrics 결과
    annualization: int            # 365 | 252
```

### 4-5. `metrics.py`
```python
def compute_metrics(returns: pd.Series, annualization: int, rf_annual: float = 0.035) -> dict
    # 키: "CAGR", "Sharpe", "Sortino", "MDD", "Calmar", "Vol"
    # Sharpe = (mean(r) - rf_d) / std(r, ddof=1) * sqrt(ann), rf_d = (1+rf)^(1/ann) - 1
    # CAGR = prod(1+r)^(ann/len(r)) - 1
    # MDD = min(equity / cummax(equity) - 1), equity = cumprod(1+r)
```
모든 지표는 이 함수 하나에서만 계산한다 (프로토콜 3장).

### 4-6. `checks.py`: 자르기 검사
```python
def truncation_test(spec, panel, n_cuts: int = 20, seed: int = 0, view_cls=PointInTimeView) -> TruncationResult
    # 전체 패널로 비중 시계열을 구한다. 무작위 날짜 c마다 panel.slice(c)로 다시 구한다.
    # c 이하 모든 날짜의 비중이 같아야 한다. 하나라도 다르면 (한쪽만 NaN인 경우 포함) passed=False, mismatches에 기록.
```
엔진이나 데이터 창에 미래 정보가 새는 버그를 잡는 장치다. G2 판정에 쓴다.

### 4-7. `ledger.py`, `holdout.py`
```python
class Ledger:
    def __init__(self, path): ...
    def append(self, family: str, name: str, params: dict, metrics: dict, note: str = ""): ...
    def count(self, family: str) -> int
class Vault:
    def __init__(self, cutoff: str, state_path, legacy_path=None): ...    # 기본 cutoff "2025-10-01"
    def open(self, strategy_name: str) -> bool           # 반환: 이번 열람이 오염인가 (두 번째부터 True)
    def split(self, panel: Panel) -> tuple[Panel, Panel] # (개발, 홀드아웃)
```
`validate`는 개발 구간에서 모든 검증을 마친 뒤 마지막에만 홀드아웃을 연다. 홀드아웃이 너무 짧아 판정할 수 없으면 열지 않는다.

열람 기록은 `vault_state.json`이고 `experiments_qv.csv` 옆에 두어 **git에 커밋한다**. 지우면 이미 본 홀드아웃이 봉인된 것으로 처리된다. 예전 위치(`data_cache/vault_state.json`)의 기록은 합쳐서 옮긴다. 파일이 깨졌으면 빈 기록으로 넘어가지 않고 오류를 낸다.

### 4-8. 게이트 판정 규칙
`GateResult(status: "PASS" | "FAIL" | "N/A", reason: str)`

| 게이트 | 규칙 |
| :--- | :--- |
| G1 | 전략 자산 전부 `survivorship_safe=True`면 PASS, 아니면 N/A |
| G2 | 정적 검사 통과 + `truncation_test` 통과면 PASS, 아니면 FAIL |
| G3 | 전략 자산 중 `contaminated=True`가 있거나 홀드아웃이 오염됐으면 N/A (사유에 "페이퍼로 대체"). 아니면 홀드아웃 Sharpe가 개발 구간의 50% 이상이고 부호가 같으면 PASS |
| G4 | `ledger.count(family)`를 N으로 DSR ≥ 0.95 또는 보정 t ≥ 3.0이면 PASS |
| G5 | 비용 배수 = max(2.5, 왕복 0.50%에 해당하는 배수)로 재실행해서 순수익 > 0이면 PASS |
| G6 | 베이스라인 대비 Sharpe 개선 + 구성요소 각각 끄면 성과 악화면 PASS (Sharpe가 같으면 악화가 아니므로 FAIL) |

표본이 3년 미만이면 G3, G4는 N/A (프로토콜 2장).

```python
def validate(spec, panel, ledger, vault, n_permutations: int = 1000, n_bootstrap: int = 1000) -> ValidationReport
@dataclass
class ValidationReport:
    gates: dict[str, GateResult]   # 키는 정확히 "G1"~"G6"
    robustness: dict               # 최소 "permutation_p", "bootstrap_ci", "extra_lag_sharpe" 포함
    score: int                     # 7장 품질 점수 (0~10)
    verdict: str                   # "APPROVE" | "CONDITIONAL" | "HOLD" | "REJECT"
```

**판정 규칙**
- 게이트 중 FAIL이 하나라도 있으면 `REJECT`.
- **G1이 N/A면 최대 `HOLD`.** 생존 편향을 확인할 수 없는 전략은 실전 후보가 될 수 없다 (로직 2의 교훈).
- G3 또는 G4가 N/A(표본 부족, 오염)면 최대 `CONDITIONAL` (프로토콜 7장: 최소 규모 + 페이퍼 우선).
- 그 외에는 점수로: 9~10 `APPROVE`, 7~8 `CONDITIONAL`, 6 이하 `HOLD`.

### 4-9. 강건성 (프로토콜 4장 + 1개)
- 순열 검정: 비중 시계열을 **원형 이동(circular shift)** 해서 연속성을 유지한다. 날짜 단위로 섞지 않는다.
- 블록 부트스트랩: 블록 길이 = 수익률 자기상관이 처음 0 근처가 되는 lag (최소 20일, 최대 50일)
- 상위 거래 제거, 파라미터 평원(`param_grid`), 구성요소 제거, 연도별, 비용 곡선(0.5~3배), 용량 *(미구현)*
- **추가: 체결 지연 +1일** (`extra_lag=1`) 재실행

### 4-10. 결과물
- `results/<name>_<YYYYMMDD>.md`: 프로토콜 9장 템플릿. 사용한 커밋 해시, 데이터 기간, N, 오염 여부, proxy 구간 표기 *(proxy 표기는 미구현)*
- 차트(plotly HTML) *(미구현)*: 수익 곡선(베이스라인 비교), 낙폭, 연도별 막대, 파라미터 히트맵, 부트스트랩 분포, 순열 분포, 비용 곡선

---

## 5. 구현 단계

| 단계 | 내용 | 완료 조건 |
| :---: | :--- | :--- |
| **A** | panel, data, view, strategy, engine, metrics, checks, ledger | `tests/acceptance/` 중 A 표시 테스트 전부 통과 |
| **B** | holdout, gates, robustness, scoring, validate, report, cli | B 표시 테스트 전부 통과 |
| **C** *(미구현)* | Streamlit 화면, 차트 | 화면 스크린샷 + 실제 전략 1개 결과 |

각 단계마다 별도 보고서로 검토를 받는다.
