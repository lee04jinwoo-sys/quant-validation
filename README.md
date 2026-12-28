# quant-validation

개인 투자 전략을 **돈을 넣기 전에 스스로 반증해 보기 위한** 검증 규칙서와 자동 검증 도구, 그리고 그 규칙으로 판정한 기록입니다.

> 원칙: 좋은 숫자는 증거가 아니라 의심의 출발점이다.

이 저장소는 수익률을 자랑하려는 것이 아닙니다. 대부분의 아이디어는 아래 기준을 통과하지 못했고, 그 기록도 함께 남겨 두었습니다.

## 무엇이 있나

| 경로 | 내용 |
|---|---|
| [`PROTOCOL.md`](PROTOCOL.md) | 검증 규칙서 v3.0. 필수 게이트 G1~G6(생존 편향, 선행 편향, 표본 외 검증, 다중검정 보정, 비용 스트레스, 단순 대안 대비 우위), 강건성 검증, 지표 정의 |
| [`quant-validator/`](quant-validator) | 전략 파일 하나를 넣으면 규칙서의 게이트, 강건성 검증, 채점을 자동으로 돌리고 결과 문서를 만드는 Python 도구 (`qv`) |
| [`research/`](research) | 결과를 보기 전에 판정 기준을 먼저 커밋한(사전 등록) 신호 탐색 연구 2건 |
| [`results/`](results) | 위 도구와 연구의 판정 결과 원문 |
| [`experiments_qv.csv`](experiments_qv.csv) | 시도 기록. 다중검정 보정에 쓰는 시도 횟수 N의 근거 |

## 검증 방식에서 신경 쓴 것

- **기준을 결과보다 먼저 고정한다.** 규칙서와 연구별 판정 기준은 데이터를 돌리기 전에 커밋했습니다. 결과를 본 뒤 기준을 바꾸면 "기준 변경됨"으로 표기합니다.
- **미래 정보가 섞이지 않게 막는다.** 전략 함수는 그날까지 확정된 데이터만 보이는 창(`view`)만 받습니다. 전략 파일이 실수로 직접 데이터를 읽지 않도록 import 전에 정적 검사를 합니다(허용한 모듈만 import 가능. 일부러 우회하는 코드까지 막는 샌드박스는 아닙니다). 데이터를 뒤에서 잘라도 과거 신호가 바뀌지 않는지 확인하는 "자르기 검사"를 게이트 G2에서 자동으로 돌립니다.
- **시도 횟수를 센다.** 파라미터를 바꿔 볼 때마다 기록하고, 그 횟수로 Deflated Sharpe Ratio를 계산합니다.
- **가장 단순한 대안과 비교한다.** 복잡한 규칙이 200일 이동평균 하나보다 나은 증거가 없으면 탈락입니다.

## 결과 요약

### 사전 등록 연구: 둘 다 신호 없음
| 연구 | 내용 | 결과 |
|---|---|---|
| [신호 판별](results/signal_screen_20261010.md) | 대시보드에서 쓰던 지표 10개(김치 프리미엄, 주식 위험 프리미엄 등)가 이후 수익률을 예측하는지, 30개 검정 | 1단계를 통과한 3개 모두 확인 구간에서 **부호가 뒤집혀 탈락** |
| [크립토 횡단면](results/crypto_xsec_20261011.md) | 상장폐지 코인을 포함한 549개 코인에서 모멘텀, 단기 반전, 저변동성 신호 4개 | **4개 모두 1단계 탈락.** 규칙에 따라 확인 구간은 열어 보지 않음 |

### 검증 도구 판정 (2018.04 ~ 2025.09 개발 구간, 비용 차감)
| 전략 | Sharpe | 단순 대안 Sharpe | 순열 검정 p (기준 ≤ 0.01) | 판정 |
|---|---:|---:|---:|---|
| [200일선 동일 비중](results/sma200_equal_weight_20261010.md) | 1.31 | 1.04 (보유) | 0.079 미달 | 조건부 (7/10) |
| [역변동성 비중](results/rb1_inverse_vol_20261010.md) | 1.14 | 1.04 (보유) | 0.386 미달 | 보류 (6/10) |
| [역변동성 + 추세](results/rb2_inverse_vol_trend_20261010.md) | 1.40 | 1.31 (200일선) | 0.054 미달 | 조건부 (9/10, 상한 적용) |

- **세 전략 모두 시그널 순열 검정을 통과하지 못했습니다.** 매매 시점을 무작위로 옮긴 경우와 비교해 우연이라고 배제할 만큼 강하지 않다는 뜻입니다. 그래서 어느 것도 "승인"이 아닙니다.
- 세 전략 모두 BTC가 포함돼 있습니다. BTC 구간은 이미 여러 번 들여다봤기 때문에 표본 외 검증(G3)을 "판정 불가"로 둡니다. 규칙상 G3가 판정 불가이면 점수가 9~10점이어도 판정은 "조건부"가 상한입니다. 진짜 표본 외 검증은 페이퍼 트레이딩으로 대신합니다.
- 위 숫자는 모두 표본 내 숫자입니다.

### 버그를 고치고 판정이 바뀐 사례
처음 결과에서는 지표 계산에 필요한 준비 기간(200일선이면 과거 200일)을 따로 확보하지 않았습니다. 데이터 시작 직후 구간이 불완전한 지표로 평가된 것입니다. 준비 기간을 앞에 붙여 고친 뒤 다시 돌렸고, 고치기 전 결과도 `*_before_warmup_fix.md`로 남겨 두었습니다.

| 전략 | 고치기 전 | 고친 뒤 |
|---|---|---|
| 역변동성 비중 | Sharpe 0.57, 단순 대안(0.88)에 **열위 → G6 FAIL** | Sharpe 1.14, 단순 대안(1.04)에 우위 → PASS |
| 200일선 동일 비중 | 1.32 (대안 0.88) | 1.31 (대안 1.04) |

판정이 바뀐 이유가 전략이 아니라 계산 오류였다는 것을 기록으로 남기는 것이 목적입니다.

## 만든 방식

검증 규칙과 판정 기준을 정하고, AI 코딩 에이전트의 도움을 받아 구현했습니다. 설계 문서는 [`quant-validator/DESIGN.md`](quant-validator/DESIGN.md)에 있습니다.

결과 문서에 적힌 커밋 해시와 서버 경로는 원래 작업하던 비공개 저장소 기준입니다. 이 저장소는 공개용으로 일부를 옮긴 것이라 커밋 기록이 이어지지 않습니다.

## 실행

```bash
cd quant-validator
python -m venv .venv && .venv/bin/pip install pandas numpy scipy pyarrow yfinance requests pytest
.venv/bin/python -m pytest -q          # 58개 테스트
.venv/bin/python -m qv.cli describe examples/sma200_equal_weight.py
.venv/bin/python -m qv.cli validate examples/sma200_equal_weight.py
```

처음 실행하면 업비트, 야후 파이낸스, FRED에서 데이터를 받아 `data_cache/`에 저장합니다.
홀드아웃을 열면 저장소 맨 위의 `vault_state.json`에 기록됩니다. 이 파일은 커밋해서 보관합니다. 지우면 이미 본 홀드아웃이 다시 봉인된 것으로 처리됩니다.

## 한계

- 세전 기준이며, 세금은 모델링하지 않았습니다.
- 결과서의 강건성 표에서 상위 거래 제거, 파라미터 평원, 비용 민감도는 수치 없이 통과 여부만 표시됩니다. 수치를 결과서에 함께 남기도록 고치는 것이 다음 작업입니다.
- 표본은 2018년 이후 약 8년이고, 크립토가 포함돼 있어 표본 외 검증이 페이퍼 기간에 의존합니다.
- `research/signal_screen/screen.py`는 지표 계산을 비공개 대시보드 코드(`analyzer.py`)에서 가져오므로 이 저장소만으로는 데이터 준비 단계를 재실행할 수 없습니다. 판별 로직(`screen_core.py`)과 그 테스트, 결과 원문(JSON)은 포함돼 있습니다.
- 투자 권유가 아닙니다. 개인 학습과 검증 기록입니다.

---

**English summary.** A personal rulebook and a Python tool for trying to falsify trading strategies before risking money: pre-registered criteria, look-ahead checks, trial counting for deflated Sharpe, and comparison against the simplest baseline. Both pre-registered signal studies found nothing, and a warm-up bug that flipped one verdict is documented with before/after results. Built with the help of AI coding agents.
