"""RB-1: 다자산 위험 균형 (변동성 반비례 비중), 추세 필터 없음.

정의: research/risk_balance/HYPOTHESIS.md 4장 (커밋 a3f5b25에서 사전 등록).
"""

import math

ASSETS = ["BTC", "ETH", "SPX", "KOSPI", "GOLD"]
ANNUALIZATION = {"BTC": 365, "ETH": 365, "SPX": 252, "KOSPI": 252, "GOLD": 252}

STRATEGY = {
    "name": "rb1_inverse_vol",
    "family": "multi_asset_riskbal",
    "hypothesis": (
        "변동성은 한동안 지속되므로 최근 변동성에 반비례하게 비중을 정하면 다섯 자산이 위험을 비슷하게 나눠 지고, "
        "동일 비중보다 위험 대비 수익이 높고 소수 상승일에 덜 의존한다."
    ),
    "counterparty": "레버리지 없이 높은 수익을 원해 고변동성 자산을 과하게 사는 투자자 (저변동성 이상 현상)",
    "assets": ASSETS,
    "params": {"vol_window": 60},
    "param_grid": {"vol_window": [40, 60, 80]},
    "baseline": "buy_and_hold",
    "components": [],
}


def _annualized_vol(view, asset, window):
    close = view.history(asset, "close", lookback=window + 1).dropna()
    if len(close) < window + 1:
        return None
    logs = [math.log(b / a) for a, b in zip(close.iloc[:-1], close.iloc[1:])]
    mean = sum(logs) / len(logs)
    var = sum((x - mean) ** 2 for x in logs) / (len(logs) - 1)
    return math.sqrt(var) * math.sqrt(ANNUALIZATION[asset]) if var > 0 else None


def base_weights(view, window):
    inv = {}
    for a in ASSETS:
        vol = _annualized_vol(view, a, window)
        if vol:
            inv[a] = 1.0 / vol
    total = sum(inv.values())
    return {a: (inv[a] / total if a in inv else 0.0) for a in ASSETS}


def signal(view, params, state):
    month = (view.today.year, view.today.month)
    if state.get("month") != month or "base" not in state:
        base = base_weights(view, params["vol_window"])
        # 관측치가 모자라 전부 0이면 다음 날 다시 계산한다
        state = {"month": month if any(base.values()) else None, "base": base}
    return dict(state["base"]), state
