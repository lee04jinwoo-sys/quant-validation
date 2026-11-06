"""RB-2 (주 후보): 다자산 위험 균형 + 자산별 200일선 필터.

정의: research/risk_balance/HYPOTHESIS.md 4장 (커밋 a3f5b25에서 사전 등록).
- 기본 비중(변동성 반비례)은 매월 첫 판단일에만 갱신한다.
- 200일선 필터는 매일 확인한다. 200일선 아래 자산의 몫은 현금으로 두고 다른 자산에 재배분하지 않는다.
"""

import math

ASSETS = ["BTC", "ETH", "SPX", "KOSPI", "GOLD"]
ANNUALIZATION = {"BTC": 365, "ETH": 365, "SPX": 252, "KOSPI": 252, "GOLD": 252}

STRATEGY = {
    "name": "rb2_inverse_vol_trend",
    "family": "multi_asset_riskbal",
    "hypothesis": (
        "변동성은 한동안 지속되므로 최근 변동성에 반비례하게 비중을 정하면 다섯 자산이 위험을 비슷하게 나눠 지고, "
        "동일 비중 200일선 전략보다 위험 대비 수익이 높고 낙폭이 작으며 소수 상승일에 덜 의존한다."
    ),
    "counterparty": "레버리지 없이 높은 수익을 원해 고변동성 자산을 과하게 사는 투자자, 하락 추세에서 보유를 유지하는 투자자",
    "assets": ASSETS,
    "params": {"vol_window": 60, "sma": 200},
    "param_grid": {"vol_window": [40, 60, 80]},
    "baseline": "sma200_binary",
    "components": ["trend_filter"],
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


def _above_trend(view, asset, n):
    close = view.history(asset, "close", lookback=n)
    return close.count() == n and close.iloc[-1] > close.mean()


def signal(view, params, state):
    month = (view.today.year, view.today.month)
    if state.get("month") != month or "base" not in state:
        base = base_weights(view, params["vol_window"])
        state = {"month": month if any(base.values()) else None, "base": base}

    if "trend_filter" in params.get("_disabled", ()):
        return dict(state["base"]), state
    weights = {a: (w if _above_trend(view, a, params["sma"]) else 0.0) for a, w in state["base"].items()}
    return weights, state
