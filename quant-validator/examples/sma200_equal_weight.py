"""자산별 200일선 추세 + 동일 비중. v1의 기준 베이스라인 전략."""

ASSETS = ["BTC", "ETH", "SPX", "KOSPI", "GOLD"]

STRATEGY = {
    "name": "sma200_equal_weight",
    "family": "multi_asset_trend",
    "hypothesis": (
        "자산군별 시계열 모멘텀은 여러 시장에서 오래 관찰된 현상이다. "
        "200일선 아래 자산을 빼면 큰 하락 구간의 노출이 줄어든다."
    ),
    "counterparty": "추세 전환에 늦게 반응하는 투자자, 손실 회피로 하락 자산을 오래 보유하는 투자자",
    "assets": ASSETS,
    "params": {"sma": 200},
    "param_grid": {"sma": [140, 200, 260]},
    "baseline": "buy_and_hold",
    "components": [],
}


def signal(view, params, state):
    n = params["sma"]
    weights = {}
    for asset in STRATEGY["assets"]:
        close = view.history(asset, "close", lookback=n)
        on = close.count() >= n and close.iloc[-1] > close.mean()
        weights[asset] = 1.0 / len(STRATEGY["assets"]) if on else 0.0
    return weights, state
