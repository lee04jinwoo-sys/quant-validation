"""로직 1 후보 B: BTC 200일선 추세 단독."""

STRATEGY = {
    "name": "logic1_b",
    "family": "btc_trend_kimp",
    "hypothesis": "BTC는 장기 추세가 지속되는 경향이 있어 200일선 아래의 하락 구간을 피하면 낙폭이 줄어든다.",
    "counterparty": "하락 추세에서도 보유를 유지하거나 물타기하는 투자자",
    "assets": ["BTC"],
    "params": {"sma": 200, "min_periods": 50},
    "param_grid": {"sma": [140, 200, 260]},
    "baseline": "buy_and_hold",
    "components": [],
}


def signal(view, params, state):
    close = view.history("BTC", "close", lookback=params["sma"])
    sma = close.mean() if close.count() >= params["min_periods"] else float("nan")
    weight = 1.0 if close.iloc[-1] > sma else 0.0
    return {"BTC": weight}, state
