"""로직 1 후보 C: BTC 200일선 추세 + 김프 히스테리시스 (5.0 / 3.5).

kimp 필드는 일별 김프의 7일 이동평균이다 (DESIGN.md 4-2).
"""

STRATEGY = {
    "name": "logic1_c",
    "family": "btc_trend_kimp",
    "hypothesis": (
        "김프 과열은 국내 개인 투자자의 쏠림을 나타내고, 자본 규제 때문에 해소가 늦어 "
        "이후 국내 BTC 수익률이 낮다. 200일선 아래의 하락 추세는 피한다."
    ),
    "counterparty": "김프가 높을 때 국내 거래소에서 BTC를 추격 매수하는 개인 투자자",
    "assets": ["BTC"],
    "params": {"sma": 200, "min_periods": 50, "entry": 5.0, "exit": 3.5},
    "param_grid": {"entry": [3.5, 5.0, 6.5], "exit": [2.0, 3.5, 4.5]},
    "baseline": "sma200_binary",
    "components": ["kimp_filter"],
}


def signal(view, params, state):
    close = view.history("BTC", "close", lookback=params["sma"])
    sma = close.mean() if close.count() >= params["min_periods"] else float("nan")
    kimp = view.history("BTC", "kimp", lookback=1).iloc[-1]

    overheated = state.get("overheated", False)
    if "kimp_filter" in params.get("_disabled", ()):
        overheated = False
    elif not overheated and kimp >= params["entry"]:
        overheated = True
    elif overheated and kimp <= params["exit"]:
        overheated = False

    trend = close.iloc[-1] > sma
    weight = 1.0 if (trend and not overheated) else 0.0
    return {"BTC": weight}, {"overheated": overheated}
