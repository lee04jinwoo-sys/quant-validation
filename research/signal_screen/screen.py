"""Run the pre-registered screen (PROTOCOL.md) over the 10 dashboard indicators.

Run with the dashboard's environment (it imports bitcoin-kimchi-predictor/analyzer.py):
    bitcoin-kimchi-predictor/venv/bin/python research/signal_screen/screen.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECTS / "bitcoin-kimchi-predictor"))

import analyzer  # noqa: E402
from screen_core import forward_pairs, holm, shift_test  # noqa: E402

INDICATORS = ["BTC", "ETH", "SP500_ERP", "SP500_VRP", "SP500_HY_SPREAD", "SP500_TOP_CONC",
              "SP500_GROWTH_DIV", "SP500_CYCLICAL_DEF", "SP500_COPPER_GOLD", "SP500_YIELD_CURVE"]
CRYPTO = {"BTC", "ETH"}
HORIZONS = {"crypto": [7, 30, 90], "stock": [5, 21, 63]}
DISCOVERY_END = "2021-12-31"
CONFIRM = ("2022-01-01", "2025-09-30")
N_PERM = 2000
MIN_EFF_N = 20
SEED = 20261010


def load(sym: str) -> tuple[pd.Series, pd.Series, str]:
    start = "2018-01-01" if sym in CRYPTO else "2008-01-01"
    df = analyzer.calculate_premium(analyzer.fetch_data(sym, start_date=start))
    price = df["crypto_krw"] if sym in CRYPTO else df["crypto_usd"]
    return df["premium"].astype(float), price.astype(float), df.index.min().strftime("%Y-%m-%d")


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows, data = [], {}
    for sym in INDICATORS:
        sig, price, first = load(sym)
        data[sym] = (sig, price, first)
        kind = "crypto" if sym in CRYPTO else "stock"
        trail = price / price.shift(200) - 1.0
        d = pd.concat([sig, trail], axis=1).dropna()
        d = d[d.index <= DISCOVERY_END]
        trend_corr = float(d.iloc[:, 0].corr(d.iloc[:, 1]))
        for h in HORIZONS[kind]:
            s, r = forward_pairs(sig, price, start=first, end=DISCOVERY_END, h=h)
            out = shift_test(s, r, h=h, n_perm=N_PERM, rng=rng)
            rows.append({"indicator": sym, "h": h, "start": s.index.min().strftime("%Y-%m-%d"),
                         "trend_corr_200d": trend_corr, **out})
        print(f"{sym}: done ({first} ~)", flush=True)

    table = pd.DataFrame(rows)
    table["eligible"] = table["eff_n"] >= MIN_EFF_N
    table["p_holm"] = holm(np.where(table["eligible"], table["p_two"], 1.0))
    table["stage1"] = table["eligible"] & (table["p_holm"] < 0.05)

    confirms = []
    for _, row in table[table["stage1"]].iterrows():
        sig, price, _ = data[row["indicator"]]
        s, r = forward_pairs(sig, price, start=CONFIRM[0], end=CONFIRM[1], h=int(row["h"]))
        out = shift_test(s, r, h=int(row["h"]), n_perm=N_PERM, rng=rng)
        same_sign = np.sign(out["r"]) == np.sign(row["r"])
        p_dir = out["p_neg"] if row["r"] < 0 else out["p_pos"]
        confirms.append({"indicator": row["indicator"], "h": int(row["h"]), "r_confirm": out["r"],
                         "p_dir_confirm": p_dir, "eff_n_confirm": out["eff_n"],
                         "real_candidate": bool(same_sign and p_dir < 0.05 and out["eff_n"] >= MIN_EFF_N)})

    out_dir = PROJECTS / "results"
    payload = {"stage1": table.to_dict(orient="records"), "stage2": confirms}
    (out_dir / "signal_screen_20261010.json").write_text(json.dumps(payload, indent=2, default=float))

    pd.set_option("display.width", 200)
    cols = ["indicator", "h", "start", "n", "eff_n", "r", "p_two", "p_holm", "stage1", "trend_corr_200d"]
    print(table[cols].round(4).to_string(index=False))
    print("\nSTAGE 2 (confirmation 2022-01-01 ~ 2025-09-30):")
    print(pd.DataFrame(confirms).round(4).to_string(index=False) if confirms else "  (no stage-1 survivors)")


if __name__ == "__main__":
    main()
