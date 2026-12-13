"""Pick the three demo SKUs from the new-SKU outputs (forecasts only; never reads hidden actuals).

1. Festival SKU: largest product of fitted festival lifts over its 8 launch weeks.
2. Disagreement SKU: largest gap between the CatBoost total and the analogue-only total.
3. Premium high-buy SKU: Premium band with the biggest initial buy.

    python pick_demo.py [--output outputs/rt04_plus] [--data data/rt04]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--output", default="outputs/rt04_plus")
ap.add_argument("--data", default="data/rt04")
args = ap.parse_args()
out, data = Path(args.output), Path(args.data)

new = pd.read_csv(data / "new_skus.csv", parse_dates=["launch_date"]).set_index("sku_id")
orders = pd.read_csv(out / "orders_plus.csv").set_index("sku_id")
fc = pd.read_csv(out / "forecasts_plus.csv")
drivers = pd.read_csv(out / "drivers.csv")
watch = pd.read_csv(out / "watchlist.csv").set_index("sku_id")
report = json.loads((out / "plus_backtest.json").read_text())
lifts = report["festival_lifts"] if report["festival_lift_used"] else {}
cal = pd.read_csv(data / "festival_calendar.csv", parse_dates=["week_start"])
cal = dict(zip(cal.week_start, cal.festivals))


def window(sid):
    ld = new.launch_date[sid]
    return [(w + 1, cal.get(ld + pd.Timedelta(weeks=w), "")) for w in range(8)]


fest_score = {s: float(np.prod([lifts.get(f, 1.0) for _, f in window(s)])) for s in new.index}
festival = max(fest_score, key=fest_score.get)
gap = np.log(orders.forecast_total / orders.knn_total).abs().drop(festival)
disagree = gap.idxmax()
prem = orders[orders.price_band.eq("Premium")].drop([festival, disagree], errors="ignore")
premium = prem.order_units.idxmax()


def card(sid, why):
    a, o, f = new.loc[sid], orders.loc[sid], fc[fc.sku_id.eq(sid)].sort_values("launch_week")
    d = drivers[drivers.sku_id.eq(sid)].sort_values("rank").head(3)
    return {"why": why, "sku_id": sid,
            "attributes": f"{a.category}/{a.subcategory}, {a.price_band}, {a.brand_tier}, {a.material}, {a.colour}, "
                          f"marketing={a.planned_marketing}, launch {a.launch_date.date()}",
            "festival_weeks": [f"wk{w} {n}" for w, n in window(sid) if n],
            "weekly_forecast": [round(x) for x in f.point_forecast], "weekly_analogues": [round(x) for x in f.knn_point],
            "total": round(o.forecast_total), "analogue_total": round(o.knn_total),
            "range_80": [round(o.lower_total), round(o.upper_total)],
            "buy_units": int(o.order_units), "packs": int(o.order_packs), "critical_ratio": round(o.critical_ratio, 2),
            "shortage_vs_leftover_inr": [o.cu, o.co], "expected_cost_inr": round(o.expected_cost_inr),
            "top_drivers": [f"{r.feature}={r.value}: {r.effect_pct:+.0f}%" for r in d.itertuples()],
            "watch_rank": int(watch.loc[sid, "rank"]), "watch_reasons": watch.loc[sid, "reasons"]}


picks = [card(festival, f"festival lift product {fest_score[festival]:.2f}"),
         card(disagree, f"CatBoost/analogue total ratio {orders.forecast_total[disagree] / orders.knn_total[disagree]:.2f}"),
         card(premium, "Premium band, largest buy")]
(out / "demo_picks.json").write_text(json.dumps(picks, indent=2, default=str))
print(json.dumps(picks, indent=2, default=str))
