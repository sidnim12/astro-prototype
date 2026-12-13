"""Stage 8: score the saved new-SKU forecasts against the hidden actuals, once.

This is the only file allowed to read actuals_new_HIDDEN.csv. It first checks that the
forecast files still match the hashes written by `predict-plus`, so nothing can be
changed after the labels are seen.

    python evaluate.py [--output outputs/rt04_plus] [--actuals ../data/actuals_new_HIDDEN.csv]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zenith.evaluation import wape
from zenith.hybrid import realised_cost, round_pack
from zenith.scoring import check_submission, score_frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs/rt04_plus")
    ap.add_argument("--actuals", default="../data/actuals_new_HIDDEN.csv")
    args = ap.parse_args()
    out = Path(args.output)
    manifest = json.loads((out / "plus_manifest.json").read_text())
    for name, digest in manifest.items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} changed after predict-plus; refusing to evaluate")
    fc = pd.read_csv(out / "forecasts_plus.csv", dtype={"sku_id": str})
    od = pd.read_csv(out / "orders_plus.csv", dtype={"sku_id": str}).set_index("sku_id")
    ids = od.index.tolist()

    # Labels are opened only after the checks above.
    raw = pd.read_csv(args.actuals, dtype={"sku_id": str})
    actual = raw.pivot(index="sku_id", columns="week_since_launch", values="actual_units").reindex(index=ids, columns=range(1, 9))
    if actual.isna().any().any():
        raise SystemExit("actuals incomplete for some SKUs")
    A = actual.to_numpy(float)
    piv = lambda col: fc.pivot(index="sku_id", columns="launch_week", values=col).loc[ids].to_numpy(float)
    point, lo, hi = piv("point_forecast"), piv("lower"), piv("upper")
    totals = A.sum(axis=1)
    bands = od.price_band.astype(str).tolist()
    policies = {"newsvendor_inr_packs": od.order_units.to_numpy(),
                "point_forecast_packs": np.array([round_pack(p) for p in point.sum(axis=1)]),
                "category_average_packs": np.array([round_pack(p) for p in piv("category_average").sum(axis=1)])}
    res = {"skus": len(ids),
           "wape_weekly": {"category_average": wape(A, piv("category_average")), "knn": wape(A, piv("knn_point")), "final": wape(A, point)},
           "wape_8wk_total": {"knn": wape(totals, piv("knn_point").sum(axis=1)), "final": wape(totals, point.sum(axis=1))},
           "weekly_coverage_80": float(((A >= lo) & (A <= hi)).mean()),
           "total_coverage_80": float(((totals >= od.lower_total) & (totals <= od.upper_total)).mean()),
           "realised_cost_inr": {k: float(sum(realised_cost(q, a, b) for q, a, b in zip(qs, totals, bands))) for k, qs in policies.items()},
           "fill_rate": {k: float(np.minimum(qs, totals).sum() / totals.sum()) for k, qs in policies.items()},
           "leftover_units": {k: float(np.maximum(qs - totals, 0).sum()) for k, qs in policies.items()}}
    # Official RT-04 score, read from the exact file we would submit.
    sub = pd.read_csv(out / "submission" / "R4_predictions.csv", dtype={"sku_id": str})
    problems = check_submission(sub, ids)
    truth = raw.rename(columns={"week_since_launch": "week_number"})[["sku_id", "week_number", "actual_units"]]
    res["official"] = {**score_frame(sub, truth), "format_problems": problems}
    wl = pd.read_csv(out / "watchlist.csv", dtype={"sku_id": str}).set_index("sku_id").reindex(ids)
    ape = np.abs(point.sum(axis=1) - totals) / np.maximum(totals, 1)
    top = wl["rank"].to_numpy() <= int(round(.15 * len(ids)))
    res["watchlist_top15pct"] = {"median_ape_flagged": float(np.median(ape[top])), "median_ape_rest": float(np.median(ape[~top]))}
    if "day0_units" in od.columns:                                    # two-step buy and budget buy, decided before labels
        from zenith.buying import WeekOneUpdate, budget_buy, simulate
        wu = json.loads((out / "plus_backtest.json").read_text())["week1_update"]
        upd = WeekOneUpdate(wu["a"], wu["b"], wu["sd_per_spread"], wu["pairs"])
        sim = [simulate(q0, A[i], {"point": point[i]}, bands[i], upd, od.spread.iloc[i])
               for i, q0 in enumerate(od.day0_units.to_numpy())]
        two = float(sum(x[0][0] for x in sim))
        one = res["realised_cost_inr"]["newsvendor_inr_packs"]
        res["two_step"] = {"one_shot_inr": one, "two_step_inr": two, "saving_pct": round(100 * (1 - two / one), 1),
                           "day0_units": int(od.day0_units.sum()), "reorder_units": int(sum(x[1][0] for x in sim)),
                           "lost_units": float(sum(x[2][0] for x in sim)), "leftover_units": float(sum(x[3][0] for x in sim)),
                           "fill_rate": float(1 - sum(x[2][0] for x in sim) / totals.sum())}
        params = list(zip(od.mu_log, od.sigma_log, bands))
        q_max = od.order_units.to_numpy()
        res["budget"] = {}
        for f in (.6, .8):
            cap = int(f * q_max.sum())
            g = budget_buy(params, cap, q_max)
            sd = np.array([round_pack(q * f) for q in q_max])
            res["budget"][f"cap_{int(f * 100)}pct_units"] = {
                "greedy_inr": float(sum(realised_cost(q, a, b) for q, a, b in zip(g, totals, bands))),
                "scale_down_inr": float(sum(realised_cost(q, a, b) for q, a, b in zip(sd, totals, bands)))}
    (out / "new_batch_evaluation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
