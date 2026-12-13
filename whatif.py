"""What-if advice before launch: change an actionable attribute, re-forecast, and check the
suggestion against the data generator's true rules (never reads the hidden actuals).

Changes per new SKU: launch date moved -3..+3 weeks, marketing switched, each other colour.
Needs predict-plus first (uses its saved CatBoost model and festival lifts).

    .venv/Scripts/python.exe whatif.py [--workers 7]
"""
import argparse
import json
import math
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from zenith.data import load_dataset
from zenith.festivals import fit_lifts, load_calendar
from zenith.hybrid import _knn_k, features, knn_cache, knn_frame

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rt04")
    ap.add_argument("--output", default="outputs/rt04_plus")
    ap.add_argument("--gen", default="../data/make_data.py")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.output)
    report = json.loads((out / "plus_backtest.json").read_text())
    ds = load_dataset(args.data)
    k, weights = _knn_k(out)
    cal_days = load_calendar(args.data)
    lifts = fit_lifts(ds.history, ds.curves, cal_days, ds.new.launch_date.min()) if report["festival_lift_used"] else {}
    booster = CatBoostRegressor()
    booster.load_model(str(out / "catboost_level.cbm"))
    COLOURS = sorted(ds.history.colour.dropna().unique())

    # ---- variants
    new = ds.new.copy()
    var = []
    for _, r in new.iterrows():
        for wks in (-3, -2, -1, 1, 2, 3):
            var.append({**r, "sku_id": f"{r.sku_id}|shift{wks:+d}w", "launch_date": r.launch_date + pd.Timedelta(weeks=wks),
                        "base": r.sku_id, "change": f"launch {wks:+d} wk", "kind": "launch"})
        var.append({**r, "sku_id": f"{r.sku_id}|mkt", "planned_marketing": 1 - int(r.planned_marketing), "base": r.sku_id,
                    "change": "marketing " + ("on" if r.planned_marketing == 0 else "off"), "kind": "marketing"})
        for col in COLOURS:
            if col != r.colour and isinstance(r.colour, str):
                var.append({**r, "sku_id": f"{r.sku_id}|{col}", "colour": col, "base": r.sku_id, "change": f"colour {col}", "kind": "colour"})
    var = pd.DataFrame(var)
    print(f"{len(var)} variants of {len(new)} SKUs")
    knn_new = knn_cache(args.data, new.sku_id.tolist(), "new", k, weights, lifts, args.workers, out / "cache_new.pkl")
    knn_var = knn_frame(args.data, var.drop(columns=["base", "change", "kind"]), k, weights, lifts, args.workers)


    def totals(frame, rows):
        sids, X = features(frame, rows)
        return dict(zip(sids, np.expm1(booster.predict(X))))


    base_t = totals(new, knn_new)
    var_t = totals(var.drop(columns=["base", "change", "kind"]), knn_var)
    var = var[var.sku_id.isin(var_t)].copy()
    var["pred_pct"] = [100 * (var_t[s] / base_t[b] - 1) for s, b in zip(var.sku_id, var.base)]

    # ---- truth from the generator's rules (expected 8-week demand), as in ceiling.py
    src = Path(args.gen).read_text(encoding="utf-8")
    world = {"np": np, "math": math, "date": date, "timedelta": timedelta, "ARGS": SimpleNamespace(seed=2026)}
    exec(src[src.index("rng = np.random.default_rng"):src.index("def make_products")], world)
    ARCH = world["ARCH"] / world["ARCH"].sum(axis=1, keepdims=True)
    raw = pd.read_csv(Path(args.gen).parent / "products_new.csv", parse_dates=["launch_date"]).set_index("sku_id")


    def true_total(rec):
        ld = rec["launch_date"]
        lift = np.array([world["LIFT"][ld + timedelta(weeks=w)] for w in range(8)])
        return float(np.exp(world["true_loglevel"](rec) + world["noise_sd"](rec) ** 2 / 2) * world["arch_probs"](rec) @ (ARCH @ lift))


    def record(base, row):
        rec = raw.loc[base].to_dict()
        ld = row.launch_date.date()
        rec.update(launch_date=ld, launch_month=ld.month, marketing_flag=int(row.planned_marketing),
                   colour=row.colour if isinstance(row.colour, str) else rec["colour"])
        return rec


    true_base = {s: true_total(record(s, r)) for s, r in new.set_index("sku_id").iterrows()}
    var["true_pct"] = [100 * (true_total(record(b, r)) / true_base[b] - 1) for b, r in zip(var.base, var.itertuples())]

    # ---- validation
    res = {"variants": len(var), "skus": int(var.base.nunique())}
    for kind, g in [("all", var)] + list(var.groupby("kind")):
        big = g.true_pct.abs() >= 5
        res[kind] = {"n": len(g), "corr_pred_vs_true_pct": round(float(np.corrcoef(g.pred_pct, g.true_pct)[0, 1]), 3),
                     "sign_agreement_when_true_change_ge_5pct": round(float((np.sign(g.pred_pct) == np.sign(g.true_pct))[big].mean()), 3),
                     "mean_abs_error_pct_points": round(float((g.pred_pct - g.true_pct).abs().mean()), 1)}
    best = var.loc[var.groupby("base").pred_pct.idxmax()].set_index("base")
    oracle = var.groupby("base").true_pct.max()
    adv = best[best.pred_pct >= 5]
    res["advice"] = {"skus_with_suggestion_ge_5pct": len(adv),
                     "suggestion_truly_helps": round(float((adv.true_pct > 0).mean()), 3),
                     "mean_true_gain_of_suggestion_pct": round(float(adv.true_pct.mean()), 1),
                     "mean_true_gain_if_oracle_picked_pct": round(float(oracle.reindex(adv.index).mean()), 1),
                     "by_kind": adv.kind.value_counts().to_dict()}
    var.drop(columns=["base"]).assign(base_sku=var.base)[["base_sku", "change", "kind", "pred_pct", "true_pct"]] \
        .round(1).to_csv(out / "whatif_validation.csv", index=False)
    # Buyer-facing file: no generator truth, just our predicted change, best 3 per SKU.
    top = var[var.pred_pct >= 2].sort_values("pred_pct", ascending=False).groupby("base").head(3)   # only changes that help
    top.assign(sku_id=top.base, predicted_change_pct=top.pred_pct.round(1),
               new_total=[var_t[s] for s in top.sku_id], base_total=[base_t[b] for b in top.base])[
        ["sku_id", "change", "kind", "base_total", "new_total", "predicted_change_pct"]].sort_values(["sku_id", "predicted_change_pct"], ascending=[True, False]) \
        .round(1).to_csv(out / "whatif.csv", index=False)
    (out / "whatif_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
