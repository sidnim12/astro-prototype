"""Steps 2-4 of the accuracy push, judged on tuning/calibration only (test never touched).

Fits CatBoost on 'initial' launches, scores on 'tuning' (choice) and 'calibration' (confirm):
  feature sets, a CatBoost/analogue blend weight, and depth/learning-rate.

    .venv/Scripts/python.exe feature_experiment.py [--data data/rt04] [--output outputs/rt04_plus]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from zenith.config import CATEGORICAL
from zenith.data import load_dataset
from zenith.evaluation import split_targets, wape
from zenith.festivals import fit_lifts, load_calendar
from zenith.hybrid import _actual, features, scale_to, knn_cache, _knn_k

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/rt04")
ap.add_argument("--output", default="outputs/rt04_plus")
args = ap.parse_args()
out = Path(args.output)
ds = load_dataset(args.data)
groups, split = split_targets(ds)
G = {n: g.sku_id.tolist() for n, g in groups.items()}
report = json.loads((out / "plus_backtest.json").read_text())
k, weights = _knn_k(out)
cal_days = load_calendar(args.data)
lifts = fit_lifts(ds.history, ds.curves, cal_days, split["tune_start"]) if cal_days else {}
ids = ds.history[ds.history.sku_id.isin(ds.curves.index)].sort_values(["launch_date", "sku_id"]).sku_id.tolist()
name = "festival" if report["festival_lift_used"] else "plain"
knn = knn_cache(args.data, ids, "history", k, weights, lifts if name == "festival" else {}, 7, out / f"cache_{name}.pkl")
hist = ds.history.set_index("sku_id")
tune_start = pd.Timestamp(split["tune_start"])
init = [s for s in G["initial"] if s in knn and hist.launch_date[s] + pd.Timedelta(days=56) <= tune_start and knn[s]["eligible"] >= 50]
init_frame = ds.history[ds.history.sku_id.isin(init)]
sub_med = init_frame.groupby("subcategory").price.median()


def extra(frame, sids):
    f = frame.set_index("sku_id").loc[sids]
    m = f.launch_date.dt.month
    fest = []
    for d in f.launch_date:
        names = [cal_days.get(d + pd.Timedelta(weeks=w), "nan") if cal_days else "nan" for w in range(8)]
        fest.append((sum(n not in ("nan", "") for n in names), sum(np.log(lifts.get(n, 1.0)) for n in names)))
    fest = np.array(fest, float)
    return pd.DataFrame({"sub_month": (f.subcategory.astype(str) + "_" + m.astype(str)).to_numpy(),
                         "mat_month": (f.material.astype(str) + "_" + m.astype(str)).to_numpy(),
                         "month_sin": np.sin(2 * np.pi * m / 12).to_numpy(), "month_cos": np.cos(2 * np.pi * m / 12).to_numpy(),
                         "rel_price": np.log(f.price / f.subcategory.map(sub_med).fillna(f.price.median())).to_numpy(),
                         "fest_weeks": fest[:, 0], "fest_log_lift": fest[:, 1]})


def xy(sids, extras):
    sids, X = features(ds.history[ds.history.sku_id.isin(sids)], knn)
    if extras:
        X = pd.concat([X, extra(ds.history, sids)[extras]], axis=1)
    return sids, X, np.log1p(_actual(ds, sids).sum(axis=1))


CAT_EXTRA = {"sub_month", "mat_month"}


def fit(X, y, Xe, ye, depth=6, lr=0.05, l2=3):
    cats = [c for c in X.columns if c in CATEGORICAL or c in CAT_EXTRA]
    m = CatBoostRegressor(loss_function="RMSE", depth=depth, learning_rate=lr, l2_leaf_reg=l2, iterations=3000,
                          random_seed=2026, verbose=0, cat_features=cats, allow_writing_files=False)
    m.fit(X, y, eval_set=(Xe, ye), use_best_model=True, early_stopping_rounds=150)
    return m


def weekly(sids, pred_log, X, a=1.0):
    knn_log = X.knn_log_total.to_numpy()
    tot = np.expm1(a * pred_log + (1 - a) * knn_log)
    return wape(_actual(ds, sids), [scale_to(knn[s], t)["point"] for s, t in zip(sids, tot)])


def run(extras, **kw):
    _, X0, y0 = xy(init, extras)
    s1, X1, y1 = xy(G["tuning"], extras)
    s2, X2, _ = xy(G["calibration"], extras)
    m = fit(X0, y0, X1, y1, **kw)
    p1, p2 = m.predict(X1), m.predict(X2)
    return {"tuning": round(weekly(s1, p1, X1), 4), "calibration": round(weekly(s2, p2, X2), 4),
            "rmse_tune": round(float(m.get_best_score()["validation"]["RMSE"]), 4), "it": m.get_best_iteration() + 1,
            "_m": (s1, p1, X1, s2, p2, X2)}


ALL = ["sub_month", "mat_month", "month_sin", "month_cos", "rel_price", "fest_weeks", "fest_log_lift"]
sets = {"base": [], "season": ["sub_month", "mat_month", "month_sin", "month_cos"], "price": ["rel_price"],
        "festival": ["fest_weeks", "fest_log_lift"], "all": ALL}
res = {}
for nm, ex in sets.items():
    res[nm] = run(ex)
    print(f"{nm:9s}", {k2: v for k2, v in res[nm].items() if k2 != "_m"}, flush=True)
best_set = min(res, key=lambda n: res[n]["tuning"])
print("best feature set on tuning:", best_set)

s1, p1, X1, s2, p2, X2 = res[best_set]["_m"]
blend = {a: (round(weekly(s1, p1, X1, a), 4), round(weekly(s2, p2, X2, a), 4)) for a in np.round(np.arange(0.5, 1.31, 0.1), 2)}
print("blend a -> (tuning, calibration):", blend)
best_a = float(min(blend, key=lambda a: blend[a][0]))

grid = {}
for depth in (4, 6, 8):
    for lr in (0.03, 0.08):
        for l2 in (3, 10):
            r = run(sets[best_set], depth=depth, lr=lr, l2=l2)
            grid[f"d{depth}_lr{lr}_l2{l2}"] = {k2: v for k2, v in r.items() if k2 != "_m"}
            print(f"d{depth} lr{lr} l2{l2}", grid[f"d{depth}_lr{lr}_l2{l2}"], flush=True)
best_p = min(grid, key=lambda g: grid[g]["tuning"])
summary = {"feature_sets": {n: {k2: v for k2, v in r.items() if k2 != "_m"} for n, r in res.items()},
           "best_set": best_set, "blend": {str(a): v for a, v in blend.items()}, "best_blend": best_a,
           "grid": grid, "best_params": best_p}
(out / "feature_experiment.json").write_text(json.dumps(summary, indent=2))
print("best params on tuning:", best_p, grid[best_p])
