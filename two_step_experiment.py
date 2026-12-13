"""Two-step buy and budget buy, developed on calibration launches only (no test split).

Booster as in backtest-plus (initial + tuning). Calibration launches split by date:
cal-A fits the range calibrator and the week-1 update, cal-B judges the policies in rupees.

    .venv/Scripts/python.exe two_step_experiment.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zenith.data import load_dataset
from zenith.evaluation import split_targets
from zenith.festivals import fit_lifts, load_calendar
from zenith.hybrid import (PACK, LogCalibrator, _actual, _knn_k, features, fit_booster, knn_cache, order_for,
                           realised_cost, scale_to)
from zenith import buying
from zenith.buying import WeekOneUpdate, budget_buy, lognormal, plan_two_step, simulate

DATA, OUT = "data/rt04", Path("outputs/rt04_plus")
ds = load_dataset(DATA)
groups, split = split_targets(ds)
G = {n: g.sku_id.tolist() for n, g in groups.items()}
k, weights = _knn_k(OUT)
lifts = fit_lifts(ds.history, ds.curves, load_calendar(DATA), split["tune_start"])
ids = ds.history[ds.history.sku_id.isin(ds.curves.index)].sort_values(["launch_date", "sku_id"]).sku_id.tolist()
knn = knn_cache(DATA, ids, "history", k, weights, lifts, 7, OUT / "cache_festival.pkl")
hist = ds.history.set_index("sku_id")
tune_start = pd.Timestamp(split["tune_start"])
init = [s for s in G["initial"] if s in knn and hist.launch_date[s] + pd.Timedelta(days=56) <= tune_start and knn[s]["eligible"] >= 50]


def xy(sids):
    sids, X = features(ds.history[ds.history.sku_id.isin(sids)], knn)
    return sids, X, np.log1p(_actual(ds, sids).sum(axis=1))


_, X0, y0 = xy(init)
_, X1, y1 = xy(G["tuning"])
sc, Xc, _ = xy(G["calibration"])
probe = fit_booster(X0, y0, X_eval=X1, y_eval=y1)
booster = fit_booster(pd.concat([X0, X1]), np.concatenate([y0, y1]), iterations=max(100, probe.get_best_iteration() + 1))
rows = [scale_to(knn[s], t) for s, t in zip(sc, np.expm1(booster.predict(Xc)))]
act = _actual(ds, sc)
dates = hist.launch_date.reindex(sc).to_numpy().astype("int64")
A = dates < np.median(dates)
iA, iB = np.where(A)[0], np.where(~A)[0]
cal = LogCalibrator.fit([rows[i] for i in iA], act[iA])
spread = np.array([lognormal(r, cal)[2] for r in rows])
upd = WeekOneUpdate.fit([rows[i] for i in iA], act[iA], spread[iA])
bands = hist.price_band.reindex(sc).astype(str).tolist()
res = {"cal_A": len(iA), "cal_B": len(iB), "update": {k_: v for k_, v in upd.to_dict().items()}}
print("week-1 update:", res["update"])


def score(premium=buying.PREMIUM, arrival=buying.ARRIVAL, fixed=None):
    old = buying.PREMIUM, buying.ARRIVAL
    buying.PREMIUM, buying.ARRIVAL = premium, arrival
    one = two = reorders = lost = left = 0.0
    shares = []
    for i in iB:
        q1 = order_for(rows[i], bands[i], cal)["order_units"]
        one += realised_cost(q1, act[i].sum(), bands[i])
        if fixed is None:
            q0 = plan_two_step(rows[i], bands[i], upd, spread[i], q1)["day0_units"]
        else:
            q0 = PACK * round(fixed * q1 / PACK)
        c, r, l, lf = simulate(q0, act[i], rows[i], bands[i], upd, spread[i], premium, arrival)
        two += c[0]; reorders += r[0]; lost += l[0]; left += lf[0]
        shares.append(q0 / max(q1, 1))
    buying.PREMIUM, buying.ARRIVAL = old
    return {"one_shot_inr": round(one), "two_step_inr": round(two), "saving_pct": round(100 * (1 - two / one), 1),
            "mean_day0_share": round(float(np.mean(shares)), 3), "reorder_units": int(reorders),
            "lost_units": int(lost), "leftover_units": int(left)}


res["two_step"] = {"model_chosen (premium .25, arrives wk3)": score(),
                   "fixed 80% day-0 (premium .25, wk3)": score(fixed=.8),
                   "model_chosen, premium 0": score(premium=0),
                   "model_chosen, premium .5": score(premium=.5),
                   "model_chosen, arrives wk4": score(arrival=4)}

# Budget: cap at 80% of the unconstrained newsvendor units; greedy vs scale everything down.
q1 = np.array([order_for(rows[i], bands[i], cal)["order_units"] for i in iB])
params = [lognormal(rows[i], cal)[:2] + (bands[i],) for i in iB]
tot = act[iB].sum(axis=1)
res["budget"] = {}
for frac in (0.6, 0.8):
    cap = int(frac * q1.sum())
    greedy = budget_buy(params, cap, q1)
    prop = PACK * np.floor(q1 * frac / PACK)
    cost = lambda qs: round(sum(realised_cost(q, a, bands[i]) for q, a, i in zip(qs, tot, iB)))
    res["budget"][f"{int(frac * 100)}% of units"] = {"cap_units": cap, "greedy_units": int(greedy.sum()), "greedy_inr": cost(greedy),
                                                     "scale_down_inr": cost(prop), "unconstrained_inr": cost(q1)}
(OUT / "two_step_experiment.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
