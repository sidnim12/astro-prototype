"""Gemini's 8 upgrades, tested without touching the test split.

Booster as in backtest-plus (initial + tuning). Calibration launches are split by date:
cal-A fits ranges / watch score / cluster shrinkage, cal-B judges them. Level and shape
changes are judged on all calibration launches (out of sample for every model here).

    .venv/Scripts/python.exe upgrade_experiment.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from zenith.config import CATEGORICAL
from zenith.data import load_dataset
from zenith.evaluation import split_targets, wape
from zenith.festivals import fit_lifts, load_calendar
from zenith.hybrid import (COSTS, PACK, LogCalibrator, WatchModel, _actual, _knn_k, cluster_shares, conformal_rank,
                           features, fit_booster, knn_cache, load_clusters, order_for, realised_cost, scale_to,
                           watch_levels, watch_signals)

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
s1, X1, y1 = xy(G["tuning"])
sc, Xc, yc = xy(G["calibration"])
cal_dates = hist.launch_date.reindex(sc).to_numpy().astype("int64")
A = cal_dates < np.median(cal_dates)          # cal-A: first half by launch date
B = ~A
probe = fit_booster(X0, y0, X_eval=X1, y_eval=y1)
it = max(100, probe.get_best_iteration() + 1)
Xtr, ytr = pd.concat([X0, X1]), np.concatenate([y0, y1])
booster = fit_booster(Xtr, ytr, iterations=it)
pc = booster.predict(Xc)
act = _actual(ds, sc)
rows = [scale_to(knn[s], t) for s, t in zip(sc, np.expm1(pc))]
res = {"cal_A": int(A.sum()), "cal_B": int(B.sum())}


def wk(shapes_or_rows, totals=None):
    if totals is None:
        return wape(act, [r["point"] for r in shapes_or_rows])
    return wape(act, [s * t for s, t in zip(shapes_or_rows, totals)])


res["base_weekly_wape_cal"] = round(wk(rows), 4)

# ---- #3 cross-family ensemble (CatBoost RMSE + CatBoost MAE + sklearn HistGB), probe-style fits
cats = list(CATEGORICAL)
mae = CatBoostRegressor(loss_function="MAE", depth=6, learning_rate=0.05, iterations=3000, random_seed=7, verbose=0,
                        cat_features=cats, allow_writing_files=False)
mae.fit(X0, y0, eval_set=(X1, y1), use_best_model=True, early_stopping_rounds=150)
mae = CatBoostRegressor(loss_function="MAE", depth=6, learning_rate=0.05, iterations=mae.get_best_iteration() + 1,
                        random_seed=7, verbose=0, cat_features=cats, allow_writing_files=False).fit(Xtr, ytr)
codes = {c: {v: i for i, v in enumerate(sorted(Xtr[c].unique()))} for c in cats}


def enc(X):
    X = X.copy()
    for c in cats:
        X[c] = X[c].map(codes[c]).fillna(-1).astype(int)
    return X


hgb = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, categorical_features=[X0.columns.get_loc(c) for c in cats],
                                    early_stopping=True, validation_fraction=0.15, random_state=2026).fit(enc(Xtr), ytr)
members = {"catboost": pc, "catboost_mae": mae.predict(Xc), "hist_gb": hgb.predict(enc(Xc))}
ens = {}
for name, p in members.items():
    ens[name] = round(wk([scale_to(knn[s], t) for s, t in zip(sc, np.expm1(p))]), 4)
avg = np.mean(list(members.values()), axis=0)
ens["average_all3"] = round(wk([scale_to(knn[s], t) for s, t in zip(sc, np.expm1(avg))]), 4)
avg2 = (members["catboost"] + members["catboost_mae"]) / 2
ens["average_catboost_pair"] = round(wk([scale_to(knn[s], t) for s, t in zip(sc, np.expm1(avg2))]), 4)
res["3_ensemble_weekly_wape_cal"] = ens
disagree = np.std(np.vstack(list(members.values())), axis=0)
print("#3", ens, flush=True)

# ---- #4 weekly shape: shrink analogue shape toward the category's average shape
cur = ds.curves.loc[[s for s in init]].to_numpy(float)
cat_of = hist.category
cshape = (pd.DataFrame(cur / cur.sum(axis=1, keepdims=True), index=init).groupby(cat_of.reindex(init).to_numpy()).mean())
kshape = np.array([r["point"] / r["point"].sum() for r in rows])
tot = np.array([r["point"].sum() for r in rows])
cs = cshape.reindex(cat_of.reindex(sc).to_numpy()).to_numpy()
res["4_shape_shrink_weekly_wape_cal"] = {str(b): round(wk((1 - b) * kshape + b * cs, tot), 4) for b in (0, .1, .2, .3, .5)}
print("#4", res["4_shape_shrink_weekly_wape_cal"], flush=True)

# ---- #7 tree-leaf analogues: neighbours = history SKUs sharing most booster leaves (pool ends before calibration)
cal_start = pd.Timestamp(split["calibration_start"])
pool = [s for s in init + G["tuning"] if s in knn and hist.launch_date[s] + pd.Timedelta(days=56) <= cal_start]
pool_s, Xp, _ = xy(pool)
Lp, Lc = booster.calc_leaf_indexes(Xp), booster.calc_leaf_indexes(Xc)
sim = np.zeros((len(sc), len(pool_s)), np.int32)
for t in range(Lp.shape[1]):
    sim += Lc[:, t, None] == Lp[None, :, t]
pc_curves = ds.curves.loc[pool_s].to_numpy(float)
pshape = pc_curves / np.maximum(pc_curves.sum(axis=1, keepdims=True), 1)
top = np.argsort(-sim, axis=1)[:, :25]
lshape = pshape[top].mean(axis=1)
res["7_leaf_analogue_shape_weekly_wape_cal"] = {"knn_shape": round(wk(kshape, tot), 4), "leaf_shape": round(wk(lshape, tot), 4),
                                               "half_half": round(wk((kshape + lshape) / 2, tot), 4)}
print("#7", res["7_leaf_analogue_shape_weekly_wape_cal"], flush=True)

# ---- #2 two-sided CQR on the log 8-week total + conformal newsvendor (fit cal-A, judge cal-B)
ALPHAS = np.round(np.arange(0.05, 0.951, 0.05), 2)
qm = CatBoostRegressor(loss_function="MultiQuantile:alpha=" + ",".join(map(str, ALPHAS)), depth=6, learning_rate=0.05,
                       iterations=3000, random_seed=2026, verbose=0, cat_features=cats, allow_writing_files=False)
qm.fit(X0, y0, eval_set=(X1, y1), use_best_model=True, early_stopping_rounds=150)
qit = qm.get_best_iteration() + 1
qm = CatBoostRegressor(loss_function="MultiQuantile:alpha=" + ",".join(map(str, ALPHAS)), depth=6, learning_rate=0.05,
                       iterations=qit, random_seed=2026, verbose=0, cat_features=cats, allow_writing_files=False).fit(Xtr, ytr)
Q = np.sort(qm.predict(Xc), axis=1)                     # log1p quantiles, sorted to avoid crossing
lo_i, hi_i = list(ALPHAS).index(0.05), list(ALPHAS).index(0.95)
el, eu = Q[A, lo_i] - yc[A], yc[A] - Q[A, hi_i]          # asymmetric: each side at 95%
ql, qu = conformal_rank(el, .95), conformal_rank(eu, .95)
cqr_lo, cqr_hi = np.expm1(Q[:, lo_i] - ql), np.expm1(Q[:, hi_i] + qu)
tB = act[B].sum(axis=1)
logcal = LogCalibrator.fit([rows[i] for i in np.where(A)[0]], act[A])
cur_b = [logcal.bounds(rows[i]) for i in np.where(B)[0]]
cur_lo, cur_hi = np.array([b[2] for b in cur_b]), np.array([b[3] for b in cur_b])
res["2_total_ranges_cal_B"] = {
    "current": {"coverage": round(float(((tB >= cur_lo) & (tB <= cur_hi)).mean()), 3), "mean_width": round(float((cur_hi - cur_lo).mean()), 1)},
    "cqr": {"coverage": round(float(((tB >= cqr_lo[B]) & (tB <= cqr_hi[B])).mean()), 3), "mean_width": round(float((cqr_hi[B] - cqr_lo[B]).mean()), 1)}}
# weekly CQR: total quantile x analogue shape, then a per-week conformal factor in log space (cal-A)
wl = np.log(np.maximum(cqr_lo[:, None] * kshape, 1e-9) + 1)
wu = np.log1p(cqr_hi[:, None] * kshape)
la = np.log1p(act)
fl = np.array([conformal_rank(np.maximum(wl[A, j] - la[A, j], la[A, j] - wu[A, j]), .9) for j in range(8)])
wlo, whi = np.expm1(wl - fl), np.expm1(wu + fl)
cw = [logcal.bounds(rows[i]) for i in np.where(B)[0]]
cwl, cwh = np.array([b[0] for b in cw]), np.array([b[1] for b in cw])
aB = act[B]
res["2_weekly_ranges_cal_B"] = {
    "current": {"coverage": round(float(((aB >= cwl) & (aB <= cwh)).mean()), 3), "mean_width": round(float((cwh - cwl).mean()), 1)},
    "cqr": {"coverage": round(float(((aB >= wlo[B]) & (aB <= whi[B])).mean()), 3), "mean_width": round(float((whi[B] - wlo[B]).mean()), 1)}}
# conformal newsvendor: per band, the quantile level whose cal-A coverage matches the critical ratio
cover_A = (yc[A, None] <= Q[A]).mean(axis=0)
bands = hist.price_band.reindex(sc).astype(str).to_numpy()


def cqr_order(i):
    cu, co = COSTS[bands[i]]
    cr = cu / (cu + co)
    lvl = np.interp(cr, cover_A, np.arange(len(ALPHAS)))
    q = np.expm1(np.interp(lvl, np.arange(len(ALPHAS)), Q[i]))
    return PACK * round(q / PACK)


costs = {"current": 0.0, "cqr": 0.0}
for i in np.where(B)[0]:
    t = act[i].sum()
    costs["current"] += realised_cost(order_for(rows[i], bands[i], logcal)["order_units"], t, bands[i])
    costs["cqr"] += realised_cost(cqr_order(i), t, bands[i])
res["2_newsvendor_cost_cal_B_inr_cr"] = {n: round(v / 1e7, 3) for n, v in costs.items()}
print("#2", res["2_total_ranges_cal_B"], res["2_weekly_ranges_cal_B"], res["2_newsvendor_cost_cal_B_inr_cr"], flush=True)

# ---- #1 watchlist: total-uncertainty score vs current learned ridge (fit cal-A, judge cal-B)
ape = np.abs(tot - act.sum(axis=1)) / np.maximum(act.sum(axis=1), 1)
err = np.abs(np.log1p(act.sum(axis=1)) - np.log1p(tot))
levels = watch_levels(ds.history)
S = np.array([watch_signals({**rows[i]}, hist.loc[sc[i]], levels) for i in range(len(sc))])
wm = WatchModel.fit(S[A], err[A], levels=levels)
cur_score = np.array([wm.score(s) for s in S])
comp = np.column_stack([np.log(cqr_hi / np.maximum(cqr_lo, 1)),                     # CQR spread
                        disagree,                                                    # cross-family disagreement
                        np.abs(pc - X_knn) if (X_knn := Xc.knn_log_total.to_numpy()) is not None else 0,  # model vs analogues
                        Xc.knn_distance.to_numpy()])                                 # rarity
mu, sd = comp[A].mean(axis=0), comp[A].std(axis=0) + 1e-9
tu = ((comp - mu) / sd).sum(axis=1)
Sx = np.column_stack([S, comp])
wm2 = WatchModel.fit(Sx[A], err[A])
tu_learned = np.array([wm2.score(s) for s in Sx])


def judge(score):
    s, a = score[B], ape[B]
    topq = s >= np.quantile(s, .85)
    worst = a >= np.quantile(a, .9)
    return {"spearman": round(float(pd.Series(s).corr(pd.Series(a), method="spearman")), 3),
            "worst_decile_caught": round(float(topq[worst].mean()), 3),
            "top15_median_ape": round(float(np.median(a[topq])), 3)}


res["1_watchlist_cal_B"] = {"current_ridge": judge(cur_score), "total_uncertainty_equal_weights": judge(tu),
                            "current_plus_uncertainty_ridge": judge(tu_learned)}
print("#1", res["1_watchlist_cal_B"], flush=True)

# ---- #8 cluster shares: shrink analogue mix toward store-count mix (pick strength on cal-A)
shares, store_share = load_clusters(DATA)
have = [i for i in range(len(sc)) if sc[i] in shares.index]
an = np.array([cluster_shares(rows[i], shares, store_share) for i in have])
true = shares.loc[[sc[i] for i in have]].to_numpy()
naive = store_share.reindex(shares.columns).to_numpy()
hA = np.array([A[i] for i in have])
err_l = {lam: (np.abs((1 - lam) * an + lam * naive - true).sum(axis=1) / 2) for lam in (0, .1, .2, .3, .5)}
best_lam = min(err_l, key=lambda l: err_l[l][hA].mean())
res["8_cluster_share_error_cal_B"] = {str(l): round(float(e[~hA].mean()), 4) for l, e in err_l.items()}
res["8_best_shrink_on_cal_A"] = best_lam
print("#8", res["8_cluster_share_error_cal_B"], "best", best_lam, flush=True)

(OUT / "upgrade_experiment.json").write_text(json.dumps(res, indent=2, default=float))
