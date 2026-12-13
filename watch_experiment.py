"""Watchlist experiment: do extra signals help rank the worst forecasts?

Rebuilds the backtest-plus hybrid from the saved KNN cache (same splits, same booster recipe),
adds candidate signals, fits the ridge watch model on calibration launches, and scores the test
launches once. Also reports 5-fold CV on calibration so the choice does not rest on test alone.

    python watch_experiment.py --data data/rt04 --output outputs/rt04_plus
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from zenith.data import load_dataset
from zenith.evaluation import split_targets
from zenith.hybrid import (LogCalibrator, WatchModel, _actual, features, fit_booster, scale_to, watch_signals)

SEEDS = (1, 2, 3, 4, 5)


def seed_spread(X_train, y_train, X, iterations):
    from catboost import CatBoostRegressor
    from zenith.hybrid import CATEGORICAL
    preds = []
    for s in SEEDS:
        m = CatBoostRegressor(loss_function="RMSE", depth=6, learning_rate=0.05, iterations=iterations, random_seed=s,
                              bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8, verbose=0,
                              cat_features=list(CATEGORICAL), allow_writing_files=False)
        m.fit(X_train, y_train)
        preds.append(m.predict(X))
    return np.std(preds, axis=0)


def rarity(hist, sids):
    """Count of earlier launches (label complete) with the same category, sub-category and price band."""
    h = hist.reset_index()
    out = []
    for s in sids:
        r = hist.loc[s]
        prior = h[(h.launch_date + pd.Timedelta(days=56) <= r.launch_date)]
        out.append([np.log1p((prior.category.eq(r.category) & prior.subcategory.eq(r.subcategory)
                              & prior.price_band.eq(r.price_band)).sum()),
                    np.log1p((prior.category.eq(r.category) & prior.price_band.eq(r.price_band)).sum())])
    return np.array(out, float)


def metrics(score, ape):
    top = score >= np.quantile(score, .85)
    worst = ape >= np.quantile(ape, .9)
    return {"worst_decile_caught": round(float(top[worst].mean()), 3),
            "spearman": round(float(pd.Series(score).corr(pd.Series(ape), method="spearman")), 3),
            "top15_median_ape": round(float(np.median(ape[top])), 3), "rest_median_ape": round(float(np.median(ape[~top])), 3)}


def cv_metrics(S, err, ape, folds=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(err))
    score = np.empty(len(err))
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        score[te] = [WatchModel.fit(S[tr], err[tr]).score(s) for s in S[te]]
    return metrics(score, ape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rt04")
    ap.add_argument("--output", default="outputs/rt04_plus")
    args = ap.parse_args()
    out = Path(args.output)
    report = json.loads((out / "plus_backtest.json").read_text())
    ds = load_dataset(args.data)
    groups, split = split_targets(ds)
    G = {n: g.sku_id.tolist() for n, g in groups.items()}
    knn = pickle.loads((out / ("cache_festival.pkl" if report["festival_lift_used"] else "cache_plain.pkl")).read_bytes())["rows"]
    hist = ds.history.set_index("sku_id")
    tune_start = pd.Timestamp(split["tune_start"])
    init = [s for s in G["initial"] if s in knn and hist.launch_date[s] + pd.Timedelta(days=56) <= tune_start and knn[s]["eligible"] >= 50]

    def xy(sids):
        sids, X = features(ds.history[ds.history.sku_id.isin(sids)], knn)
        return sids, X, np.log1p(_actual(ds, sids).sum(axis=1))
    _, X0, y0 = xy(init)
    _, X1, y1 = xy(G["tuning"])
    Xtr, ytr = pd.concat([X0, X1]), np.concatenate([y0, y1])
    it = report["booster"]["iterations"]
    booster = fit_booster(Xtr, ytr, iterations=it)

    def block(name):
        sids, X = features(ds.history[ds.history.sku_id.isin(G[name])], knn)
        rows = {s: scale_to(knn[s], p) for s, p in zip(sids, np.expm1(booster.predict(X)))}
        actual = _actual(ds, sids)
        pred_t = np.array([rows[s]["point"].sum() for s in sids])
        tot = actual.sum(axis=1)
        return {"sids": sids, "X": X, "rows": rows, "actual": actual,
                "err": np.abs(np.log1p(tot) - np.log1p(pred_t)), "ape": np.abs(pred_t - tot) / np.maximum(tot, 1)}
    cal, test = block("calibration"), block("test")
    logcal = LogCalibrator.fit([cal["rows"][s] for s in cal["sids"]], cal["actual"])

    for b in (cal, test):
        base = np.array([watch_signals(b["rows"][s]) for s in b["sids"]])
        width = np.array([np.log((logcal.bounds(b["rows"][s])[3] + 1) / (logcal.bounds(b["rows"][s])[2] + 1)) for s in b["sids"]])
        b["S"] = {"base": base,
                  "seed_sd": seed_spread(Xtr, ytr, b["X"], it)[:, None],
                  "rarity": rarity(hist, b["sids"]),
                  "knn_sd_top": b["X"][["knn_log_sd", "top_distance"]].to_numpy(float),
                  "width": width[:, None]}
    # Attribute one-hots: some colours / brand tiers may simply be noisier (learned from calibration residuals).
    levels = {f: sorted(hist[f].astype(str).unique()) for f in ("colour", "brand_tier", "category")}
    for b in (cal, test):
        for f, lv in levels.items():
            v = hist.loc[b["sids"], f].astype(str).to_numpy()
            b["S"][f] = np.array([[float(x == l) for l in lv] for x in v])

    sets = {"current (6 signals)": ["base"], "+seed_sd": ["base", "seed_sd"], "+rarity": ["base", "rarity"],
            "+knn_sd_top": ["base", "knn_sd_top"], "+width": ["base", "width"],
            "all": ["base", "seed_sd", "rarity", "knn_sd_top", "width"],
            "+colour+brand_tier": ["base", "colour", "brand_tier"],
            "+colour+brand_tier+category": ["base", "colour", "brand_tier", "category"]}
    res = {}
    for name, parts in sets.items():
        Sc = np.hstack([cal["S"][p] for p in parts])
        St = np.hstack([test["S"][p] for p in parts])
        m = WatchModel.fit(Sc, cal["err"])
        res[name] = {"calibration_cv": cv_metrics(Sc, cal["err"], cal["ape"]),
                     "test": metrics(np.array([m.score(s) for s in St]), test["ape"])}
    # Upper-bound check: how predictable is the error at all? Spearman of each single signal on test.
    single = {}
    for p in ("seed_sd", "rarity", "knn_sd_top", "width"):
        for j in range(test["S"][p].shape[1]):
            single[f"{p}[{j}]"] = round(float(pd.Series(test["S"][p][:, j]).corr(pd.Series(test["ape"]), method="spearman")), 3)
    for j, n in enumerate(["flagged", "distance", "log_spread", "replacement_change", "model_gap", "log_volume"]):
        single[n] = round(float(pd.Series(test["S"]["base"][:, j]).corr(pd.Series(test["ape"]), method="spearman")), 3)
    result = {"sets": res, "single_signal_spearman_test": single}
    (out / "watch_experiment.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
