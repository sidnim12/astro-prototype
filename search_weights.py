"""Coordinate search of the KNN feature weights and k, on the tuning split only.

Distances are linear in the weights, so the unweighted per-feature mismatch matrix is
built once per tuning launch and every candidate is scored with numpy. The calibration
split is reported for an overfitting check only; the test split is never touched here.

    python search_weights.py --data data/rt04 --out outputs/weight_search
Then: python -m zenith backtest --data data/rt04 --output outputs/rt04_knn --config outputs/weight_search/config.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from zenith.config import BASE_WEIGHTS, ModelConfig
from zenith.data import load_dataset
from zenith.evaluation import split_targets, wape
from zenith.features import distance_components
from zenith.model import eligible_history

NAMES = list(BASE_WEIGHTS)


def prepare(ds, targets):
    items = []
    for _, t in targets.sort_values(["launch_date", "sku_id"]).iterrows():
        elig = eligible_history(ds.history, ds.curves, t.launch_date)
        same = elig[elig.category.eq(t.category)]
        pool = same if len(same) >= 3 else elig
        raw, _ = distance_components(t, elig, {n: 1.0 for n in NAMES})  # each column = mismatch / 9
        pool = pool.sort_values("sku_id")  # stable tie-break by sku_id, as in model.predict
        items.append((raw.loc[pool.index, NAMES].to_numpy() * len(NAMES), ds.curves.loc[pool.sku_id].to_numpy(float)))
    actual = ds.curves.loc[targets.sort_values(["launch_date", "sku_id"]).sku_id].to_numpy(float)
    return items, actual


def score(items, actual, w, k, eps=1e-9):
    w = np.asarray(w, float) / np.sum(w)
    pts = np.empty_like(actual)
    for i, (raw, curves) in enumerate(items):
        d = raw @ w
        idx = np.argsort(d, kind="stable")[:k]
        dd = d[idx]
        exact = dd <= eps
        wt = exact.astype(float) if exact.any() else 1 / dd
        pts[i] = wt @ curves[idx] / wt.sum()
    return wape(actual, pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/rt04")
    ap.add_argument("--out", default="outputs/weight_search")
    ap.add_argument("--start", default="outputs/rt04_knn/model.json", help="model.json to start from")
    args = ap.parse_args()
    ds = load_dataset(args.data)
    groups, _ = split_targets(ds)
    tune, tune_y = prepare(ds, groups["tuning"])
    cal, cal_y = prepare(ds, groups["calibration"])
    start = json.loads(Path(args.start).read_text())["config"] if Path(args.start).exists() else ModelConfig().to_dict()
    w = np.array([start["weights"][n] for n in NAMES], float)
    k = start["k"]
    best = score(tune, tune_y, w, k)
    log = [{"step": "start", "k": k, "weights": dict(zip(NAMES, w.tolist())), "tuning_wape": best, "calibration_wape": score(cal, cal_y, w, k)}]
    print(log[0])
    for sweep in range(4):
        improved = False
        for j, name in enumerate(NAMES):
            for mult in (0.0, 0.25, 0.5, 0.75, 1.5, 2.0, 3.0):
                cand = w.copy(); cand[j] = w[j] * mult if w[j] > 0 else mult
                if cand.sum() <= 0:
                    continue
                s = score(tune, tune_y, cand, k)
                if s < best - 1e-4:
                    best, w, improved = s, cand, True
        for kk in (10, 15, 20, 25, 30, 40, 50):
            s = score(tune, tune_y, w, kk)
            if s < best - 1e-4:
                best, k, improved = s, kk, True
        entry = {"step": f"sweep {sweep + 1}", "k": k, "weights": dict(zip(NAMES, np.round(w, 4).tolist())),
                 "tuning_wape": best, "calibration_wape": score(cal, cal_y, w, k)}
        log.append(entry)
        print(entry)
        if not improved:
            break
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "search_log.json").write_text(json.dumps(log, indent=2))
    (out / "config.json").write_text(json.dumps({"k": int(k), "weights": dict(zip(NAMES, np.round(w, 4).tolist()))}, indent=2))
    print("calibration WAPE:", log[0]["calibration_wape"], "->", log[-1]["calibration_wape"])


if __name__ == "__main__":
    main()
