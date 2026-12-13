"""Does our synthetic data help when real data is scarce? 5-part test on the official pack.

The 1,050 official launches with a full weeks 1-8 curve are cut into 5 parts by launch date (~210 each).
For each part:
    Model A = our synthetic data (translated + rescaled) + that part
    Model B = that part only
    (reference) organisers' baseline method trained on that part only
Each is tested on the other 4 parts with the official score; "later parts only" is the honest view
(no learning from the future). Same light model for A and B, so the only difference is the training data.

Light model (settings fixed in advance, nothing tuned here):
1. Analogues: k=5 nearest by the same weighted attribute distance as the main model, same category if possible.
2. CatBoost (179 iterations, as picked on the official run) predicts log1p(8-week total) from attributes +
   analogue summaries; the analogue curve spreads it over weeks 1-8.
3. 80% ranges: out-of-fold errors on the official training part (5 folds), scaled by analogue spread.

    python transfer_experiment.py [--parts 5] [--out outputs/transfer]
Reads data/official and data/rt04 (run convert first). Never reads dev_truth.csv or hidden actuals.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zenith.config import BASE_WEIGHTS, CATEGORICAL
from zenith.data import load_dataset
from zenith.scoring import primary_score

K, ITERATIONS, FLOOR, COVER, SEED = 5, 179, 0.15, 0.80, 2026
WEIGHTS = {**BASE_WEIGHTS, "launch_month": 1.0}          # as picked by the official KNN backtest
NUM = ["price", "planned_marketing"]

# ---- translation table: our synthetic labels -> the official pack's labels
SUB = {"Jeans": ("apparel", "jeans"), "T-shirts": ("apparel", "t_shirts"), "Kurtas": ("apparel", "kurtas"),
       "Coats": ("apparel", "winterwear"), "Jackets": ("apparel", "winterwear"), "Hoodies": ("apparel", "winterwear"),
       "Sweaters": ("apparel", "winterwear"), "Sneakers": ("footwear", "sneakers"), "Sandals": ("footwear", "ethnic_footwear"),
       # no official counterpart: kept as their own sub-category inside the matching category
       "Shirts": ("apparel", "shirts"), "Chinos": ("apparel", "chinos"), "Shorts": ("apparel", "shorts"),
       "Casual dresses": ("apparel", "casual_dresses"), "Party dresses": ("apparel", "party_dresses"),
       "Formal shoes": ("footwear", "formal_shoes")}          # Accessories (bags, belts, caps): dropped, no category
COLOUR = {"Navy": "Navy Blue", "Olive": "Olive Green", "Pink": "Pastel Pink"}
MATERIAL = {"Denim": "Cotton Denim", "Wool": "Wool Blend"}
BAND = {"Entry": "Value", "Value": "Value", "Mid": "Mid", "Premium": "Premium"}
TIER = {"Designer": "premium_brand", "National": "national_brand", "Private label": "private_label"}


def translate(syn, off):
    """Synthetic attributes in official labels; price rescaled per band so its range matches the official one."""
    h = syn.history[syn.history.sku_id.isin(syn.curves.index) & syn.history.subcategory.isin(SUB)].copy()
    h["category"] = h.subcategory.map(lambda s: SUB[s][0])
    h["subcategory"] = h.subcategory.map(lambda s: SUB[s][1])
    h["colour"] = h.colour.replace(COLOUR)
    h["material"] = h.material.replace(MATERIAL)
    old_band = h.price_band.copy()
    h["price_band"] = h.price_band.map(BAND)
    h["brand_tier"] = h.brand_tier.map(TIER)
    off_med = off.history.groupby("price_band").price.median()
    syn_med = syn.history.groupby("price_band").price.median()
    h["price"] = h.price * old_band.map(lambda b: off_med[BAND[b]] / syn_med[b])
    h["sku_id"] = "SYN-" + h.sku_id
    curves = syn.curves.loc[h.sku_id.str[4:]].to_numpy(float)
    return h.reset_index(drop=True), curves


def rescale(curves, attrs, part_attrs, part_curves):
    """Per sub-category (else category, else overall): synthetic mean 8-week total -> the training part's mean."""
    tot, ptot = curves.sum(axis=1), part_curves.sum(axis=1)
    factors = {}
    for key in ("subcategory", "category"):
        p = pd.Series(ptot).groupby(part_attrs[key].to_numpy()).mean()
        s = pd.Series(tot).groupby(attrs[key].to_numpy()).mean()
        factors[key] = (p / s).dropna()
    overall = ptot.mean() / tot.mean()
    f = np.array([factors["subcategory"].get(sub, factors["category"].get(cat, overall))
                  for cat, sub in zip(attrs.category, attrs.subcategory)])
    return curves * f[:, None]


# ---- light model
class Pool:
    def __init__(self, attrs, curves):
        self.a, self.c = attrs.reset_index(drop=True), np.asarray(curves, float)
        self.vocab = {col: {v: i for i, v in enumerate(self.a[col].dropna().astype(str).unique())} for col in CATEGORICAL}
        self.cat = {col: np.array([self.vocab[col].get(str(v), -1) if pd.notna(v) else -2 for v in self.a[col]]) for col in CATEGORICAL}
        self.num = {col: self.a[col].to_numpy(float) for col in NUM}
        self.scale = {}
        for col in NUM:
            v = self.a[col].dropna()
            s = float(v.quantile(.75) - v.quantile(.25))
            self.scale[col] = s if s > 0 else max(float(v.max() - v.min()), 1.0)
        self.month = self.a.launch_date.dt.month.to_numpy()
        self.ltot = np.log1p(self.c.sum(axis=1))

    def neighbours(self, t, exclude=None):
        total = sum(WEIGHTS.values())
        d = np.zeros(len(self.a))
        code = {col: (self.vocab[col].get(str(t[col]), -3) if pd.notna(t[col]) else -3) for col in CATEGORICAL}
        for col in CATEGORICAL:                                   # unknown vs unknown is not a match
            d += WEIGHTS[col] * (self.cat[col] != code[col])
        for col in NUM:
            d += WEIGHTS[col] * np.nan_to_num(np.clip(np.abs(self.num[col] - float(t[col])) / self.scale[col], 0, 1), nan=1.0)
        dm = np.abs(self.month - t.launch_date.month)
        d += WEIGHTS["launch_month"] * np.minimum(dm, 12 - dm) / 6.0
        d /= total
        ok = np.ones(len(d), bool) if exclude is None else self.a.sku_id.to_numpy() != exclude
        same = ok & (self.cat["category"] == code["category"])
        cand = np.flatnonzero(same if same.sum() >= 3 else ok)
        idx = cand[np.argsort(d[cand], kind="stable")[:K]]
        w = 1 / np.maximum(d[idx], 1e-9)
        return idx, w / w.sum(), d[idx]

    def summary(self, t, exclude=None):
        idx, w, dist = self.neighbours(t, exclude)
        lw, lt = np.log1p(self.c[idx]), self.ltot[idx]
        sd = lambda x: float(np.sqrt(np.average((x - np.average(x, weights=w)) ** 2, weights=w)))
        point = np.average(self.c[idx], axis=0, weights=w)
        return {"shape": point / max(point.sum(), 1e-9), "knn_total": float(point.sum()), "knn_log_total": float(np.average(lt, weights=w)),
                "knn_log_sd": sd(lt), "knn_distance": float(np.average(dist, weights=w)), "top_distance": float(dist[0]),
                "s_week": np.maximum(FLOOR, [sd(lw[:, j]) for j in range(8)])}


FEATS = list(CATEGORICAL) + ["price", "planned_marketing", "launch_month", "knn_log_total", "knn_log_sd", "knn_distance", "top_distance"]


def frame(attrs, summ):
    X = attrs[list(CATEGORICAL) + NUM].copy().reset_index(drop=True)
    for col in CATEGORICAL:
        X[col] = X[col].astype(str)
    X["launch_month"] = attrs.launch_date.dt.month.to_numpy()
    for f in ("knn_log_total", "knn_log_sd", "knn_distance", "top_distance"):
        X[f] = [s[f] for s in summ]
    return X[FEATS]


def booster(X, y):
    from catboost import CatBoostRegressor
    m = CatBoostRegressor(loss_function="RMSE", depth=6, learning_rate=0.05, iterations=ITERATIONS, random_seed=SEED,
                          verbose=0, cat_features=list(CATEGORICAL), allow_writing_files=False)
    return m.fit(X, y)


def conformal(scores):
    s = np.sort(scores)
    return float(s[min(len(s), int(np.ceil((len(s) + 1) * COVER))) - 1])


def light_model(train_attrs, train_curves, n_official, test_attrs):
    """Train on (train_attrs, train_curves); the LAST n_official rows are the official part (used for ranges)."""
    pool = Pool(train_attrs, train_curves)
    tr_summ = [pool.summary(t, exclude=t.sku_id) for _, t in pool.a.iterrows()]
    X, y = frame(pool.a, tr_summ), np.log1p(pool.c.sum(axis=1))
    off = np.arange(len(pool.a) - n_official, len(pool.a))
    rng = np.random.default_rng(SEED)
    folds = np.array_split(rng.permutation(off), 5)
    errs = []
    for f in folds:                                           # out-of-fold error on official rows -> ranges
        keep = np.setdiff1d(np.arange(len(pool.a)), f)
        m = booster(X.iloc[keep], y[keep])
        tot = np.expm1(m.predict(X.iloc[f]))
        for i, T in zip(f, tot):
            p = np.maximum(T * tr_summ[i]["shape"], 0)
            errs.append(np.abs(np.log1p(pool.c[i]) - np.log1p(p)) / tr_summ[i]["s_week"])
    q = np.array([conformal(np.array(errs)[:, j]) for j in range(8)])
    m = booster(X, y)
    te_summ = [pool.summary(t) for _, t in test_attrs.iterrows()]
    tot = np.expm1(m.predict(frame(test_attrs, te_summ)))
    p50 = np.array([np.maximum(T * s["shape"], 0) for T, s in zip(tot, te_summ)])
    s_w = np.array([s["s_week"] for s in te_summ])
    lp = np.log1p(p50)
    return np.clip(np.expm1(lp - q * s_w), 0, None), p50, np.expm1(lp + q * s_w)


def organiser_baseline(train_attrs, train_curves, test_attrs, min_group=8):
    """The pack's baseline.py method: per-week percentiles by (sub-category, price band), else sub-category, else all."""
    tr = train_attrs.reset_index(drop=True)
    out = []
    for _, t in test_attrs.iterrows():
        fine = np.asarray((tr.subcategory == t.subcategory) & (tr.price_band == t.price_band))
        sub = np.asarray(tr.subcategory == t.subcategory)
        mask = fine if fine.sum() >= min_group else sub if sub.any() else np.ones(len(tr), bool)
        c = train_curves[mask]
        out.append(np.percentile(c, [10, 50, 90], axis=0))
    o = np.array(out)
    return o[:, 0], o[:, 1], o[:, 2]


def score(actual, lo, mid, hi):
    r = primary_score(actual, lo, mid, hi)
    return {k: round(r[k], 4) for k in ("primary_score", "wape", "coverage", "scaled_interval_score")} | \
           {"bias": round(float(mid.sum() / actual.sum() - 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=int, default=5)
    ap.add_argument("--out", default="outputs/transfer")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    off, syn = load_dataset("data/official"), load_dataset("data/rt04")
    oh = off.history.set_index("sku_id").loc[off.curves.index].reset_index().sort_values(["launch_date", "sku_id"]).reset_index(drop=True)
    oc = off.curves.loc[oh.sku_id].to_numpy(float)
    sh, sc_raw = translate(syn, off)
    parts = np.array_split(np.arange(len(oh)), args.parts)
    print(f"official launches {len(oh)} in {args.parts} parts; synthetic rows after translation {len(sh)}")
    rows, per = [], []
    for p, idx in enumerate(parts, 1):
        rest = np.setdiff1d(np.arange(len(oh)), idx)
        later = rest[rest > idx.max()]
        pa, pc = oh.iloc[idx].reset_index(drop=True), oc[idx]
        span = f"{pa.launch_date.min().date()} to {pa.launch_date.max().date()}"
        ta = oh.iloc[rest].reset_index(drop=True)
        sc = rescale(sc_raw, sh, pa, pc)
        preds = {"A_synthetic_plus_part": light_model(pd.concat([sh, pa], ignore_index=True), np.vstack([sc, pc]), len(pa), ta),
                 "B_part_only": light_model(pa, pc, len(pa), ta),
                 "organiser_baseline_part_only": organiser_baseline(pa, pc, ta)}
        actual = oc[rest]
        later_mask = np.isin(rest, later)
        for name, (lo, mid, hi) in preds.items():
            rec = {"part": p, "train_span": span, "model": name, "all_other_parts": score(actual, lo, mid, hi)}
            if later_mask.any():
                rec["later_parts_only"] = score(actual[later_mask], lo[later_mask], mid[later_mask], hi[later_mask])
            rows.append(rec)
            print(f"part {p} ({span}) {name:30s} all={rec['all_other_parts']['primary_score']:.3f}"
                  + (f" later={rec['later_parts_only']['primary_score']:.3f}" if later_mask.any() else ""))
            per += [{"part": p, "model": name, "sku_id": s, "week_number": w + 1, "actual": actual[i, w], "p10": lo[i, w],
                     "p50": mid[i, w], "p90": hi[i, w], "later": bool(later_mask[i])} for i, s in enumerate(ta.sku_id) for w in range(8)]
    summary = {}
    for name in ("A_synthetic_plus_part", "B_part_only", "organiser_baseline_part_only"):
        r = [x for x in rows if x["model"] == name]
        summary[name] = {view: {m: round(float(np.mean([x[view][m] for x in r if view in x])), 4)
                                for m in ("primary_score", "wape", "coverage", "bias")}
                         for view in ("all_other_parts", "later_parts_only")}
    a = [x["all_other_parts"]["primary_score"] for x in rows if x["model"] == "A_synthetic_plus_part"]
    b = [x["all_other_parts"]["primary_score"] for x in rows if x["model"] == "B_part_only"]
    summary["A_beats_B_in_parts"] = f"{sum(x > y for x, y in zip(a, b))} of {len(a)}"
    res = {"setup": {"parts": args.parts, "k": K, "iterations": ITERATIONS, "coverage": COVER,
                     "synthetic_rows": len(sh), "official_rows": len(oh)}, "summary": summary, "per_part": rows}
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(per).to_csv(out / "predictions.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
