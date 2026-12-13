"""Stages 3-7 (+4) on top of the KNN analogue engine.

3  CatBoost predicts the 8-week total (log1p) from attributes + KNN summary features;
   the KNN weekly shape spreads that total over the weeks.
4  Festival lift: optional Context that de-festivalises analogue curves (festivals.py).
5  Per-SKU ranges: normalised conformal in log space, scale = analogue spread.
6  Rupee newsvendor per price band, case packs of 6, cluster split with a 20% reserve.
7  SHAP drivers per SKU + a watchlist score with reasons.

Every choice is made on the tuning/calibration splits; the test split is scored once.
"""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .config import CATEGORICAL, ModelConfig
from .data import load_dataset
from .evaluation import split_targets, wape
from .festivals import Context, fit_lifts, lift_vector, load_calendar
from .model import predict
from .ordering import recommend
from .pipeline import write_json

COSTS = {"Entry": (105.0, 160.0), "Value": (225.0, 140.0), "Mid": (780.0, 228.0), "Premium": (2250.0, 360.0)}
PACK, RESERVE, FLOOR = 6, 0.20, 0.15
COVERAGE = 0.80   # brief: [p10, p90] should hold the actual ~80% of the time; more is penalised like less
FEATURES = list(CATEGORICAL) + ["price", "planned_marketing", "launch_month", "knn_log_total", "knn_log_sd",
                                "knn_distance", "top_distance", "baseline_log_total", "festival_lift"]
Z = np.array([NormalDist().inv_cdf((i + .5) / 400) for i in range(400)])


# ------------------------------------------------------------------ KNN cache (parallel)
_G = {}


def _init(data_dir, k, weights, lifts, freeze=None):
    ds = load_dataset(data_dir)
    ctx = Context(ds.history, ds.curves, load_calendar(data_dir), lifts) if lifts else None
    _G.update(ds=ds, config=ModelConfig(k=k, weights=weights).validate(), ctx=ctx, freeze=freeze)


def _wsd(x, w):
    m = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - m) ** 2, weights=w)))


def _summarise(row, p, ctx):
    w = p.neighbors.weight.to_numpy()
    lift = ctx.target_lift(row) if ctx is not None else np.ones(8)
    return {"sku_id": row.sku_id, "point": p.point, "baseline": p.baseline, "scen": p.scenarios, "w": w,
            "nb": p.neighbors.sku_id.tolist(), "dist": p.neighbors.distance.to_numpy(),
            "rep_scen": p.replacement_scenarios, "rep_w": p.replacement.weight.to_numpy(),
            "flags": list(p.flags), "eligible": p.eligible_count, "festival_lift": float(lift.mean())}


def _chunk(args):
    ids, which = args
    frame = _G["ds"].history if which == "history" else _G["ds"].new
    return _chunk_frame(frame.set_index("sku_id").loc[ids].reset_index())


def _chunk_frame(rows):
    ds = _G["ds"]
    out = []
    for _, row in rows.iterrows():
        try:
            out.append(_summarise(row, predict(row, ds.history, ds.curves, _G["config"], _G["ctx"], _G.get("freeze")), _G["ctx"]))
        except ValueError:
            continue
    return out


def knn_cache(data_dir, ids, which, k, weights, lifts, workers, path, freeze=None):
    key = {"k": k, "weights": weights, "lifts": lifts, "which": which, "n": len(ids)}
    if freeze:
        key["freeze"] = str(freeze)
    path = Path(path)
    if path.exists():
        saved = pickle.loads(path.read_bytes())
        if saved["key"] == key:
            return saved["rows"]
    chunks = [(ids[i:i + 150], which) for i in range(0, len(ids), 150)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(data_dir, k, weights, lifts, freeze)) as pool:
        rows = {r["sku_id"]: r for part in pool.map(_chunk, chunks) for r in part}
    path.write_bytes(pickle.dumps({"key": key, "rows": rows}))
    return rows


def knn_frame(data_dir, frame, k, weights, lifts, workers):
    """Analogue forecasts for any frame of SKUs (e.g. what-if variants of new SKUs); not cached."""
    chunks = [frame.iloc[i:i + 100].reset_index(drop=True) for i in range(0, len(frame), 100)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(data_dir, k, weights, lifts)) as pool:
        return {r["sku_id"]: r for part in pool.map(_chunk_frame, chunks) for r in part}


# ------------------------------------------------------------------ stage 3: CatBoost level
def features(frame, rows):
    out = frame.set_index("sku_id").loc[[s for s in frame.sku_id if s in rows]].reset_index()
    rec = []
    for _, r in out.iterrows():
        c = rows[r.sku_id]
        totals = np.log1p(c["scen"].sum(axis=1))
        rec.append({**{f: str(r[f]) for f in CATEGORICAL}, "price": float(r.price), "planned_marketing": float(r.planned_marketing),
                    "launch_month": int(r.launch_date.month), "knn_log_total": float(np.log1p(c["point"].sum())),
                    "knn_log_sd": _wsd(totals, c["w"]), "knn_distance": float(np.average(c["dist"], weights=c["w"])),
                    "top_distance": float(c["dist"].min()), "baseline_log_total": float(np.log1p(c["baseline"].sum())),
                    "festival_lift": c["festival_lift"]})
    return out.sku_id.tolist(), pd.DataFrame(rec, columns=FEATURES)


def fit_booster(X, y, iterations=None, X_eval=None, y_eval=None):
    from catboost import CatBoostRegressor
    model = CatBoostRegressor(loss_function="RMSE", depth=6, learning_rate=0.05, iterations=iterations or 3000,
                              random_seed=2026, verbose=0, cat_features=list(CATEGORICAL), allow_writing_files=False)
    if X_eval is not None:
        model.fit(X, y, eval_set=(X_eval, y_eval), use_best_model=True, early_stopping_rounds=150)
    else:
        model.fit(X, y)
    return model


def scale_to(c, total):
    """KNN scenarios and point rescaled so the weighted mean total equals the booster total."""
    ratio = total / max(c["point"].sum(), 1e-9)
    return {**c, "point": c["point"] * ratio, "scen": c["scen"] * ratio, "rep_scen": c["rep_scen"] * ratio,
            "knn_total": float(c["point"].sum())}


SHAPE_GRID = (0.0, 0.2, 0.4, 0.6, 0.8)


def category_shapes(ds, sids, lifts, calendar):
    """Mean weekly share per category, with festival weeks divided out (labels of `sids` only)."""
    h = ds.history.set_index("sku_id")
    cur = ds.curves.loc[sids].to_numpy(float)
    cur = cur / np.vstack([lift_vector(h.launch_date[s], lifts, calendar) for s in sids])
    share = cur / np.maximum(cur.sum(axis=1, keepdims=True), 1e-9)
    return {c: g.to_numpy() for c, g in pd.DataFrame(share).groupby(h.category.reindex(sids).to_numpy()).mean().iterrows()}


def shrink_shape(c, attrs, shapes, lifts, calendar, b):
    """Blend the analogue weekly shape toward the category shape (festival weeks put back); total unchanged."""
    cat = shapes.get(attrs.category)
    if b <= 0 or cat is None:
        return c
    total = c["point"].sum()
    m = cat * lift_vector(attrs.launch_date, lifts, calendar)
    return {**c, "point": total * ((1 - b) * c["point"] / max(total, 1e-9) + b * m / m.sum())}


def top_analogues(c, n=3):
    order = np.argsort(-np.asarray(c["w"]))[:n]
    return "; ".join(str(c["nb"][i]) for i in order)


# ------------------------------------------------------------------ stage 5: per-SKU log ranges
def spreads(c):
    lw = np.log1p(c["scen"])
    week = np.array([max(FLOOR, _wsd(lw[:, j], c["w"])) for j in range(8)])
    total = max(FLOOR, _wsd(np.log1p(c["scen"].sum(axis=1)), c["w"]))
    return week, total


def conformal_rank(scores, coverage=COVERAGE):
    scores = np.sort(np.asarray(scores, float))
    rank = min(len(scores), int(np.ceil((len(scores) + 1) * coverage)))
    return float(scores[rank - 1])


class LogCalibrator:
    def __init__(self, q_week, q_total):
        self.q_week, self.q_total = list(map(float, q_week)), float(q_total)

    @classmethod
    def fit(cls, preds, actual):
        sw, st, ew, et = [], [], [], []
        for c, a in zip(preds, actual):
            s_week, s_total = spreads(c)
            ew.append(np.abs(np.log1p(a) - np.log1p(c["point"])) / s_week)
            et.append(abs(np.log1p(a.sum()) - np.log1p(c["point"].sum())) / s_total)
        ew = np.array(ew)
        return cls([conformal_rank(ew[:, j]) for j in range(8)], conformal_rank(et))

    def bounds(self, c):
        s_week, s_total = spreads(c)
        lp, lt = np.log1p(c["point"]), np.log1p(c["point"].sum())
        q = np.array(self.q_week)
        return (np.expm1(lp - q * s_week), np.expm1(lp + q * s_week),
                float(np.expm1(lt - self.q_total * s_total)), float(np.expm1(lt + self.q_total * s_total)), s_total)

    def to_dict(self):
        return {"q_week": self.q_week, "q_total": self.q_total, "floor": FLOOR, "coverage": COVERAGE,
                "method": "normalised split conformal on |log1p(actual)-log1p(point)| / analogue log spread"}


def absolute_bounds(cal_preds, cal_actual, preds):
    """Teammate's method (same radius for every SKU) on the same points, for comparison."""
    from .calibration import Calibrator
    cal = Calibrator.fit(cal_actual, [c["point"] for c in cal_preds], COVERAGE)
    return cal.bounds(np.array([c["point"] for c in preds]))


# ------------------------------------------------------------------ stage 6: rupee order + clusters
def order_for(c, band, cal):
    cu, co = COSTS.get(band, (1.0, 1.0))
    cr = cu / (cu + co)
    _, _, _, _, s_total = cal.bounds(c)
    mu, sigma = np.log1p(c["point"].sum()), cal.q_total * s_total / NormalDist().inv_cdf(.5 + COVERAGE / 2)
    demand = np.expm1(mu + Z * sigma)
    raw = float(np.expm1(mu + NormalDist().inv_cdf(cr) * sigma))
    def cost(q):
        return float(np.mean(cu * np.maximum(demand - q, 0) + co * np.maximum(q - demand, 0)))
    lo, hi = PACK * np.floor(raw / PACK), PACK * np.ceil(raw / PACK)
    q = min((lo, hi), key=lambda v: (cost(v), v))
    return {"price_band": band, "cu": cu, "co": co, "critical_ratio": round(cr, 3), "newsvendor_raw": raw,
            "order_units": int(q), "order_packs": int(q // PACK), "expected_cost_inr": cost(q)}


def realised_cost(q, actual_total, band):
    cu, co = COSTS.get(band, (1.0, 1.0))
    return cu * max(actual_total - q, 0) + co * max(q - actual_total, 0)


def round_pack(x):
    return PACK * int(np.floor(max(x, 0) / PACK + .5))


def load_clusters(data_dir):
    path = Path(data_dir) / "cluster_sales.csv"
    if not path.exists():
        return None, None
    cs = pd.read_csv(path, dtype={"sku_id": str}).pivot(index="sku_id", columns="cluster_id", values="units").fillna(0)
    stores = pd.read_csv(Path(data_dir) / "store_clusters.csv").set_index("cluster_id").n_stores
    return cs.div(cs.sum(axis=1).replace(0, np.nan), axis=0).fillna(0), stores / stores.sum()


def cluster_shares(c, shares, fallback):
    known = [(s, w) for s, w in zip(c["nb"], c["w"]) if s in shares.index]
    if not known:
        return fallback.reindex(shares.columns).fillna(0).to_numpy()
    ids, w = zip(*known)
    return np.average(shares.loc[list(ids)].to_numpy(), axis=0, weights=w)


def allocate(order_units, share, clusters, reserve=RESERVE):
    """(1 - reserve) to clusters in whole packs (largest remainder), the rest held back.
    With the two-step buy, reserve = 1 - day-0 share: that part is not bought until week-1 sales are seen."""
    packs = int(order_units // PACK)
    to_stores = int(np.floor(packs * (1 - reserve)))
    raw = share / max(share.sum(), 1e-9) * to_stores
    alloc = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - alloc))[:to_stores - alloc.sum()]:
        alloc[j] += 1
    rows = [{"cluster_id": cl, "packs": int(p), "units": int(p * PACK), "share": float(s)} for cl, p, s in zip(clusters, alloc, share)]
    rows.append({"cluster_id": "RESERVE", "packs": packs - int(alloc.sum()), "units": int((packs - alloc.sum()) * PACK), "share": None})
    return rows


# ------------------------------------------------------------------ stage 7: drivers + watchlist
def drivers(model, X, top=3):
    from catboost import Pool
    shap = model.get_feature_importance(Pool(X, cat_features=list(CATEGORICAL)), type="ShapValues")[:, :-1]
    out = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(shap[i]))[:top]
        out.append([{"feature": X.columns[j], "value": X.iloc[i, j], "effect_pct": float(np.expm1(shap[i, j]) * 100)} for j in order])
    return shap, out


WATCH_SIGNALS = ["flagged", "distance", "log_spread", "replacement_change", "model_gap", "log_volume"]
# Attribute groups whose past misses were larger (learned on calibration). Picked by watch_experiment.py:
# test Spearman 0.065 -> 0.241, worst-decile catch 0.197 -> 0.256 (chance 0.15).
WATCH_ATTRS = ("colour", "brand_tier")


def watch_levels(frame):
    return {f: sorted(frame[f].astype(str).unique()) for f in WATCH_ATTRS}


def watch_signals(c, attrs=None, levels=None):
    total = max(c["point"].sum(), 1)
    base = recommend(c["scen"], c["w"])["recommended_order"]
    rep = recommend(c["rep_scen"], c["rep_w"])["recommended_order"]
    s = [float(bool(c["flags"])), float(np.average(c["dist"], weights=c["w"])), spreads(c)[1],
         abs(rep - base) / max(base, 1), abs(np.log1p(total) - np.log1p(c.get("knn_total", total))), np.log1p(total)]
    for f, lv in (levels or {}).items():
        s += [float(str(attrs[f]) == x) for x in lv]
    return np.array(s)


class WatchModel:
    """Ridge regression of |log error of the 8-week total| on the watch signals, fitted on calibration launches."""

    def __init__(self, mean, sd, coef, intercept, levels=None):
        self.mean, self.sd, self.coef, self.intercept = map(np.asarray, (mean, sd, coef, intercept))
        self.levels = levels or {}

    @classmethod
    def fit(cls, S, err, ridge=1.0, levels=None):
        S = np.asarray(S, float)
        mean, sd = S.mean(axis=0), S.std(axis=0) + 1e-9
        Z = (S - mean) / sd
        coef = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (err - err.mean()))
        return cls(mean, sd, coef, err.mean(), levels)

    def score(self, s):
        return float(self.intercept + ((np.asarray(s) - self.mean) / self.sd) @ self.coef)

    def attribute_effect(self, s):
        """Part of the score that comes from the attribute one-hots (log-error units)."""
        n = len(WATCH_SIGNALS)
        return float(((np.asarray(s)[n:] - self.mean[n:]) / self.sd[n:]) @ self.coef[n:]) if len(s) > n else 0.0

    def to_dict(self):
        return {"signals": WATCH_SIGNALS, "levels": self.levels, "mean": self.mean.tolist(), "sd": self.sd.tolist(),
                "coef": self.coef.tolist(), "intercept": float(self.intercept)}


def watch(c, lo_t, hi_t, model=None, attrs=None):
    s = watch_signals(c, attrs, model.levels if model is not None else None)
    flagged, dist, _, rel, gap, _ = s[:len(WATCH_SIGNALS)]
    total = max(c["point"].sum(), 1)
    width = (hi_t - lo_t) / total
    score = model.score(s) if model is not None else 2 * flagged + dist + width + 3 * rel + 2 * gap
    reasons = list(c["flags"])
    if gap > .25:
        reasons.append(f"CatBoost and analogues disagree: {c.get('knn_total', 0):.0f} vs {total:.0f} units")
    if width > 1.5:
        reasons.append(f"wide range: {lo_t:.0f}-{hi_t:.0f} units")
    if rel >= .1:
        reasons.append(f"swapping the nearest analogue moves the order {rel:.0%}")
    if dist > .25:
        reasons.append(f"distant analogues (weighted distance {dist:.2f})")
    if model is not None and attrs is not None and model.attribute_effect(s) > .03:
        reasons.append(f"{attrs['colour']} / {attrs['brand_tier']} launches were harder to call in the past")
    return float(score), "; ".join(reasons) or "routine"


# ------------------------------------------------------------------ level fix: growth over time + mean vs median
def growth_rate(ds, ids):
    """Yearly growth in log units of the 8-week total, after removing sub-category x price-band mix."""
    h = ds.history.set_index("sku_id").loc[list(ids)]
    y = pd.Series(np.log1p(_actual(ds, list(ids)).sum(axis=1)), index=h.index)
    r = y - y.groupby([h.subcategory, h.price_band]).transform("mean")
    t = (h.launch_date - h.launch_date.min()).dt.days / 365.25
    return float(np.polyfit(t, r, 1)[0])


class LevelFix:
    """point x exp(a + g * years since t0).

    g: yearly sales growth from past launches. t0: average launch date of the rows the level model learned from,
    so a launch further in the future gets more growth. a: one constant, set on tuning launches so that
    total forecast = total actual there (undoes the log-model's pull toward the typical SKU).
    run_backtest picks none / growth / growth + a by calibration WAPE."""

    def __init__(self, a, g, t0):
        self.a, self.g, self.t0 = float(a), float(g), pd.Timestamp(t0)

    def factor(self, launch_date):
        return float(np.exp(self.a + self.g * (pd.Timestamp(launch_date) - self.t0).days / 365.25))

    def apply(self, rows, dates):
        return {s: {**c, "point": c["point"] * self.factor(dates[s])} for s, c in rows.items()}

    @classmethod
    def fit(cls, rows, actual_totals, dates, g, t0):
        base = cls(0.0, g, t0)
        pred = sum(c["point"].sum() * base.factor(dates[s]) for s, c in rows.items())
        return cls(np.log(float(np.sum(actual_totals)) / pred), g, t0)

    def to_dict(self):
        return {"a": self.a, "g_per_year": self.g, "t0": self.t0.date().isoformat(),
                "method": "point x exp(a + g x years since t0); g from launches before calibration, a on tuning; picked on calibration"}


# ------------------------------------------------------------------ official output format
def official_bounds(point, lo, hi):
    point = np.asarray(point, float)
    return np.clip(np.minimum(lo, point), 0, None), np.maximum(hi, point)


def official_rows(ids, points, los, his):
    """Rows of submission/R4_predictions.csv: national units, p10 <= p50 <= p90, all >= 0."""
    out = []
    for s, pt, lo, hi in zip(ids, points, los, his):
        p10, p90 = official_bounds(pt, lo, hi)
        out += [{"sku_id": s, "week_number": w + 1, "p10": round(float(p10[w]), 2), "p50": round(float(max(pt[w], 0)), 2),
                 "p90": round(float(p90[w]), 2)} for w in range(8)]
    return out


def cluster_buy(alloc):
    """8-week buy per SKU x cluster for R4_cluster_allocation.csv: the reserve is spread back by share, whole packs."""
    rows = []
    for s, g in alloc.groupby("sku_id", sort=False):
        cl = g[g.cluster_id != "RESERVE"]
        extra = int(g.loc[g.cluster_id == "RESERVE", "packs"].sum())
        share = cl.share.fillna(0).to_numpy(float)
        raw = share / max(share.sum(), 1e-9) * extra
        add = np.floor(raw).astype(int)
        for j in np.argsort(-(raw - add))[:extra - add.sum()]:
            add[j] += 1
        rows += [{"sku_id": s, "cluster_id": c, "buy_qty": int((p + a) * PACK)} for c, p, a in zip(cl.cluster_id, cl.packs, add)]
    return rows


def write_submission(output, ids, fc, od, al):
    sub = Path(output) / "submission"
    sub.mkdir(exist_ok=True)
    f = pd.DataFrame(fc)
    piv = lambda col: f.pivot(index="sku_id", columns="launch_week", values=col).loc[ids].to_numpy(float)
    pd.DataFrame(official_rows(ids, piv("point_forecast"), piv("lower"), piv("upper"))).to_csv(sub / "R4_predictions.csv", index=False)
    if al:
        pd.DataFrame(cluster_buy(pd.DataFrame(al))).to_csv(sub / "R4_cluster_allocation.csv", index=False)
    cols = ["sku_id", "forecast_total", "lower_total", "upper_total", "price_band", "cu", "co", "critical_ratio",
            "order_units", "order_packs", "day0_units", "top_analogues"]
    o = pd.DataFrame(od)
    o[[c for c in cols if c in o.columns]].rename(columns={"cu": "stockout_cost_inr", "co": "markdown_cost_inr"}).to_csv(
        sub / "R4_buy_plan.csv", index=False)


# ------------------------------------------------------------------ backtest
def _actual(ds, ids):
    return ds.curves.loc[ids].to_numpy(float)


def _knn_k(output):
    out = Path(output)
    own = out.parent / (out.name.removesuffix("_plus") + "_knn") / "model.json"   # e.g. official_plus -> official_knn
    path = own if own.exists() else out.parent / "rt04_knn" / "model.json"
    if path.exists():
        cfg = json.loads(path.read_text())["config"]
        return cfg["k"], cfg["weights"]
    return ModelConfig().k, ModelConfig().weights


def run_backtest(data_dir, output, workers=6, boundaries=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(data_dir)
    groups, split = split_targets(ds, boundaries)
    k, weights = _knn_k(output)
    cal_days = load_calendar(data_dir)
    lifts = fit_lifts(ds.history, ds.curves, cal_days, split["tune_start"]) if cal_days else {}
    ids = ds.history[ds.history.sku_id.isin(ds.curves.index)].sort_values(["launch_date", "sku_id"]).sku_id.tolist()
    print(f"k={k}; festival lifts fitted on labels before {split['tune_start']}: {json.dumps({a: round(b, 3) for a, b in lifts.items()})}")
    variants = {"plain": knn_cache(data_dir, ids, "history", k, weights, {}, workers, output / "cache_plain.pkl")}
    if lifts:
        variants["festival"] = knn_cache(data_dir, ids, "history", k, weights, lifts, workers, output / "cache_festival.pkl")
    G = {name: g.sku_id.tolist() for name, g in groups.items()}
    # Brief's dev rule: a scored launch may only use analogues launched before its window starts.
    # Calibration and test rows get a pool frozen at their window start (new SKUs face the same gap).
    for name, rows in list(variants.items()):
        lf = lifts if name == "festival" else {}
        for split_name, start in (("calibration", split["calibration_start"]), ("test", split["test_start"])):
            frozen = knn_cache(data_dir, [s for s in ids if s in set(G[split_name])], "history", k, weights, lf, workers,
                               output / f"cache_{name}_frozen_{split_name}.pkl", freeze=start)
            variants[name] = rows = {**rows, **frozen}
    report = {"k": k, "analogue_pool": "frozen at calibration_start / test_start for those splits", "festival_lifts": lifts, "splits": {n: len(v) for n, v in G.items()}}

    # Stage 4 decision on tuning + calibration launches only.
    sel = G["tuning"] + G["calibration"]
    choice = {}
    for name, rows in variants.items():
        have = [s for s in sel if s in rows]
        choice[name] = wape(_actual(ds, have), [rows[s]["point"] for s in have])
    festival_on = "festival" in choice and choice["festival"] < choice["plain"]
    knn = variants["festival" if festival_on else "plain"]
    report["stage4_selection_wape_tuning_plus_calibration"] = choice
    report["festival_lift_used"] = festival_on
    print("Stage 4 selection WAPE:", choice, "-> festival" if festival_on else "-> plain")

    # Stage 3: booster. Fit on initial launches whose label ends by tune_start, early-stop on tuning.
    tune_start = pd.Timestamp(split["tune_start"])
    hist = ds.history.set_index("sku_id")
    init = [s for s in G["initial"] if s in knn and hist.launch_date[s] + pd.Timedelta(days=56) <= tune_start and knn[s]["eligible"] >= 50]
    def xy(sids):
        sids, X = features(ds.history[ds.history.sku_id.isin(sids)], knn)
        return sids, X, np.log1p(_actual(ds, sids).sum(axis=1))
    _, X0, y0 = xy(init)
    _, X1, y1 = xy(G["tuning"])
    probe = fit_booster(X0, y0, X_eval=X1, y_eval=y1)
    best_it = max(100, probe.get_best_iteration() + 1)
    booster = fit_booster(pd.concat([X0, X1]), np.concatenate([y0, y1]), iterations=best_it)
    report["booster"] = {"train_rows": len(X0) + len(X1), "iterations": best_it}

    # Weekly shape: blend toward the category shape. Strength picked on tuning (init-only booster and shapes).
    sh_lifts = lifts if festival_on else {}
    tune_ids, X1s = features(ds.history[ds.history.sku_id.isin(G["tuning"])], knn)
    shapes0 = category_shapes(ds, init, sh_lifts, cal_days)
    t_rows = [scale_to(knn[s], p) for s, p in zip(tune_ids, np.expm1(probe.predict(X1s)))]
    grid = {b: wape(_actual(ds, tune_ids), [shrink_shape(r, hist.loc[s], shapes0, sh_lifts, cal_days, b)["point"]
                                            for s, r in zip(tune_ids, t_rows)]) for b in SHAPE_GRID}
    shape_b = min(grid, key=grid.get)
    cal_start = pd.Timestamp(split["calibration_start"])
    done = [s for s in G["initial"] + G["tuning"] if hist.launch_date[s] + pd.Timedelta(days=56) <= cal_start]
    shapes = category_shapes(ds, done, sh_lifts, cal_days)
    report["shape_shrink"] = {"b": shape_b, "tuning_wape": grid}
    print("Shape shrink WAPE (tuning):", grid, "-> b =", shape_b)

    def hybrid_rows(sids):
        sids, X = features(ds.history[ds.history.sku_id.isin(sids)], knn)
        pred = np.expm1(booster.predict(X))
        return sids, X, {s: shrink_shape(scale_to(knn[s], p), hist.loc[s], shapes, sh_lifts, cal_days, shape_b)
                         for s, p in zip(sids, pred)}
    cal_ids, _, cal_h = hybrid_rows(G["calibration"])
    choice3 = {"knn": wape(_actual(ds, cal_ids), [knn[s]["point"] for s in cal_ids]),
               "hybrid": wape(_actual(ds, cal_ids), [cal_h[s]["point"] for s in cal_ids])}
    hybrid_on = choice3["hybrid"] < choice3["knn"]
    report["stage3_selection_wape_calibration"] = choice3
    report["catboost_used"] = hybrid_on
    print("Stage 3 selection WAPE (calibration):", choice3)
    cal_rows = cal_h if hybrid_on else {s: {**knn[s], "knn_total": float(knn[s]["point"].sum())} for s in cal_ids}
    # Level fix: three candidates, picked by WAPE on calibration launches (like every other stage choice).
    # g = yearly growth from launches finished before calibration; a (constant) is learned on tuning launches
    # with the tuning-time booster, so calibration judges it out of sample.
    g = growth_rate(ds, [s for s in ds.curves.index if hist.launch_date[s] + pd.Timedelta(days=56) <= cal_start])
    t0 = hist.launch_date[init + G["tuning"]].mean()
    a_tune = LevelFix.fit(dict(zip(tune_ids, t_rows)), _actual(ds, tune_ids).sum(axis=1), hist.launch_date, g,
                          hist.launch_date[init].mean()).a
    cands = {"none": LevelFix(0.0, 0.0, t0), "growth": LevelFix(0.0, g, t0), "growth_plus_constant": LevelFix(a_tune, g, t0)}
    cal_act = _actual(ds, cal_ids)
    lvl_wape = {n: wape(cal_act, [l.apply({s: cal_rows[s]}, hist.launch_date)[s]["point"] for s in cal_ids]) for n, l in cands.items()}
    lvl_choice = min(lvl_wape, key=lvl_wape.get)
    level = cands[lvl_choice]
    cal_rows = level.apply(cal_rows, hist.launch_date)
    report["level_fix"] = {**level.to_dict(), "choice": lvl_choice, "calibration_wape": lvl_wape}
    print("Level fix selection WAPE (calibration):", lvl_wape, "->", lvl_choice)

    # Stage 5: calibrate on calibration launches.
    cal_actual = _actual(ds, cal_ids)
    logcal = LogCalibrator.fit([cal_rows[s] for s in cal_ids], cal_actual)
    report["calibration"] = logcal.to_dict()
    cal_err = np.abs(np.log1p(cal_actual.sum(axis=1)) - np.log1p([cal_rows[s]["point"].sum() for s in cal_ids]))
    levels = watch_levels(ds.history)
    wmodel = WatchModel.fit([watch_signals(cal_rows[s], hist.loc[s], levels) for s in cal_ids], cal_err, levels=levels)
    report["watch_model"] = wmodel.to_dict()
    from .buying import WeekOneUpdate, budget_buy, lognormal, plan_two_step, simulate
    upd = WeekOneUpdate.fit([cal_rows[s] for s in cal_ids], cal_actual, [lognormal(cal_rows[s], logcal)[2] for s in cal_ids])
    report["week1_update"] = {**upd.to_dict(), "pairs": upd.pairs.tolist()}

    # ---- score the test split once
    test_ids, X_test, test_h = hybrid_rows(G["test"])
    rows = test_h if hybrid_on else {s: {**knn[s], "knn_total": float(knn[s]["point"].sum())} for s in test_ids}
    unfixed = np.array([rows[s]["point"] for s in test_ids])
    rows = level.apply(rows, hist.launch_date)
    actual = _actual(ds, test_ids)
    totals = actual.sum(axis=1)
    point = np.array([rows[s]["point"] for s in test_ids])
    plain = variants["plain"]
    bands = hist.price_band.reindex(test_ids).astype(str).tolist()
    res = {"wape": {"category_average": wape(actual, [plain[s]["baseline"] for s in test_ids]),
                    "knn_plain": wape(actual, [plain[s]["point"] for s in test_ids]),
                    "knn_festival": wape(actual, [variants["festival"][s]["point"] for s in test_ids]) if lifts else None,
                    "hybrid_catboost": wape(actual, [test_h[s]["point"] for s in test_ids]),
                    "chosen_before_level_fix": wape(actual, unfixed),
                    "chosen": wape(actual, point)},
           "bias_total_vs_actual": {"before_level_fix": float(unfixed.sum() / actual.sum() - 1),
                                    "after": float(point.sum() / actual.sum() - 1)},
           "wape_8wk_total": {"knn_plain": wape(totals, [plain[s]["point"].sum() for s in test_ids]),
                              "chosen": wape(totals, point.sum(axis=1))}}
    lo, hi, lo_t, hi_t = [], [], [], []
    for s in test_ids:
        a, b, c, d, _ = logcal.bounds(rows[s])
        lo.append(a); hi.append(b); lo_t.append(c); hi_t.append(d)
    lo, hi, lo_t, hi_t = map(np.array, (lo, hi, lo_t, hi_t))
    # Official RT-04 score on these held-out launches (trained only on earlier launches), as the dev check.
    from .scoring import primary_score
    p10, p90 = official_bounds(point, lo, hi)
    res["official_score"] = primary_score(actual, p10, point, p90)
    dev = output / "dev"
    dev.mkdir(exist_ok=True)
    pd.DataFrame(official_rows(test_ids, point, lo, hi)).to_csv(dev / "R4_dev_predictions.csv", index=False)
    pd.DataFrame([{"sku_id": s, "week_number": w + 1, "actual_units": actual[i, w]} for i, s in enumerate(test_ids)
                  for w in range(8)]).to_csv(dev / "dev_truth.csv", index=False)
    print("Official score on held-out launches:", json.dumps(res["official_score"]))
    alo, ahi = absolute_bounds([cal_rows[s] for s in cal_ids], cal_actual, [rows[s] for s in test_ids])
    res["ranges"] = {"per_sku_log": {"weekly_coverage": float(((actual >= lo) & (actual <= hi)).mean()),
                                     "mean_weekly_width": float((hi - lo).mean()),
                                     "total_coverage": float(((totals >= lo_t) & (totals <= hi_t)).mean()),
                                     "mean_total_width": float((hi_t - lo_t).mean())},
                     "same_radius_for_all_skus": {"weekly_coverage": float(((actual >= alo) & (actual <= ahi)).mean()),
                                                  "mean_weekly_width": float((ahi - alo).mean())}}
    # Coverage by volume tercile shows whether the band adapts to each SKU.
    terc = np.digitize(totals, np.quantile(totals, [1 / 3, 2 / 3]))
    res["ranges"]["weekly_coverage_by_volume_tercile"] = {
        "per_sku_log": [float(((actual >= lo) & (actual <= hi))[terc == t].mean()) for t in range(3)],
        "same_radius": [float(((actual >= alo) & (actual <= ahi))[terc == t].mean()) for t in range(3)]}

    # Stage 6: rupee cost of each ordering rule on the test launches.
    orders = [order_for(rows[s], b, logcal) for s, b in zip(test_ids, bands)]
    policies = {"newsvendor_inr_packs": [o["order_units"] for o in orders],
                "point_forecast_packs": [round_pack(p) for p in point.sum(axis=1)],
                "knn_1to1_newsvendor (teammate)": [recommend(plain[s]["scen"], plain[s]["w"])["recommended_order"] for s in test_ids],
                "category_average_packs": [round_pack(plain[s]["baseline"].sum()) for s in test_ids]}
    res["realised_cost_inr"] = {name: float(sum(realised_cost(q, a, b) for q, a, b in zip(qs, totals, bands))) for name, qs in policies.items()}
    res["fill_rate"] = {name: float(np.minimum(qs, totals).sum() / totals.sum()) for name, qs in policies.items()}
    res["leftover_units"] = {name: float(np.maximum(np.array(qs) - totals, 0).sum()) for name, qs in policies.items()}

    # Two-step buy: day-0 share chosen per SKU from calibration scenarios, then week-1 sales drive the reorder.
    two = {"one_shot_inr": res["realised_cost_inr"]["newsvendor_inr_packs"], "two_step_inr": 0.0, "day0_units": 0,
           "reorder_units": 0.0, "lost_units": 0.0, "leftover_units": 0.0}
    for s, b, o, a in zip(test_ids, bands, orders, actual):
        spr = lognormal(rows[s], logcal)[2]
        q0 = plan_two_step(rows[s], b, upd, spr, o["order_units"])["day0_units"]
        c_, r_, l_, lf = simulate(q0, a, rows[s], b, upd, spr)
        two["two_step_inr"] += float(c_[0]); two["day0_units"] += q0; two["reorder_units"] += float(r_[0])
        two["lost_units"] += float(l_[0]); two["leftover_units"] += float(lf[0])
    two["saving_pct"] = 100 * (1 - two["two_step_inr"] / two["one_shot_inr"])
    two["fill_rate"] = 1 - two["lost_units"] / totals.sum()
    res["two_step"] = two
    # Budget cap: greedy pack-by-pack vs scaling every order down by the same share.
    q_one = np.array(policies["newsvendor_inr_packs"])
    params = [lognormal(rows[s], logcal)[:2] + (b,) for s, b in zip(test_ids, bands)]
    res["budget"] = {}
    for frac in (0.6, 0.8):
        greedy = budget_buy(params, int(frac * q_one.sum()), q_one)
        cost = lambda qs: float(sum(realised_cost(q, a, b) for q, a, b in zip(qs, totals, bands)))
        res["budget"][f"cap_{int(frac * 100)}pct_units"] = {"greedy_inr": cost(greedy), "scale_down_inr": cost(PACK * np.floor(q_one * frac / PACK))}

    shares, store_share = load_clusters(data_dir)
    if shares is not None:
        have = [s for s in test_ids if s in shares.index]
        pred_sh = np.array([cluster_shares(rows[s], shares, store_share) for s in have])
        true_sh = shares.loc[have].to_numpy()
        naive = store_share.reindex(shares.columns).to_numpy()
        res["cluster_split_mean_abs_share_error"] = {"analogue_mix": float(np.abs(pred_sh - true_sh).sum(axis=1).mean() / 2),
                                                     "store_count_mix": float(np.abs(naive - true_sh).sum(axis=1).mean() / 2)}

    # Stage 7: watchlist should catch the worst misses.
    ape = np.abs(point.sum(axis=1) - totals) / np.maximum(totals, 1)
    worst = ape >= np.quantile(ape, .9)
    res["watchlist"] = {}
    for name, m in (("hand_weighted", None), ("learned_on_calibration", wmodel)):
        scores = np.array([watch(rows[s], a, b, m, hist.loc[s])[0] for s, a, b in zip(test_ids, lo_t, hi_t)])
        top = scores >= np.quantile(scores, .85)
        res["watchlist"][name] = {"top15pct_median_abs_pct_error": float(np.median(ape[top])),
                                  "rest_median_abs_pct_error": float(np.median(ape[~top])),
                                  "share_of_worst_decile_caught": float(top[worst].mean()),
                                  "spearman_score_vs_ape": float(pd.Series(scores).corr(pd.Series(ape), method="spearman"))}
    if hybrid_on:
        shap, _ = drivers(booster, X_test)
        imp = np.abs(shap).mean(axis=0)
        res["mean_abs_shap"] = {f: float(v) for f, v in sorted(zip(FEATURES, imp), key=lambda t: -t[1])}
    report["test"] = res
    report["freeze_date"] = split["test_start"]
    report["boundaries"] = {k_: split[k_] for k_ in ("tune_start", "calibration_start", "test_start", "test_end")}
    report["data_source"] = ds.manifest["data_source"]
    report["data_dir"] = Path(data_dir).as_posix()
    # Per-SKU test predictions, so a mixed-source backtest can be scored per source afterwards.
    pd.DataFrame([{"sku_id": s, "launch_week": w + 1, "actual": actual[i, w], "chosen": point[i, w],
                   "knn_plain": plain[s]["point"][w], "category_average": plain[s]["baseline"][w]}
                  for i, s in enumerate(test_ids) for w in range(8)]).to_csv(output / "test_predictions.csv", index=False)
    write_json(output / "plus_backtest.json", report)
    print(json.dumps(res, indent=2))
    return report


# ------------------------------------------------------------------ predict new SKUs
def run_predict(data_dir, output, workers=6):
    output = Path(output)
    report = json.loads((output / "plus_backtest.json").read_text())
    ds = load_dataset(data_dir)
    if (ds.new.launch_date < pd.Timestamp(report["freeze_date"])).any():
        raise ValueError("New launch precedes the freeze date")
    k, weights = _knn_k(output)
    cal_days = load_calendar(data_dir)
    cutoff = ds.new.launch_date.min()
    lifts = fit_lifts(ds.history, ds.curves, cal_days, cutoff) if report["festival_lift_used"] else {}
    hist_ids = ds.history[ds.history.sku_id.isin(ds.curves.index)].sort_values(["launch_date", "sku_id"]).sku_id.tolist()
    knn_hist = knn_cache(data_dir, hist_ids, "history", k, weights, lifts, workers, output / f"cache_final_{'f' if lifts else 'p'}.pkl")
    knn_new = knn_cache(data_dir, ds.new.sku_id.tolist(), "new", k, weights, lifts, workers, output / "cache_new.pkl")
    logcal = LogCalibrator(report["calibration"]["q_week"], report["calibration"]["q_total"])
    wm = report.get("watch_model")
    wmodel = WatchModel(wm["mean"], wm["sd"], wm["coef"], wm["intercept"], wm.get("levels")) if wm else None
    new_ids, X_new = features(ds.new, knn_new)
    booster = None
    if report["catboost_used"]:
        train = [s for s in hist_ids if s in knn_hist and knn_hist[s]["eligible"] >= 50]
        sids, X = features(ds.history[ds.history.sku_id.isin(train)], knn_hist)
        booster = fit_booster(X, np.log1p(_actual(ds, sids).sum(axis=1)), iterations=report["booster"]["iterations"])
        booster.save_model(str(output / "catboost_level.cbm"))
        b = report.get("shape_shrink", {}).get("b", 0.0)
        shapes = category_shapes(ds, [s for s in hist_ids if s in knn_hist], lifts, cal_days)
        na = ds.new.set_index("sku_id")
        rows = {s: shrink_shape(scale_to(knn_new[s], p), na.loc[s], shapes, lifts, cal_days, b)
                for s, p in zip(new_ids, np.expm1(booster.predict(X_new)))}
    else:
        rows = {s: {**knn_new[s], "knn_total": float(knn_new[s]["point"].sum())} for s in new_ids}
        train = [s for s in hist_ids if s in knn_hist]
    lf = report.get("level_fix")
    if lf and lf.get("choice", "growth_plus_constant") != "none":       # follow the backtest's choice
        hd = ds.history.set_index("sku_id").launch_date
        level = LevelFix(lf["a"], growth_rate(ds, list(ds.curves.index)), hd[train].mean())
        rows = level.apply(rows, ds.new.set_index("sku_id").launch_date)
        print("Level fix (new SKUs):", level.to_dict())
    from .buying import WeekOneUpdate, lognormal, plan_two_step
    wu = report.get("week1_update")
    upd = WeekOneUpdate(wu["a"], wu["b"], wu["sd_per_spread"], wu["pairs"]) if wu else None
    shares, store_share = load_clusters(data_dir)
    attrs = ds.new.set_index("sku_id")
    _, drv = drivers(booster, X_new) if booster is not None else (None, [[] for _ in new_ids])
    fc, od, al, dr, wl = [], [], [], [], []
    for i, s in enumerate(new_ids):
        c = rows[s]
        lo, hi, lo_t, hi_t, _ = logcal.bounds(c)
        for w in range(8):
            fc.append({"sku_id": s, "launch_week": w + 1, "point_forecast": c["point"][w], "lower": lo[w], "upper": hi[w],
                       "knn_point": knn_new[s]["point"][w], "category_average": knn_new[s]["baseline"][w]})
        o = order_for(c, str(attrs.price_band[s]), logcal)
        mu, sigma, spr = lognormal(c, logcal)
        two = plan_two_step(c, str(attrs.price_band[s]), upd, spr, o["order_units"]) if upd else {}
        od.append({"sku_id": s, "forecast_total": c["point"].sum(), "lower_total": lo_t, "upper_total": hi_t,
                   "knn_total": c["knn_total"], **o, "top_analogues": top_analogues(c),
                   "mu_log": mu, "sigma_log": sigma, "spread": spr, **two})
        if shares is not None:
            hold = 1 - two["day0_share"] if two else RESERVE
            for a in allocate(o["order_units"], cluster_shares(c, shares, store_share), list(shares.columns), hold):
                al.append({"sku_id": s, **a})
        for rank, d in enumerate(drv[i], 1):
            dr.append({"sku_id": s, "rank": rank, **d})
        score, why = watch(c, lo_t, hi_t, wmodel, attrs.loc[s])
        wl.append({"sku_id": s, "category": attrs.category[s], "watch_score": score, "reasons": why})
    wl = pd.DataFrame(wl).sort_values(["watch_score", "sku_id"], ascending=[False, True]).reset_index(drop=True)
    wl.insert(0, "rank", np.arange(1, len(wl) + 1))
    for name, frame in (("forecasts_plus", fc), ("orders_plus", od), ("allocation", al), ("drivers", dr), ("watchlist", wl)):
        pd.DataFrame(frame).to_csv(output / f"{name}.csv", index=False)
    write_submission(output, new_ids, fc, od, al)
    import hashlib
    write_json(output / "plus_manifest.json", {f: hashlib.sha256((output / f).read_bytes()).hexdigest()
                                               for f in ("forecasts_plus.csv", "orders_plus.csv", "allocation.csv",
                                                         "submission/R4_predictions.csv")})
    print(f"Wrote {len(new_ids)} SKUs to {output.resolve()}; total order {sum(o['order_units'] for o in od):,} units; "
          f"festival lift {'on' if lifts else 'off'}; CatBoost {'on' if booster is not None else 'off'}")
