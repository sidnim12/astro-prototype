"""The official RT-04 score (ZENITH '26 brief), on national weekly units per SKU x week 1-8.

primary_score = 0.60 * (1 - min(WAPE, 1))
              + 0.25 * (1 - |coverage - 0.80| / 0.80)
              + 0.15 * (1 - min(scaled_interval_score / 4, 1))

WAPE uses p50. Coverage is the share of SKU-weeks with p10 <= actual <= p90 (target 0.80; more is
penalised like less). Interval score (Winkler, alpha 0.2) = width + 10 x the distance of any miss,
averaged and divided by mean actual. Missing SKU-weeks count as p10 = p50 = p90 = 0.
"""
import numpy as np
import pandas as pd

ALPHA, TARGET, K = 0.20, 0.80, 4.0
WEIGHTS = (0.60, 0.25, 0.15)
COLUMNS = ["sku_id", "week_number", "p10", "p50", "p90"]


def primary_score(actual, p10, p50, p90):
    a, lo, mid, hi = (np.asarray(x, float).ravel() for x in (actual, p10, p50, p90))
    wape = float(np.abs(a - mid).sum() / a.sum())
    coverage = float(((lo <= a) & (a <= hi)).mean())
    interval = (hi - lo) + (2 / ALPHA) * np.maximum(lo - a, 0) + (2 / ALPHA) * np.maximum(a - hi, 0)
    sis = float(interval.mean() / a.mean())
    parts = (1 - min(wape, 1), 1 - abs(coverage - TARGET) / TARGET, 1 - min(sis / K, 1))
    return {"primary_score": float(sum(w * p for w, p in zip(WEIGHTS, parts))), "wape": wape, "coverage": coverage,
            "scaled_interval_score": sis, "mean_width": float((hi - lo).mean()),
            "parts": dict(zip(("wape_part", "coverage_part", "interval_part"), map(float, parts)))}


def check_submission(sub, sku_ids):
    """The brief's six rules. Returns a list of problems (empty = ready to submit)."""
    problems = [f"missing column {c}" for c in COLUMNS if c not in sub.columns]
    if problems:
        return problems
    wk = pd.to_numeric(sub.week_number, errors="coerce")
    if wk.isna().any() or (wk != wk.round()).any() or not wk.between(1, 8).all():
        problems.append("week_number must be a whole number 1-8")
    if sub.duplicated(["sku_id", "week_number"]).any():
        problems.append("duplicate (sku_id, week_number) rows")
    vals = sub[["p10", "p50", "p90"]].apply(pd.to_numeric, errors="coerce")
    if vals.isna().any().any() or (vals < 0).any().any():
        problems.append("p10/p50/p90 must be numbers >= 0")
    elif ((vals.p10 > vals.p50) | (vals.p50 > vals.p90)).any():
        problems.append("p10 <= p50 <= p90 broken in some rows")
    need = {(s, w) for s in sku_ids for w in range(1, 9)}
    have = set(zip(sub.sku_id.astype(str), wk.fillna(0).astype(int)))
    if need - have:
        problems.append(f"{len(need - have)} SKU-weeks missing (scored as 0)")
    return problems


def score_frame(sub, truth):
    """sub: official columns; truth: sku_id, week_number, actual_units (any cluster rows are summed)."""
    t = truth.groupby(["sku_id", "week_number"], as_index=False).actual_units.sum()
    m = t.merge(sub[COLUMNS], on=["sku_id", "week_number"], how="left").fillna({"p10": 0, "p50": 0, "p90": 0})
    return primary_score(m.actual_units, m.p10, m.p50, m.p90)
