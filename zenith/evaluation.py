"""Chronological tuning, independent calibration, and frozen-settings rolling test."""
from dataclasses import replace
import numpy as np
import pandas as pd

from .calibration import Calibrator
from .config import ModelConfig, tuning_grid
from .model import predict
from .ordering import recommend, rounded_total


def wape(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    denominator = float(actual.sum())
    return float(np.abs(actual - predicted).sum() / denominator) if denominator > 0 else None


def forecast_metrics(actual, point, lower, upper):
    actual, point, lower, upper = map(lambda x: np.asarray(x, float), (actual, point, lower, upper))
    covered = (actual >= lower) & (actual <= upper)
    return {"wape": wape(actual, point), "wape_zero_denominator_policy": "null when total actual units = 0",
            "actual_units": float(actual.sum()), "absolute_error": float(np.abs(actual - point).sum()),
            "weekly_coverage": covered.mean(axis=0).tolist(), "overall_week_coverage": float(covered.mean()),
            "weekly_mean_interval_width": (upper - lower).mean(axis=0).tolist(),
            "mean_interval_width": float((upper - lower).mean()), "sku_count": len(actual)}


def split_targets(dataset, boundaries=None):
    hist = dataset.history[dataset.history.sku_id.isin(dataset.curves.index)].copy()
    years = sorted(hist.launch_date.dt.year.unique())
    if boundaries is None:
        if len(years) != 3 or years != list(range(years[0], years[0] + 3)):
            raise ValueError("Automatic split needs exactly three consecutive launch years; supply explicit tune_start, calibration_start, test_start, test_end")
        boundaries = dict(tune_start=f"{years[1]}-01-01", calibration_start=f"{years[1]}-07-01",
                          test_start=f"{years[2]}-01-01", test_end=f"{years[2]+1}-01-01")
    dates = [pd.Timestamp(boundaries[k]) for k in ("tune_start", "calibration_start", "test_start", "test_end")]
    if any(a >= b for a, b in zip(dates, dates[1:])):
        raise ValueError("Split boundaries must be strictly increasing")
    a, b, c, d = dates
    groups = {"initial": hist[hist.launch_date < a], "tuning": hist[(hist.launch_date >= a) & (hist.launch_date < b)],
              "calibration": hist[(hist.launch_date >= b) & (hist.launch_date < c)], "test": hist[(hist.launch_date >= c) & (hist.launch_date < d)]}
    # A validation label must be fully observable before fitting the next stage.
    purged = {}
    for name, end in (("tuning", b), ("calibration", c)):
        complete = groups[name].launch_date + pd.Timedelta(days=56) <= end
        purged[name] = groups[name].loc[~complete, "sku_id"].tolist()
        groups[name] = groups[name][complete]
    if any(len(group) == 0 for group in groups.values()):
        raise ValueError("Chronological split has an empty stage after 56-day label embargo; supply suitable date boundaries")
    return groups, {**boundaries, "interval_convention": "inclusive start, exclusive end", "counts": {k: len(v) for k, v in groups.items()},
                    "purged_at_stage_boundary": purged, "outside_test_end": hist.loc[hist.launch_date >= d, "sku_id"].tolist()}


def run_predictions(targets, dataset, config):
    targets = targets.sort_values(["launch_date", "sku_id"])
    predictions = [predict(row, dataset.history, dataset.curves, config) for _, row in targets.iterrows()]
    actual = dataset.curves.loc[targets.sku_id].to_numpy()
    return targets, predictions, actual


def backtest(dataset, base=None, boundaries=None, progress=print):
    base = (base or ModelConfig()).validate()
    groups, split = split_targets(dataset, boundaries)
    tuning = []
    for config in tuning_grid(base):
        _, preds, actual = run_predictions(groups["tuning"], dataset, config)
        score = wape(actual, [p.point for p in preds])
        tuning.append({"k": config.k, "launch_month_weight": config.weights["launch_month"], "wape": score})
        progress(f"Tuning k={config.k}, month weight={config.weights['launch_month']}: WAPE={score}")
    if all(t["wape"] is None for t in tuning):
        raise ValueError("Cannot tune WAPE: all tuning actuals sum to zero")
    best = min(tuning, key=lambda t: (t["wape"] if t["wape"] is not None else float("inf"), t["k"], t["launch_month_weight"]))
    config = replace(base, k=best["k"], weights={**base.weights, "launch_month": best["launch_month_weight"]})
    _, calibration_preds, calibration_actual = run_predictions(groups["calibration"], dataset, config)
    cal = Calibrator.fit(calibration_actual, [p.point for p in calibration_preds], config.nominal_coverage, config.min_calibration)
    baseline_cal = Calibrator.fit(calibration_actual, [p.baseline for p in calibration_preds], config.nominal_coverage, config.min_calibration)
    progress("Settings frozen; calibration complete. Scoring final chronological test.")
    targets, preds, actual = run_predictions(groups["test"], dataset, config)
    point = np.asarray([p.point for p in preds])
    baseline = np.asarray([p.baseline for p in preds])
    lo, hi = cal.bounds(point)
    blo, bhi = baseline_cal.bounds(baseline)
    metrics = {"knn": forecast_metrics(actual, point, lo, hi), "category_average": forecast_metrics(actual, baseline, blo, bhi)}
    evidence = []
    totals = actual.sum(axis=1)
    for idx, ((_, row), pred) in enumerate(zip(targets.iterrows(), preds)):
        order = recommend(pred.scenarios, pred.neighbors.weight, config.shortage_cost, config.leftover_cost)
        revised = recommend(pred.replacement_scenarios, pred.replacement.weight, config.shortage_cost, config.leftover_cost)
        evidence.append({"sku_id": row.sku_id, "category": row.category, "launch_date": row.launch_date.date().isoformat(),
                         "actual_total": totals[idx], **order, "replacement_order": revised["recommended_order"],
                         "replacement_change": revised["recommended_order"] - order["recommended_order"],
                         "replacement_relative_change": abs(revised["recommended_order"] - order["recommended_order"]) / max(order["recommended_order"], 1),
                         "removed_comparable": pred.neighbors.iloc[0].sku_id,
                         "added_comparable": next((s for s in pred.replacement.sku_id if s not in set(pred.neighbors.sku_id)), "leave-one-out"),
                         "baseline_rounded_order": rounded_total(pred.baseline.sum()), "eligible_count": pred.eligible_count,
                         "latest_comparable_window_end": pred.neighbors.window_end.max().date().isoformat(),
                         "flags": "; ".join(pred.flags)})
    evidence = pd.DataFrame(evidence)
    def realized(quantities, shortage, leftover):
        return float((shortage * np.maximum(totals - quantities, 0) + leftover * np.maximum(quantities - totals, 0)).sum())
    policies = {}
    for s, l, name in ((config.shortage_cost, config.leftover_cost, "configured"), (3., 1., "3:1"), (1., 3., "1:3")):
        qs = np.array([recommend(p.scenarios, p.neighbors.weight, s, l)["recommended_order"] for p in preds])
        policies[name] = {"shortage_cost": s, "leftover_cost": l, "knn_optimized": realized(qs, s, l),
                          "knn_rounded_forecast": realized(evidence.rounded_forecast_order.to_numpy(), s, l),
                          "category_average_rounded_forecast": realized(evidence.baseline_rounded_order.to_numpy(), s, l)}
    stable = evidence.sort_values(["replacement_relative_change", "sku_id"]).iloc[0]
    fragile = evidence.sort_values(["replacement_relative_change", "sku_id"], ascending=[False, True]).iloc[0]
    metrics["order_policy_total_cost"] = policies
    metrics["buyer_examples"] = {"stable": stable.to_dict(), "fragile": fragile.to_dict(),
                                 "selection": "minimum/maximum relative order change on removing nearest comparable; descriptive, not used in tuning"}
    metrics["provenance"] = dataset.manifest["data_source"] + "; held-out historical launch backtest"
    artifact = {"config": config.to_dict(), "calibrator": cal.to_dict(), "baseline_calibrator": baseline_cal.to_dict(),
                "splits": split, "tuning_grid": tuning, "test_results": metrics,
                "rolling_policy": "Reference pool expands only when an eight-week window finishes by target launch cutoff. Earlier test labels may enter later test reference pools. Settings and calibration never refit on test labels.",
                "freeze_date": split["test_start"]}
    return artifact, evidence
