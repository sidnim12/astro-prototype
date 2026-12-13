import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .calibration import Calibrator
from .config import ModelConfig
from .model import predict
from .ordering import recommend


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")


def history_fingerprint(dataset):
    digest = hashlib.sha256()
    digest.update(dataset.history.to_csv(index=False).encode())
    digest.update(dataset.curves.sort_index().to_csv().encode())
    return digest.hexdigest()


def calibrator_from_dict(value):
    return Calibrator(**{k: value[k] for k in ("radii", "nominal_coverage", "sample_count", "fallback")})


def predict_batch(dataset, artifact, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if artifact["history_sha256"] != history_fingerprint(dataset):
        raise ValueError("History differs from backtest artifact; run backtest on this dataset before prediction")
    if (dataset.new.launch_date < pd.Timestamp(artifact["freeze_date"])).any():
        raise ValueError("New launch precedes model/calibration freeze date")
    config = ModelConfig(**artifact["config"]).validate()
    cal = calibrator_from_dict(artifact["calibrator"])
    censored = set(dataset.audit["stockout_censored_skus"])
    forecasts, orders, comparables, scenarios, replacements, review = [], [], [], [], [], []
    for _, row in dataset.new.iterrows():
        pred = predict(row, dataset.history, dataset.curves, config)
        lo, hi = cal.bounds(pred.point)
        for week in range(8):
            forecasts.append(dict(sku_id=row.sku_id, launch_week=week + 1, point_forecast=pred.point[week], lower=lo[week], upper=hi[week]))
        order = recommend(pred.scenarios, pred.neighbors.weight, config.shortage_cost, config.leftover_cost)
        replacement = recommend(pred.replacement_scenarios, pred.replacement.weight, config.shortage_cost, config.leftover_cost)
        delta = replacement["recommended_order"] - order["recommended_order"]
        orders.append({"sku_id": row.sku_id, **order, "replacement_order": replacement["recommended_order"], "replacement_change": delta,
                       "penalty_units": "illustrative penalty points per unit", "flags": "; ".join(pred.flags)})
        for j, neighbor in pred.neighbors.iterrows():
            comparables.append({"target_sku_id": row.sku_id, "historical_sku_id": neighbor.sku_id, "distance": neighbor.distance,
                                "weight": neighbor.weight, "window_end": neighbor.window_end.date().isoformat(),
                                "prediction_cutoff": row.launch_date.date().isoformat(), "stockout_censored": neighbor.sku_id in censored,
                                "matching_evidence": neighbor.matching_evidence})
        for collection, neighbors, curves in ((scenarios, pred.neighbors, pred.scenarios), (replacements, pred.replacement, pred.replacement_scenarios)):
            for j, neighbor in neighbors.iterrows():
                collection.append({"sku_id": row.sku_id, "historical_sku_id": neighbor.sku_id, "weight": neighbor.weight,
                                   "distance": neighbor.distance, **{f"week_{w+1}": curves[j, w] for w in range(8)}, "total_demand": curves[j].sum()})
        relative = abs(delta) / max(order["recommended_order"], 1)
        width_ratio = float(np.sum(hi - lo) / max(order["forecast_total"], 1))  # diagnostic only, never a total interval
        distance = float(np.average(pred.neighbors.distance, weights=pred.neighbors.weight))
        reasons = list(pred.flags)
        if distance > .25:
            reasons.append(f"distant comparables: weighted distance {distance:.3f}")
        if width_ratio > 1:
            reasons.append(f"wide weekly bands: mean width / mean forecast {width_ratio:.2f}")
        if relative >= .1:
            reasons.append(f"replacement changes order {order['recommended_order']} -> {replacement['recommended_order']} ({relative:.0%})")
        if cal.fallback:
            reasons.append(cal.fallback)
        review.append({"sku_id": row.sku_id, "category": row.category, "review_score": 2 * bool(pred.flags) + distance + width_ratio + 3 * relative,
                       "reasons": "; ".join(reasons) or "routine review: highest remaining uncertainty score",
                       "original_order": order["recommended_order"], "revised_order": replacement["recommended_order"],
                       "order_change": delta, "weighted_distance": distance, "weekly_width_ratio": width_ratio,
                       "removed_comparable": pred.neighbors.iloc[0].sku_id,
                       "added_comparable": next((s for s in pred.replacement.sku_id if s not in set(pred.neighbors.sku_id)), "leave-one-out")})
    frames = {"forecasts": pd.DataFrame(forecasts), "orders": pd.DataFrame(orders), "comparables": pd.DataFrame(comparables),
              "scenarios": pd.DataFrame(scenarios), "replacement_scenarios": pd.DataFrame(replacements)}
    review = pd.DataFrame(review).sort_values(["review_score", "sku_id"], ascending=[False, True]).reset_index(drop=True)
    review.insert(0, "rank", np.arange(1, len(review) + 1))
    frames["review_queue"] = review.head(10)
    frames["review_all"] = review
    acceptance = validate_outputs(frames, dataset.new.sku_id.tolist())
    for name, frame in frames.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    dataset.new.to_csv(output / "new_skus.csv", index=False)
    metrics = {"data_source": dataset.manifest, "data_audit": dataset.audit, "settings": artifact["config"],
               "splits": artifact["splits"], "calibration": artifact["calibrator"], "tuning_grid": artifact["tuning_grid"],
               "rolling_policy": artifact["rolling_policy"], "internal_backtest": artifact["test_results"],
               "acceptance": acceptance, "official_evaluation": {"status": "not run", "reason": "No organizer evaluator or submission contract supplied"},
               "history_sha256": artifact["history_sha256"], "forecast_sha256": hashlib.sha256((output / "forecasts.csv").read_bytes()).hexdigest()}
    write_json(output / "metrics.json", metrics)
    return metrics


def validate_outputs(frames, sku_ids):
    f, o, c, r = (frames[n] for n in ("forecasts", "orders", "comparables", "review_queue"))
    ids = set(sku_ids)
    if len(ids) != len(sku_ids) or len(ids) < 10:
        raise ValueError("Acceptance requires at least ten unique supplied new SKUs")
    if set(f.sku_id) != ids or len(f) != len(ids) * 8 or f.duplicated(["sku_id", "launch_week"]).any():
        raise ValueError("Forecast coverage/count mismatch")
    if not f.groupby("sku_id").launch_week.apply(lambda s: set(s) == set(range(1, 9))).all():
        raise ValueError("Forecast launch weeks must be exactly 1–8")
    values = f[["point_forecast", "lower", "upper"]].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (f.lower > f.point_forecast).any() or (f.point_forecast > f.upper).any():
        raise ValueError("Forecast bounds must be finite, nonnegative, and ordered")
    if set(o.sku_id) != ids or len(o) != len(ids) or o.sku_id.duplicated().any():
        raise ValueError("Order coverage/count mismatch")
    numeric = o.select_dtypes(include="number")
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Orders must be finite")
    for col in ("recommended_order", "rounded_forecast_order", "order_3_to_1", "order_1_to_3", "replacement_order"):
        if (o[col] < 0).any() or (o[col] % 1 != 0).any():
            raise ValueError("Purchase quantities must be nonnegative integers")
    if set(c.target_sku_id) != ids or c.duplicated(["target_sku_id", "historical_sku_id"]).any() or not np.isfinite(c[["weight", "distance"]]).all().all() or (c[["weight", "distance"]] < 0).any().any() or not np.allclose(c.groupby("target_sku_id").weight.sum(), 1):
        raise ValueError("Comparable weights or coverage invalid")
    if (pd.to_datetime(c.window_end) > pd.to_datetime(c.prediction_cutoff)).any():
        raise ValueError("Comparable chronology violation")
    if len(r) != 10 or r.sku_id.nunique() != 10 or not set(r.sku_id) <= ids:
        raise ValueError("Review queue must contain ten unique batch SKUs")
    for name in ("scenarios", "replacement_scenarios"):
        s = frames[name]
        vals = s[["weight", "total_demand", *[f"week_{w}" for w in range(1, 9)]]].to_numpy()
        if set(s.sku_id) != ids or not np.isfinite(vals).all() or (vals < 0).any() or not np.allclose(s.groupby("sku_id").weight.sum(), 1):
            raise ValueError(f"{name}: invalid scenario values, weights, or coverage")
        if not np.allclose(s[[f"week_{w}" for w in range(1, 9)]].sum(axis=1), s.total_demand):
            raise ValueError(f"{name}: scenario total does not preserve the eight-week curve")
    return {"passed": True, "sku_count": len(ids), "unique_forecast_rows": len(f), "unique_orders": len(o), "unique_reviewed_skus": len(r),
            "150_sku_acceptance": len(ids) == 150 and len(f) == 1200 and len(o) == 150 and len(r) == 10}


def evaluate_saved_actuals(dataset, output, actuals_path):
    """Only this evaluation path reads new-SKU labels, after output verification."""
    from .data import weekly_sales, first_eight
    from .evaluation import forecast_metrics
    output = Path(output)
    paths = {n: output / f"{n}.csv" for n in ("forecasts", "orders", "comparables", "review_queue", "scenarios", "replacement_scenarios")}
    frames = {n: pd.read_csv(p, dtype={"sku_id": str, "target_sku_id": str, "historical_sku_id": str}) for n, p in paths.items()}
    validate_outputs(frames, dataset.new.sku_id.tolist())
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    if hashlib.sha256(paths["forecasts"].read_bytes()).hexdigest() != metrics["forecast_sha256"]:
        raise ValueError("Forecast file changed after saving metrics")
    # Labels are deliberately opened only after persisted forecast checks above.
    raw = pd.read_csv(actuals_path, dtype={"sku_id": str})
    if "units" not in raw.columns and "actual_units" in raw.columns:
        raw = raw.rename(columns={"actual_units": "units"})
    sales = weekly_sales(raw, dataset.new)
    actual, audit = first_eight(sales, dataset.new)
    if len(actual) != len(dataset.new):
        raise ValueError(f"Evaluation actuals incomplete: {audit['excluded_skus']}")
    ids = dataset.new.sku_id.tolist()
    def pivot(col):
        return frames["forecasts"].pivot(index="sku_id", columns="launch_week", values=col).loc[ids].to_numpy()
    result = forecast_metrics(actual.loc[ids].to_numpy(), pivot("point_forecast"), pivot("lower"), pivot("upper"))
    o = frames["orders"].set_index("sku_id").loc[ids]
    demand = actual.loc[ids].sum(axis=1).to_numpy()
    def loss(q, s, l):
        return float((s * np.maximum(demand - q, 0) + l * np.maximum(q - demand, 0)).sum())
    result["order_policy_total_cost"] = {"configured": {"knn_optimized": loss(o.recommended_order.to_numpy(), o.shortage_cost.to_numpy(), o.leftover_cost.to_numpy()),
                                                        "knn_rounded_forecast": loss(o.rounded_forecast_order.to_numpy(), o.shortage_cost.to_numpy(), o.leftover_cost.to_numpy())},
                                        "3:1": {"knn_optimized": loss(o.order_3_to_1.to_numpy(), 3, 1), "knn_rounded_forecast": loss(o.rounded_forecast_order.to_numpy(), 3, 1)},
                                        "1:3": {"knn_optimized": loss(o.order_1_to_3.to_numpy(), 1, 3), "knn_rounded_forecast": loss(o.rounded_forecast_order.to_numpy(), 1, 3)}}
    result["provenance"] = dataset.manifest["data_source"] + "; separately saved new-SKU actuals, opened after forecasts written"
    result["actuals_sha256"] = hashlib.sha256(Path(actuals_path).read_bytes()).hexdigest()
    metrics["new_batch_evaluation"] = result
    write_json(output / "metrics.json", metrics)
    return result
