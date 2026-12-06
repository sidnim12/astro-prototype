"""Discrete weighted newsvendor optimizer; deterministic smallest-quantity optimum."""
import numpy as np


def validate(demands, weights, shortage, leftover):
    demands, weights = np.asarray(demands, float), np.asarray(weights, float)
    if demands.ndim != 1 or len(demands) == 0 or weights.shape != demands.shape:
        raise ValueError("Demand and weight vectors must be nonempty and aligned")
    if not np.isfinite(demands).all() or (demands < 0).any() or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Invalid demand scenarios or weights")
    if not np.isfinite([shortage, leftover]).all() or min(shortage, leftover) < 0:
        raise ValueError("Penalties must be finite and nonnegative")
    return demands, weights / weights.sum()


def expected_cost(quantity, demands, weights, shortage=1., leftover=1.):
    demands, weights = validate(demands, weights, shortage, leftover)
    return float(np.dot(weights, shortage * np.maximum(demands - quantity, 0) + leftover * np.maximum(quantity - demands, 0)))


def optimize_order(demands, weights, shortage=1., leftover=1.):
    demands, weights = validate(demands, weights, shortage, leftover)
    # Piecewise linear convex loss: an integer minimum lies at floor/ceil of a kink or 0.
    # This is equivalent to testing every integer Q, without allocating an enormous Q grid.
    candidates = np.unique(np.concatenate(([0.], np.floor(demands), np.ceil(demands)))).astype(np.int64)
    losses = shortage * np.maximum(demands[None, :] - candidates[:, None], 0) + leftover * np.maximum(candidates[:, None] - demands[None, :], 0)
    costs = losses @ weights
    minimum = costs.min()
    tolerance = 16 * np.finfo(float).eps * max(abs(minimum), np.finfo(float).tiny)
    index = np.flatnonzero(np.abs(costs - minimum) <= tolerance)[0]
    return int(candidates[index]), float(costs[index])


def rounded_total(total):
    return int(np.floor(float(total) + .5))


def recommend(curves, weights, shortage=1., leftover=1.):
    totals = np.asarray(curves, float).sum(axis=1)
    quantity, cost = optimize_order(totals, weights, shortage, leftover)
    forecast_total = float(np.average(totals, weights=weights))
    rounded = rounded_total(forecast_total)
    return {"forecast_total": forecast_total, "recommended_order": quantity,
            "shortage_cost": shortage, "leftover_cost": leftover,
            "scenario_expected_cost": cost, "rounded_forecast_order": rounded,
            "rounded_scenario_expected_cost": expected_cost(rounded, totals, weights, shortage, leftover),
            "order_3_to_1": optimize_order(totals, weights, 3, 1)[0],
            "order_1_to_3": optimize_order(totals, weights, 1, 3)[0]}
