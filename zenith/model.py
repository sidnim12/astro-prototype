from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from .features import distance_components


@dataclass
class Prediction:
    point: np.ndarray
    baseline: np.ndarray
    neighbors: pd.DataFrame
    scenarios: np.ndarray
    replacement: pd.DataFrame
    replacement_scenarios: np.ndarray
    flags: list
    eligible_count: int


def eligible_history(history, curves, cutoff):
    # Week 8 is [launch + 49d, launch + 56d). Labels are known only at the end.
    return history.loc[history.sku_id.isin(curves.index) & ((history.launch_date + pd.Timedelta(days=56)) <= pd.Timestamp(cutoff))].copy()


def normalized_weights(distances, epsilon=1e-9):
    distances = np.asarray(distances, float)
    exact = distances <= epsilon
    if exact.any():
        return exact.astype(float) / exact.sum()
    inverse = 1 / np.maximum(distances, epsilon)
    return inverse / inverse.sum()


def weighted_curve(curves, weights):
    return np.average(np.asarray(curves, float), axis=0, weights=weights)


def predict(target, history, curves, config):
    eligible = eligible_history(history, curves, target.launch_date)
    if eligible.empty:
        raise ValueError(f"{target.sku_id}: no completed eight-week launch before cutoff {target.launch_date.date()}")
    same = eligible[eligible.category.eq(target.category)]
    baseline_pool = same if len(same) else eligible
    baseline = curves.loc[baseline_pool.sku_id].mean(axis=0).to_numpy()
    flags = []
    if len(same) < 3:
        pool = eligible
        flags.append("wider fallback: fewer than three completed launches in category")
    else:
        pool = same
    if len(pool) < config.k:
        flags.append(f"fewer than k comparables: {len(pool)} available of {config.k}")
    if pd.isna(target.category) or not len(same):
        flags.append("category baseline uses global history")
    if target[list(config.weights.keys() - {"launch_month"})].isna().any():
        flags.append("missing pre-launch attributes")
    # Fit numeric scaling to all chronologically eligible history, never to target or future rows.
    components, scales = distance_components(target, eligible, config.weights)
    ranked = pool[["sku_id", "launch_date"]].copy()
    ranked["distance"] = components.loc[pool.index].sum(axis=1)
    ranked = ranked.sort_values(["distance", "sku_id"], kind="stable")
    def materialize(selected):
        result = selected.copy()
        result["weight"] = normalized_weights(result.distance, config.distance_epsilon)
        result["matching_evidence"] = [json.dumps({"method": "weighted distance contributions (not causal)",
            "contributions": {c: round(float(components.loc[idx, c]), 8) for c in components},
            "numeric_scales": scales,
            "exact_attribute_matches": [c for c in components if components.loc[idx, c] == 0 and config.weights[c] > 0]}, sort_keys=True) for idx in result.index]
        result["window_end"] = result.launch_date + pd.Timedelta(days=56)
        return result.reset_index(drop=True)
    selected = ranked.head(config.k)
    neighbors = materialize(selected)
    scenarios = curves.loc[neighbors.sku_id].to_numpy()
    if len(ranked) > len(selected):
        # Remove the highest weight / nearest comparable, insert the next ranked candidate.
        replacement = materialize(ranked.iloc[1:len(selected) + 1])
    elif len(selected) > 1:
        replacement = materialize(ranked.iloc[1:len(selected)])
        flags.append("replacement uses leave-one-out; no spare comparable")
    else:
        replacement = neighbors.copy()
        flags.append("replacement unavailable: only one comparable")
    return Prediction(weighted_curve(scenarios, neighbors.weight), baseline, neighbors, scenarios,
                      replacement, curves.loc[replacement.sku_id].to_numpy(), flags, len(eligible))
