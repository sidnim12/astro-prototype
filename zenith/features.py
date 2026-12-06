import numpy as np
import pandas as pd

from .config import CATEGORICAL, NUMERIC


def month_distance(a, b):
    delta = np.abs(np.asarray(a) - np.asarray(b))
    return np.minimum(delta, 12 - delta) / 6.0


def distance_components(target, eligible, weights):
    """Weighted contributions sum to distance. Numeric scales fit eligible history only."""
    raw, scales = {}, {}
    for col in CATEGORICAL:
        # Unknown vs unknown is not evidence of a match.
        raw[col] = np.where(eligible[col].notna() & pd.notna(target[col]) & eligible[col].eq(target[col]), 0.0, 1.0)
    for col in NUMERIC:
        values = eligible[col].dropna()
        scale = float(values.quantile(.75) - values.quantile(.25)) if len(values) else 1.0
        if not np.isfinite(scale) or scale <= 0:
            scale = max(float(values.max() - values.min()), 1.0) if len(values) else 1.0
        scales[col] = scale
        raw[col] = np.clip(np.abs(eligible[col].to_numpy(float) - target[col]) / scale, 0, 1)
        raw[col] = np.nan_to_num(raw[col], nan=1.0)
    raw["launch_month"] = month_distance(eligible.launch_date.dt.month.to_numpy(), target.launch_date.month)
    total = sum(weights.values())
    contributions = pd.DataFrame({name: values * weights[name] / total for name, values in raw.items()}, index=eligible.index)
    return contributions, scales
