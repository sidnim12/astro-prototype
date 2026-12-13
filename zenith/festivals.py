"""Stage 4: learn a weekly sales multiplier per festival from the holiday calendar.

Model on first-eight-week sales: log1p(units[sku, w]) = sku level + launch-week shape + festival effect.
Fitted by alternating means (shrunk toward 0). Past curves are divided by the festival
multipliers of their own calendar weeks; the target's curve is multiplied by the
multipliers of its weeks. So a Diwali launch borrows shape from a non-Diwali launch correctly.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def load_calendar(directory):
    path = Path(directory) / "festival_calendar.csv"
    if not path.exists():
        return None
    cal = pd.read_csv(path)
    cal["week_start"] = pd.to_datetime(cal.week_start)
    return dict(zip(cal.week_start, cal.festivals.astype(str)))


def window_weeks(launch_date):
    return [pd.Timestamp(launch_date) + pd.Timedelta(days=7 * w) for w in range(8)]


def fit_lifts(history, curves, calendar, cutoff, iterations=20, shrink=20.0):
    """Festival -> multiplier, using only launches whose eight weeks finished by cutoff."""
    if not calendar:
        return {}
    done = history[history.sku_id.isin(curves.index) & (history.launch_date + pd.Timedelta(days=56) <= pd.Timestamp(cutoff))]
    if done.empty:
        return {}
    y = np.log1p(curves.loc[done.sku_id].to_numpy(float))            # (n, 8)
    names = np.array([[calendar.get(d, "") for d in window_weeks(ld)] for ld in done.launch_date])
    festivals = sorted({n for n in names.ravel() if n})
    sku, week, fest = np.zeros(len(y)), np.zeros(8), {f: 0.0 for f in festivals}
    for _ in range(iterations):
        f_mat = np.vectorize(lambda n: fest.get(n, 0.0))(names) if festivals else np.zeros_like(y)
        sku = (y - week - f_mat).mean(axis=1)
        week = (y - sku[:, None] - f_mat).mean(axis=0)
        resid = y - sku[:, None] - week[None, :]
        for f in festivals:
            mask = names == f
            fest[f] = float(resid[mask].sum() / (mask.sum() + shrink))
    return {f: float(np.exp(v)) for f, v in fest.items()}


def lift_vector(launch_date, lifts, calendar):
    if not lifts or not calendar:
        return np.ones(8)
    return np.array([lifts.get(calendar.get(d, ""), 1.0) for d in window_weeks(launch_date)])


class Context:
    """Festival-adjusted curves for the analogue engine."""

    def __init__(self, history, curves, calendar, lifts):
        self.calendar, self.lifts = calendar, lifts
        dates = history.set_index("sku_id").launch_date.reindex(curves.index)
        matrix = np.vstack([lift_vector(d, lifts, calendar) for d in dates]) if len(curves) else np.ones((0, 8))
        self.adj = curves / matrix

    def target_lift(self, target):
        return lift_vector(target.launch_date, self.lifts, self.calendar)
