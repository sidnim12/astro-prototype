"""Best-possible accuracy on the 150 new SKUs, from the generator's own hidden rules.

Never reads the hidden actuals. For each new SKU it simulates weekly demand many times
with data/make_data.py's true world (same seed, so the same hidden effects), then reports:
  - the oracle: a model that knows the true rules but not the random noise (per-week median)
  - our forecasts, scored against the same simulated demand (expected WAPE, far less noisy
    than one draw of 150 SKUs)

    .venv/Scripts/python.exe ceiling.py [--sims 2000] [--forecasts outputs/rt04_plus/forecasts_plus.csv]
"""
import argparse
import math
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--sims", type=int, default=2000)
ap.add_argument("--forecasts", default="outputs/rt04_plus/forecasts_plus.csv")
ap.add_argument("--gen", default="../data/make_data.py")
args = ap.parse_args()

# Load the generator's definitions (hidden effects, festival lifts) without running it.
src = Path(args.gen).read_text(encoding="utf-8")
start, stop = src.index("rng = np.random.default_rng"), src.index("def make_products")
world = {"np": np, "math": math, "date": date, "timedelta": timedelta, "ARGS": SimpleNamespace(seed=2026)}
exec(src[start:stop], world)

new = pd.read_csv(Path(args.gen).parent / "products_new.csv", parse_dates=["launch_date"])
rng = np.random.default_rng(7)
S = args.sims
sims = {}
for r in new.to_dict("records"):
    r["launch_date"] = r["launch_date"].date()
    mu0 = world["true_loglevel"](r)
    L = np.exp(mu0 + rng.normal(0, world["noise_sd"](r), S))
    arch = rng.choice(3, p=world["arch_probs"](r), size=S)
    shape = np.stack([rng.dirichlet(world["ARCH"][a] * 80) for a in arch])
    lift = np.array([world["LIFT"][r["launch_date"] + timedelta(weeks=w)] for w in range(8)])
    mu = L[:, None] * shape * lift
    sims[r["sku_id"]] = rng.poisson(rng.gamma(20, mu / 20))          # S x 8 simulated demand

ids = list(sims)
D = np.stack([sims[s] for s in ids])                                   # sku x sim x week
denom = D.sum(axis=(0, 2)).mean()


def expected_wape(point):                                              # point: sku x week
    return float(np.abs(D - point[:, None, :]).sum(axis=(0, 2)).mean() / denom)


def expected_total_wape(point):
    t = D.sum(axis=2)
    return float(np.abs(t - point.sum(axis=1)[:, None]).sum(axis=0).mean() / t.sum(axis=0).mean())


oracle = np.median(D, axis=1)
oracle_total = np.median(D.sum(axis=2), axis=1)
rows = {"oracle (knows the rules, not the noise)": (expected_wape(oracle),
        float(np.abs(D.sum(axis=2) - oracle_total[:, None]).sum(axis=0).mean() / D.sum(axis=2).sum(axis=0).mean()))}
fc = pd.read_csv(args.forecasts)
for col in ("point_forecast", "knn_point", "category_average"):
    p = fc.pivot(index="sku_id", columns="launch_week", values=col).loc[ids].to_numpy()
    rows[col] = (expected_wape(p), expected_total_wape(p))
out = pd.DataFrame(rows, index=["weekly WAPE", "8wk total WAPE"]).T.round(3)
print(out.to_string())

# Where is the remaining gap: the 8-week level or the weekly shape?
ours = fc.pivot(index="sku_id", columns="launch_week", values="point_forecast").loc[ids].to_numpy()
our_shape = ours / ours.sum(axis=1, keepdims=True)
orc_shape = oracle / oracle.sum(axis=1, keepdims=True)
print("\nour total x oracle shape :", round(expected_wape(ours.sum(axis=1, keepdims=True) * orc_shape), 3))
print("oracle total x our shape :", round(expected_wape(oracle.sum(axis=1, keepdims=True) * our_shape), 3))
