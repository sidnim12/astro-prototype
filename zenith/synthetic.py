"""Deterministic demonstration data. Held-out labels are never loaded by inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(destination, seed=404):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    categories = ["Basics", "Fashion", "Outdoor", "Gifts"]
    attributes, sales, actuals = [], [], []
    for i in range(1350):
        historical = i < 1200
        year = 2022 + i // 400 if historical else 2025
        # 44 weekly launch dates per historical year; all eight weeks finish in that year.
        starts = pd.date_range(f"{year}-01-01", periods=44 if historical else 13, freq="W-MON")
        launch = starts[int(rng.integers(len(starts)))]
        category = categories[int(rng.integers(4))]
        # Sparse / unseen groups deliberately exercise wider fallback and review.
        if i % 137 == 0 or (not historical and i % 19 == 0):
            category = "Experimental" if historical else "New concept"
        sub = int(rng.integers(3))
        tier = rng.choice(["Value", "Core", "Premium"])
        price = float(round(rng.uniform(12, 90), 2))
        marketing = float(rng.choice([0, 500, 1500, 4000]))
        sku = f"H{i + 1:04d}" if historical else f"N{i - 1199:03d}"
        row = dict(sku_id=sku, launch_date=launch.date().isoformat(), category=category,
                   subcategory=f"{category}-{sub + 1}", material=rng.choice(["Cotton", "Wool", "Synthetic"]),
                   colour=rng.choice(["Black", "Blue", "Red", "Natural"]),
                   price_band="Entry" if price < 35 else "Mid" if price < 65 else "High",
                   brand_tier=tier, price=price, planned_marketing=marketing)
        # Unknown pre-launch attributes are genuine missing values, not a predictive class.
        if i % 79 == 0:
            row["material"] = None
        attributes.append(row)
        category_scale = {"Basics": 34, "Fashion": 55, "Outdoor": 42, "Gifts": 28}.get(category, 65)
        seasonal = 1 + 0.45 * np.cos(2 * np.pi * (launch.month - (11 if category == "Gifts" else 6)) / 12)
        latent = rng.lognormal(0, 0.15 if category == "Basics" else 0.5)
        level = category_scale * (0.75 + 0.28 * sub) * seasonal * latent * (1 + marketing / 8000)
        level *= {"Value": 0.8, "Core": 1.0, "Premium": 1.15}[tier]
        level *= (55 / price) ** 0.22
        curves = {
            "Basics": np.array([1, 1.02, 1, 1.05, 1.03, 1, 1, 1]),
            "Fashion": np.array([1.8, 1.5, 1.2, 1, 0.85, 0.7, 0.6, 0.5]),
            "Outdoor": np.array([0.5, 0.7, 0.9, 1.1, 1.2, 1.3, 1.4, 1.4]),
            "Gifts": np.array([0.7, 0.8, 1, 1.4, 1.8, 1.3, 0.8, 0.5]),
        }
        curve = curves.get(category, np.array([0.2, 0.4, 0.8, 1.5, 2, 2, 1.1, 0.4]))
        weeks = pd.date_range(launch, "2024-12-30", freq="7D") if historical else pd.date_range(launch, periods=8, freq="7D")
        for w, date in enumerate(weeks):
            mean = level * (curve[w] if w < 8 else 0.6 + 0.2 * np.cos(w / 8))
            units = int(rng.poisson(max(mean, 0)))
            available = 4 if historical and i % 41 == 0 and w == 2 else 7
            if available < 7:
                units = int(round(units * available / 7))
            record = dict(sku_id=sku, week_start=date.date().isoformat(), units=units, available_days=available)
            (sales if historical else actuals).append(record)
    attrs = pd.DataFrame(attributes)
    attrs.iloc[:1200].to_csv(destination / "historical_skus.csv", index=False)
    attrs.iloc[1200:].to_csv(destination / "new_skus.csv", index=False)
    pd.DataFrame(sales).to_csv(destination / "historical_sales.csv", index=False)
    # Isolated directory; this path is only passed to the evaluation command.
    (destination / "evaluation_only").mkdir(exist_ok=True)
    pd.DataFrame(actuals).to_csv(destination / "evaluation_only" / "new_actuals.csv", index=False)
    pd.DataFrame({"cluster_id": ["Urban", "Suburban", "Rural"], "description": ["Context only; national SKU totals"] * 3}).to_csv(destination / "store_clusters.csv", index=False)
    holidays = [(f"{y}-12-25", "Christmas") for y in range(2022, 2026)]
    pd.DataFrame(holidays, columns=["date", "name"]).to_csv(destination / "holiday_calendar.csv", index=False)
    manifest = {
        "data_source": "SYNTHETIC DEMO — not official Zenith data", "seed": seed,
        "historical_skus": 1200, "new_skus": 150, "units": "units sold per SKU nationally per week",
        "week_convention": "Monday start, [week_start, week_start + 7 days); launch_date is first sales Monday",
        "calendar_coverage": "2022-01-03 through 2024-12-30 historical week starts",
        "labels": "Observed sales; occasional stockout censoring; no lost-demand correction",
        "context_files": "Store clusters and holiday calendar are illustrative metadata, not model inputs",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
