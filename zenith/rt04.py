"""Stage 1 (data prep): convert the RT-04 files into the canonical contract.

Renames columns, marks stock-out weeks as censored (available_days=6) and
estimates the lost demand in those weeks, so the model learns demand, not
stock-capped sales. Never reads the hidden new-SKU actuals.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

RENAME = {"sub_category": "subcategory", "mrp_inr": "price", "marketing_flag": "planned_marketing"}
KEEP = ["sku_id", "launch_date", "category", "subcategory", "material", "colour",
        "price_band", "brand_tier", "price", "planned_marketing"]


def _attributes(path):
    frame = pd.read_csv(path, dtype={"sku_id": str}).rename(columns=RENAME)
    return frame[KEEP]


def category_shapes(sales, attrs):
    """Average weeks 1-8 share per category, from SKUs with no stock-out in weeks 1-8."""
    first = sales[sales.week_since_launch.between(1, 8)]
    clean_ids = first.groupby("sku_id").closing_stock.min().gt(0)
    clean = first[first.sku_id.isin(clean_ids[clean_ids].index)]
    curves = clean.pivot(index="sku_id", columns="week_since_launch", values="units_sold").reindex(columns=range(1, 9))
    curves = curves.dropna()
    shares = curves.div(curves.sum(axis=1).replace(0, np.nan), axis=0).dropna()
    shares = shares.join(attrs.set_index("sku_id").category)
    overall = shares.drop(columns="category").mean().to_numpy()
    by_cat = {cat: grp.drop(columns="category").mean().to_numpy() for cat, grp in shares.groupby("category")}
    return by_cat, overall


def uncensor(sales, attrs):
    """Estimate demand in stock-out weeks 1-8 from the SKU's own pre-stock-out weeks.

    level = sum(units before first stock-out) / sum(category shape over those weeks)
    demand_w = max(observed_w, level * shape_w) for censored weeks.
    A stock-out in week 1 leaves no clean week: the observed value is kept (flagged).
    """
    by_cat, overall = category_shapes(sales, attrs)
    cats = attrs.set_index("sku_id").category
    sales = sales.copy()
    sales["units"] = sales.units_sold.astype(float)
    sales["available_days"] = np.where(sales.closing_stock.eq(0), 6, 7)
    first = sales.week_since_launch.between(1, 8)
    report = {"censored_skus": 0, "week1_stockouts_kept": 0, "units_added": 0.0}
    for sku, grp in sales[first & sales.closing_stock.eq(0)].groupby("sku_id"):
        rows = sales[first & sales.sku_id.eq(sku)].sort_values("week_since_launch")
        stock_week = int(grp.week_since_launch.min())
        report["censored_skus"] += 1
        if stock_week == 1:
            report["week1_stockouts_kept"] += 1
            continue
        shape = by_cat.get(cats.get(sku), overall)
        clean = rows[rows.week_since_launch < stock_week]
        level = clean.units.sum() / max(shape[clean.week_since_launch.to_numpy() - 1].sum(), 1e-9)
        censored = rows[rows.week_since_launch >= stock_week]
        estimate = level * shape[censored.week_since_launch.to_numpy() - 1]
        new = np.maximum(censored.units.to_numpy(), estimate)
        report["units_added"] += float((new - censored.units.to_numpy()).sum())
        sales.loc[censored.index, "units"] = np.round(new, 1)
    return sales, report


def convert(source, target):
    source, target = Path(source), Path(target)
    (target).mkdir(parents=True, exist_ok=True)
    history = _attributes(source / "products_history.csv")
    new = _attributes(source / "products_new.csv")
    raw = pd.read_csv(source / "sales_weekly_history.csv", dtype={"sku_id": str})
    sales, report = uncensor(raw, history)
    history.to_csv(target / "historical_skus.csv", index=False)
    new.to_csv(target / "new_skus.csv", index=False)
    sales.rename(columns={"units_sold": "units_observed"})[
        ["sku_id", "week_start", "units", "units_observed", "available_days"]].to_csv(target / "historical_sales.csv", index=False)
    clusters = pd.read_csv(source / "sales_by_cluster_history.csv", dtype={"sku_id": str})
    clusters.rename(columns={"units_sold_wk1_8": "units"}).to_csv(target / "cluster_sales.csv", index=False)
    for name in ("festival_calendar.csv", "store_clusters.csv"):
        shutil.copy(source / name, target / name)
    manifest = {"data_source": "SYNTHETIC RT-04 Indian-shaped data (team make_data.py); not organiser data",
                "converter": "zenith.rt04", "uncensoring": report}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
