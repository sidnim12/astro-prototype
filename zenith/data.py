"""Strict canonical contract plus an explicit column/store aggregation adapter."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CATEGORICAL, NUMERIC


@dataclass
class Dataset:
    history: pd.DataFrame
    sales: pd.DataFrame
    new: pd.DataFrame
    curves: pd.DataFrame
    audit: dict
    manifest: dict


def attributes(frame, label):
    required = {"sku_id", "launch_date", *CATEGORICAL, *NUMERIC}
    if frame.columns.duplicated().any():
        raise ValueError(f"{label}: duplicate column names after adaptation")
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing columns {sorted(missing)}; chronology requires launch_date")
    frame = frame.copy()
    if frame.sku_id.isna().any() or frame.sku_id.astype(str).str.strip().eq("").any() or frame.sku_id.duplicated().any():
        raise ValueError(f"{label}: SKU IDs must be nonempty and unique")
    frame["sku_id"] = frame.sku_id.astype(str)
    frame["launch_date"] = pd.to_datetime(frame.launch_date, errors="raise")
    if frame.launch_date.isna().any() or (frame.launch_date.dt.dayofweek != 0).any() or (frame.launch_date != frame.launch_date.dt.normalize()).any():
        raise ValueError(f"{label}: launch_date must be a date at Monday midnight, canonical first sales week")
    for col in NUMERIC:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
        observed = frame[col].dropna()
        if not np.isfinite(observed).all() or (observed < 0).any():
            raise ValueError(f"{label}: invalid nonnegative pre-launch numeric feature {col}")
    for col in CATEGORICAL:
        frame[col] = frame[col].replace(r"^\s*$", np.nan, regex=True)
    return frame.sort_values("sku_id").reset_index(drop=True)


def weekly_sales(frame, attrs, store_aggregation=None):
    if frame.columns.duplicated().any():
        raise ValueError("Sales: duplicate column names after adaptation")
    required = {"sku_id", "week_start", "units"}
    if required - set(frame.columns):
        raise ValueError(f"Sales: missing columns {sorted(required - set(frame.columns))}")
    frame = frame.copy()
    if frame.sku_id.isna().any():
        raise ValueError("Sales: null SKU ID")
    frame["sku_id"] = frame.sku_id.astype(str)
    frame["week_start"] = pd.to_datetime(frame.week_start, errors="raise")
    if frame.week_start.isna().any() or (frame.week_start.dt.dayofweek != 0).any() or (frame.week_start != frame.week_start.dt.normalize()).any():
        raise ValueError("Sales: week_start must be Monday midnight")
    frame["units"] = pd.to_numeric(frame.units, errors="raise")
    # A NaN observation remains missing, never silently replaced by zero.
    observed = frame.units.dropna()
    if not np.isfinite(observed).all() or (observed < 0).any():
        raise ValueError("Sales: units must be finite and nonnegative, or null for missing observation")
    if "available_days" in frame:
        frame["available_days"] = pd.to_numeric(frame.available_days, errors="raise")
        known = frame.available_days.dropna()
        if not np.isfinite(known).all() or not known.between(0, 7).all():
            raise ValueError("Sales: available_days must lie in [0, 7]")
    if "store_id" in frame:
        if store_aggregation != "sum_units_min_availability":
            raise ValueError("Store rows require explicit sum_units_min_availability adapter policy")
        if frame.store_id.isna().any() or frame.duplicated(["sku_id", "store_id", "week_start"]).any():
            raise ValueError("Sales: null store ID or duplicate SKU-store-week")
        aggregation = {"units": lambda s: s.sum() if s.notna().all() else np.nan}
        if "available_days" in frame:
            aggregation["available_days"] = lambda s: s.min() if s.notna().all() else np.nan
        frame = frame.groupby(["sku_id", "week_start"], as_index=False).agg(aggregation)
    if frame.duplicated(["sku_id", "week_start"]).any():
        raise ValueError("Sales: duplicate SKU-week record")
    unknown = sorted(set(frame.sku_id) - set(attrs.sku_id))
    if unknown:
        raise ValueError(f"Sales: unknown SKU IDs {unknown[:10]}")
    frame = frame.merge(attrs[["sku_id", "launch_date"]], on="sku_id", validate="many_to_one")
    delta = (frame.week_start - frame.launch_date).dt.days
    if (delta < 0).any() or (delta % 7 != 0).any():
        raise ValueError("Sales: records must align to launch week and cannot precede launch")
    frame["launch_week"] = delta // 7 + 1
    return frame.sort_values(["sku_id", "launch_week"]).reset_index(drop=True)


def first_eight(sales, attrs):
    first = sales[sales.launch_week.between(1, 8)]
    curves = first.pivot(index="sku_id", columns="launch_week", values="units").reindex(index=attrs.sku_id, columns=range(1, 9))
    complete = curves.notna().all(axis=1)
    excluded = [{"sku_id": sku, "reason": "missing first-eight-week observation", "missing_weeks": [int(w) for w in curves.columns[curves.loc[sku].isna()]]} for sku in curves.index[~complete]]
    censored = sorted(first.loc[first.available_days.lt(7), "sku_id"].unique().tolist()) if "available_days" in first else []
    audit = {"input_sku_count": len(attrs), "complete_sku_count": int(complete.sum()), "excluded_skus": excluded,
             "stockout_censored_skus": censored, "stockout_policy": "Retain and score observed sales; intervals and costs do not measure unconstrained lost demand",
             "missing_availability_rows": int(first.available_days.isna().sum()) if "available_days" in first else None,
             "post_week8_rows_ignored": int((sales.launch_week > 8).sum()), "zero_sales_observations": int(first.units.eq(0).sum())}
    return curves.loc[complete].astype(float), audit


def load_dataset(directory, adapter_path=None):
    directory = Path(directory)
    adapter = json.loads(Path(adapter_path).read_text(encoding="utf-8")) if adapter_path else {}
    def read(name):
        filename = adapter.get("files", {}).get(name, f"{name}.csv")
        # Read identifiers as text even when their source column has an alias (e.g. product_code).
        return pd.read_csv(directory / filename, dtype=str).rename(columns=adapter.get("columns", {}).get(name, {}))
    history = attributes(read("historical_skus"), "Historical attributes")
    new = attributes(read("new_skus"), "New attributes")
    if set(history.sku_id) & set(new.sku_id):
        raise ValueError("Historical and new SKU IDs overlap")
    sales = weekly_sales(read("historical_sales"), history, adapter.get("store_aggregation"))
    curves, audit = first_eight(sales, history)
    audit["historical_sales_rows"] = len(sales)
    audit["new_sku_count"] = len(new)
    audit["adapter"] = adapter
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"data_source": "USER-SUPPLIED; official status unverified"}
    return Dataset(history, sales, new, curves, audit, manifest)
