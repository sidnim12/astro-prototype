"""Stage 1 for the official ZENITH '26 RT-04 pack (Saffron Retail): convert it to the canonical contract.

- Attributes: rename columns, clean colour spellings to new_skus.csv's standard ones, blank material -> "Unknown",
  price_band title-cased so the rupee costs per band apply.
- Sales: the 6 clusters summed to national weekly units. The brief says stock was enough, so no uncensoring.
  SKUs launched before the history starts keep their attributes but have no weeks 1-8, so they are never
  used as analogues or training rows (load_dataset drops incomplete curves).
- cluster_sales.csv: weeks 1-8 units per SKU per cluster (for the cluster split).
- festival_calendar.csv: one event label per week from the holiday calendar, most specific first.
Never reads dev_truth.csv (those sales are already in the history; the split handles them).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RENAME = {"sub_category": "subcategory", "price_inr": "price", "marketing_spend_flag": "planned_marketing"}
KEEP = ["sku_id", "launch_date", "category", "subcategory", "material", "colour",
        "price_band", "brand_tier", "price", "planned_marketing"]
COLOUR_SYNONYMS = {"gray": "Grey", "charcoal": "Charcoal Grey", "lightbluewash": "Light Wash Blue", "multi": "Multicolour",
                   "multicolour": "Multicolour", "mustard": "Mustard Yellow", "navy": "Navy Blue", "silver": "Steel Silver"}
HISTORY_START = "2023-07-03"


def _key(x):
    return re.sub(r"[^a-z]", "", str(x).lower())


def clean_attributes(frame, canon_colours):
    f = frame.rename(columns=RENAME)
    canon = {_key(c): c for c in canon_colours}
    f["colour"] = [COLOUR_SYNONYMS.get(_key(c)) or canon.get(_key(c)) or str(c).strip().title() for c in f.colour]
    f["material"] = f.material.fillna("Unknown").replace(r"^\s*$", "Unknown", regex=True)
    f["price_band"] = f.price_band.str.strip().str.title()
    return f[KEEP]


def event_labels(cal):
    """One label per week. Big retail events beat single holidays; the first listed holiday otherwise."""
    out = []
    for _, r in cal.iterrows():
        hol = [h.strip() for h in re.split(r"[;/]", str(r.holidays_in_week)) if h.strip() and str(r.holidays_in_week) != "nan"]
        if r.diwali_week_flag:
            out.append("Diwali")
        elif r.navratri_durga_puja_flag:
            out.append("Navratri / Durga Puja")
        elif r.festive_sale_flag:
            out.append("Festive sale")
        elif r.eoss_sale_flag:
            out.append("End-of-season sale")
        elif r.wedding_season_flag:
            out.append("Wedding season")
        else:
            out.append(hol[0] if hol else "")
    f = pd.DataFrame({"week_start": cal.week_start, "festivals": out})
    return f[f.festivals != ""]          # weeks with no event are left out (an empty cell would read as "nan")


def convert(source, target):
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    new_raw = pd.read_csv(source / "new_skus.csv", dtype={"sku_id": str})
    hist_raw = pd.read_csv(source / "sku_attributes_history.csv", dtype={"sku_id": str})
    canon = sorted(new_raw.colour.unique())
    history, new = clean_attributes(hist_raw, canon), clean_attributes(new_raw, canon)
    history.to_csv(target / "historical_skus.csv", index=False)
    new.to_csv(target / "new_skus.csv", index=False)

    sales = pd.read_csv(source / "weekly_sales_history.csv", dtype={"sku_id": str})
    nat = sales.groupby(["sku_id", "week_start"], as_index=False).units_sold.sum()
    nat["units"] = nat.units_sold.astype(float)
    nat["available_days"] = 7
    nat.rename(columns={"units_sold": "units_observed"})[["sku_id", "week_start", "units", "units_observed", "available_days"]] \
        .to_csv(target / "historical_sales.csv", index=False)

    s = sales.merge(history[["sku_id", "launch_date"]], on="sku_id")
    s["week_number"] = (pd.to_datetime(s.week_start) - pd.to_datetime(s.launch_date)).dt.days // 7 + 1
    s = s[s.week_number.between(1, 8) & (s.launch_date >= HISTORY_START)]
    s.groupby(["sku_id", "cluster_id"], as_index=False).units_sold.sum().rename(columns={"units_sold": "units"}) \
        .to_csv(target / "cluster_sales.csv", index=False)
    pd.read_csv(source / "store_clusters.csv").to_csv(target / "store_clusters.csv", index=False)
    event_labels(pd.read_csv(source / "holiday_calendar.csv")).to_csv(target / "festival_calendar.csv", index=False)

    changed = int((hist_raw.colour.astype(str) != history.colour).sum())
    manifest = {"data_source": "OFFICIAL ZENITH '26 RT-04 pack (synthetic Saffron Retail data)", "converter": "zenith.saffron",
                "history_skus": len(history), "new_skus": len(new), "colour_values_cleaned": changed,
                "material_filled_unknown": int(hist_raw.material.isna().sum()),
                "pre_history_launches": int((pd.to_datetime(history.launch_date) < pd.Timestamp(HISTORY_START)).sum()),
                "uncensoring": "none (brief: stock was enough, units sold = demand)"}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
