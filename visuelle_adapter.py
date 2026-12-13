"""Convert VISUELLE 2.0 (real Italian fast-fashion sales) to the canonical RT-04 format.

Writes two datasets:
  <real_out>/      VISUELLE only (launches 2017-2019; 2016 dropped so the 3-year split works)
  <combined_out>/  synthetic RT-04 history + VISUELLE shifted +313 weeks (2017->2023), so both
                   sources share the 2023-2025 chronology. New SKUs = the synthetic 150.

Run with the venv and -I (the raw folder is untrusted; only pandas is imported):
    .venv/Scripts/python.exe -I visuelle_adapter.py ../real_data/visuelle2_raw data/rt04 data/visuelle data/combined
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COARSE = {
    "Dresses": ["doll dress", "long dress", "kimono dress", "trapeze dress", "sheath dress", "shirt dress", "maxi", "jumpsuit"],
    "Tops": ["long sleeve", "sleeveless", "solid color top", "short sleeves", "patterned top", "drop sleeve", "printed shirt"],
    "Outerwear": ["long coat", "medium coat", "short coat", "short cardigan", "medium cardigan", "long cardigan", "long duster"],
    "Bottoms": ["culottes", "capris", "gitana skirt", "miniskirt", "shorts"],
}
FINE_TO_COARSE = {f: c for c, fs in COARSE.items() for f in fs}
BANDS = ["Entry", "Value", "Mid", "Premium"]  # cheapest -> dearest, matching the rupee COSTS table
SHIFT = pd.Timedelta(weeks=313)  # 2017-01-02 -> 2023-01-02, keeps Mondays


def build(raw):
    s = pd.read_csv(raw / "sales.csv")
    p = pd.read_csv(raw / "price_discount_series.csv")
    s["release_date"] = pd.to_datetime(s.release_date)
    launch = s.groupby("external_code").release_date.min().rename("launch_date")
    s = s.join(launch, on="external_code")
    offset = ((s.release_date - s.launch_date).dt.days // 7).to_numpy()
    rows = []
    for w in range(8):  # store week w is launch week offset + w + 1
        lw = offset + w + 1
        keep = lw <= 8
        rows.append(pd.DataFrame({"code": s.external_code[keep], "launch_week": lw[keep], "units": s[str(w)][keep]}))
    curves = pd.concat(rows).groupby(["code", "launch_week"]).units.sum().unstack(fill_value=0.0).reindex(columns=range(1, 9), fill_value=0.0).clip(lower=0)  # returns can make a week negative
    mode = lambda c: s.groupby("external_code")[c].agg(lambda x: x.mode().iat[0])
    price = p.groupby("external_code").price.mean() * 10000
    attrs = pd.DataFrame({"launch_date": launch, "subcategory": mode("category"), "material": mode("fabric"),
                          "colour": mode("color"), "price": price.reindex(launch.index).round()})
    attrs["category"] = attrs.subcategory.map(FINE_TO_COARSE)
    attrs["price_band"] = pd.qcut(attrs.price.rank(method="first"), 4, labels=BANDS).astype(str)
    attrs["brand_tier"] = "VISUELLE"
    attrs["planned_marketing"] = 0
    attrs = attrs[attrs.launch_date >= "2017-01-01"]
    attrs.index = ["V%05d" % c for c in attrs.index]
    curves.index = ["V%05d" % c for c in curves.index]
    return attrs, curves.loc[attrs.index]


def sales_rows(attrs, curves):
    out = []
    for sid, ld in attrs.launch_date.items():
        for w in range(1, 9):
            out.append({"sku_id": sid, "week_start": (ld + pd.Timedelta(weeks=w - 1)).date(), "units": float(curves.at[sid, w])})
    return pd.DataFrame(out)


COLS = ["sku_id", "launch_date", "category", "subcategory", "material", "colour", "price_band", "brand_tier", "price", "planned_marketing"]


def write(out, hist, sales, new, source):
    out.mkdir(parents=True, exist_ok=True)
    hist = hist.copy(); new = new.copy()
    for f in (hist, new):
        f["launch_date"] = pd.to_datetime(f.launch_date).dt.date
    hist[COLS].to_csv(out / "historical_skus.csv", index=False)
    sales.to_csv(out / "historical_sales.csv", index=False)
    new[COLS].to_csv(out / "new_skus.csv", index=False)
    (out / "manifest.json").write_text(json.dumps({"data_source": source}, indent=2))


def main():
    raw, synth, real_out, comb_out = map(Path, sys.argv[1:5])
    attrs, curves = build(raw)
    print("VISUELLE SKUs:", len(attrs), attrs.launch_date.dt.year.value_counts().sort_index().to_dict())
    print("8-week total: median", float(curves.sum(axis=1).median()), "mean", round(float(curves.sum(axis=1).mean()), 1))
    v = attrs.reset_index(names="sku_id")

    # Real only: the last launch date is held out as a placeholder "new" batch (not scored).
    last = v.launch_date.max()
    hist, new = v[v.launch_date < last], v[v.launch_date == last]
    write(real_out, hist, sales_rows(hist.set_index("sku_id"), curves), new,
          "REAL: VISUELLE 2.0 (Italian fast fashion, 2017-2019), store-summed; price = normalised price x 10000")

    # Combined: synthetic + shifted VISUELLE (category prefixed so KNN analogues stay within source).
    vs = v.copy()
    vs["launch_date"] = vs.launch_date + SHIFT
    vs["category"] = "V-" + vs.category
    sh = pd.read_csv(synth / "historical_skus.csv")
    ss = pd.read_csv(synth / "historical_sales.csv")[["sku_id", "week_start", "units", "available_days"]]
    vsales = sales_rows(vs.set_index("sku_id"), curves)
    vsales["available_days"] = 7
    write(comb_out, pd.concat([sh, vs[COLS]]), pd.concat([ss, vsales]), pd.read_csv(synth / "new_skus.csv"),
          "COMBINED: synthetic RT-04 + VISUELLE 2.0 shifted +313 weeks (categories prefixed V-)")
    for f in ("festival_calendar.csv", "cluster_sales.csv", "store_clusters.csv"):
        if (synth / f).exists():
            shutil.copy(synth / f, comb_out / f)
    print("wrote", real_out, "and", comb_out)


if __name__ == "__main__":
    main()
