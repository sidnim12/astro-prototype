"""Three-model comparison: synthetic-only (A), real-only (B), combined (C).

Reads each backtest's test_predictions.csv (written by backtest-plus) and scores WAPE per source.
VISUELLE SKU ids start with "V". Test launches: synthetic 2025, VISUELLE 2019 (shifted to 2025 in C).

    python compare_models.py
"""
import json
from pathlib import Path

import pandas as pd

RUNS = {"A synthetic-only": "outputs/rt04_plus", "B real-only": "outputs/visuelle_plus", "C combined": "outputs/combined_plus"}
COLS = ["category_average", "knn_plain", "chosen"]


def wape(df, col):
    return round(float((df[col] - df.actual).abs().sum() / df.actual.sum()), 3)


def total_wape(df, col):
    t = df.groupby("sku_id")[["actual", col]].sum()
    return round(float((t[col] - t.actual).abs().sum() / t.actual.sum()), 3)


rows = []
for name, out in RUNS.items():
    p = Path(out) / "test_predictions.csv"
    if not p.exists():
        print("missing", p)
        continue
    df = pd.read_csv(p)
    for source, part in (("synthetic", df[~df.sku_id.str.startswith("V")]), ("real (VISUELLE)", df[df.sku_id.str.startswith("V")])):
        if part.empty:
            continue
        rows.append({"model": name, "test set": source, "SKUs": part.sku_id.nunique(),
                     **{f"weekly {c}": wape(part, c) for c in COLS}, "8wk total chosen": total_wape(part, "chosen")})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
Path("outputs/three_models.json").write_text(json.dumps(rows, indent=2))
