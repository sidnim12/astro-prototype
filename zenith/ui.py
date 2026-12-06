"""Streamlit/React boundary. All purchase calculations stay in the Python optimizer."""
import json
import math
from pathlib import Path

import pandas as pd

from .ordering import recommend

TABLES = ("forecasts", "orders", "comparables", "scenarios", "replacement_scenarios", "review_queue", "review_all", "new_skus")
DOWNLOADS = ("forecasts", "orders", "comparables", "review_queue", "scenarios", "replacement_scenarios")


def load_workspace(directory):
    root = Path(directory)
    tables = {name: pd.read_csv(root / f"{name}.csv", dtype={"sku_id": str, "target_sku_id": str, "historical_sku_id": str}) for name in TABLES}
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    return tables, metrics


def workspace_payload(tables, metrics, directory):
    # pandas JSON converts NaNs to null; no non-standard JSON crosses the UI boundary.
    records = {name: json.loads(frame.to_json(orient="records")) for name, frame in tables.items()}
    for comparable in records["comparables"]:
        comparable["matching_evidence"] = json.loads(comparable["matching_evidence"])
    downloads = {f"{name}.csv": (Path(directory) / f"{name}.csv").read_text(encoding="utf-8") for name in DOWNLOADS}
    downloads["metrics.json"] = json.dumps(metrics, indent=2, allow_nan=False)
    return {"tables": records, "metrics": metrics, "downloads": downloads}


def calculate_request(tables, request):
    """Validate an untrusted browser request and return both original/replacement buys."""
    if not isinstance(request, dict):
        raise ValueError("Invalid order request")
    sku = request.get("sku_id")
    if sku not in set(tables["orders"].sku_id):
        raise ValueError("Unknown SKU")
    penalties = []
    for key in ("shortage_cost", "leftover_cost"):
        value = request.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1_000_000:
            raise ValueError("Penalties must be finite numbers between 0 and 1,000,000")
        penalties.append(float(value))
    request_id = request.get("request_id")
    if not isinstance(request_id, str) or len(request_id) > 100:
        raise ValueError("Invalid request ID")
    results = {}
    for name, key in (("scenarios", "original"), ("replacement_scenarios", "replacement")):
        scenarios = tables[name].loc[tables[name].sku_id.eq(sku)]
        results[key] = recommend(scenarios[[f"week_{w}" for w in range(1, 9)]].to_numpy(), scenarios.weight, *penalties)
    return {"request_id": request_id, "sku_id": sku, "shortage_cost": penalties[0], "leftover_cost": penalties[1], **results}
