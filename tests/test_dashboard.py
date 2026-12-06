"""Python boundary tests. Real React/browser interactions live in frontend/tests."""
from pathlib import Path

import pytest

from zenith.ui import calculate_request, load_workspace, workspace_payload


pytestmark = pytest.mark.skipif(not Path("outputs/demo/metrics.json").exists(), reason="Run python -m zenith demo first")


@pytest.fixture(scope="module")
def workspace():
    return load_workspace("outputs/demo")


def test_streamlit_mounts_react_workspace():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=30).run()
    assert not app.exception
    assert len(app.get("bidi_component")) == 1


def test_order_callback_uses_saved_curves_and_preserves_penalty_monotonicity(workspace):
    tables, _ = workspace
    request = {"request_id": "test-1", "sku_id": "N001", "shortage_cost": 1, "leftover_cost": 1}
    original = calculate_request(tables, request)
    saved = tables["orders"].set_index("sku_id").loc["N001"]
    assert original["original"]["recommended_order"] == saved.recommended_order
    assert original["replacement"]["recommended_order"] == saved.replacement_order
    increased = calculate_request(tables, {**request, "shortage_cost": 3})
    assert increased["original"]["recommended_order"] >= original["original"]["recommended_order"]
    zero = calculate_request(tables, {**request, "shortage_cost": 0, "leftover_cost": 0})
    assert zero["original"]["recommended_order"] == 0


@pytest.mark.parametrize("change", [{"sku_id": "unknown"}, {"shortage_cost": -1}, {"leftover_cost": float("inf")}, {"shortage_cost": float("nan")}, {"leftover_cost": "3"}, {"shortage_cost": True}, {"leftover_cost": 1_000_001}, {"request_id": None}])
def test_browser_requests_are_validated(workspace, change):
    tables, _ = workspace
    with pytest.raises(ValueError):
        calculate_request(tables, {"request_id": "test", "sku_id": "N001", "shortage_cost": 1, "leftover_cost": 1, **change})


def test_payload_contains_explainable_evidence_and_exact_downloads(workspace):
    import json
    tables, metrics = workspace
    payload = workspace_payload(tables, metrics, "outputs/demo")
    assert len(payload["tables"]["new_skus"]) == 150
    assert len(payload["tables"]["forecasts"]) == 1200
    assert isinstance(payload["tables"]["comparables"][0]["matching_evidence"], dict)
    assert payload["downloads"]["orders.csv"] == Path("outputs/demo/orders.csv").read_text(encoding="utf-8")
    json.dumps(payload, allow_nan=False)
