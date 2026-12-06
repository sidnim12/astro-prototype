import builtins
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from zenith.data import load_dataset
from zenith.evaluation import split_targets
from zenith.pipeline import history_fingerprint, validate_outputs


ROOT = Path("outputs/demo")
pytestmark = pytest.mark.skipif(not (ROOT / "metrics.json").exists(), reason="Run python -m zenith demo first")


def saved_frames():
    return {name: pd.read_csv(ROOT / f"{name}.csv") for name in ("forecasts", "orders", "comparables", "review_queue", "scenarios", "replacement_scenarios")}


def test_entire_acceptance_batch_and_order_consistency():
    from zenith.ordering import recommend
    frames = saved_frames()
    ids = pd.read_csv(ROOT / "new_skus.csv").sku_id.tolist()
    acceptance = validate_outputs(frames, ids)
    assert acceptance["150_sku_acceptance"]
    totals = frames["forecasts"].groupby("sku_id").point_forecast.sum()
    assert np.allclose(totals, frames["orders"].set_index("sku_id").loc[totals.index].forecast_total)
    for _, order in frames["orders"].iterrows():
        s = frames["scenarios"].query("sku_id == @order.sku_id")
        result = recommend(s[[f"week_{w}" for w in range(1, 9)]], s.weight, order.shortage_cost, order.leftover_cost)
        assert result["recommended_order"] == order.recommended_order
        assert result["scenario_expected_cost"] <= result["rounded_scenario_expected_cost"] + 1e-8


def test_acceptance_rejects_corrupted_bounds_and_weights():
    frames = saved_frames()
    ids = frames["orders"].sku_id.tolist()
    frames["forecasts"].loc[0, "lower"] = -1
    with pytest.raises(ValueError, match="bounds"):
        validate_outputs(frames, ids)
    frames = saved_frames()
    frames["comparables"].loc[0, "weight"] = 10
    with pytest.raises(ValueError, match="weights"):
        validate_outputs(frames, ids)


def test_training_and_loading_do_not_open_new_actuals(monkeypatch):
    original_open = builtins.open
    def guarded_open(file, *args, **kwargs):
        assert "evaluation_only" not in str(file) and "new_actuals" not in str(file), "Prediction path tried to read held-out labels"
        return original_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", guarded_open)
    dataset = load_dataset("data/synthetic")
    assert len(dataset.curves) == 1200
    artifact = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
    assert history_fingerprint(dataset) == artifact["history_sha256"]
    from zenith.model import predict
    from zenith.config import ModelConfig
    pred = predict(dataset.new.iloc[0], dataset.history, dataset.curves, ModelConfig(**artifact["config"]))
    assert np.isfinite(pred.point).all()


def test_stage_embargo_and_final_test_separation():
    dataset = load_dataset("data/synthetic")
    groups, split = split_targets(dataset)
    assert all(len(groups[a].merge(groups[b], on="sku_id")) == 0 for a, b in [("tuning", "calibration"), ("calibration", "test"), ("tuning", "test")])
    assert ((groups["tuning"].launch_date + pd.Timedelta(days=56)) <= pd.Timestamp(split["calibration_start"])).all()
    assert ((groups["calibration"].launch_date + pd.Timedelta(days=56)) <= pd.Timestamp(split["test_start"])).all()
    assert split["counts"] == {"initial": 400, "tuning": 152, "calibration": 174, "test": 400}


def test_rolling_test_comparable_cutoffs_are_auditable():
    evidence = pd.read_csv(ROOT / "backtest_orders.csv")
    assert len(evidence) == 400
    assert (pd.to_datetime(evidence.latest_comparable_window_end) <= pd.to_datetime(evidence.launch_date)).all()
    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    examples = metrics["internal_backtest"]["buyer_examples"]
    assert examples["stable"]["replacement_change"] == 0
    assert examples["fragile"]["replacement_relative_change"] > .1
