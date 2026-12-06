import numpy as np
import pandas as pd
import pytest

from zenith.calibration import Calibrator
from zenith.config import ModelConfig
from zenith.data import attributes, first_eight, weekly_sales
from zenith.evaluation import wape
from zenith.features import distance_components, month_distance
from zenith.model import eligible_history, normalized_weights, predict, weighted_curve
from zenith.ordering import expected_cost, optimize_order


def attrs(ids=("A", "B", "C")):
    return attributes(pd.DataFrame([dict(sku_id=s, launch_date="2022-01-03", category="Basics", subcategory="Tee", material="Cotton", colour="Blue", price_band="Mid", brand_tier="Core", price=20., planned_marketing=0.) for s in ids]), "test")


def test_chronology_includes_only_completed_windows():
    hist = attrs()
    hist.loc[1, "launch_date"] = pd.Timestamp("2022-01-10")
    curves = pd.DataFrame(np.ones((3, 8)), index=hist.sku_id)
    assert eligible_history(hist, curves, "2022-02-27").empty
    assert eligible_history(hist, curves, "2022-02-28").sku_id.tolist() == ["A", "C"]


def test_launch_alignment_missing_is_not_zero():
    a = attrs(("A", "B"))
    a.loc[1, "launch_date"] = pd.Timestamp("2022-02-07")
    rows = []
    for _, row in a.iterrows():
        for w in range(8):
            if row.sku_id == "B" and w == 3:
                continue
            rows.append(dict(sku_id=row.sku_id, week_start=row.launch_date + pd.Timedelta(days=w*7), units=0 if w == 0 else w))
    sales = weekly_sales(pd.DataFrame(rows), a)
    curves, audit = first_eight(sales, a)
    assert list(curves.index) == ["A"]
    assert curves.loc["A", 1] == 0
    assert audit["excluded_skus"] == [{"sku_id": "B", "reason": "missing first-eight-week observation", "missing_weeks": [4]}]
    assert sales.query("sku_id == 'B'").launch_week.min() == 1


def test_duplicate_negative_unknown_and_bad_date_fail():
    a = attrs(("A",))
    base = pd.DataFrame([dict(sku_id="A", week_start="2022-01-03", units=1)])
    for bad in (pd.concat([base, base]), base.assign(units=-1), base.assign(sku_id="unknown"), base.assign(week_start="2022-01-04")):
        with pytest.raises(ValueError):
            weekly_sales(bad, a)
    with pytest.raises(ValueError, match="launch_date"):
        attributes(a.drop(columns="launch_date"), "bad")


def test_explicit_store_aggregation():
    a = attrs(("A",))
    frame = pd.DataFrame([dict(sku_id="A", store_id=s, week_start="2022-01-03", units=u, available_days=d) for s, u, d in [("X", 2, 7), ("Y", 4, 3)]])
    with pytest.raises(ValueError, match="Store rows"):
        weekly_sales(frame, a)
    result = weekly_sales(frame, a, "sum_units_min_availability")
    assert result.units.iloc[0] == 6 and result.available_days.iloc[0] == 3
    frame.loc[0, "units"] = np.nan
    assert pd.isna(weekly_sales(frame, a, "sum_units_min_availability").units.iloc[0])


def test_december_january_circular_distance():
    assert month_distance(12, 1) == pytest.approx(1/6)
    assert month_distance(12, 6) == 1


def test_weighted_curve_and_exact_match():
    weights = normalized_weights([1., 2.])
    assert weights == pytest.approx([2/3, 1/3])
    assert weighted_curve([[3]*8, [12]*8], weights) == pytest.approx([6]*8)
    assert normalized_weights([0, 0, .4]) == pytest.approx([.5, .5, 0])


def test_fallback_tie_breaking_missing_and_fewer_neighbors():
    history = attrs()
    curves = pd.DataFrame([[10]*8, [20]*8, [30]*8], index=history.sku_id, columns=range(1, 9))
    target = attrs(("N",)).iloc[0].copy()
    target.launch_date = pd.Timestamp("2023-01-02")
    target.category = "Unseen"
    target.material = np.nan
    result = predict(target, history, curves, ModelConfig(k=5))
    assert result.neighbors.sku_id.tolist() == ["A", "B", "C"]
    assert np.allclose(result.point, 20)
    assert any("wider fallback" in f for f in result.flags)
    assert any("fewer than k" in f for f in result.flags)
    assert any("missing" in f for f in result.flags)
    assert np.allclose(result.baseline, 20)


def test_future_rows_and_labels_cannot_change_prediction():
    history = attrs()
    curves = pd.DataFrame([[10]*8, [20]*8, [30]*8], index=history.sku_id, columns=range(1, 9))
    target = attrs(("N",)).iloc[0].copy()
    target.launch_date = pd.Timestamp("2023-01-02")
    before = predict(target, history, curves, ModelConfig())
    future = attrs(("FUTURE",))
    future["launch_date"] = pd.Timestamp("2023-01-02")
    future["price"] = 999999999
    after = predict(target, pd.concat([history, future], ignore_index=True), pd.concat([curves, pd.DataFrame([[1e9]*8], index=["FUTURE"], columns=range(1, 9))]), ModelConfig())
    assert np.array_equal(before.point, after.point)
    assert before.neighbors.sku_id.tolist() == after.neighbors.sku_id.tolist()


def test_unknown_matches_do_not_reduce_distance():
    history = attrs()
    history["material"] = np.nan
    target = history.iloc[0]
    components, _ = distance_components(target, history, ModelConfig().weights)
    assert (components.material > 0).all()


def test_intervals_are_nonnegative_and_sparse_pool_is_reported():
    cal = Calibrator.fit(np.ones((3, 8))*10, np.zeros((3, 8)), min_count=30)
    lo, hi = cal.bounds(np.ones(8))
    assert np.all(lo == 0) and np.all(hi == 11)
    assert cal.fallback and cal.sample_count == 3


@pytest.mark.parametrize("shortage,leftover", [(1, 1), (3, 1), (1, 3), (0, 1), (1, 0), (0, 0)])
def test_optimizer_matches_exhaustive_integer_search(shortage, leftover):
    demand = [0, 2.4, 7, 11]
    weight = [.1, .2, .3, .4]
    costs = [expected_cost(q, demand, weight, shortage, leftover) for q in range(13)]
    q, cost = optimize_order(demand, weight, shortage, leftover)
    assert q == int(np.argmin(costs))
    assert cost == pytest.approx(min(costs))


def test_increasing_shortage_penalty_never_reduces_order():
    quantities = [optimize_order([5, 10, 100], [.5, .3, .2], penalty, 1)[0] for penalty in [0, .1, 1, 2, 3, 10, 100]]
    assert quantities == sorted(quantities)
    assert optimize_order([10, 20], [.5, .5], 1, 1)[0] == 10
    assert optimize_order([10, 20], [.5, .5], 0, 0)[0] == 0


def test_wape_zero_denominator_is_explicit():
    assert wape([[0]*8], [[1]*8]) is None
    assert wape([[2, 8]], [[4, 6]]) == .4


def test_tiny_nonzero_penalties_are_not_treated_as_zero():
    assert optimize_order([10], [1], 1e-12, 0)[0] == 10
