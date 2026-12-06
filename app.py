"""Buyer dashboard. Reads persisted forecasts; cost controls call the batch optimizer."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from zenith.ordering import recommend


st.set_page_config(page_title="Zenith | Launch buyer", page_icon="📦", layout="wide")
st.title("Zenith RT-04 · Launch buyer")
output = Path(os.environ.get("ZENITH_OUTPUT_DIR", "outputs/demo"))
if not (output / "metrics.json").exists():
    st.info("Prepare the batch first: python -m zenith demo")
    st.stop()


@st.cache_data
def read_outputs(directory, stamp):
    root = Path(directory)
    tables = {name: pd.read_csv(root / f"{name}.csv", dtype={"sku_id": str, "target_sku_id": str, "historical_sku_id": str}) for name in ("forecasts", "orders", "comparables", "scenarios", "replacement_scenarios", "review_queue", "review_all", "new_skus")}
    return tables, json.loads((root / "metrics.json").read_text(encoding="utf-8"))


tables, metrics = read_outputs(str(output), (output / "metrics.json").stat().st_mtime_ns)
st.warning(metrics["data_source"]["data_source"])
st.caption("One initial purchase covers eight weeks. Quantities are units; penalties are illustrative points per unit. Forecasts model observed sales, including flagged stockout histories.")
batch_tab, sku_tab, review_tab, evaluation_tab = st.tabs(["Batch", "SKU detail", "Buyer review", "Evaluation"])

with batch_tab:
    cols = st.columns(3)
    cols[0].metric("New SKUs", len(tables["orders"]))
    cols[1].metric("Expected eight-week units", f"{tables['orders'].forecast_total.sum():,.0f}")
    cols[2].metric("Recommended initial units", f"{tables['orders'].recommended_order.sum():,}")
    st.dataframe(tables["new_skus"][["sku_id", "category", "subcategory", "launch_date"]].merge(tables["orders"], on="sku_id"), hide_index=True, width="stretch")
    for name in ("forecasts", "orders", "comparables", "review_queue", "scenarios", "replacement_scenarios"):
        st.download_button(f"Download {name}.csv", (output / f"{name}.csv").read_bytes(), f"{name}.csv", "text/csv", key=f"download_{name}")
    st.download_button("Download metrics.json", (output / "metrics.json").read_bytes(), "metrics.json", "application/json")

with sku_tab:
    sku = st.selectbox("Choose SKU", tables["orders"].sku_id.tolist())
    attrs = tables["new_skus"].set_index("sku_id").loc[sku]
    st.caption(f"{attrs.category} / {attrs.subcategory} · Launch {attrs.launch_date} · {attrs.brand_tier} · {attrs.material}")
    forecast = tables["forecasts"].query("sku_id == @sku").sort_values("launch_week")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast.launch_week, y=forecast.upper, mode="lines", line=dict(width=0), name="Upper", showlegend=False))
    fig.add_trace(go.Scatter(x=forecast.launch_week, y=forecast.lower, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(37,99,235,0.18)", name=f"{metrics['settings']['nominal_coverage']:.0%} nominal weekly band"))
    fig.add_trace(go.Scatter(x=forecast.launch_week, y=forecast.point_forecast, mode="lines+markers", line=dict(color="#2563eb", width=3), name="Expected sales"))
    fig.update_layout(xaxis_title="Week since launch", yaxis_title="Units sold", height=360, margin=dict(l=20, r=20, t=20, b=20), xaxis=dict(dtick=1))
    st.plotly_chart(fig, width="stretch", key="forecast_chart")
    st.caption("Bands are calibrated separately by week. They are not a joint eight-week interval and must not be added to form one.")
    controls = st.columns(2)
    shortage = controls[0].number_input("Shortage penalty per unit", min_value=0.0, value=float(metrics["settings"]["shortage_cost"]), step=.5)
    leftover = controls[1].number_input("Leftover penalty per unit", min_value=0.0, value=float(metrics["settings"]["leftover_cost"]), step=.5)
    scenario = tables["scenarios"].query("sku_id == @sku")
    alternate = tables["replacement_scenarios"].query("sku_id == @sku")
    week_cols = [f"week_{w}" for w in range(1, 9)]
    original = recommend(scenario[week_cols].to_numpy(), scenario.weight, shortage, leftover)
    replacement = recommend(alternate[week_cols].to_numpy(), alternate.weight, shortage, leftover)
    use_replacement = st.checkbox("Challenge recommendation: replace nearest comparable with next eligible match")
    chosen = replacement if use_replacement else original
    cards = st.columns(3)
    cards[0].metric("Expected demand · saved forecast", f"{forecast.point_forecast.sum():,.1f}")
    cards[1].metric("Initial buy · current scenario", f"{chosen['recommended_order']:,}")
    cards[2].metric("Expected penalty · current scenario", f"{chosen['scenario_expected_cost']:,.1f}")
    st.write(f"Order sensitivity: shortage:leftover 3:1 → **{chosen['order_3_to_1']} units**; 1:3 → **{chosen['order_1_to_3']} units**.")
    review = tables["review_all"].set_index("sku_id").loc[sku]
    st.write(f"Comparable challenge: remove **{review.removed_comparable}**, add **{review.added_comparable}**. Order at current penalties: **{original['recommended_order']} → {replacement['recommended_order']}**.")
    st.caption(f"Replacement scenario expected demand: {replacement['forecast_total']:.1f} units. This challenge recomputes ordering; the chart retains the saved calibrated forecast.")
    if shortage == 0 and leftover == 0:
        st.info("Both penalties are zero: every quantity ties; deterministic policy selects zero.")
    st.write("Review signals: " + str(review.reasons))
    st.subheader("Comparable evidence")
    comparable = tables["comparables"].query("target_sku_id == @sku")
    st.dataframe(comparable[["historical_sku_id", "distance", "weight", "window_end", "prediction_cutoff", "stockout_censored"]], hide_index=True, width="stretch")
    st.caption("Influence method: each feature's weighted contribution to distance. This explains similarity, not causality. Exact matches share all weight; distance ties use SKU ID.")
    contributions = []
    for _, row in comparable.iterrows():
        evidence = json.loads(row.matching_evidence)
        contributions.append({"historical_sku_id": row.historical_sku_id, **evidence["contributions"]})
    st.dataframe(pd.DataFrame(contributions), hide_index=True, width="stretch")
    with st.expander("Saved full eight-week demand scenarios"):
        st.dataframe(alternate if use_replacement else scenario, hide_index=True, width="stretch")

with review_tab:
    st.subheader("Top 10 · Launch buy review")
    st.dataframe(tables["review_queue"], hide_index=True, width="stretch")
    st.caption("Review score = 2 × any fallback/missing-data flag + weighted distance + mean weekly band width / mean weekly forecast + 3 × relative replacement order change. Deterministic ties use SKU ID.")
    examples = metrics["internal_backtest"]["buyer_examples"]
    st.subheader("Held-out buyer examples")
    st.dataframe(pd.DataFrame([{ "example": name, **examples[name]} for name in ("stable", "fragile")]), hide_index=True, width="stretch")
    st.caption(examples["selection"])

with evaluation_tab:
    st.subheader("Historical chronological test")
    results = metrics["internal_backtest"]
    st.caption(results["provenance"])
    st.dataframe(pd.DataFrame([{"model": model, "WAPE": results[model]["wape"], "weekly coverage (pooled)": results[model]["overall_week_coverage"], "mean interval width": results[model]["mean_interval_width"], "SKUs": results[model]["sku_count"]} for model in ("knn", "category_average")]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame({"launch_week": range(1, 9), "KNN coverage": results["knn"]["weekly_coverage"], "KNN mean width": results["knn"]["weekly_mean_interval_width"], "category coverage": results["category_average"]["weekly_coverage"]}), hide_index=True, width="stretch")
    st.write("Realized order costs on identical held-out launches and penalties")
    st.dataframe(pd.DataFrame(results["order_policy_total_cost"]).T, width="stretch")
    if "new_batch_evaluation" in metrics:
        st.subheader("Separate new-batch evaluation")
        st.json(metrics["new_batch_evaluation"])
    st.write("Official evaluation: " + metrics["official_evaluation"]["status"] + ". " + metrics["official_evaluation"]["reason"])
    st.write(metrics["rolling_policy"])
    with st.expander("Date boundaries, counts, calibration, settings and data audit"):
        st.json({k: metrics[k] for k in ("data_source", "splits", "calibration", "settings", "data_audit", "acceptance")})
