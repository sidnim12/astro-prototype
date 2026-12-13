"""Buyer dashboard for the hybrid pipeline (backtest-plus / predict-plus outputs).

    streamlit run app_plus.py          (reads outputs/rt04_plus, or ZENITH_PLUS_DIR)
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from zenith.buying import ARRIVAL, PREMIUM, WeekOneUpdate, budget_buy
from zenith.hybrid import COSTS, PACK

st.set_page_config(page_title="Zenith | Launch buyer (hybrid)", page_icon="📦", layout="wide")
st.title("Zenith RT-04 · Launch buyer")
output = Path(os.environ.get("ZENITH_PLUS_DIR", "outputs/rt04_plus"))
if not (output / "orders_plus.csv").exists():
    st.info("Run first: python -m zenith backtest-plus, then python -m zenith predict-plus")
    st.stop()


def data_dir(report):
    """Folder with new_skus.csv: ZENITH_DATA_DIR, else the one backtest-plus recorded, else data/rt04."""
    d = Path(os.environ.get("ZENITH_DATA_DIR") or report.get("data_dir") or "data/rt04")
    return d if d.is_absolute() or d.exists() else Path(__file__).resolve().parent / d


@st.cache_data
def load(directory, stamp):
    root = Path(directory)
    t = {n: pd.read_csv(root / f"{n}.csv", dtype={"sku_id": str})
         for n in ("forecasts_plus", "orders_plus", "allocation", "drivers", "watchlist")}
    report = json.loads((root / "plus_backtest.json").read_text())
    t["new_skus"] = pd.read_csv(data_dir(report) / "new_skus.csv", dtype={"sku_id": str})
    wi = root / "whatif.csv"
    t["whatif"] = pd.read_csv(wi, dtype={"sku_id": str}) if wi.exists() else None
    ev = root / "new_batch_evaluation.json"
    return t, report, json.loads(ev.read_text()) if ev.exists() else None


_Z = np.random.default_rng(0).standard_normal(4000)


def expected_cost(q, mu, sigma, band):
    """Expected newsvendor cost of buying q units when log1p(demand) ~ N(mu, sigma)."""
    d = np.expm1(mu + sigma * _Z)
    cu, co = COSTS.get(band, (1.0, 1.0))
    return float((cu * np.maximum(d - q, 0) + co * np.maximum(q - d, 0)).mean())


t, report, new_eval = load(str(output), (output / "orders_plus.csv").stat().st_mtime_ns)
orders = t["orders_plus"]
st.warning(report["data_source"])
two_step = "day0_units" in orders.columns
st.caption("Buy in two steps: a day-0 buy chosen per SKU, then one reorder after week-1 sales are seen (arrives week "
           f"{ARRIVAL}, costs {PREMIUM:.0%} of the leftover cost extra per unit). Packs of 6. "
           "Costs are illustrative ₹ per unit (shortage = lost margin, leftover = markdown + holding).")
batch_tab, sku_tab, watch_tab, eval_tab = st.tabs(["Batch", "SKU detail", "Watchlist", "Evaluation"])

with batch_tab:
    c = st.columns(4)
    c[0].metric("New SKUs", len(orders))
    c[1].metric("Expected 8-week units", f"{orders.forecast_total.sum():,.0f}")
    if two_step:
        c[2].metric("Day-0 buy (units)", f"{orders.day0_units.sum():,}", f"one-shot buy would be {orders.order_units.sum():,}", delta_color="off")
        c[3].metric("Expected cost (₹)", f"{orders.expected_cost_two_step_inr.sum():,.0f}",
                    f"{orders.expected_cost_two_step_inr.sum() / orders.expected_cost_inr.sum() - 1:+.0%} vs one-shot", delta_color="inverse")
    else:
        c[2].metric("Initial buy (units)", f"{orders.order_units.sum():,}")
        c[3].metric("Expected cost (₹)", f"{orders.expected_cost_inr.sum():,.0f}")
    view = t["new_skus"][["sku_id", "category", "subcategory", "price_band", "launch_date"]].merge(
        orders[["sku_id", "forecast_total", "lower_total", "upper_total", "order_units", "order_packs", "critical_ratio"]], on="sku_id")
    if two_step:
        view = view.merge(orders[["sku_id", "day0_units", "day0_share"]], on="sku_id")
    st.dataframe(view.round(1), hide_index=True, width="stretch")
    if "mu_log" in orders.columns:
        st.subheader("Budget limit")
        cap_pct = st.slider("Units you can afford, as % of the cost-optimal buy", 40, 100, 70, 5)
        q_max = orders.order_units.to_numpy()
        cap = int(cap_pct / 100 * q_max.sum())
        params = list(zip(orders.mu_log, orders.sigma_log, orders.price_band.astype(str)))
        greedy = budget_buy(params, cap, q_max)
        flat = PACK * np.floor(q_max * cap_pct / 100 / PACK)
        cost = lambda qs: sum(expected_cost(q, *p) for q, p in zip(qs, params))
        b = st.columns(3)
        b[0].metric("Units allowed", f"{cap:,}")
        b[1].metric("Expected cost, cut every SKU equally (₹)", f"{cost(flat):,.0f}")
        b[2].metric("Expected cost, our pack-by-pack plan (₹)", f"{cost(greedy):,.0f}", f"{cost(greedy) / cost(flat) - 1:+.1%}", delta_color="inverse")
        cut = orders[["sku_id", "price_band", "order_units"]].assign(budget_units=greedy, cut_units=q_max - greedy)
        st.caption("Each next pack goes to the SKU where it saves the most expected rupees. Premium and Mid SKUs keep their stock; "
                   "cheap SKUs with wide ranges are cut first. Biggest cuts:")
        st.dataframe(cut.sort_values("cut_units", ascending=False).head(10), hide_index=True, width="stretch")
    for name in ("forecasts_plus", "orders_plus", "allocation", "drivers", "watchlist"):
        st.download_button(f"Download {name}.csv", (output / f"{name}.csv").read_bytes(), f"{name}.csv", "text/csv", key=f"dl_{name}")

with sku_tab:
    sku = st.selectbox("Choose SKU", orders.sku_id.tolist())
    a = t["new_skus"].set_index("sku_id").loc[sku]
    o = orders.set_index("sku_id").loc[sku]
    st.caption(f"{a.category} / {a.subcategory} · {a.price_band} · {a.brand_tier} · {a.material} · {a.colour} · launch {a.launch_date}")
    f = t["forecasts_plus"].query("sku_id == @sku").sort_values("launch_week")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.upper, mode="lines", line=dict(width=0), showlegend=False))
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.lower, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,99,235,0.18)", name="80% weekly range (p10-p90)"))
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.point_forecast, mode="lines+markers", line=dict(color="#2563eb", width=3), name="Forecast"))
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.knn_point, mode="lines", line=dict(color="#9ca3af", dash="dot"), name="Analogues only"))
    fig.update_layout(xaxis_title="Week since launch", yaxis_title="Units", height=340, margin=dict(l=20, r=20, t=20, b=20), xaxis=dict(dtick=1))
    st.plotly_chart(fig, width="stretch", key="sku_chart")
    m = st.columns(4)
    m[0].metric("8-week forecast", f"{o.forecast_total:,.0f}")
    m[1].metric("80% range (total)", f"{o.lower_total:,.0f} – {o.upper_total:,.0f}")
    if two_step:
        m[2].metric("Day-0 buy", f"{int(o.day0_units):,} units", f"one-shot {o.order_units:,} ({o.day0_share:.0%} now)", delta_color="off")
    else:
        m[2].metric("Buy", f"{o.order_units:,} units ({o.order_packs} packs)")
    m[3].metric("Critical ratio", f"{o.critical_ratio:.2f}")
    st.caption(f"Shortage ₹{o.cu:.0f}/unit vs leftover ₹{o.co:.0f}/unit → buy at the {o.critical_ratio:.0%} demand quantile.")
    if "top_analogues" in o.index:
        st.caption(f"Closest past launches: {o.top_analogues} (analogues alone say {o.knn_total:,.0f} units).")
    wu = report.get("week1_update")
    if two_step and wu:
        upd = WeekOneUpdate(wu["a"], wu["b"], wu["sd_per_spread"], wu["pairs"])
        cu, co = COSTS.get(str(a.price_band), (1.0, 1.0))
        ratio = (cu - PREMIUM * co) / (cu + co)
        c_ = {"point": f.point_forecast.to_numpy()}
        w1 = f.point_forecast.iloc[0]
        rule = []
        for k in (.5, .75, 1.0, 1.25, 1.5):
            s1 = min(k * w1, o.day0_units)
            target = float(upd.rest_quantile(c_, s1, o.spread, ratio))
            stock_left = o.day0_units - s1
            rule.append({"week-1 sales": f"{s1:,.0f} ({k:.0%} of forecast)",
                         "reorder (units)": int(PACK * np.ceil(max(target - stock_left, 0) / PACK))})
        st.subheader("Reorder rule after week 1")
        st.dataframe(pd.DataFrame(rule), hide_index=True, width="stretch")
        st.caption(f"Learned from past launches: if week 1 sells 50% above forecast, the weeks-2–8 forecast rises about "
                   f"{1.5 ** wu['b'] - 1:.0%}. The reorder fills to the {ratio:.0%} quantile of that updated forecast.")
    if t["whatif"] is not None:
        wi = t["whatif"].query("sku_id == @sku")
        if len(wi):
            st.subheader("What-if before launch")
            st.dataframe(wi[["change", "base_total", "new_total", "predicted_change_pct"]].round(0), hide_index=True, width="stretch")
            st.caption("Top 3 changes our model predicts would raise 8-week demand. Checked against the data's true rules: see Evaluation tab.")
        else:
            st.subheader("What-if before launch")
            st.write("No launch-week, marketing or colour change is predicted to raise demand by 2% or more. Keep the plan.")
    left, right = st.columns(2)
    with left:
        st.subheader("Main drivers")
        d = t["drivers"].query("sku_id == @sku")[["feature", "value", "effect_pct"]]
        st.dataframe(d.round(1), hide_index=True, width="stretch")
        st.caption("SHAP contribution of each attribute to the 8-week total, as % change vs the average SKU. Not causal.")
    with right:
        st.subheader("Cluster split")
        st.dataframe(t["allocation"].query("sku_id == @sku")[["cluster_id", "packs", "units"]], hide_index=True, width="stretch")
        st.caption("Day-0 units allocated by the analogues' cluster mix; RESERVE is the part not bought until week-1 sales are seen."
                   if two_step else "80% allocated by the analogues' cluster mix; RESERVE is the 20% held back for replenishment.")
    w = t["watchlist"].set_index("sku_id").loc[sku]
    st.write(f"Watchlist rank **{w['rank']} of {len(orders)}** · {w.reasons}")

with watch_tab:
    st.subheader("SKUs to watch after launch")
    st.dataframe(t["watchlist"].head(20).round(3), hide_index=True, width="stretch")
    st.caption("Score = predicted log error of the 8-week total, from analogue distance, range width, CatBoost vs analogue gap, "
               "sensitivity to the nearest analogue and flags. Learned on calibration launches. The signal is weak: treat it as a review order, not a risk estimate.")

with eval_tab:
    r = report["test"]
    st.subheader("Chronological backtest (2025 launches, scored once)")
    st.dataframe(pd.DataFrame({"weekly WAPE": r["wape"]}).dropna().round(4), width="stretch")
    st.dataframe(pd.DataFrame({"₹ realised cost": r["realised_cost_inr"], "fill rate": r["fill_rate"],
                               "leftover units": r["leftover_units"]}).round(3), width="stretch")
    if "two_step" in r:
        st.subheader("Innovations, scored on the same backtest")
        ts = r["two_step"]
        st.write(f"**Two-step buy:** ₹{ts['two_step_inr']:,.0f} vs ₹{ts['one_shot_inr']:,.0f} for one buy ({-ts['saving_pct']:+.1f}%).")
        st.dataframe(pd.DataFrame(r["budget"]).T.round(0), width="stretch")
    wc = output / "whatif_check.json"
    if wc.exists():
        st.write("**What-if check against the data's true rules** (no actuals used):")
        st.json(json.loads(wc.read_text()))
    st.json({"ranges": r["ranges"], "cluster_split": r.get("cluster_split_mean_abs_share_error"), "watchlist": r["watchlist"]})
    if new_eval:
        st.subheader("New-batch evaluation (hidden actuals, via evaluate.py)")
        st.json(new_eval)
    with st.expander("Model choices, festival lifts, calibration, boundaries"):
        st.json({k: report[k] for k in ("festival_lift_used", "festival_lifts", "catboost_used", "booster", "calibration", "boundaries")})
