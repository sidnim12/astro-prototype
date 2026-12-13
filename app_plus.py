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

ACCENT = "#3b82f6"
st.set_page_config(page_title="Zenith · Launch buyer", page_icon=":material/inventory_2:", layout="wide")
output = Path(os.environ.get("ZENITH_PLUS_DIR", "outputs/rt04_plus"))
if not (output / "orders_plus.csv").exists():
    st.title("Launch buyer")
    st.info("No forecasts yet. Run `python -m zenith backtest-plus`, then `python -m zenith predict-plus`.")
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


def num(label, fmt="%,d"):
    return st.column_config.NumberColumn(label, format=fmt)


def rupees(x):
    return f"₹{x / 1e5:,.1f} lakh" if x < 1e7 else f"₹{x / 1e7:,.2f} crore"


METHOD_NAMES = {"category_average": "Category average", "knn_plain": "Look-alikes", "knn_festival": "Look-alikes + festivals",
                "hybrid_catboost": "Look-alikes + CatBoost", "chosen_before_level_fix": "Before growth correction",
                "chosen": "Final model", "newsvendor_inr_packs": "Cost-based buy (ours)",
                "point_forecast_packs": "Buy the forecast", "knn_1to1_newsvendor (teammate)": "Prototype buy (main branch)",
                "category_average_packs": "Category average"}

FEATURES = {"knn_log_total": "Look-alikes' sales", "baseline_log_total": "Category average sales", "knn_distance": "Look-alike distance",
            "top_distance": "Nearest look-alike distance", "planned_marketing": "Planned marketing", "price_band": "Price band",
            "brand_tier": "Brand tier", "subcategory": "Type"}


def driver_rows(d):
    """Readable attribute names and values: log totals back to units, numbers rounded."""
    def value(f, v):
        try:
            x = float(v)
        except ValueError:
            return str(v).replace("_", " ")
        if f.endswith("log_total"):
            return f"{np.expm1(x):,.0f} units"
        if f == "price":
            return f"₹{x:,.0f}"
        return f"{x:,.2f}" if abs(x) < 10 else f"{x:,.0f}"
    return d.assign(value=[value(f, v) for f, v in zip(d.feature, d.value)],
                    feature=[FEATURES.get(f, f.replace("_", " ").capitalize()) for f in d.feature])


t, report, new_eval = load(str(output), (output / "orders_plus.csv").stat().st_mtime_ns)
orders = t["orders_plus"]
two_step = "day0_units" in orders.columns
attrs = t["new_skus"].set_index("sku_id")

st.title("Launch buyer")
st.caption(f"{report['data_source']} · {len(orders)} new products · ranges are 80% (p10–p90) · costs in ₹")

plan_tab, sku_tab, budget_tab, watch_tab, eval_tab = st.tabs(["Buy plan", "Product", "Budget", "Watchlist", "Backtest"])

# ------------------------------------------------------------------ buy plan
with plan_tab:
    c = st.columns(4)
    c[0].metric("New products", len(orders))
    c[1].metric("Expected sales, 8 weeks", f"{orders.forecast_total.sum():,.0f}")
    if two_step:
        c[2].metric("Buy now", f"{orders.day0_units.sum():,}", f"of {orders.order_units.sum():,} in one buy", delta_color="off", delta_arrow="off",
                    help=f"The rest is reordered after week-1 sales are seen. The reorder arrives in week {ARRIVAL}.")
        c[3].metric("Expected cost", rupees(orders.expected_cost_two_step_inr.sum()),
                    f"{orders.expected_cost_two_step_inr.sum() / orders.expected_cost_inr.sum() - 1:+.0%} vs one buy",
                    delta_color="inverse", help="Expected stock-out plus leftover cost over 8 weeks.")
    else:
        c[2].metric("Buy now", f"{orders.order_units.sum():,}")
        c[3].metric("Expected cost", rupees(orders.expected_cost_inr.sum()))

    view = t["new_skus"][["sku_id", "category", "subcategory", "price_band", "launch_date"]].merge(
        orders[["sku_id", "forecast_total", "lower_total", "upper_total", "order_units"] + (["day0_units"] if two_step else [])],
        on="sku_id")
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "sku_id": "Product", "category": "Category", "subcategory": "Type", "price_band": "Price band",
        "launch_date": "Launch", "forecast_total": num("Forecast", "%,.0f"), "lower_total": num("Low (p10)", "%,.0f"),
        "upper_total": num("High (p90)", "%,.0f"), "order_units": num("One-buy qty"), "day0_units": num("Buy now")})

    files = ("orders_plus", "forecasts_plus", "allocation", "drivers", "watchlist")
    d = st.columns([1, 1, 3])
    d[0].download_button("Download buy plan", (output / "orders_plus.csv").read_bytes(), "orders_plus.csv", "text/csv",
                         icon=":material/download:", type="primary", key="dl_orders_plus", width="stretch")
    with d[1].popover("Other files", icon=":material/folder_open:", width="stretch"):
        for name in files[1:]:
            st.download_button(f"{name}.csv", (output / f"{name}.csv").read_bytes(), f"{name}.csv", "text/csv",
                               key=f"dl_{name}", width="stretch")

    with st.expander("How the buy is worked out"):
        st.markdown(
            f"- Each product's quantity balances the cost of running out against the cost of leftovers, rounded up to packs of {PACK}.\n"
            "- Costs per unit are assumptions, not learned values:\n\n"
            + "\n| Price band | Stock-out (₹/unit) | Leftover (₹/unit) |\n|---|--:|--:|\n"
            + "".join(f"| {band} | {cu:,.0f} | {co:,.0f} |\n" for band, (cu, co) in COSTS.items()) + "\n"
            + (f"- **Two steps:** part is bought now; one reorder is placed after week-1 sales are seen. It arrives in week {ARRIVAL} "
               f"and costs {PREMIUM:.0%} of the leftover cost extra per unit." if two_step else ""))

# ------------------------------------------------------------------ one product
with sku_tab:
    def label(s):
        a = attrs.loc[s]
        return f"{s} · {a.subcategory.replace('_', ' ')} · {a.price_band}"

    sku = st.selectbox("Product", orders.sku_id.tolist(), format_func=label)
    a, o = attrs.loc[sku], orders.set_index("sku_id").loc[sku]
    w = t["watchlist"].set_index("sku_id").loc[sku]
    st.caption(f"{a.category} / {a.subcategory} · {a.brand_tier} · {a.material} · {a.colour} · launches {a.launch_date} · "
               f"watchlist rank {w['rank']} of {len(orders)}")

    m = st.columns(4)
    m[0].metric("Forecast, 8 weeks", f"{o.forecast_total:,.0f}")
    m[1].metric("80% range", f"{o.lower_total:,.0f} – {o.upper_total:,.0f}")
    if two_step:
        m[2].metric("Buy now", f"{int(o.day0_units):,}", f"{o.day0_share:.0%} of {o.order_units:,}", delta_color="off", delta_arrow="off")
        m[3].metric("Held for reorder", f"{o.order_units - int(o.day0_units):,}", "decided after week 1", delta_color="off", delta_arrow="off")
    else:
        m[2].metric("Buy", f"{o.order_units:,}", f"{o.order_packs} packs", delta_color="off", delta_arrow="off")

    f = t["forecasts_plus"].query("sku_id == @sku").sort_values("launch_week")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.upper, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.lower, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(59,130,246,0.16)", name="80% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.knn_point, mode="lines", line=dict(color="#94a3b8", dash="dot", width=1.5),
                             name="Look-alikes only", hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=f.launch_week, y=f.point_forecast, mode="lines+markers", line=dict(color=ACCENT, width=2.5),
                             marker=dict(size=6), name="Forecast", hovertemplate="%{y:,.0f}"))
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified",
                      legend=dict(orientation="h", x=0, y=1.12, bgcolor="rgba(0,0,0,0)"),
                      xaxis=dict(title="Week since launch", dtick=1, showgrid=False), yaxis=dict(title="Units", rangemode="tozero"))
    st.plotly_chart(fig, width="stretch", key="sku_chart")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### What moved the forecast")
        d = t["drivers"].query("sku_id == @sku")[["feature", "value", "effect_pct"]]
        st.dataframe(driver_rows(d), hide_index=True, width="stretch", column_config={
            "feature": "Attribute", "value": "Value", "effect_pct": num("Effect", "%+.0f%%")})
        st.caption("Each attribute's push on the 8-week total compared with an average product (SHAP). Not proof of cause.")
    with right:
        st.markdown("#### Where the stock goes")
        st.dataframe(t["allocation"].query("sku_id == @sku")[["cluster_id", "packs", "units"]], hide_index=True, width="stretch",
                     column_config={"cluster_id": "Store cluster", "packs": num("Packs"), "units": num("Units")})
        st.caption("Split by the look-alikes' sales mix. RESERVE is held until week-1 sales are seen."
                   if two_step else "Split by the look-alikes' sales mix. RESERVE is held back for replenishment.")

    st.caption(f"Watchlist: {w.reasons}.")

    with st.expander("Why this quantity"):
        st.markdown(f"Running out costs ₹{o.cu:,.0f} a unit and a leftover costs ₹{o.co:,.0f}, so the buy covers demand "
                    f"{o.critical_ratio:.0%} of the time.")
        if "top_analogues" in o.index:
            st.markdown(f"Closest past launches: {o.top_analogues}. On their own they suggest {o.knn_total:,.0f} units.")

    wu = report.get("week1_update")
    if two_step and wu:
        with st.expander("Reorder after week 1"):
            upd = WeekOneUpdate(wu["a"], wu["b"], wu["sd_per_spread"], wu["pairs"])
            cu, co = COSTS.get(str(a.price_band), (1.0, 1.0))
            ratio = (cu - PREMIUM * co) / (cu + co)
            c_ = {"point": f.point_forecast.to_numpy()}
            w1 = f.point_forecast.iloc[0]
            rule = []
            for k in (.5, .75, 1.0, 1.25, 1.5):
                s1 = min(k * w1, o.day0_units)
                target = float(upd.rest_quantile(c_, s1, o.spread, ratio))
                rule.append({"Week-1 sales": f"{s1:,.0f} ({k:.0%} of forecast)",
                             "Reorder": int(PACK * np.ceil(max(target - (o.day0_units - s1), 0) / PACK))})
            st.dataframe(pd.DataFrame(rule), hide_index=True, width="stretch", column_config={"Reorder": num("Reorder (units)")})
            st.caption(f"From past launches: when week 1 sells 50% above forecast, weeks 2–8 come in about "
                       f"{1.5 ** wu['b'] - 1:.0%} higher.")

    if t["whatif"] is not None:
        with st.expander("What-if before launch"):
            wi = t["whatif"].query("sku_id == @sku")
            if len(wi):
                st.dataframe(wi[["change", "base_total", "new_total", "predicted_change_pct"]], hide_index=True, width="stretch",
                             column_config={"change": "Change", "base_total": num("Now", "%,.0f"),
                                            "new_total": num("After", "%,.0f"), "predicted_change_pct": num("Change", "%+.0f%%")})
            else:
                st.write("No launch-week, marketing or colour change is predicted to raise demand by 2% or more.")

# ------------------------------------------------------------------ budget
with budget_tab:
    if "mu_log" not in orders.columns:
        st.info("Budget planning needs `mu_log` in orders_plus.csv. Rerun `python -m zenith predict-plus`.")
    else:
        cap_pct = st.slider("Budget, as % of the full buy", 40, 100, 70, 5, format="%d%%")
        q_max = orders.order_units.to_numpy()
        cap = int(cap_pct / 100 * q_max.sum())
        params = list(zip(orders.mu_log, orders.sigma_log, orders.price_band.astype(str)))
        greedy = budget_buy(params, cap, q_max)
        flat = PACK * np.floor(q_max * cap_pct / 100 / PACK)
        cost = lambda qs: sum(expected_cost(q, *p) for q, p in zip(qs, params))
        b = st.columns(3)
        b[0].metric("Units you can buy", f"{cap:,}")
        b[1].metric("Cost if every product is cut equally", rupees(cost(flat)))
        b[2].metric("Cost with our plan", rupees(cost(greedy)), f"{cost(greedy) / cost(flat) - 1:+.1%}", delta_color="inverse")
        st.caption("Each pack goes to the product where it saves the most expected cost. Cheap products with wide ranges are cut first.")
        cut = orders[["sku_id", "price_band", "order_units"]].assign(budget_units=greedy, cut_units=q_max - greedy)
        st.dataframe(cut.sort_values("cut_units", ascending=False).head(10), hide_index=True, width="stretch", column_config={
            "sku_id": "Product", "price_band": "Price band", "order_units": num("Full buy"),
            "budget_units": num("Within budget"), "cut_units": num("Cut")})

# ------------------------------------------------------------------ watchlist
with watch_tab:
    st.caption("Products most likely to be off, to check first after launch. The signal is weak: use it as a review order, "
               "not a risk estimate.")
    st.dataframe(t["watchlist"].head(20)[["rank", "sku_id", "category", "reasons"]], hide_index=True, width="stretch",
                 column_config={"rank": st.column_config.NumberColumn("Rank", width="small"), "sku_id": "Product",
                                "category": st.column_config.TextColumn("Category", width="small"),
                                "reasons": st.column_config.TextColumn("Why", width="large")})

# ------------------------------------------------------------------ backtest
with eval_tab:
    r = report["test"]
    st.caption("Past launches held out by date and scored once, using only data from before their window.")
    sc = r.get("official_score")
    k = st.columns(4)
    if sc:
        k[0].metric("Official score", f"{sc['primary_score']:.3f}")
        k[1].metric("Weekly error (WAPE)", f"{sc['wape']:.1%}")
        k[2].metric("Range coverage", f"{sc['coverage']:.1%}", "target 80%", delta_color="off", delta_arrow="off")
    if "two_step" in r:
        k[3].metric("Two-step buy saves", f"{r['two_step']['saving_pct']:.0f}%", "vs one buy", delta_color="off", delta_arrow="off")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Forecast error by method")
        err = pd.DataFrame({"Method": [METHOD_NAMES.get(n, n) for n in r["wape"]], "WAPE": list(r["wape"].values())}).dropna()
        st.dataframe(err, hide_index=True, width="stretch", column_config={"WAPE": st.column_config.NumberColumn(format="percent")})
    with right:
        st.markdown("#### Buying rules on the same launches")
        pol = pd.DataFrame({"Rule": [METHOD_NAMES.get(n, n) for n in r["realised_cost_inr"]],
                            "Cost": [rupees(v) for v in r["realised_cost_inr"].values()],
                            "Fill rate": list(r["fill_rate"].values()), "Leftover": list(r["leftover_units"].values())})
        st.dataframe(pol, hide_index=True, width="stretch", column_config={
            "Fill rate": st.column_config.NumberColumn(format="percent"), "Leftover": num("Leftover units", "%,.0f")})

    with st.expander("All backtest details"):
        st.json({k_: r[k_] for k_ in ("two_step", "budget", "ranges", "watchlist") if k_ in r}, expanded=False)
        st.json({"cluster_split": r.get("cluster_split_mean_abs_share_error")}, expanded=False)
        wc = output / "whatif_check.json"
        if wc.exists():
            st.markdown("**What-if check against the data's true rules** (no actuals used)")
            st.json(json.loads(wc.read_text()), expanded=False)
        if new_eval:
            st.markdown("**New-batch evaluation** (hidden actuals, via evaluate.py)")
            st.json(new_eval, expanded=False)
        st.markdown("**Model choices**")
        st.json({k_: report[k_] for k_ in ("festival_lift_used", "festival_lifts", "catboost_used", "booster", "calibration",
                                           "boundaries")}, expanded=False)
