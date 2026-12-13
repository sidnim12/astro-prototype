"""Generate a synthetic RT-04 dataset shaped like the brief.

  - past products (SKUs, default 12,000) with weekly sales over 3 years, Jan 2023 to Dec 2025
  - new products (default 150) launching in 2026, with hidden actuals for scoring
  - a festival calendar and 5 store clusters

Demand comes from a hidden "true world" (attribute effects, seasonality, launch-curve
archetypes, festival lifts, noise). The models never see those rules; they must learn
them from the CSVs. Recorded past sales are capped by stock, so stock-outs hide demand,
as in real retail data.

Run:  python make_data.py                 (12,000 past SKUs, the default)
      python make_data.py --n-hist 1200     (the brief's 1,200)
Needs numpy only.
"""
import math, os
from datetime import date, timedelta
import argparse, csv
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--n-hist", type=int, default=12000)
ap.add_argument("--n-new", type=int, default=150)
ap.add_argument("--seed", type=int, default=2026)
ARGS = ap.parse_args()
rng = np.random.default_rng(ARGS.seed)

# ------------------------------------------------------------------ schema
CATS = ["Tops", "Bottoms", "Dresses", "Outerwear", "Footwear", "Accessories"]
SUBS = {"Tops": ["T-shirts", "Shirts", "Sweaters"], "Bottoms": ["Jeans", "Chinos", "Shorts"],
        "Dresses": ["Casual dresses", "Party dresses", "Kurtas"], "Outerwear": ["Jackets", "Hoodies", "Coats"],
        "Footwear": ["Sneakers", "Sandals", "Formal shoes"], "Accessories": ["Bags", "Belts", "Caps"]}
COLOURS = ["Black", "White", "Navy", "Grey", "Red", "Olive", "Beige", "Pink"]
MAT_BY_CAT = {"Tops": ["Cotton", "Linen", "Polyester", "Wool"], "Bottoms": ["Denim", "Cotton", "Linen", "Polyester"],
              "Dresses": ["Cotton", "Linen", "Polyester"], "Outerwear": ["Wool", "Polyester", "Denim", "Leather", "Cotton"],
              "Footwear": ["Leather", "Polyester", "Cotton"], "Accessories": ["Leather", "Cotton", "Polyester"]}
PRICE = ["Entry", "Value", "Mid", "Premium"]
PRICE_RANGE = [(199, 449), (449, 799), (999, 1799), (2299, 4499)]   # MRP in Rs per band
TIER = ["Private label", "National", "Designer"]
CLUSTERS = [("CL1", "Metro flagship", 18), ("CL2", "Metro mall", 42), ("CL3", "Tier-2 city", 55),
            ("CL4", "Tier-3 town", 38), ("CL5", "High street", 27)]

# ------------------------------------------------------------------ hidden true world
cat_eff = dict(Tops=.30, Bottoms=.15, Dresses=-.10, Outerwear=-.05, Footwear=-.15, Accessories=-.30)
sub_eff = {s: float(rng.normal(0, .22)) for c in CATS for s in SUBS[c]}
col_eff = dict(Black=.15, White=.10, Navy=.08, Grey=0., Red=-.12, Olive=-.18, Beige=-.05, Pink=-.15)
mat_eff = dict(Cotton=.08, Denim=.05, Linen=-.05, Wool=-.08, Polyester=0., Leather=-.10)
price_eff, tier_eff = [.45, .20, 0., -.45], [-.15, .05, .15]
SEASON = {"Jackets": (11, .45), "Hoodies": (11, .35), "Coats": (12, .5), "Sweaters": (12, .4), "Shorts": (4, .35),
          "Sandals": (4, .35), "Kurtas": (10, .3), "Party dresses": (10, .25)}
ARCH = np.array([[.20, .19, .15, .12, .10, .09, .08, .07],   # fast burn
                 [.11, .13, .13, .13, .13, .13, .12, .12],   # steady
                 [.06, .08, .11, .13, .15, .16, .16, .15]])  # slow build
LIFE_WEEKS = 20          # weeks 9-20 decay after the 8-week launch window


def season(sub, mat, month):
    peak, amp = SEASON.get(sub, (6, .06))
    e = amp * math.cos(2 * math.pi * (month - peak) / 12)
    if mat == "Linen":
        e += .2 * math.cos(2 * math.pi * (month - 5) / 12)
    if mat == "Wool":
        e += .15 * math.cos(2 * math.pi * (month - 12) / 12)
    return e


def true_loglevel(r):
    p, t = PRICE.index(r["price_band"]), TIER.index(r["brand_tier"])
    return (6.55 + cat_eff[r["category"]] + sub_eff[r["sub_category"]] + col_eff[r["colour"]] + mat_eff[r["material"]]
            + price_eff[p] + tier_eff[t] + .35 * r["marketing_flag"] + season(r["sub_category"], r["material"], r["launch_month"])
            + (.2 if (p == 3 and t == 2) else 0) + (-.3 if (p == 0 and t == 2) else 0))


def noise_sd(r):
    if r["colour"] in ("Pink", "Olive", "Red") or r["brand_tier"] == "Designer":
        return .45
    if r["colour"] in ("Black", "White", "Navy", "Grey") and r["brand_tier"] == "Private label":
        return .20
    return .30


def arch_probs(r):
    f = -.2 + .9 * r["marketing_flag"] + .5 * (r["brand_tier"] == "Designer") + .4 * (r["sub_category"] in ("Party dresses", "Sneakers"))
    st = .2 + .6 * (r["colour"] in ("Black", "White", "Navy", "Grey")) + .5 * (r["sub_category"] in ("T-shirts", "Jeans", "Chinos", "Belts"))
    sl = .5 * (r["price_band"] == "Premium") + .4 * (r["category"] in ("Footwear", "Outerwear"))
    z = np.array([f, st, sl])
    p = np.exp(z - z.max())
    return p / p.sum()


# ------------------------------------------------------------------ festival calendar
FEST = {"Sankranti": ([date(2023, 1, 14), date(2024, 1, 15), date(2025, 1, 14), date(2026, 1, 14)], 1.10),
        "Republic Day": ([date(y, 1, 26) for y in range(2023, 2027)], 1.10),
        "Holi": ([date(2023, 3, 8), date(2024, 3, 25), date(2025, 3, 14), date(2026, 3, 4)], 1.12),
        "Eid al-Fitr": ([date(2023, 4, 22), date(2024, 4, 11), date(2025, 3, 31), date(2026, 3, 20)], 1.10),
        "Independence Day": ([date(y, 8, 15) for y in range(2023, 2027)], 1.12),
        "Onam": ([date(2023, 8, 29), date(2024, 9, 15), date(2025, 9, 5), date(2026, 8, 26)], 1.05),
        "Dussehra": ([date(2023, 10, 24), date(2024, 10, 12), date(2025, 10, 2), date(2026, 10, 20)], 1.25),
        "Diwali": ([date(2023, 11, 12), date(2024, 11, 1), date(2025, 10, 20), date(2026, 11, 8)], 1.60),
        "Christmas": ([date(y, 12, 25) for y in range(2023, 2027)], 1.20),
        "New Year": ([date(y, 1, 1) for y in range(2023, 2028)], 1.15)}
WEEK0 = date(2023, 1, 2)                       # a Monday
ALL_WEEKS = [WEEK0 + timedelta(weeks=k) for k in range(52 * 5 + 10)]   # 2023 to early 2028
LIFT, NAMES = {}, {}
for mon in ALL_WEEKS:
    m, names = 1.0, []
    for name, (dates, mult) in FEST.items():
        for d in dates:
            if mon <= d < mon + timedelta(days=7):
                m *= mult; names.append(name)
            if name == "Diwali" and mon <= d - timedelta(days=7) < mon + timedelta(days=7):
                m *= 1.30; names.append("Pre-Diwali")
    LIFT[mon], NAMES[mon] = m, names

# ------------------------------------------------------------------ products


def make_products(n, start, end, prefix):
    rows, span = [], (end - start).days // 7
    for _ in range(n):
        c = CATS[rng.choice(6, p=[.24, .2, .14, .14, .14, .14])]
        pb, tr = int(rng.choice(4, p=[.2, .35, .3, .15])), int(rng.choice(3, p=[.4, .4, .2]))
        if tr == 2 and rng.random() < .5:
            pb = max(pb, 2)
        wk = start + timedelta(weeks=int(rng.integers(span + 1)))
        lo, hi = PRICE_RANGE[pb]
        mrp = int(round(rng.uniform(lo, hi) / 50) * 50 - 1)
        rows.append(dict(category=c, sub_category=SUBS[c][rng.integers(3)], colour=COLOURS[rng.integers(8)],
                         material=MAT_BY_CAT[c][rng.integers(len(MAT_BY_CAT[c]))], price_band=PRICE[pb], mrp_inr=mrp,
                         brand_tier=TIER[tr], launch_date=wk, launch_month=wk.month, marketing_flag=int(rng.random() < .3)))
    rows.sort(key=lambda r: r["launch_date"])
    for i, r in enumerate(rows):
        r["sku_id"] = f"{prefix}{i + 1:05d}"
    return rows


def demand_paths(r):
    """True weekly demand for LIFE_WEEKS weeks, plus the cluster mix."""
    L = math.exp(true_loglevel(r) + rng.normal(0, noise_sd(r)))
    shape8 = rng.dirichlet(ARCH[rng.choice(3, p=arch_probs(r))] * 80)
    decay = shape8[-1] * (rng.uniform(.80, .90) ** np.arange(1, LIFE_WEEKS - 7))
    shape = np.concatenate([shape8, decay])
    weeks = [r["launch_date"] + timedelta(weeks=w) for w in range(LIFE_WEEKS)]
    mu = L * shape * np.array([LIFT[w] for w in weeks])
    dem = rng.poisson(rng.gamma(20, mu / 20))
    p, t = PRICE.index(r["price_band"]), TIER.index(r["brand_tier"])
    z = np.array([0., .2, .3, .1, 0.]) + np.array([.5, .2, -.2, -.5, 0.]) * (p - 1.5) / 1.5 \
        + np.array([.4, .1, -.1, -.4, 0.]) * (t - 1) + rng.normal(0, .25, 5)
    mix = np.exp(z) / np.exp(z).sum()
    return weeks, dem, mix


hist = make_products(ARGS.n_hist, date(2023, 1, 2), date(2025, 11, 3), "H")   # last launch still has 8 full weeks
new = make_products(ARGS.n_new, date(2026, 1, 5), date(2026, 10, 26), "N")
HIST_END = date(2025, 12, 29)   # last week of recorded history

# ------------------------------------------------------------------ past sales (capped by stock)
sales, cluster_rows, units8_all, stocked_out = [], [], [], 0
for r in hist:
    weeks, dem, mix = demand_paths(r)
    # the buyer's opening order: a noisy guess of launch demand; one top-up at week 6 if selling fast
    stock = int(math.exp(true_loglevel(r) + rng.normal(0, .30)) * 1.45)
    units8, out8 = 0, False
    for w, (wk, d) in enumerate(zip(weeks, dem)):
        if wk > HIST_END:
            break
        if w == 5 and stock < 0.25 * sum(dem[:5]) and rng.random() < .5:
            stock += int(0.6 * sum(dem[:5]))
        sold = int(min(d, stock))
        stock -= sold
        if w < 8:
            units8 += sold
            out8 = out8 or stock == 0
        sales.append((r["sku_id"], wk, w + 1, sold, stock))
    units8_all.append(units8); stocked_out += out8
    for (cid, _, _), u in zip(CLUSTERS, rng.multinomial(units8, mix)):
        cluster_rows.append((r["sku_id"], cid, int(u)))

# ------------------------------------------------------------------ new products: hidden actuals (true demand, weeks 1-8)
actuals = []
for r in new:
    weeks, dem, mix = demand_paths(r)
    for w in range(8):
        actuals.append((r["sku_id"], weeks[w], w + 1, int(dem[w])))

# ------------------------------------------------------------------ light real-world mess: ~1% missing colour / material
for col in ("colour", "material"):
    for i in rng.choice(len(hist), max(1, len(hist) // 100), replace=False):
        hist[i][col] = ""


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


COLS = ["sku_id", "category", "sub_category", "colour", "material", "price_band", "mrp_inr", "brand_tier",
        "launch_date", "launch_month", "marketing_flag"]
write("products_history.csv", COLS, [[r[c] for c in COLS] for r in hist])
write("products_new.csv", COLS, [[r[c] for c in COLS] for r in new])
write("sales_weekly_history.csv", ["sku_id", "week_start", "week_since_launch", "units_sold", "closing_stock"], sales)
write("sales_by_cluster_history.csv", ["sku_id", "cluster_id", "units_sold_wk1_8"], cluster_rows)
write("actuals_new_HIDDEN.csv", ["sku_id", "week_start", "week_since_launch", "actual_units"], actuals)
write("festival_calendar.csv", ["week_start", "festivals"], [(w, "; ".join(NAMES[w])) for w in ALL_WEEKS if NAMES[w]])
write("store_clusters.csv", ["cluster_id", "cluster_name", "n_stores"], CLUSTERS)

# ------------------------------------------------------------------ summary
u = np.array(units8_all)
print(f"past products: {len(hist):,}, weekly sales rows: {len(sales):,}, weeks {min(s[1] for s in sales)} to {max(s[1] for s in sales)}")
print(f"new products: {len(new)}, hidden actual rows: {len(actuals)}")
print(f"8-week units per past SKU: P10 {np.percentile(u, 10):.0f}, median {np.median(u):.0f}, P90 {np.percentile(u, 90):.0f}")
print(f"past SKUs that stocked out within 8 weeks: {stocked_out / len(hist):.0%}")
