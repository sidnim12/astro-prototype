"""Buying innovations on top of the forecast.

1. Two-step buy: buy part of the stock on day 0, read week-1 sales, then reorder for weeks 3..8.
   The day-0 share is chosen per SKU by simulating every candidate against scenarios built from
   past forecast errors (calibration launches), so no fixed reserve percentage is needed.
2. Budget buy: with a cap on total units, give each next pack to the SKU where it saves the most
   expected rupees (greedy on the marginal newsvendor gain, optimal for this separable problem).

Assumptions (stated, not learned): a reorder unit costs PREMIUM x leftover cost extra (small-batch
freight), and arrives at the start of week ARRIVAL. Unmet demand is lost.
"""
from statistics import NormalDist

import numpy as np

from .hybrid import COSTS, COVERAGE, PACK

PREMIUM, ARRIVAL = 0.25, 3
PAIR_CAP = 3          # scenario errors capped at median +/- 3 robust SDs
Q0_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
_ZC = NormalDist().inv_cdf(.5 + COVERAGE / 2)


def lognormal(c, cal):
    """(mu, sigma) of log1p(8-week total), the same distribution order_for uses."""
    _, _, _, _, s_total = cal.bounds(c)
    return float(np.log1p(c["point"].sum())), float(cal.q_total * s_total / _ZC), float(s_total)


class WeekOneUpdate:
    """log1p(rest) - prior = a + b * (log1p(week-1) - prior week-1) + noise; noise sd scales with the SKU's spread."""

    def __init__(self, a, b, sd, pairs):
        self.a, self.b, self.sd = float(a), float(b), float(sd)
        p = np.asarray(pairs, float)
        # Cap each error at median +/- 3 robust SDs. A past SKU with a tiny spread can give a scale-free error of 9+,
        # which on a wide-spread SKU becomes a scenario of 10,000x the forecast and swamps the expected cost.
        med = np.median(p, axis=0)
        mad = 1.4826 * np.median(np.abs(p - med), axis=0)
        self.pairs = np.clip(p, med - PAIR_CAP * mad, med + PAIR_CAP * mad)

    @classmethod
    def fit(cls, rows, actual, spreads):
        p, act, s = np.array([c["point"] for c in rows]), np.asarray(actual, float), np.asarray(spreads, float)
        e1 = np.log1p(act[:, 0]) - np.log1p(p[:, 0])
        er = np.log1p(act[:, 1:].sum(axis=1)) - np.log1p(p[:, 1:].sum(axis=1))
        b, a = np.polyfit(e1, er, 1)
        sd = float(np.std((er - a - b * e1) / s))
        return cls(a, b, sd, np.column_stack([e1 / s, er / s]))      # pairs: scale-free scenario errors

    def rest_quantile(self, c, s1, s_total, ratio):
        p = c["point"]
        mu = np.log1p(p[1:].sum()) + self.a + self.b * (np.log1p(s1) - np.log1p(p[0]))
        return np.expm1(mu + NormalDist().inv_cdf(ratio) * self.sd * s_total)

    def scenarios(self, c, s_total):
        """Weekly demand scenarios (n x 8) from the past (week-1, rest) error pairs."""
        p = c["point"]
        d1 = np.expm1(np.log1p(p[0]) + self.pairs[:, 0] * s_total)
        rest = np.expm1(np.log1p(p[1:].sum()) + self.pairs[:, 1] * s_total)
        return np.column_stack([d1, rest[:, None] * p[1:] / max(p[1:].sum(), 1e-9)])

    def to_dict(self):
        return {"a": self.a, "b": self.b, "sd_per_spread": self.sd, "pairs": len(self.pairs),
                "premium_x_leftover_cost": PREMIUM, "reorder_arrives_week": ARRIVAL, "pair_cap_robust_sd": PAIR_CAP}


def simulate(q0, d, c, band, upd, s_total, premium=None, arrival=None):
    """Cost of buying q0 on day 0 then reordering after week 1, for weekly demand d (n x 8). Returns cost, reorder, lost, left."""
    premium = PREMIUM if premium is None else premium
    arrival = ARRIVAL if arrival is None else arrival
    cu, co = COSTS.get(band, (1.0, 1.0))
    d = np.atleast_2d(np.asarray(d, float))
    s1 = np.minimum(d[:, 0], q0)
    stock = q0 - s1
    ratio = min(max((cu - premium * co) / (cu + co), 1e-3), 1 - 1e-3)
    pre = d[:, 1:arrival - 1].sum(axis=1)                       # weeks served only from day-0 stock
    target = upd.rest_quantile(c, s1, s_total, ratio)           # what weeks 2..8 need at the reorder's critical ratio
    r = PACK * np.ceil(np.maximum(target - stock, 0) / PACK)
    lost = d[:, 0] - s1 + np.maximum(pre - stock, 0)
    stock = np.maximum(stock - pre, 0) + r
    post = d[:, arrival - 1:].sum(axis=1)
    lost = lost + np.maximum(post - stock, 0)
    left = np.maximum(stock - post, 0)
    return cu * lost + co * left + premium * co * r, r, lost, left


def plan_two_step(c, band, upd, s_total, q_one):
    """Pick the day-0 buy (share of the one-shot order) with the lowest expected cost over the scenarios."""
    d = upd.scenarios(c, s_total)
    best = None
    for f in Q0_GRID:
        q0 = PACK * round(f * q_one / PACK)
        cost, r, _, _ = simulate(q0, d, c, band, upd, s_total)
        if best is None or cost.mean() < best[1] - 1e-9:
            best = (q0, float(cost.mean()), float(r.mean()))
    return {"day0_units": int(best[0]), "day0_share": round(best[0] / max(q_one, 1), 3),
            "expected_reorder_units": best[2], "expected_cost_two_step_inr": best[1]}


# ------------------------------------------------------------------ budget-limited buying
def pack_gain(mu, sigma, band, q):
    """Expected rupees saved by adding one pack on top of q units (newsvendor marginal, lognormal demand)."""
    cu, co = COSTS.get(band, (1.0, 1.0))
    nd = NormalDist()
    gain = 0.0
    for u in range(PACK):
        x = q + u
        p_more = 1 - nd.cdf((np.log1p(x) - mu) / sigma) if x > 0 else 1.0
        gain += cu * p_more - co * (1 - p_more)
    return gain


def budget_buy(params, cap_units, q_max):
    """Greedy pack-by-pack allocation under a unit cap. params: list of (mu, sigma, band); q_max: unconstrained orders."""
    import heapq
    q = np.zeros(len(params), int)
    heap = [(-pack_gain(m, s, b, 0), i) for i, (m, s, b) in enumerate(params)]
    heapq.heapify(heap)
    used = 0
    while heap and used + PACK <= cap_units:
        g, i = heapq.heappop(heap)
        if -g <= 0 or q[i] >= q_max[i]:
            continue
        q[i] += PACK
        used += PACK
        m, s, b = params[i]
        heapq.heappush(heap, (-pack_gain(m, s, b, q[i]), i))
    return q
