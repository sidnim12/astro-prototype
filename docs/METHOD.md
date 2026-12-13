# How the forecast works

[Back to README](../README.md)

The model is in [`zenith/hybrid.py`](../zenith/hybrid.py). It runs as `backtest-plus`, which builds and scores the model on past launches, and then as `predict-plus`, which forecasts the new products.

## Pipeline

| Step | What happens | Code |
|---|---|---|
| 1. Convert | Load the source files into one format. For the organisers' pack: rename columns, merge colour spellings (`gray` → `Grey`, `navy` → `Navy Blue`, …), fill blank material with `Unknown`, sum the 6 store clusters to national weekly sales, and reduce the event calendar to one label per week. For our synthetic data: also estimate the sales lost in sold-out weeks. | `zenith/saffron.py`, `zenith/rt04.py` |
| 2. Look-alikes | For each product, find the k most similar past launches using a weighted distance over category, sub-category, material, colour, price band, brand tier, price, planned marketing and launch month. k is picked on the tuning launches (k = 5 on the organisers' data). | `zenith/model.py`, `zenith/features.py` |
| 3. Total | CatBoost predicts log(1 + 8-week total) from the product's attributes plus summaries of its look-alikes. It is kept only if it beats the look-alikes alone on the calibration launches. | `zenith/hybrid.py` |
| 4. Weekly shape | The look-alikes' week-by-week curve, blended a little toward the category's average curve, spreads the total over weeks 1–8. | `zenith/hybrid.py` |
| 5. Festivals | A lift per festival and category, learned from past launches only, is applied to the weeks it covers. | `zenith/festivals.py` |
| 6. Growth | Sales drift up year on year. A growth rate is fitted on launches before calibration and applied to later launches. The level correction is picked on calibration launches from three options: none, growth only, or growth plus a constant. On the organisers' data it picked growth only. | `LevelFix` in `zenith/hybrid.py` |
| 7. Ranges | Split-conformal intervals in log space, scaled per product by how much its look-alikes disagree, calibrated to an 80% target (p10–p90). | `zenith/hybrid.py` |
| 8. Buy | Newsvendor quantity in rupees per price band, rounded up to packs of 6. Optional two-step plan: buy part now and reorder after week 1. Optional budget cap: packs go wherever they save the most expected cost. | `zenith/hybrid.py`, `zenith/buying.py` |
| 9. Explain | SHAP drivers per product, plus a watchlist score learned from past forecast misses, each with a plain-language reason. | `zenith/hybrid.py` |

## Fair evaluation

- **Split by launch date.** Data runs in order: initial history, then tuning, then calibration, then test. Nothing is split at random. The organisers' cut-offs are in [`boundaries_official.json`](../boundaries_official.json): tuning from 2024-07-01, calibration from 2025-01-01, and the practice window 2025-07-07 to 2025-10-06.
- **Frozen look-alike pool.** A product in a scored window can only use look-alikes that finished their 8 weeks before that window started.
- **Settings chosen early.** Every setting is chosen on tuning or calibration launches. The scored window is used once, at the end.
- **One reader of the answers.** On our synthetic data, only [`evaluate.py`](../evaluate.py) reads the hidden actuals, and only after the forecasts are saved.

## Scoring

[`zenith/scoring.py`](../zenith/scoring.py) re-implements the organisers' formula. It matches their `evaluate.py` to 4 decimals.

```
primary = 0.60 · (1 − min(WAPE, 1))
        + 0.25 · (1 − |coverage − 0.80| / 0.80)
        + 0.15 · (1 − min(SIS / 4, 1))
```

| Term | Meaning |
|---|---|
| WAPE | Total absolute error of the p50 forecast, divided by total actual sales |
| Coverage | Share of product-weeks where the actual falls inside p10–p90. Too wide is penalised as much as too narrow. |
| SIS | Winkler interval score (α = 0.2): range width plus 10 × how far a miss falls outside it, averaged and divided by mean actual sales |

`check_submission` applies the brief's six format rules:

1. All required columns are present.
2. `week_number` is a whole number from 1 to 8.
3. No duplicate (`sku_id`, `week_number`) rows.
4. p10, p50 and p90 are numbers ≥ 0.
5. `p10 ≤ p50 ≤ p90` in every row.
6. Every new product has all 8 weeks. Missing product-weeks are scored as 0.

## Buying costs

These are assumptions, not learned values: ₹ per unit, stock-out cost / leftover cost.

| Price band | Stock-out | Leftover |
|---|---|---|
| Entry | 105 | 160 |
| Value | 225 | 140 |
| Mid | 780 | 228 |
| Premium | 2,250 | 360 |

A reorder unit costs an extra 25% of the leftover cost and arrives at the start of week 3. Unmet demand is lost.

The two-step plan simulates demand by replaying past forecast errors (week 1 and weeks 2–8), each scaled to the product's own uncertainty. Each past error is capped at the median ± 3 robust standard deviations. Without the cap, one past product with a very narrow range produced scenarios of 10,000× the forecast on the organisers' data, and the expected two-step cost came out 10× the one-shot cost.
