# RT-04: first 8 weeks of demand for new SKUs

For each new SKU this project gives a weekly forecast for weeks 1–8 (p10 / p50 / p90, national), a buy quantity, the attributes that drove the number, and a list of the SKUs it is least sure about.

## What is in this zip
| Path | What it is |
|---|---|
| `submission/R4_predictions.csv` | Scored file: one row per SKU × week 1–8, national units, `p10 ≤ p50 ≤ p90` |
| `submission/R4_cluster_allocation.csv` | Stretch: 8-week buy per SKU per store cluster (`sku_id, cluster_id, buy_qty`) |
| `submission/R4_buy_plan.csv` | Buy quantity per SKU, with the stock-out and markdown cost used |
| `FULL_CODE/` | All code: pipeline (`zenith/`), dashboard (`app_plus.py`), scorer (`evaluate.py`), experiments, tests |

## Setup (Python 3.11)
```powershell
cd FULL_CODE
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Data is not in the zip. Put the CSV files in `FULL_CODE/../data/` (the folder above `FULL_CODE`), then convert them:
```powershell
.\.venv\Scripts\python.exe -m zenith convert --source ../data --data data/rt04
```

## Run
```powershell
.\.venv\Scripts\python.exe -m zenith backtest --data data/rt04 --output outputs/rt04_knn
.\.venv\Scripts\python.exe -m zenith backtest-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe -m zenith predict-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe -m zenith check-submission --data data/rt04 --output outputs/rt04_plus
.\.venv\Scripts\python.exe -m streamlit run app_plus.py
```
1. `backtest` picks the number of analogues (k) on the tuning launches.
2. `backtest-plus` builds the full model on past launches only, then scores held-out launches with the official formula. Results: `outputs/rt04_plus/plus_backtest.json` (`test.official_score`), plus `outputs/rt04_plus/dev/R4_dev_predictions.csv` and `dev_truth.csv`.
3. `predict-plus` forecasts the new SKUs and writes `outputs/rt04_plus/submission/`.
4. `check-submission` runs the brief's format rules.
5. `streamlit` opens the buyer dashboard.

The first `backtest-plus` takes about 10 minutes on 7 cores. Later runs use the cache.

## Method
1. **Convert and uncensor.** Map the files to one format. Mark stock-out weeks and estimate the demand lost in them, so the model learns demand, not stock-capped sales.
2. **Analogues.** Find the k most similar past launches by attribute distance (category, sub-category, material, colour, price band, brand tier, price, marketing, launch month).
3. **Level and shape.** CatBoost predicts the 8-week total from attributes plus analogue summaries. The analogue curve, blended toward the category's festival-aware shape, spreads that total over weeks 1–8.
4. **Festivals.** Lifts by festival and category, learned only from past launches.
5. **Ranges.** Per-SKU conformal intervals in log space, scaled by how much the SKU's analogues disagree. Calibrated to cover 80%, the brief's target.
6. **Buy.** Newsvendor in rupees per price band, rounded to case packs of 6. Two-step option: buy part on day 0 and reorder after week 1.
7. **Explain and watch.** SHAP drivers per SKU. A watchlist score learned from past misses, with plain-language reasons.

## Honest validation
- All splits are by launch date, never random. The data is split into tuning, then calibration, then test.
- Each scored launch uses only analogues launched before its window starts. The pool is frozen at the window start, so the model never sees a launch from inside the scored window.
- Every setting is chosen on the tuning or calibration launches. The test window is scored once.

## Costs we assume (₹ per unit: stock-out / markdown)
| Price band | Stock-out | Markdown |
|---|---|---|
| Entry | 105 | 160 |
| Value | 225 | 140 |
| Mid | 780 | 228 |
| Premium | 2,250 | 360 |

A reorder unit costs 25% more than the markdown cost and arrives in week 3. Unmet demand is lost.
