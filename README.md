# Zenith RT-04: forecasting sales for brand-new products

A shop is about to launch 150 new products that have never been sold. How many of each will sell in the first 8 weeks, and how many should the shop buy?

For every new product this project gives:

- **A weekly forecast for weeks 1 to 8**: a middle guess (p50), plus a low (p10) and a high (p90) value, so the real sales land inside that range about 80% of the time.
- **How many to buy**, in packs of 6, balancing the cost of running out against the cost of leftover stock.
- **Why**: the product details that pushed the number up or down.
- **A watchlist**: the products the model is least sure about, so a person can check them.

This branch (`rt04-official`) builds on the original prototype on `main`. The section [What changed compared with `main`](#what-changed-compared-with-main) lists every file added or changed.

---

## Results on the organisers' data

The organisers gave a practice set: 107 past products launched between July and September 2025, with their real sales. We forecast them using only data from before July 2025, then scored the forecasts with the organisers' own `evaluate.py`.

| Model | Middle guess off by (WAPE) | Range caught real sales | **Official score** (0 to 1, higher is better) |
|---|---|---|---|
| Organisers' baseline | 44.6% | 71% of the time | 0.626 |
| **Ours** | **39.3%** | 76% of the time | **0.660** |

The official score is 60% accuracy of the middle guess, 25% whether the range catches the real sales 80% of the time, and 15% how tight the range is.

The forecast for the 150 real new products is written to `outputs/official_plus/submission/R4_predictions.csv`. The organisers' checker says it is ready to submit.

---

## How it works, in plain words

1. **Clean the data.** Put the files into one format, fix colour spellings ("gray" and "Grey" become one colour), and fill blank materials with "Unknown".
2. **Find look-alikes.** For each new product, find the 5 past products most like it: same category, similar price, same brand tier, launched in a similar month, and so on.
3. **Guess the total.** A CatBoost model predicts total 8-week sales from the product's details plus what its look-alikes sold.
4. **Spread it over 8 weeks.** The look-alikes' week-by-week pattern, mixed a little with the usual pattern for the category, shares that total out across the weeks.
5. **Add festivals.** Weeks with Diwali, Navratri, sales and so on get a boost learned from past launches.
6. **Allow for growth.** Sales grow year on year (about 8% here), so forecasts are nudged up for products launching later.
7. **Set the range.** The low/high range is set so that, on past products the model never trained on, it caught the real sales 80% of the time. Products whose look-alikes disagree get a wider range.
8. **Decide the buy.** Choose the quantity with the lowest expected cost: running out is expensive for premium items, leftovers are expensive for cheap ones. Round to packs of 6.

### How we kept the test fair

- Data is always split by **launch date**, never at random, so the model is always predicting the future from the past.
- When we score a period, the model can only use look-alikes that launched **before** that period started.
- Every setting is chosen on earlier data. The scored period is used once, at the end.

---

## Experiment: does our own made-up data help?

Before the organisers' data arrived, we built a synthetic dataset of 12,000 made-up products (`data_generator/make_data.py`). We tested whether mixing it in helps when real data is scarce.

- We cut the organisers' 1,050 past products into 5 slices by launch date (about 210 each).
- **Model A** learned from our made-up data plus one real slice. **Model B** learned from the real slice only.
- Both forecast the other 4 slices. We repeated this for all 5 slices.

| Trained on | Average official score |
|---|---|
| **B: one real slice only** | **0.626** |
| A: made-up data + one real slice | 0.547 |
| Organisers' simple method, one real slice | 0.474 |

**B won all 5 rounds.** There are about 50 made-up products for every real one, so they crowd out the real ones. Their sales also follow our invented rules, not real shoppers. **Decision: the final model uses real data only.** Code: `transfer_experiment.py`.

---

## Set up (Windows, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Data is **not** in this repo (the `data/` folder is ignored). Put the organisers' folder `R4_New_Product_Demand_Forecasting/` next to this repo folder, so it sits at `../R4_New_Product_Demand_Forecasting/`.

## Run on the organisers' data

Run these from the repo folder, one after another:

```powershell
.\.venv\Scripts\python.exe -m zenith convert --format official --source ../R4_New_Product_Demand_Forecasting/data --data data/official
.\.venv\Scripts\python.exe -m zenith backtest --data data/official --output outputs/official_knn --boundaries boundaries_official.json
.\.venv\Scripts\python.exe -m zenith backtest-plus --data data/official --output outputs/official_plus --boundaries boundaries_official.json --workers 7
.\.venv\Scripts\python.exe -m zenith predict-plus --data data/official --output outputs/official_plus --workers 7
.\.venv\Scripts\python.exe -I ../R4_New_Product_Demand_Forecasting/evaluate.py --submission outputs/official_plus/dev/R4_dev_predictions.csv --truth ../R4_New_Product_Demand_Forecasting/data/dev_truth.csv
```

| Step | What it does | Time |
|---|---|---|
| `convert` | Cleans the organisers' files into `data/official/` | seconds |
| `backtest` | Picks how many look-alikes to use (5) | about 1 min |
| `backtest-plus` | Builds the full model on past launches and scores the practice window | about 10 min the first time, cached after |
| `predict-plus` | Forecasts the 150 new products and writes `outputs/official_plus/submission/` | a few minutes |
| `evaluate.py` | The organisers' scorer on the practice set | seconds |

Then:

- **Dashboard:** `$env:ZENITH_PLUS_DIR="outputs/official_plus"; .\.venv\Scripts\python.exe -m streamlit run app_plus.py`
- **Check the file format:** `.\.venv\Scripts\python.exe -m zenith check-submission --data data/official --output outputs/official_plus`
- **Build the submission zip:** `.\.venv\Scripts\python.exe package_submission.py --team <TEAM_ID> --output outputs/official_plus --data data/official`
- **Tests:** `.\.venv\Scripts\python.exe -m zenith demo`, then `.\.venv\Scripts\python.exe -m pytest -q`

### Run on our made-up data instead

```powershell
python data_generator/make_data.py
.\.venv\Scripts\python.exe -m zenith convert --source data_generator --data data/rt04
.\.venv\Scripts\python.exe -m zenith backtest --data data/rt04 --output outputs/rt04_knn
.\.venv\Scripts\python.exe -m zenith backtest-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe -m zenith predict-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe evaluate.py --actuals data_generator/actuals_new_HIDDEN.csv
```

---

## What changed compared with `main`

`main` had the original prototype: look-alike forecasting (`zenith/model.py`), ranges, ordering, a Streamlit dashboard (`app.py`) and a synthetic demo. All of it is still here and still works (`python -m zenith demo`, `streamlit run app.py`).

### Added: the full model

| File | What it does |
|---|---|
| `zenith/hybrid.py` | The full model: look-alikes + CatBoost total + weekly shape, festivals, growth nudge, 80% ranges, buy quantities, drivers, watchlist, and the submission files. Runs as `backtest-plus` and `predict-plus`. |
| `zenith/saffron.py` | Converts the organisers' data pack (`convert --format official`) |
| `zenith/rt04.py` | Converts our synthetic data and estimates the sales lost when products sold out |
| `zenith/festivals.py` | Learns how much each festival lifts each category |
| `zenith/buying.py` | Buy plans: buy-then-reorder after week 1, and buying within a fixed budget |
| `zenith/scoring.py` | The official score formula and the 6 submission format rules. Matches the organisers' scorer to 4 decimals. |
| `boundaries_official.json` | Date cut-offs for the organisers' data: tuning from Jul 2024, calibration from Jan 2025, practice window Jul to Sep 2025 |

### Added: tools

| File | What it does |
|---|---|
| `app_plus.py` | Dashboard for the full model |
| `evaluate.py` | Scores forecasts on our synthetic data. The only file allowed to read the hidden real sales. |
| `package_submission.py` | Checks the format, then builds `dist/<team>_R4.zip` (README, submission files, code) |
| `SUBMISSION_README.md` | The README that goes inside the zip |
| `pick_demo.py` | Picks 3 good example products for a live demo |
| `whatif.py` | "What if we launch a week later / add marketing / change colour?" per product |
| `data_generator/make_data.py` | Makes the synthetic dataset (numpy only) |
| `tests/test_dashboard_plus.py` | Tests for the new dashboard |

### Added: experiments (each one tests one idea fairly; none is needed to run the model)

| File | Question it answers |
|---|---|
| `transfer_experiment.py` | Does our made-up data help? **No**, see above. |
| `search_weights.py` | Which product details matter most when finding look-alikes? |
| `upgrade_experiment.py` | Do 8 suggested upgrades help? Only the shape mix did, so only it was kept. |
| `feature_experiment.py` | Do extra features or different CatBoost settings help? |
| `two_step_experiment.py` | Does buying in two steps (reorder after week 1) save money? |
| `watch_experiment.py` | Does the watchlist really flag the products the model gets wrong? |
| `ceiling.py` | The best score possible on our synthetic data, as a reference |
| `compare_models.py` | One table comparing the models' results |
| `visuelle_adapter.py` | Converts the public VISUELLE 2.0 fashion dataset into our format |

### Changed

| File | Change |
|---|---|
| `zenith/model.py` | `predict` takes an optional cut-off date, so a scored period only uses look-alikes launched before it (keeps the test fair) |
| `zenith/__main__.py` | New commands `backtest-plus`, `predict-plus`, `check-submission`; new options `--format official`, `--boundaries`, `--workers`, `--submission` |
| `zenith/pipeline.py` | Accepts the actual-sales column under the name `actual_units` as well as `units` |
| `requirements.txt` | Added `catboost` and `scikit-learn` |
| `.gitignore` | Ignores `data/`, `dist/`, generated CSVs and editor files |

### Moved

- The old `README.md` is now `docs/PROTOTYPE_README.md`. Nothing was deleted.

---

## Folder map

```
zenith/              the model code (prototype + full model)
tests/               pytest tests
data_generator/      makes synthetic data
docs/                technical notes and the prototype's README
*.py (top level)     dashboard, scorers, packaging, experiments
data/, outputs/      created when you run it; not in git
```
