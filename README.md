# Zenith RT-04

**First-8-week demand forecasts for retail products with no sales history.**

[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/model-CatBoost-FFCC00)](https://catboost.ai/)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

A buyer has 150 new products about to launch. For each one, Zenith answers four questions:

- **How much will sell?** A week-by-week forecast for weeks 1–8, with an 80% range (p10 / p50 / p90).
- **How much should we buy?** A cost-based quantity in packs of 6, with an optional reorder after week 1.
- **Why?** The attributes that pushed the forecast up or down.
- **Which forecasts should a person check?** A watchlist ranked by how likely the forecast is to be wrong.

Built for problem RT-04 of the Zenith 2K26 hackathon. It runs on the organisers' data pack and on our own synthetic data.

![Batch view: 150 new products with 8-week forecasts, ranges and buy quantities](docs/assets/screenshots/dashboard-batch.png)

## Results

Scored with the organisers' `evaluate.py` on their practice set: 107 products launched July to September 2025, forecast using only data from before July 2025.

| | Official score ↑ | WAPE ↓ | 80% range coverage | Bias |
|---|---|---|---|---|
| Organisers' baseline | 0.626 | 44.6% | 71.4% | −17.9% |
| **Zenith** | **0.660** | **39.3%** | 75.8% | −3.0% |

The official score combines forecast error (60%), range coverage against the 80% target (25%) and range tightness (15%). See [docs/METHOD.md](docs/METHOD.md#scoring).

## Dashboard

| | |
|---|---|
| ![Product view with the weekly forecast and its 80% range](docs/assets/screenshots/dashboard-sku.png) | ![Main drivers and store-cluster split for one product](docs/assets/screenshots/dashboard-drivers.png) |
| **Product view.** Weekly forecast, 80% range, the look-alike-only forecast for comparison, and the two-step buy. | **Drivers and cluster split.** What raised or lowered this forecast, and how the buy is spread across store clusters. |
| ![Budget limit: packs go where they save the most expected cost](docs/assets/screenshots/dashboard-budget.png) | ![Watchlist of products to check after launch](docs/assets/screenshots/dashboard-watchlist.png) |
| **Budget limit.** With less money than the ideal buy, packs go where they save the most expected cost. That beats cutting every product equally. | **Watchlist.** Products most likely to be off, each with a reason. |

<sub>Screenshots show the synthetic-data run.</sub>

## How it works

```mermaid
flowchart LR
    A[Product attributes] --> B[5 most similar<br/>past launches]
    B --> C[CatBoost predicts<br/>8-week total]
    B --> D[Weekly shape<br/>+ festival lifts]
    C --> E[Weekly forecast<br/>+ growth correction]
    D --> E
    E --> F[80% range<br/>conformal]
    F --> G[Buy quantity<br/>packs of 6]
    E --> H[Drivers and<br/>watchlist]
```

Every setting is chosen on earlier launches. A scored launch can only learn from products that finished selling before its window opened. The full walkthrough is in [docs/METHOD.md](docs/METHOD.md).

## Quick start

Requires Python 3.11 on Windows. The commands are PowerShell.

```powershell
git clone -b rt04-official https://github.com/sidnim12/astro-prototype.git
cd astro-prototype
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Data is not stored in the repo. Make synthetic data and run the full pipeline:

```powershell
.\.venv\Scripts\python.exe data_generator/make_data.py
.\.venv\Scripts\python.exe -m zenith convert --source data_generator --data data/rt04
.\.venv\Scripts\python.exe -m zenith backtest --data data/rt04 --output outputs/rt04_knn
.\.venv\Scripts\python.exe -m zenith backtest-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe -m zenith predict-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe -m streamlit run app_plus.py
```

The first `backtest-plus` takes about 10 minutes, and later runs are cached. To run on the organisers' pack, build the submission zip or run the tests, see [docs/USAGE.md](docs/USAGE.md).

## Repository layout

```
zenith/              forecasting package (prototype + full model in hybrid.py)
app_plus.py          dashboard for the full model
evaluate.py          scorer for synthetic runs
package_submission.py  builds the submission zip
data_generator/      synthetic data generator
*_experiment.py      one-off experiments, see docs/EXPERIMENTS.md
tests/               pytest suite
docs/                method, usage, experiments, change log
```

## Documentation

| Document | Contents |
|---|---|
| [METHOD.md](docs/METHOD.md) | Pipeline, fair-evaluation rules, scoring formula, cost assumptions |
| [USAGE.md](docs/USAGE.md) | Every command, the organisers' data, output files, dashboard, packaging, tests |
| [EXPERIMENTS.md](docs/EXPERIMENTS.md) | What we tried, including why synthetic data is left out of training |
| [CHANGES.md](docs/CHANGES.md) | What this branch adds to and changes from `main` |
| [TECHNICAL.md](docs/TECHNICAL.md), [PROTOTYPE_README.md](docs/PROTOTYPE_README.md) | The original prototype on `main` |

## Known limitations

- The dashboard reads product attributes from `data/rt04/`, so it shows only the synthetic run correctly. Pointing it at the organisers' run gives an empty product table.
- The ranges catch 75.8% of real sales on the practice set, short of the 80% target, and range tightness is the weakest part of the score.
- Buying costs per price band are assumptions, not learned values. They are listed in [docs/METHOD.md](docs/METHOD.md#buying-costs).
