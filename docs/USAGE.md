# Usage

[Back to README](../README.md)

All commands run from the repo root in PowerShell, using the virtual environment from the README's setup step.

## Commands

`python -m zenith <command>`. The options that matter most are below.

| Command | What it does | Key options |
|---|---|---|
| `convert` | Converts source CSVs into the pipeline format | `--format official\|team`, `--source <folder>`, `--data <out folder>` |
| `backtest` | Look-alike-only model. Picks k on the tuning launches and writes `model.json`. | `--data`, `--output`, `--boundaries` |
| `backtest-plus` | Builds the full model on past launches and scores the held-out window | `--data`, `--output`, `--boundaries`, `--workers` |
| `predict-plus` | Forecasts the new products and writes the submission files | `--data`, `--output`, `--workers` |
| `check-submission` | Runs the brief's six format rules on `R4_predictions.csv` | `--data`, `--output` or `--submission` |
| `demo`, `prepare`, `predict`, `evaluate`, `validate` | The original prototype workflow. See [TECHNICAL.md](TECHNICAL.md). | |

`backtest-plus` looks for the k chosen by `backtest` in `<output>_knn/model.json`. With `--output outputs/official_plus` that is `outputs/official_knn`, so run `backtest` first.

## Organisers' data

Place the organisers' folder next to the repo as `../R4_New_Product_Demand_Forecasting/`.

```powershell
.\.venv\Scripts\python.exe -m zenith convert --format official --source ../R4_New_Product_Demand_Forecasting/data --data data/official
.\.venv\Scripts\python.exe -m zenith backtest --data data/official --output outputs/official_knn --boundaries boundaries_official.json
.\.venv\Scripts\python.exe -m zenith backtest-plus --data data/official --output outputs/official_plus --boundaries boundaries_official.json --workers 7
.\.venv\Scripts\python.exe -m zenith predict-plus --data data/official --output outputs/official_plus --workers 7
```

Score the practice window with the organisers' own scorer. Run it with `-I` because it comes from outside the repo:

```powershell
.\.venv\Scripts\python.exe -I ../R4_New_Product_Demand_Forecasting/evaluate.py --submission outputs/official_plus/dev/R4_dev_predictions.csv --truth ../R4_New_Product_Demand_Forecasting/data/dev_truth.csv
```

The first `backtest-plus` takes about 10 minutes on 7 worker processes. Later runs reuse the cached look-alike searches in the output folder.

## Synthetic data

`data_generator/make_data.py` needs only numpy. It writes its CSVs next to itself, including `actuals_new_HIDDEN.csv`.

```powershell
.\.venv\Scripts\python.exe data_generator/make_data.py
.\.venv\Scripts\python.exe -m zenith convert --source data_generator --data data/rt04
.\.venv\Scripts\python.exe -m zenith backtest --data data/rt04 --output outputs/rt04_knn
.\.venv\Scripts\python.exe -m zenith backtest-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe -m zenith predict-plus --data data/rt04 --output outputs/rt04_plus --workers 7
.\.venv\Scripts\python.exe evaluate.py --actuals data_generator/actuals_new_HIDDEN.csv
```

## Output files

`predict-plus` writes these into `--output`:

| File | Contents |
|---|---|
| `submission/R4_predictions.csv` | The scored file: `sku_id, week_number, p10, p50, p90`, national units, 1,200 rows |
| `submission/R4_cluster_allocation.csv` | Buy per product per store cluster |
| `submission/R4_buy_plan.csv` | Buy per product, with the stock-out and markdown costs used |
| `forecasts_plus.csv` | Weekly point forecast, range, and the look-alike-only forecast |
| `orders_plus.csv` | Buy quantity, packs, critical ratio, and the two-step plan |
| `drivers.csv` | Top SHAP drivers per product |
| `watchlist.csv` | Watchlist rank, score and reasons |
| `plus_backtest.json` | Backtest scores and every model choice made |

`backtest-plus` also writes `dev/R4_dev_predictions.csv` and `dev/dev_truth.csv` for the held-out window.

## Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app_plus.py
```

The dashboard reads `outputs/rt04_plus` by default. To open the run on the organisers' data:

```powershell
$env:ZENITH_PLUS_DIR = "outputs/official_plus"
.\.venv\Scripts\python.exe -m streamlit run app_plus.py
```

Product attributes come from the data folder that `backtest-plus` recorded in `plus_backtest.json`. Set `ZENITH_DATA_DIR` to override it.

## Submission zip

```powershell
.\.venv\Scripts\python.exe package_submission.py --team <TEAM_ID> --output outputs/official_plus --data data/official
```

This checks the format first, then writes `dist/<TEAM_ID>_R4.zip`. The zip contains `README.md` (from `SUBMISSION_README.md`), `submission/` and `FULL_CODE/`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m zenith demo
.\.venv\Scripts\python.exe -m pytest -q
```

Run `demo` once first. Some tests read its outputs.
