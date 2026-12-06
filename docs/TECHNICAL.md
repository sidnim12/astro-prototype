# Technical guide

[Back to the quick start](../README.md)

A working Python batch pipeline and Streamlit-hosted React dashboard for products with zero sales history. Each SKU receives eight weekly forecasts, calibrated weekly intervals, weighted comparable evidence, an initial order, cost sensitivity, and a comparable-replacement challenge. The [interface guide](INTERFACE.md) covers the animated UI, explanations, themes and browser tests.

**SYNTHETIC DEMO:** the starting repository contained only a README. No official SKU/sales files, organizer evaluator, submission schema, or hidden actuals were supplied. No official score or submission format is claimed.

`Zenith.pdf` appeared during implementation and was inspected: it is a four-page team proposal, not a dataset or evaluator contract. Its proposed cumulative interval metric is not implemented; this prototype reports calibrated weekly bands as requested, without treating summed weekly bounds as a total interval. The original PDF was preserved.

## Setup and one-command demo

PowerShell, from this repository; verified with Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m zenith demo
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501. `demo` generates data, tunes, calibrates, backtests, writes all 150 predictions, validates the saved batch, and only then reads separate synthetic actuals. Regeneration overwrites named demo files; use dedicated data/output directories.

The managed Windows sandbox prevented `ensurepip`. The alternative used here was `python -m venv --without-pip .venv`, then `python -m pip --python .venv install -r requirements.txt`. Downloads required approved network access because the environment disables the index/proxy by default. The delivered `.venv` is isolated from global packages. `requirements-lock.txt` records exact verified dependencies.

Individual workflow commands:

```powershell
.\.venv\Scripts\python.exe -m zenith prepare --data data/synthetic --seed 404
.\.venv\Scripts\python.exe -m zenith validate --data data/synthetic
.\.venv\Scripts\python.exe -m zenith backtest --data data/synthetic --output outputs/demo --config config.example.json
.\.venv\Scripts\python.exe -m zenith predict --data data/synthetic --output outputs/demo
.\.venv\Scripts\python.exe -m zenith evaluate --data data/synthetic --output outputs/demo --actuals data/synthetic/evaluation_only/new_actuals.csv
.\.venv\Scripts\python.exe -m pytest -q
```

`predict` uses saved `model.json`; it never opens new-product actuals. `evaluate` requires an explicit actuals path and validates saved outputs and their forecast hash before reading labels. A history fingerprint prevents mixing changed history with an old model artifact. Batch settings are supplied to `backtest`, then reused by `predict`. Dashboard penalties recompute orders immediately without refitting.

## Input contract and replacing synthetic data

Supply these three files in a separate directory:

| File | Required columns | Granularity |
|---|---|---|
| `historical_skus.csv` | `sku_id`, `launch_date`, `category`, `subcategory`, `material`, `colour`, `price_band`, `brand_tier`, `price`, `planned_marketing` | One row per historical SKU; attributes known before launch |
| `new_skus.csv` | Same as historical attributes | One row per new SKU; disjoint IDs; 150 for RT-04 acceptance |
| `historical_sales.csv` | `sku_id`, `week_start`, `units`; optional `available_days`, `store_id` | Weekly units sold, never revenue |

`launch_date` is the **Monday starting the first sales week**. Weeks are `[Monday, next Monday)`; `week_start = launch_date + 7*(launch_week-1)`. Week 8 ends at launch plus 56 days. Missing chronology, non-Monday dates, sales before launch, duplicate IDs/records, orphan sales IDs, negative units, or nonfinite values raise errors. Official fiscal/ISO-week or partial-launch conventions require documented conversion; the adapter never guesses dates.

Categorical columns are required but values may be missing. Price/marketing are nonnegative pre-launch numbers with consistent currency/budget units. Price band and brand tier are nominal categories. Missing numeric and nominal values incur maximum feature distance; two unknown values do not constitute a match.

Missing rows/null units stay missing, while zero is a valid sale observation. SKUs missing any first-eight-week observation are excluded from reference and scored targets, with every ID/missing week reported in the audit. Later weeks are explicitly counted and ignored. `available_days < 7` flags censored histories in the audit/comparables. These stay in training and evaluation: results measure observed sales, not unconstrained lost demand. Missing availability is counted separately.

Use `adapter.example.json` to map **source column names to canonical names** and override filenames. IDs remain strings, including leading zeros. Store rows require explicit `sum_units_min_availability`: sum units and take minimum availability to flag any affected store; any null constituent makes the aggregate missing. Duplicate SKU-store-weeks fail. Complete intended store coverage must be supplied; absent store rows cannot be detected without an expected roster. No store allocation is performed.

```powershell
.\.venv\Scripts\python.exe -m zenith validate --data data/official --adapter adapter.example.json
.\.venv\Scripts\python.exe -m zenith backtest --data data/official --adapter adapter.example.json --output outputs/official
.\.venv\Scripts\python.exe -m zenith predict --data data/official --adapter adapter.example.json --output outputs/official
$env:ZENITH_OUTPUT_DIR = 'outputs/official'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

An optional `manifest.json` supplies `data_source`; absent that, the UI says “USER-SUPPLIED; official status unverified.” Supply the organizer's sample submission/schema and evaluator contract before official export/evaluation can be implemented. Hidden actuals are not needed for inference. Also needed to reconcile official fields: store-cluster definitions, holiday calendar, availability semantics, currency/marketing units, and actual launch-week definitions. Demo calendar/cluster files are context-only; the model uses month seasonality and national SKU totals.

## Chronology, similarity and uncertainty

Seed 404 generates 1,200 historical launches over 2022–2024, weekly sales through the last 2024 week, and 150 new January–March 2025 launches. Categories have flat, decaying, ramping and peaked curves, seasonal levels, strong/sparse comparable groups, missing attributes and some stockout censoring. New actuals live separately in `data/synthetic/evaluation_only/new_actuals.csv`.

| Stage | Launch-date range (end exclusive) | Count |
|---|---|---:|
| Initial history | 2022 | 400 |
| Tuning | 2023-01-01 to 2023-07-01 | 152 |
| Calibration | 2023-07-01 to 2024-01-01 | 174 |
| Final test | 2024-01-01 to 2025-01-01 | 400 |

Another 74 Year-2 launches are purged from tuning because their labels finish after calibration begins; their IDs are recorded. They may later enter the reference pool once complete. No calibration launches were purged. For other data pass `--boundaries boundaries.json` with ISO `tune_start`, `calibration_start`, `test_start`, `test_end`. Empty stages fail; there is no random-split fallback.

Every prediction requires reference launch plus 56 days <= target launch date. Whole SKU curves stay together. Numeric scaling fits only eligible history. Tuning settings freeze before calibration; calibration residuals exclude final test. The reference pool rolls forward: an earlier test launch may enter a later prediction only after its eight weeks finish. Settings and calibration do not refit on test.

The category baseline averages each week's units from earlier complete launches in the category, using all eligible history when the category is absent. KNN uses the same eligibility, preferring the category when it has at least three earlier complete launches; otherwise it widens to global history and flags fallback. Fewer than `k` uses all available and reports the shortfall.

Distance is the weighted mean of nominal mismatch (0/1); absolute numeric difference divided by eligible-history IQR and clipped to 1 (zero IQR uses range, then scale 1); and circular month distance `min(abs(m1-m2),12-abs(m1-m2))/6`. December is adjacent to January. Every weight, epsilon and setting is explicit in `config.example.json`.

The six tuning combinations are `k={5,12,25}` × month weight `{1,3}`. WAPE selects `k=12`, month weight 3; tied scores choose smaller k then month weight. Distance ties use lexical SKU ID. Inverse distances normalize to weights; exact matches within epsilon `1e-9` share all weight. Each weekly forecast averages the same week across comparables. Evidence exposes weighted feature contributions and fitted numeric scales, explaining similarity without causal claims.

The default 90% band uses a finite-sample corrected absolute-residual quantile separately by week from calibration launches. Fewer than 30 launches pools weekly residuals and records the fallback; tiny-sample ranks cap at the available maximum. Lower bounds clip to zero. Coverage is measured, not guaranteed under distribution shifts. These are marginal weekly bands, never summed into an eight-week interval.

## Initial buys and buyer review

One initial purchase covers all eight weeks. Each comparable's complete curve produces a total-demand scenario with its original normalized weight. Expected demand stays separate from the buy.

The integer optimizer minimizes weighted `shortage_cost*max(D-Q,0) + leftover_cost*max(Q-D,0)`. Since this is convex piecewise linear loss, only 0 and floor/ceiling of scenario totals need checking, equivalent to exhaustive nonnegative integer search. Ties select the smallest Q. Both zero penalties select 0; zero shortage selects 0; zero leftover selects the smallest integer covering all positive-weight scenarios. Default 1:1 and sensitivity 3:1 / 1:3 are illustrative penalty points per unit. Rounded forecast ordering uses round-half-up.

Review score = 2 × any fallback/missing-data flag + weighted distance + mean weekly width / mean weekly forecast + 3 × relative order change after replacement. The width ratio is only a diagnostic, not an eight-week interval. Replacement drops the nearest comparable and inserts the next eligible match; without a spare, it uses leave-one-out, or reports unavailable for a singleton. Top ten rows have unique IDs, reasons, removed/added matches and original/revised buys.

The dashboard uses the same `zenith.ordering.recommend` as the CLI through `zenith/ui.py`. React, Motion and Recharts provide the interface inside a Streamlit v2 component. It includes the entire batch/downloads, SKU forecast band, comparables and contribution evidence, penalty controls, replacement comparison, review queue, historical stable/fragile examples, evaluation provenance, term explanations and About/GitHub links. A replacement recomputes order/scenario cost while the chart retains the labeled saved calibrated forecast.

## Artifacts and verification

Outputs are under `outputs/demo/`:

| File | Content |
|---|---|
| `forecasts.csv` | 1,200 unique SKU-week rows: SKU ID, launch week, point, lower, upper |
| `orders.csv` | 150 expected totals, integer buys, penalties, scenario costs, rounded-policy cost, sensitivity quantities |
| `comparables.csv` | Reference IDs, distance, weight, window end/cutoff, censor flag, JSON matching evidence |
| `review_queue.csv` | Ten ranked unique SKU IDs, reasons, original/revised buys |
| `metrics.json` | Provenance, audit, splits/counts, tuning/settings, calibration, backtest, separate new-batch evaluation, acceptance |
| `scenarios.csv`, `replacement_scenarios.csv` | Full eight-week comparable curves and weights for reproducible ordering |
| `review_all.csv`, `new_skus.csv` | Batch-wide diagnostics and dashboard metadata |
| `model.json`, `backtest_orders.csv`, `data_audit.json` | Frozen model, historical buyer evidence, input exclusions |

Acceptance checks target coverage, eight weeks each, finite nonnegative ordered bounds, integer buys, normalized nonnegative comparable weights, chronology, preserved scenario totals and ten unique review IDs. The 150/1,200/10 result is explicit in metrics.

Tests cover chronology/future-data invariance, alignment, missing vs zero, invalid joins/duplicates, store aggregation, circular months, exact matches, weighted forecasts, fallback, interval pooling/clipping, exhaustive integer optimization, zero/tiny penalties, shortage-cost monotonicity, stage embargo, label isolation, batch consistency/corruption detection, and Streamlit controls. Run the demo first: artifact-dependent tests explicitly skip if outputs are absent.

Measured results and verification details are in [VERIFICATION.md](../VERIFICATION.md). Generated data/output files are ignored by Git but are present locally and reproducible with `demo`.

## Modules

`data.py`: contracts/adapter; `synthetic.py`: demo generation; `features.py`: distances; `model.py`: eligibility, baseline, KNN; `calibration.py`: residual bands; `ordering.py`: buy optimizer; `evaluation.py`: chronological backtest; `pipeline.py`: artifacts/acceptance; `__main__.py`: CLI; `app.py`: buyer UI.
