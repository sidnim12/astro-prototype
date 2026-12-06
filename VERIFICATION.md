# Zenith RT-04 verification — 2026-12-05

**Interface update, 2026-12-06:** the `test` branch adds the Streamlit-hosted React interface, light/dark themes, explanations and real-app README screenshots. The current suite has 35 Python tests plus 7 browser scenarios; see [interface verification](docs/INTERFACE.md#verification-2026-12-06). The historical measurements below are unchanged.

All numbers below are **synthetic**, using seed 404. No official evaluation was possible because official data, submission schema and evaluator were absent. The later-added `Zenith.pdf` is a proposal, with no machine-readable data or evaluator contract; it was inspected and left unchanged.

## Data and chronology

- 1,200 historical SKUs; 99,720 weekly historical sales records spanning 2022–2024 week starts.
- All 1,200 have complete first-eight-week curves (9,600 target observations); 90,120 later-week rows are explicitly ignored. Three observed target-week sales values are zero.
- 30 historical SKU curves have known availability censoring. These are flagged, retained, and evaluated as observed sales. No unconstrained-demand claims are made.
- 150 new SKUs; their 1,200 actual observations are isolated in `data/synthetic/evaluation_only/new_actuals.csv` and read only after forecasts are written and validated.
- Initial history: 400 launches in 2022. Tune: 152 launches in first-half 2023. Calibrate: 174 in second-half 2023. Final test: 400 in 2024.
- 74 launches purged from tuning because labels would cross the calibration boundary; all IDs recorded in metrics. Eligibility always requires completion of all eight weeks by the target cutoff. Earlier test launches can enter later reference pools only after completing their windows.
- Chosen settings: k=12, circular month weight=3, all other configured feature weights unchanged. Settings and interval calibration remain frozen throughout final testing.

## Historical final test: 400 launches

| Forecast | WAPE | Observed weekly coverage | Mean weekly interval width (units) |
|---|---:|---:|---:|
| Weighted KNN | 41.3740% | 89.5000% | 101.4438 |
| Category-average baseline | 49.3895% | 87.0313% | 103.5985 |

WAPE is sum(abs(actual-predicted))/sum(actual), with null when actual total is zero. Both models use the same targets and eligible reference history. Each model's interval residuals come from the independent calibration period. Intervals are nominal 90% marginal weekly bands, not a joint eight-week interval.

| Launch week | KNN coverage | KNN mean width |
|---|---:|---:|
| 1 | 90.00% | 108.77 |
| 2 | 89.50% | 102.32 |
| 3 | 87.75% | 96.67 |
| 4 | 87.75% | 105.08 |
| 5 | 91.25% | 115.25 |
| 6 | 90.75% | 103.91 |
| 7 | 86.50% | 87.58 |
| 8 | 92.50% | 91.96 |

Realized total penalties on the same 400 launches (illustrative points, not currency):

| Shortage:leftover | KNN optimized buy | Rounded KNN forecast | Rounded category forecast |
|---|---:|---:|---:|
| 1:1 | 75,646 | 77,135 | 93,810 |
| 3:1 | 143,618 | 159,615 | 197,622 |
| 1:3 | 105,091 | 148,925 | 177,618 |

## Separate evaluation of the 150 new synthetic SKUs

WAPE **49.1438%**; observed weekly coverage **90.8333%**; mean interval width **100.1196 units**. Actual eight-week batch sales total 64,602 units. Weekly coverage: 92.67%, 92.67%, 91.33%, 90.00%, 89.33%, 90.00%, 88.67%, 92.00%.

| Shortage:leftover | Optimized buy cost | Rounded-forecast cost |
|---|---:|---:|
| 1:1 | 28,549 | 30,101 |
| 3:1 | 60,575 | 59,963 |
| 1:3 | 37,605 | 60,441 |

The optimized policy improves 1:1 synthetic cost by 5.16%, but is worse by 612 points at 3:1. Scenario-optimal does not guarantee lower realized cost; the scenario distribution can misrepresent demand. Settings were not retuned against these new-SKU labels.

## Buyer demonstrations

- Stable historical SKU **H0806** (Basics, launch 2024-09-16): expected total 329.70, buy 310. Replacing H0510 with H1185 keeps the order at **310 → 310**. Actual observed total was 451; stability does not imply accuracy.
- Fragile historical SKU **H1200** (Outdoor, launch 2024-08-26): expected total 540.49, buy 311. Replacing H0142 with H0511 changes the order **311 → 772** (+148.23%). Actual total was 605. This is a reason to review the supporting comparables, not an automatic claim that the replacement is better.

Examples are selected by minimum/maximum relative order sensitivity after scoring, not used for model selection. The dashboard has all ten named batch review rows with reasons and the same before/after controls.

## Executed checks

```powershell
.\.venv\Scripts\python.exe -m zenith demo
.\.venv\Scripts\python.exe -m zenith predict
.\.venv\Scripts\python.exe -m zenith evaluate --actuals data/synthetic/evaluation_only/new_actuals.csv
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

- **25 tests passed**, including actual Streamlit AppTest execution, plot rendering in the app element tree, N001/N150 selection, increased shortage cost, and comparable replacement. Full app execution had no Streamlit exceptions.
- Acceptance passed: exactly **1,200 unique forecast rows, 150 unique orders, 10 unique reviewed SKUs**; all required IDs and weeks covered, finite nonnegative bounds, normalized weights, chronological comparables, and complete scenario curves validated.
- A second complete `demo` run reproduced identical SHA-256 hashes for `forecasts.csv`, `orders.csv`, `comparables.csv`, `review_queue.csv`, `scenarios.csv`, and `replacement_scenarios.csv`.
- Dashboard process started; `/` and `/_stcore/health` both returned HTTP 200; health body was `ok`. This is application/server verification, not a claim of manual browser screenshot review.
- The sandbox denied cleanup of Streamlit's temporary test directory even after tests passed. A rerun with normal Windows permissions passed and cleaned up normally.
- The installed pandas 2.3.3 / NumPy 2.5.5 combination emits 34 upstream datetime deprecation warnings in the test suite; they do not alter results. Exact verified versions are in `requirements-lock.txt`.

## Artifacts and remaining limits

See `outputs/demo/metrics.json` for machine-readable evidence and `outputs/demo/verification_hashes.json` for saved artifact hashes. The directory includes all five required outputs, full original/replacement demand scenarios, input metadata, frozen settings/calibration, data audit and historical buyer examples. Data and output directories are generated locally and ignored by Git.

The remaining external blocker is official validation: provide historical attributes, dated weekly unit sales, 150 pre-launch SKU attribute rows, units/week/availability semantics, and organizer submission/evaluator contracts. Store clusters and holiday calendar are needed if official features depend on them. No official score can be reported from a synthetic demo. The model currently learns observed sales, has broad intervals and material demand error, and needs validation on real launch behavior before operational buying decisions.
