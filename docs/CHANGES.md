# Changes on `rt04-official` compared with `main`

[Back to README](../README.md)

`main` holds the original prototype: look-alike forecasting (`zenith/model.py`), calibrated ranges, ordering, a Streamlit dashboard (`app.py`) and a synthetic demo. All of it is still on this branch and still runs with `python -m zenith demo` and `streamlit run app.py`. Nothing was deleted.

## Added: model

| File | Purpose |
|---|---|
| `zenith/hybrid.py` | Full model: look-alikes + CatBoost total + weekly shape, festivals, growth correction, 80% ranges, buy plan, drivers, watchlist and submission files (`backtest-plus`, `predict-plus`) |
| `zenith/saffron.py` | Converter for the organisers' data pack (`convert --format official`) |
| `zenith/rt04.py` | Converter for our synthetic data, with lost-sales estimates for sold-out weeks |
| `zenith/festivals.py` | Festival lifts per category |
| `zenith/buying.py` | Two-step buy with a week-1 reorder, and a budget-limited buy |
| `zenith/scoring.py` | Official score formula and the six format rules |
| `boundaries_official.json` | Date cut-offs for the organisers' data |

## Added: tools and docs

| File | Purpose |
|---|---|
| `app_plus.py`, `.streamlit/config.toml` | Dashboard for the full model, and its theme |
| `evaluate.py` | Scores the synthetic run against its hidden actuals |
| `package_submission.py`, `SUBMISSION_README.md` | Builds the submission zip and the README that goes inside it |
| `pick_demo.py` | Picks 3 example products for a live demo |
| `data_generator/make_data.py` | Synthetic data generator |
| `tests/test_dashboard_plus.py` | Smoke test for `app_plus.py` |
| `docs/METHOD.md`, `docs/USAGE.md`, `docs/EXPERIMENTS.md`, `docs/CHANGES.md`, `docs/assets/screenshots/` | This documentation |

## Added: experiments

`transfer_experiment.py`, `search_weights.py`, `upgrade_experiment.py`, `feature_experiment.py`, `two_step_experiment.py`, `watch_experiment.py`, `whatif.py`, `ceiling.py`, `compare_models.py`, `visuelle_adapter.py`. See [EXPERIMENTS.md](EXPERIMENTS.md).

## Changed

| File | Change |
|---|---|
| `zenith/model.py` | `predict` takes an optional cut-off date, so scored launches use only look-alikes completed before their window |
| `zenith/__main__.py` | New commands `backtest-plus`, `predict-plus`, `check-submission`; new options `--format`, `--boundaries`, `--workers`, `--submission` |
| `zenith/pipeline.py` | Accepts the actuals column as `actual_units` as well as `units` |
| `requirements.txt` | Adds `catboost` and `scikit-learn` |
| `.gitignore` | Ignores `data/`, `dist/`, generated CSVs and editor files |
| `README.md` | Rewritten for this branch. The prototype's README is kept as [PROTOTYPE_README.md](PROTOTYPE_README.md). |
