# Experiments

[Back to README](../README.md)

Each script tests one idea on tuning or calibration launches only. None of them is needed to produce a forecast.

## Does our synthetic data help when real data is scarce?

`transfer_experiment.py` · results in `outputs/transfer/results.json`

How it works:

- The organisers' 1,050 past launches with full 8-week curves are cut into 5 parts by launch date, about 210 each.
- For each part, two models are trained. **A** learns from our 10,325 synthetic products plus the part. **B** learns from the part only.
- Before mixing, the synthetic labels are mapped to the organisers' categories (for example, Jackets and Coats → `winterwear`), and synthetic sales are rescaled per sub-category to the part's level.
- A and B use the same light model and settings. Each forecasts the other 4 parts and is scored with the official formula.

| Trained on | Mean official score | WAPE |
|---|---|---|
| **B: part only** | **0.626** | 0.452 |
| A: synthetic + part | 0.547 | 0.532 |
| Organisers' baseline method, part only | 0.474 | 0.591 |

B beat A in all 5 parts. Scoring only the later parts gives the same picture. The synthetic products outnumber the real ones about 50 to 1, they follow invented rules, and they have no home textiles or kitchenware. **The submission model uses the organisers' data only.**

## Other experiments

| Script | Question | Outcome |
|---|---|---|
| `search_weights.py` | Which attributes should count most when finding look-alikes? | Picks the distance weights on the tuning split |
| `upgrade_experiment.py` | Do 8 suggested model upgrades help? | Only blending the weekly shape toward the category curve helped; only that was kept |
| `feature_experiment.py` | Do extra features, blends or CatBoost settings help? | Tested on tuning and calibration only |
| `two_step_experiment.py` | Does buying in two steps, with a reorder after week 1, lower cost? Does a budget-limited greedy buy beat cutting every product equally? | Both are used by the dashboard |
| `watch_experiment.py` | Does the watchlist score really flag the products we get wrong? | The signal is weak, so the dashboard treats it as a review order, not a risk estimate |
| `whatif.py` | What happens to demand if the launch week, marketing or colour changes? | Checked against the synthetic generator's true rules |
| `ceiling.py` | What is the best score possible on our synthetic data? | Reference point only |
| `compare_models.py` | Side-by-side table of runs | Reads each run's `test_predictions.csv` |
| `visuelle_adapter.py` | Can the pipeline run on the public VISUELLE 2.0 fashion dataset? | Converts it to `data/visuelle` |
