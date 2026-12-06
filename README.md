<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/zenith-home-dark.png">
  <img src="docs/assets/zenith-home-light.png" alt="Actual Zenith app: overview, eight-week forecast, and suggested first buy">
</picture>

*A screenshot of the running app. The README uses the same interface you will open.*

Forecast sales for a new product. See the similar products behind the forecast. Decide how much to order.

**Python · Streamlit · React · Motion · Recharts**

> **Demo data only.** Results use synthetic retail data. Official datasets and evaluation files have not been supplied.

## Run it now

This workspace already has the environment and demo outputs. Open **PowerShell** and run:

```powershell
cd C:\Siddu\H\Zenith
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open **[http://127.0.0.1:8501](http://127.0.0.1:8501)**. Keep the terminal open; press **Ctrl+C** to stop.

The React interface and Inter font are bundled locally. You do not need a separate frontend server or Node.js to run it.

<details>
<summary><strong>First time on another computer? Set up here.</strong></summary>

Use Python 3.13 and open PowerShell in the project folder.

**1. Install dependencies**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Generate the demo**

```powershell
.\.venv\Scripts\python.exe -m zenith demo
```

This creates data, trains and checks the model, then saves forecasts and orders. It replaces any previous demo files.

**3. Start the dashboard** using the command in “Run it now” above.

</details>

## Try the dashboard

| Page | What to do |
|---|---|
| **Overview** | Get a quick introduction and see how the prototype works. |
| **Forecasts → All products** | Search all 150 products, filter by category, and download results. |
| **Forecasts → Product studio** | Inspect a forecast, change penalties, and challenge a comparable. |
| **Buyer review** | See the 10 products that most need a closer look. |
| **Results** | Compare model quality, order costs, and data provenance. |
| **Quick guide** | Click SKU, KNN, forecast error, or another term for a short explanation and example. |
| **About** | Understand the project and open its GitHub repository. |

**Try this:** open **Forecasts → Product studio**, increase the shortage penalty, and watch the order change. Turn on **Use replacement** to see what happens when one comparable changes.

Use the **sun/moon button** for light or dark mode and the **pause button** to reduce animation. System reduced-motion preferences are respected too.

<details>
<summary><strong>See the actual product workspace</strong></summary>

![The running Zenith product studio in dark mode, with a forecast and working order calculator](docs/assets/zenith-product-studio.png)

</details>

## Useful commands

Run these from the project folder:

| Task | PowerShell command |
|---|---|
| Rebuild the full demo | `.\.venv\Scripts\python.exe -m zenith demo` |
| Run tests | `.\.venv\Scripts\python.exe -m pytest -q` |
| Recreate forecasts using the saved model | `.\.venv\Scripts\python.exe -m zenith predict` |

## Where are the results?

Look in **`outputs/demo/`** after running the demo.

| File | What's inside |
|---|---|
| `forecasts.csv` | Eight weekly forecasts and prediction ranges per product |
| `orders.csv` | Expected sales, recommended order and cost sensitivity |
| `comparables.csv` | Similar historical products, weights and matching reasons |
| `review_queue.csv` | The top 10 products to review |
| `metrics.json` | Evaluation results, settings and data checks |

## Verified demo results

**35 Python tests + 7 browser tests passed · 1,200 forecast rows · 150 orders · 10 review entries**

On 400 historical test products, using **synthetic data**:

| Metric | Result |
|---|---:|
| KNN forecast error (WAPE; lower is better) | **41.37%** |
| Category-average forecast error | 49.39% |
| Weekly interval coverage (90% target) | 89.50% |

The order optimizer does not always beat ordering the forecast total. See the [full results and limitations](VERIFICATION.md).

## Need help?

| Problem | Fix |
|---|---|
| Python or `.venv` is missing | Follow the first-time setup above. |
| Dashboard asks you to prepare data | Run `.\.venv\Scripts\python.exe -m zenith demo`. |
| Port 8501 is already in use | Open the existing app, or change `--server.port 8501` to `--server.port 8502` and open port 8502. |
| `ensurepip` fails in the managed environment | See the [environment setup notes](docs/TECHNICAL.md#setup-and-one-command-demo). |

## Go deeper

- [Technical guide](docs/TECHNICAL.md) — data format, model, chronology, intervals and individual pipeline commands.
- [Interface guide](docs/INTERFACE.md) — React development, browser testing, accessibility and screenshot capture.
- [Verification report](VERIFICATION.md) — measured results, buyer examples and limitations.
- [Model configuration](config.example.json) — feature weights, coverage and order penalties.
- [Data adapter](adapter.example.json) — map your own files and column names.

To use real data, supply historical product attributes, weekly unit sales and new-product attributes. Follow the [input contract](docs/TECHNICAL.md#input-contract-and-replacing-synthetic-data).
