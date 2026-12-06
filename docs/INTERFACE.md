# Zenith interface guide

[Back to the quick start](../README.md)

The interface is implemented on the `test` branch. Streamlit still runs the Python application. A custom React component supplies the complete buyer interface, with the same Python order calculator behind the controls.

## Run the app

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501. The checked-in `frontend/dist/zenith.js` and local Inter font are ready to run; users do not need Node or a second server. Generate missing demo outputs with `python -m zenith demo`.

## Pages and explanations

| Destination | What it answers |
|---|---|
| Overview | What does Zenith do, and where should I start? |
| Forecasts / All products | What is predicted for each product? |
| Forecasts / Product studio | Why this forecast, and how much should I buy? |
| Buyer review | Which orders deserve a closer look? |
| Results | How well did it work, and what are the limits? |
| Quick guide | What does this term mean? |
| About | Who is this for, and where is the source code? |

The twelve quick guides cover SKU, expected sales, order quantity, KNN, comparables, prediction range, penalties, scenarios, WAPE, coverage, the category baseline, and review priority. Each has a one-sentence definition, a practical illustrative example, a buying implication, and a working link back to the relevant screen. Contextual term links open these same pages.

Deep links use `?view=forecasts&sku=N150` or `?view=learn&topic=knn`. Browser Back/Forward works. Unknown view values return to Overview; unknown guide topics show the guide index. Dataset values are rendered as React text, not injected as raw HTML.

## Design and accessibility

- One navy/teal palette with complete light and dark variants, including tables, controls, charts, menus and guides.
- Inter variable font is served locally; its OFL license is in `frontend/dist/INTER-LICENSE.txt`.
- Theme and motion choices persist in browser local storage. If storage is disabled, the app still works for the current session.
- Motion provides directional scroll reveals, page fades, and menu transitions. Ambient gradients and floating preview details animate subtly.
- The pause control disables decorative motion. OS reduced-motion settings take precedence.
- Keyboard focus states, a skip link, labeled controls, semantic tables, chart value tables, and text descriptions accompany visual content.
- Mobile navigation collapses to a labeled menu. Wide data tables scroll within their container rather than widening the page.
- The recommended order is marked as recalculating while the Python response is pending. Invalid penalties show an inline explanation; stale responses are not displayed as current. A delayed response offers a retry.

## How the integration works

`app.py` mounts a Streamlit v2 custom component. `zenith/ui.py` reads the same saved CSVs as the CLI, prepares JSON/downloads, and validates incoming calculation requests. The React component sends only the SKU, shortage/leftover penalties and a request ID. Python calls `zenith.ordering.recommend` on the saved original and replacement eight-week scenarios and returns both results.

The model is not retrained when a buyer changes penalties. The forecast chart stays fixed while the order changes. The interface performs no alternative JavaScript order optimization. No external React CDN, font service, or frontend API is needed at runtime.

## Edit and rebuild

Use Node.js 22+ (verified with 24) only for frontend development:

```powershell
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
```

Commit the source, lockfile and refreshed `frontend/dist/` together. CSS is read from `frontend/src/styles.css`; JavaScript changes require a rebuild. Restart/reload Streamlit after a rebuild so new browser sessions receive the new bundle.

| Path | Responsibility |
|---|---|
| `frontend/src/index.jsx` | Theme, routes, navigation, motion and Streamlit lifecycle |
| `frontend/src/Landing.jsx` | Animated overview using saved demo forecasts |
| `frontend/src/Workspace.jsx` | Batch, studio, review and results |
| `frontend/src/Learn.jsx` | Quick explanations and About |
| `frontend/src/components.jsx` | Tables, charts, help links and formatting |
| `frontend/src/styles.css` | Responsive design and both palettes |
| `zenith/ui.py` | Validated Python data/calculation boundary |

## Verify and capture

Run Python tests from the repository root. Start the app on port 8501 before browser tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cd frontend
npm.cmd run test:e2e
npm.cmd run capture
cd ..
```

Browser tests use locally installed Microsoft Edge in headless mode. Set the Playwright browser channel in `playwright.config.js` and `capture.mjs` if using another installed browser. No browser download is required on the verified Windows machine.

`capture` takes real screenshots of the running Streamlit application. It writes the light/dark overview and product-studio images to `docs/assets/`, and mobile checks to `outputs/ui/`. The README uses these screenshots, not a separately designed mockup.

The managed environment needs normal subprocess/temporary-directory access to build with esbuild, launch the browser, or clean up Streamlit AppTest files. These operations were verified with approved execution outside those sandbox restrictions.

## Verification, 2026-12-06

35 Python tests and 7 browser scenarios passed. Browser checks cover local font loading; both themes and persistence; motion preferences and scroll reveals; search, filtering and empty results; exact CSV downloads; Python order recalculation and comparable replacement; zero/invalid penalties; product switching; contextual guides; browser history; all twelve guide destinations; About/GitHub links; results and cost sensitivity; mobile navigation, deep links and page overflow.

The prior batch forecast files were not regenerated or changed for this interface update. Model limitations and synthetic results remain in [the verification report](../VERIFICATION.md). Browser testing verifies behavior and layout; it is not a claim of a formal accessibility certification.

Implementation references: [Streamlit's React component lifecycle](https://docs.streamlit.io/develop/tutorials/custom-components/template-react), [bidirectional component communication](https://docs.streamlit.io/develop/concepts/custom-components/components-v2/communicate), [Motion scroll animations](https://motion.dev/docs/react-scroll-animations), and [Motion reduced-motion configuration](https://motion.dev/docs/react-motion-config).
