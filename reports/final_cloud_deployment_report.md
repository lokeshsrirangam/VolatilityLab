# VolatilityLab Cloud Deployment Report

**Verification date:** 2026-12-04  
**Code revision deployed to Render:** `0b846c5` (cloud deployment report and strict-JSON backtest fix)

## Public services

- Dashboard: <https://volatilitylab.vercel.app>
- Backend: <https://volatilitylab-api-z9lj.onrender.com>
- API documentation: <https://volatilitylab-api-z9lj.onrender.com/docs>
- Historical dataset: <https://huggingface.co/datasets/lokesh7722/volatilitylab-data>
- Source options dataset attribution: <https://huggingface.co/datasets/bsakash137/india-index-options-1m>

## Historical data uploaded

The public Hugging Face repository contains **165 files** totaling **721,078,558 bytes (about 687.67 MiB)**. This includes 84 Parquet files totaling 584,621,759 bytes: 83 cleaned options-expiry partitions and one NIFTY spot file. The remaining files are the manifest, saved feature outputs, reports and supporting metadata required by the hosted application.

The remote manifest enumerates all 83 expiry partitions. Two actual remote Parquet downloads were opened and schema-checked: the 2021-05-27 options partition (333,365 rows) and `data/raw/index/NIFTY.parquet` (486,050 rows). The dataset card and the backend status identify the inherited **CC-BY-NC-4.0** license; the data is not cleared for commercial use.

No `.env`, credentials, virtual environment, cache, or unrelated private user files were uploaded. Original local raw data was preserved. Render uses the public dataset ID, so no Hugging Face access token is required in its environment.

## Deployment and data access

The Vercel frontend is connected to the Render API. Render is connected to the GitHub `main` branch and its latest deployment for revision `17ebdda` is marked successful. The Render environment sets the Hugging Face dataset ID and Python 3.12.14. The dataset manifest was readable by the deployed API and reported 83 options partitions. The Vercel `/api/health` route returned HTTP 200 and reported historical data configured and trading disabled.

The backend retrieves named files from the Hugging Face repository on demand and caches them under `/tmp/volatilitylab-dataset-cache`. It does not need to fetch all 165 files to serve a single request. Render Free has ephemeral storage: the cache is lost on restart or sleep, so a later request may download files again and can be slow. Cold starts or restarts can briefly return 502 while Render wakes or replaces the process; retry after the service is live.

## Backtest verification

The seven-strategy historical backtesting routes use the existing backtest engine and filtered Parquet adapter. A local real-data smoke test and a separate hosted `POST /api/backtests/local-runs` both completed against the existing 2021-05-24 through 2021-06-03 options/spot history: each returned HTTP 200 with one completed long-call trade. The hosted result reports net indicative P&L of 10.60 in the configured units, and returns undefined Sharpe as JSON `null` for this short sample. It is labeled `INDICATIVE_HISTORICAL_MARK`; this is not executable P&L and does not establish strategy performance.

This one-trade smoke test does not establish strategy performance. More observations and genuine historical bid/ask quotes are required for a defensible executable backtest. No bid/ask prices were created or inferred.

## Validation run

- Backend suite: **101 passed**, with 4 existing NumPy timedelta deprecation warnings.
- Frontend tests: **12 passed** across 3 files.
- Frontend production build: **succeeded**. Vite still reports its existing large Plotly bundle warning.
- Focused adapter and backtest tests: **11 passed**.
- Vercel root HTML, JavaScript and CSS assets returned HTTP 200. Its `/api/health` rewrite returned HTTP 200.
- Live Render HTTP checks returned 200 for health, data status, overview, NIFTY prices, options filters/chain/IV/term structure, volatility forecasts/comparison/regimes/regime models, alpha summary, portfolio risk/allocation/optimization, data quality, local backtest data catalog, paper status, and OpenAPI documentation. NIFTY prices, forecasts and regimes returned 100 records each with valid query limits. The hosted historical backtest POST also returned 200 after the JSON fix deployed.
- The Render service temporarily returned 502 during its restart; it recovered, and health/data-status subsequently returned 200. A browser refresh during that restart also exposed the transient 502; the health rewrite now returns 200.
- Render marks deployment `17ebdda` successful. No paid upgrade was enabled.

## Remaining limits

- Historical options prices are candle close marks, not executable bid/ask quotes.
- The dataset license is non-commercial (CC-BY-NC-4.0); check attribution and source terms before redistribution or use beyond permitted research.
- Render Free suspends idle services and has no persistent filesystem. Paper-trading records stored on the instance are not durable. Paper trading remains virtual-only; no market-data provider is configured and no real-order path is enabled.
- Some model/strategy panels can be limited by historical overlap, available samples, or saved outputs; empty or unsupported results should not be interpreted as model success.
- A large Plotly client bundle remains in the frontend build.

## Reproduction

Run backend checks from the project root:

```bash
.venv/bin/python -m pytest -p no:cacheprovider -q
```

Run frontend checks from `frontend/`:

```bash
npm test
npm run build
```

For a real-data local indicative smoke run, start the API with the hosted dataset ID configured (or place the existing project data locally), then use the dashboard's **Strategy Backtesting** view and clearly label the output as indicative close-mark research.
