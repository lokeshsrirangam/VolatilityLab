# VolatilityLab Cloud Deployment Report

**Verification date:** 2026-12-04  
**Latest code revision pushed and live on Render:** `f62cefb` — Reduce hosted dashboard memory usage

## Public services

- Dashboard: <https://volatilitylab.vercel.app>
- Backend: <https://volatilitylab-api-z9lj.onrender.com>
- API documentation: <https://volatilitylab-api-z9lj.onrender.com/docs>
- Historical dataset: <https://huggingface.co/datasets/lokesh7722/volatilitylab-data>
- Source options dataset attribution: <https://huggingface.co/datasets/bsakash137/india-index-options-1m>

## Historical data uploaded

The public Hugging Face repository contains **165 files** totaling **721,078,558 bytes (about 687.67 MiB)**. This includes 84 Parquet files totaling 584,621,759 bytes: 83 cleaned options-expiry partitions and one NIFTY spot file. The remaining files are the manifest, saved feature outputs, reports, and supporting metadata used by the hosted application.

The remote manifest enumerates all 83 expiry partitions. Two remote Parquet downloads were opened and schema-checked: the 2021-05-27 options partition (333,365 rows) and `data/raw/index/NIFTY.parquet` (486,050 rows). The dataset card and backend status identify the inherited **CC-BY-NC-4.0** license; this data is not cleared for commercial use.

No `.env`, credentials, virtual environment, cache, or unrelated private user files were uploaded. Original local raw data was preserved. Render uses the public dataset ID, so no Hugging Face access token is required in its environment.

## Hosting and data access

Vercel serves the React/Vite frontend and proxies `/api/*` to the Render FastAPI backend. Render is connected to the GitHub `main` branch; its free web service now marks `f62cefb` live. The public dataset ID and Python 3.12.14 are configured on Render. No paid upgrade was enabled.

The backend fetches named files from Hugging Face on demand into `/tmp/volatilitylab-dataset-cache`; it does not download all 165 files for a single request. Render Free storage is ephemeral, so a restart or sleep clears the cache and the first request may be slower. Render also suspends idle services, which can add a cold-start delay.

## Memory issue fixed

Render events showed repeated free-instance restarts after the backend exceeded its 512 MB memory limit. The dashboard API had cached up to eight full CSV tables in memory; the options snapshot and IV analytics files are approximately 55 MB and 38 MB on disk before parsing.

Revision `f62cefb` removes that unbounded table retention and reads the large options CSVs in 4,096-row chunks, selecting only the columns used by each endpoint. Overview counts and option filter menus are aggregated chunk by chunk. Targeted tests cover chunk filtering and summary counts.

The Render dashboard marked `f62cefb` live at 2:32 PM. After that rollout, direct Render checks and Vercel proxy checks returned HTTP 200 for health, overview, option filters, a filtered chain, a filtered IV query, saved volatility forecasts, portfolio risk, the local backtest data catalog, and paper status. The overview reported 93,058 saved indicative snapshots, 80,269 valid IV/Greek rows, and 82 expiries. No later OOM event was shown in the inspected event list. This is a successful smoke check, not a guarantee against every future free-tier memory restart.

## Backtest verification

The existing historical backtesting routes use the project's filtered Parquet adapter. A local real-data smoke test and a hosted `POST /api/backtests/local-runs` completed against existing 2021-05-24 through 2021-06-03 options/spot history; each returned HTTP 200 with one completed long-call trade. The hosted result reports net indicative P&L of 10.60 in the configured units and an undefined Sharpe serialized as JSON `null` for this short sample. It is labeled `INDICATIVE_HISTORICAL_MARK`; it is not executable P&L and does not establish strategy performance.

No bid/ask prices were created or inferred. Executable historical options backtesting remains blocked until genuine historical quotes and contract specifications are available.

## Validation

- Backend suite: **102 passed**, with 4 existing NumPy timedelta deprecation warnings.
- Frontend tests: **12 passed** across 3 files.
- Frontend production build: **succeeded**; Vite reports the existing large Plotly bundle warning.
- Targeted dashboard/data-adapter tests: **19 passed**.
- Live Vercel root returned HTTP 200 and served the app shell. Through Vercel rewrites, `/api/health`, `/api/overview`, and a filtered options chain returned HTTP 200.
- Live Render smoke checks after `f62cefb` returned HTTP 200 for health, overview, options filters, filtered options chain and IV, one-session forecasts, portfolio risk, local backtest data, and paper status.
- Hugging Face remote files and Parquet schemas were verified as documented above. Earlier hosted historical backtest smoke test returned HTTP 200.
- GitHub `main` contains `f62cefb`; Render marks that revision live. The README includes the public service links.

## Remaining limits

- Options history contains candle-close marks, not executable bid/ask quotes. Historical strategy P&L is indicative only.
- The data license is non-commercial (CC-BY-NC-4.0); follow attribution and source terms and do not treat this as commercial-use clearance.
- Render Free suspends idle services and has no persistent filesystem. Paper-trading records stored on the instance are not durable. Paper trading remains virtual-only; no market-data provider is configured and no real-order path is enabled.
- Some model and strategy panels are constrained by historical overlap, sample size, or saved outputs; empty or unsupported results are not evidence of model success.
- A large Plotly client bundle remains in the frontend build.

## Reproduction

From the project root:

```bash
PYTHONPATH=. .venv/bin/pytest -p no:cacheprovider -q
```

From `frontend/`:

```bash
npm test
npm run build
```

For a local indicative backtest, configure the hosted dataset ID or use the existing local datasets, run the API, then use **Strategy Backtesting**. Interpret close-based outputs as indicative research only.
