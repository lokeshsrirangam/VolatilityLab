# VolatilityLab deployment

VolatilityLab uses two services: Vercel serves the React/Vite dashboard, and Render runs the FastAPI backend. The Vercel route `/api/*` is forwarded to the Render API so the browser uses the dashboard's origin and does not need a cross-origin API setting.

## Current production services

- Frontend: `https://volatilitylab.vercel.app`
- Backend: `https://volatilitylab-api-z9lj.onrender.com`
- Health check: `https://volatilitylab-api-z9lj.onrender.com/api/health`
- Git branch: `main`

Both services should deploy from the VolatilityLab GitHub repository. Vercel's Root Directory may be either `frontend` (the current project setting) or the repository root. The two Vercel configuration files support those two layouts. If using the repository root, Vercel builds `frontend/` and publishes `frontend/dist/`.

## Vercel settings

For the current Vercel project, keep Root Directory set to `frontend`. The framework is Vite and the build output is `dist`. The checked-in `frontend/vercel.json` forwards `/api/*` to the existing Render service and rewrites client-side routes to `index.html`.

If creating a Vercel project with repository root `.` instead, the root `vercel.json` installs the frontend lockfile, builds the Vite app, publishes `frontend/dist`, and applies the same API and single-page-app rewrites. Do not select Vercel's multi-service preset for this split deployment.

## Render settings

`render.yaml` records the current API service setup:

- Runtime: Python 3.12.14
- Region: Singapore
- Build: `python -m pip install -r requirements.txt`
- Start: `python -m uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`
- Health check: `/api/health`
- Branch: `main`

The existing `volatilitylab-api` service is already connected to the repository and successfully deployed from `main`. If adding the Blueprint in Render, associate it with the existing service rather than creating a second API service. Leave the existing `CORS_ORIGINS` environment value in Render; it is not needed for the same-origin Vercel rewrite, but the backend supports direct origins when configured.

## Data and service limits

The large `data/raw/`, `data/processed/`, `data/features/` and `data/paper_trading/` directories are intentionally excluded from Git. They are not copied to either host. A clean deployment therefore shows empty or unavailable research panels until data is supplied through the workspace or installed through a separately managed, licensed data store. Do not commit licensed market data or provider credentials to solve this.

Render is currently on its Free plan. It can spin down after inactivity, making the first request slow while the API starts. Its filesystem is ephemeral, so uploads, local backtest artifacts and the SQLite paper-trading ledger are not durable across restarts or spin-downs. Durable workspace and paper-trading state requires paid persistent storage or a managed database/object store; this configuration does not silently upgrade the service or add a bill.

Paper trading remains virtual only. A provider is not connected by this deployment configuration, and the API must continue to report it as unavailable unless licensed credentials and a supported provider are configured in Render.

## Verify after a deploy

```bash
curl -fsS https://volatilitylab-api-z9lj.onrender.com/api/health
curl -fsS https://volatilitylab.vercel.app/api/health
```

Both should return JSON with `"status":"ok"` and `"trading_enabled":false`.

To reproduce the frontend build locally:

```bash
cd frontend
npm ci
npm test
npm run build
```

To run the API locally:

```bash
.venv/bin/python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

## Hosted historical dataset

The backend is configured to read `lokesh7722/volatilitylab-data` from Hugging Face Datasets by exact file path. It retrieves only the feature CSV or Parquet partitions requested and caches them locally. The repository includes the cleaned NIFTY expiry partitions, NIFTY spot Parquet, saved dashboard feature outputs, a partition manifest, and a dataset card with attribution. The source declares CC-BY-NC-4.0; this data is not licensed for commercial use. Option prices are candle closes, not bid/ask quotes.

Render environment settings are `VOLATILITYLAB_HF_DATASET_ID` and `VOLATILITYLAB_DATA_CACHE`. A public dataset requires no token. For a private dataset, configure `HF_TOKEN` in Render only; never set it in Vercel or commit it. `GET /api/data-status` reports dataset configuration and manifest availability without exposing credential values.

The Hugging Face download cache is on Render's temporary filesystem. A service restart or sleep may require requested files to be downloaded again; no permanent storage or paid service is added. The per-user workspaces and SQLite paper-trading ledger also remain ephemeral on the Free plan.

To publish updated research data, upload only `data/features/`, `data/raw/index/NIFTY.parquet`, `data/processed/options_clean/`, and the dataset card. Do not upload raw source archives, quarantined data, user workspaces, paper-trading state, `.env`, or credentials. Keep source attribution and license terms in the dataset card.
