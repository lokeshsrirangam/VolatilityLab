# VolatilityLab

VolatilityLab is my workspace for studying NIFTY volatility and options. I use it to compare volatility forecasts, inspect options data, explore strategy payoffs, and understand portfolio risk. It is a research project, not a live trading system.

The project has grown in stages, so there are several connected parts:

- A **React dashboard** for exploring saved research and running supported workflows.
- A **FastAPI service** that reads the research outputs and provides the dashboard API.
- Python modules for pricing, implied volatility, GARCH and EGARCH forecasts, evaluation, options research, backtesting, portfolio risk, and paper trading.
- Tests for the core calculations, data handling, API routes, and paper-trading controls.

## Before you start

The code is in GitHub; the market data is stored separately from the code. The local `data/` folder is ignored by Git. The hosted read-only API retrieves its historical NIFTY research files from the Hugging Face dataset configured in Render. Local files take precedence during development. This dataset carries the source's CC-BY-NC-4.0 restrictions and is not licensed for commercial use.

The current options history contains candle close marks, not historical bid/ask quotes. Treat those closes as indicative prices. The project does not have the quote data needed to describe historical strategy results as executable fills. Paper trading is virtual-only and needs a licensed provider to supply current data; none is configured by default.

## Run it locally

### 1. Set up Python

From the project folder, create and activate a virtual environment, then install the project requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Set up the dashboard

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

### 3. Start the API

Back in a terminal at the project root, start the API:

```bash
PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Open the address printed by Vite (usually `http://127.0.0.1:5173`). The API docs are at `http://127.0.0.1:8000/docs` while the API is running.

If you configure an approved market-data provider for paper trading, keep its credentials in a local `.env` file. Never commit that file or put credentials in the frontend. Leaving provider settings blank keeps the provider disconnected.

## Run tests and build

From the project root:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -p no:cacheprovider -q
```

From `frontend/`:

```bash
npm test
npm run build
```

## Deploy

The production dashboard is served by Vercel and its FastAPI endpoints by Render. Deployment settings, health checks, and the Render free-tier data-persistence limits are documented in [DEPLOYMENT.md](DEPLOYMENT.md).

- Dashboard: [volatilitylab.vercel.app](https://volatilitylab.vercel.app)
- Backend API: [volatilitylab-api-z9lj.onrender.com](https://volatilitylab-api-z9lj.onrender.com)
- API documentation: [Interactive API docs](https://volatilitylab-api-z9lj.onrender.com/docs)
- Historical research dataset: [Hugging Face dataset](https://huggingface.co/datasets/lokesh7722/volatilitylab-data)

## Where things live

```text
backend/       FastAPI app and dashboard/data services
frontend/      React dashboard (Vite)
src/           Pricing, models, features, evaluation, signals, strategies,
               backtesting, portfolio risk, and paper trading
tests/         Python and frontend tests
notebooks/     Exploratory and model-validation notebooks
reports/       Saved research reports and figures
data/          Local source data and generated research outputs (not in Git)
```

The dashboard uses saved outputs; it does not refit expensive models on every page load. To reproduce research, first place appropriately licensed source data in the expected local folders, then use the relevant scripts or dashboard workflow. Some reports describe limited or indicative samples, so check their methodology and sample-size notes before interpreting a result.

## Hosted historical data

Render reads named files on demand from `lokesh7722/volatilitylab-data` using the Hugging Face Hub cache. It does not download the whole archive for a dashboard request. Local files take precedence during development. The dataset contains cleaned NIFTY expiry partitions, spot Parquet, saved features and a manifest. To use a private dataset, set `VOLATILITYLAB_HF_DATASET_ID` and `HF_TOKEN` in the backend environment only. Public access needs only the dataset ID. Render Free has no persistent disk, so cached files are downloaded again after restart or sleep. See [DEPLOYMENT.md](DEPLOYMENT.md) for upload and verification steps.

## Research and safety notes

- Forecast comparisons are historical research and do not guarantee future accuracy.
- Strategy payoff diagrams are theoretical; close-only historical analysis is indicative.
- No real brokerage orders can be placed by this project.
- Do not use any result as a trading recommendation without independent validation and realistic market data.
