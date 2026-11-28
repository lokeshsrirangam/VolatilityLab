# VolatilityLab dashboard

The dashboard reads saved research artifacts and supports isolated user-upload research workspaces. It does not place orders.

From the project root, start the API:

```bash
PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal, start the React interface:

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` calls to the local FastAPI server. Build with `cd frontend && npm run build`; the built assets are in `frontend/dist`.

API documentation is available at `http://127.0.0.1:8000/docs` while the API runs.

The API uses cached, materialized CSV feature outputs and does not load raw multi-million-row option files into the browser. Historical options marks remain indicative. Bid/ask quote absence blocks executable backtesting.

## Isolated user data workspace

The **Data workspace** page accepts CSV and Parquet uploads up to 50 MB. Upload bytes are stored under a UUID folder in `data/user_workspaces/`; they do not replace source files, feature outputs, or reports. A SHA-256 digest, source label, license label, schema preview, and validation status are retained with each upload. Saved uploads can be reopened in the page.

The first complete workflow is a **current option chain**. Map underlying, expiry, strike, option side, and premium columns; provide the NIFTY spot, valuation timestamp, annual risk-free rate and dividend yield; validate; then choose an expiry and uploaded premium or a mapped bid/ask midpoint. IV inversion, theoretical Black–Scholes values, and Greeks call the existing VolatilityLab pricing modules. The selected premium/midpoint is still only a user-supplied observation; the workflow never treats it as an executable fill. Conflicting repeated contract keys are excluded when any of their market price, bid, or ask values conflict.

`historical_options` and `underlying_history` uploads currently support isolated schema and data validation only. They are not automatically joined to project forecasts or used to claim backtest performance.

Workspace API routes:

- `POST /api/workspaces/upload?dataset_kind=current_chain|historical_options|underlying_history` — raw CSV/Parquet body, `X-Filename` header, optional `source_id` and `license_tag` query parameters.
- `GET /api/workspaces` and `GET /api/workspaces/{dataset_id}` — list/reopen isolated uploads and inspect their preview/status.
- `POST /api/workspaces/{dataset_id}/validate` — JSON object with `mapping` (canonical field to uploaded column) and `context` (market assumptions where needed).
- `POST /api/workspaces/{dataset_id}/analyze-chain` — current-chain IV and Greeks, with selected `expiry` and `price_basis` (`market_price` or `mid`).

Start the API and UI with the commands above. Existing tests can be run from project root with `PYTHONPATH=. .venv/bin/pytest -p no:cacheprovider`; frontend tests/build run from `frontend` with `npm test` and `npm run build`.

## Phase 16 historical research

Upload and validate separate `historical_options` and `underlying_history` datasets on the Data workspace page. Map an underlying symbol on each (or set the same explicit symbol context); map option timestamp, expiry, strike, option type, and either a market mark or bid/ask; map underlying timestamp and close, with OHLCV fields if available. Then open **Historical research**, select both validated dataset IDs, review their mapping/hash metadata, set timezone, prior-spot tolerance, pricing assumptions, model(s) and horizon(s), run the synchronization check, and start the run.

The API performs backward-only `merge_asof` matching and rejects a future spot match. Daily realized-volatility features are calculated from completed sessions; option rows receive prior-session features. IV, theoretical Black-Scholes values and Greeks reuse `src/pricing/`; GARCH and EGARCH reuse `src/models/`; XGBoost uses the existing ML feature and estimator helpers and requires uploaded OHLCV plus at least 100 matured training rows. Forecast origins are chronological, targets must mature before model fit, and scored windows do not overlap. Requested models that lack compatible sample/features are recorded as unavailable with warnings. Forecast metrics include MAE, RMSE, QLIKE, bias, and a limited-sample label where fewer than 30 evaluation windows exist.

A run is stored under `data/user_workspaces/<options-dataset-id>/research_runs/<run-id>/`. It records both dataset IDs and SHA-256 hashes, mappings, source/license labels, assumptions, validation counts, model configuration, and run timestamp. Per-run files include synchronized observations, underlying features, historical option analytics, IV term-structure observations, forecasts, metrics, feature importance, validation JSON, and a Markdown report. This increment supports at most 200,000 validated rows per historical upload and 100,000 option rows per research run to bound memory and per-row IV calculations. It does not write to the project's shared `data/features/` or reports.

New API endpoints:

- `GET /api/research/datasets` — validated historical upload catalog and supported model/horizon choices.
- `POST /api/research/compatibility` — shared-underlying-symbol check for a selected pair.
- `POST /api/research/validate` — backward-only synchronization check and coverage report.
- `POST /api/research/features` — bounded preview of synchronized prior-only underlying and option features; full feature/IV output is persisted by a run.
- `POST /api/research/runs` — execute and persist a reproducible workspace run.
- `GET /api/research/runs?options_dataset_id=...` — run history scoped to the options upload workspace.
- `GET /api/research/runs/{run_id}?options_dataset_id=...` — run status and bounded result preview.

Option candle closes and uploaded midpoints remain indicative observations, not executable fills. A successful research run does not establish strategy profitability.

## Phase 17 historical options strategy backtesting

Open **Strategy backtesting** after validating one historical-options upload and one underlying-history upload. Configure one of seven strategies, entry signal, expiry target, holding period, position sizing, costs, and risk limits. Forecast comparison signals can use a saved completed Phase 16 OOS run from the same options workspace and selected underlying dataset. The backtest is scored only on its final chronological 20% test partition; strategy inputs are not tuned on that test window.

Runs are stored separately at `data/user_workspaces/<options-dataset-id>/research_runs/backtests/<run-id>/`. Each run includes `metadata.json`, `metrics.csv`, `trades.csv`, `daily_pnl.csv`, and `research_report.md`; other workspaces and shared Phase 1–16 outputs are not rewritten. The page compares strategies under identical data and assumptions, displays test-period realized trade P&L, and links to CSV and Markdown exports. Result APIs return bounded previews rather than loading all trades into the browser.

API routes:

- `GET /api/backtests/strategies` and `GET /api/backtests/forecast-runs?options_dataset_id=...` — strategy and saved OOS forecast catalogues.
- `POST /api/backtests/runs` — run one strategy; returns completed status, metrics, and bounded previews.
- `POST /api/backtests/compare` — run the selected strategy set on the same datasets and assumptions; each strategy gets an isolated run record.
- `GET /api/backtests/runs?options_dataset_id=...` and `GET /api/backtests/runs/{run_id}?options_dataset_id=...&limit=100&offset=0` — scoped history and paginated results.
- `GET /api/backtests/runs/{run_id}/trades.csv?options_dataset_id=...` and `/report.md` — export run artifacts.

Close-only input produces `INDICATIVE_HISTORICAL_MARK` research and is never labeled executable. `executable_quotes` requires genuine validated bid/ask and displayed sizes; execution uses ask for buys and bid for sells through the existing Phase 13 fill helper. This workspace does not provide historical lot-size records, so the user-supplied lot size is disclosed as an assumption. No bid/ask is inferred from OHLC. See `reports/phase17_options_strategy_backtesting.md` for strategy rules, split methodology, risk/metric limits, and reproduction commands.

## Phase 17.1 existing local dataset integration

The same **Strategy backtesting** page can use **Existing cleaned NIFTY Parquet** without uploading, copying, or changing the raw/cleaned datasets. The local adapter reads one expiry partition at a time, applies Parquet date/strike/option-side filters, reduces minute candles to one latest observed mark per session and contract, then synchronizes NIFTY spot with a backward-only as-of match. The default maximum spot age is five minutes. Local runs are isolated under `data/processed/local_backtests/<run-id>/`, outside uploaded workspace folders.

Local API routes:

- `GET /api/backtests/local-data` — coverage, expiry list, cleaned row count and indicative/execution availability.
- `POST /api/backtests/local-runs` — run one of the seven existing strategies using local Parquet data.
- `POST /api/backtests/local-compare` — compare selected strategies on the same local sample and assumptions.
- `GET /api/backtests/local-runs/{run_id}` — bounded run result preview.
- `GET /api/backtests/local-runs/{run_id}/trades.csv` and `/report.md` — download run artifacts.

The project dataset has no genuine historical bid/ask prices or displayed quote sizes, so local runs are always `INDICATIVE_HISTORICAL_MARK`. Select dates, expiry, strike range and call/put side in the dashboard. Coverage and observed run results are documented in `reports/phase17_1_local_dataset_integration.md`.

## Phase 18 strategy robustness

Open **Strategy robustness** in the dashboard to compare the seven existing strategies over the continuous local options-data segment. The analysis uses the existing Phase 17 engine, compares fixed candidate values for momentum, IV versus realized volatility, IV skew, GARCH/EGARCH forecast versus IV and past-only volatility regime rules, and makes one-factor variations in strike steps, target expiry, holding period, stop/target levels and position sizing. It evaluates the candidate grid on two chronological validation folds, selects parameters from those folds only, then freezes them for the last-period holdout. The final holdout is also replayed with conservative and stress costs.

API: `POST /api/backtests/local-robustness` runs the analysis; `GET /api/backtests/local-robustness/report.md` and the `sensitivity.csv`, `periods.csv`, `selection.csv` and `regimes.csv` routes download saved outputs. Outputs go to `data/features/options_strategy_robustness_*.csv` and `reports/options_strategy_robustness*.png|md`. The negative-P&L breakdown for saved Phase 17.1 baseline ledgers is written to `data/features/options_strategy_negative_pnl_diagnostics.csv`.

All local outputs are indicative close-mark research. The bounded candidate grid is not an exhaustive combinatorial search, small validation/regime samples remain uncertain, and actual historical spread costs cannot be measured without bid/ask data. Reproduce from the project root using the command in `reports/options_strategy_robustness.md`.
