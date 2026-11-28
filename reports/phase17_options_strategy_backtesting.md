# Phase 17 — Historical Options Strategy Backtesting Engine

## Status

The reusable engine and dashboard integration are implemented. **No genuine historical backtest was run in this project workspace:** `data/user_workspaces/` contains no validated user uploads. The project’s options candles are indicative closing marks and its checked-in quote audit reports no bid/ask data. Synthetic fixtures are used only by automated software tests and are not market-performance evidence.

## Architecture and reused components

- `src/backtesting/historical_strategy_backtest.py` runs each simulation inside the selected options upload’s `research_runs/backtests/<run_id>/` folder. It records both dataset IDs, SHA-256 hashes, configuration, split, status, and artifacts. The options and underlying uploads remain separate and are joined with backward as-of spot lookup.
- `src/backtesting/options_execution.py` supplies the existing bid/ask, quote-size, lot, partial-fill, cost and mark validation primitives. Executable quote mode requires valid bid/ask and displayed sizes; a close is never substituted. The user must also supply the lot size because historical contract specifications are not available in the workspace schema.
- `src/strategies/options_payoffs.py` supplies existing payoff and Greek helpers. This phase adds bull-call and bear-put spread legs and their bounded payoff profiles.
- `backend/app/main.py` exposes the catalogue, run, compare, run-history, bounded result, ledger-download, report-download, and saved OOS forecast-run endpoints.
- The React **Strategy backtesting** page configures a run, compares all strategies on identical datasets and assumptions, plots the realized test-period equity path, previews up to 100 trades, and downloads a full CSV ledger and Markdown report.

## Supported strategy and entry rules

The engine supports long call, long put, bull call spread, bear put spread, long straddle, long strangle, and iron condor. It chooses the nearest paired ATM strike, uses observed paired strikes for wings, and selects the future expiry closest to the configured calendar-day target. Date-only expiries are interpreted at the user-configured local close time (default 15:30 in the dataset timezone). Each leg must have an observed entry and exit mark.

Entry rules are: unconditional; prior-session momentum up/down; calculated ATM implied volatility rich/cheap versus trailing realized volatility; past-only high/low volatility regime; put/call IV skew; and a saved Phase 16 out-of-sample forecast above/below IV. Forecast rules use only the selected completed forecast run and chosen model/horizon; because those forecasts are date-level after-close values, the engine uses the latest forecast origin strictly before the option entry session. IV uses the existing Black–Scholes inversion with configurable rate/dividend assumptions and ACT/365 maturity. Regime thresholds use past realized-volatility observations only.

Exit rules include a configured profit target, loss limit, or maximum holding sessions. The simulation is serial, with at most one open strategy position. Missing, stale or unmatched contract marks skip that candidate; the engine does not interpolate. Expiry exits use an observed option mark, not an inferred official settlement value.

## Validation and result classification

Runs reserve a chronological 60%/20%/20% train/calibration/test split and report trades and metrics only for the final test partition. Strategy parameters are provided before the run and are not optimized on the holdout. Positions cannot overlap, preventing overlapping trade leakage. Spot observations are selected at or before the option decision timestamp; tests include a deliberately later spot row and assert that it is not used.

- `INDICATIVE_HISTORICAL_MARK`: premiums are observed candle marks. Configured brokerage, exchange/regulatory charges, taxes and slippage are deducted, but the results are **not executable performance** and do not model bid/ask spread.
- `HISTORICAL_BID_ASK_SIMULATION`: observed side-appropriate bid/ask fills must pass the existing quote-size and freshness checks. It remains a simulation; a user-supplied lot size and cost assumptions are recorded.
- Synthetic fixtures are restricted to automated tests and labeled as synthetic test data.

Stored metrics include daily mark-to-market P&L from the selected contract marks while positions are open, with brokerage and configured charges booked on entry and exit. The report includes total net P&L, return on starting capital, trade count, win rate, average winning/losing trade, profit factor, max drawdown, holding period, capital utilization and entry Greeks. CAGR, daily volatility, Sharpe and Sortino are emitted only when the test partition contains at least 60 sessions. The engine does not have historical margin or official settlement series. Risk guards include per-trade max-loss budget, daily mark-to-market loss stop, mark-to-market drawdown stop, configurable delta/gamma/vega and delta-notional caps, and a single-position limit. Partial multi-leg fills are reported by the quote helper and the candidate is skipped unless all legs can be filled; it does not leave unhedged positions in the simulation.

## APIs

- `GET /api/backtests/strategies`
- `GET /api/backtests/forecast-runs?options_dataset_id=...`
- `POST /api/backtests/runs`
- `POST /api/backtests/compare`
- `GET /api/backtests/runs?options_dataset_id=...`
- `GET /api/backtests/runs/{run_id}?options_dataset_id=...&limit=100&offset=0`
- `GET /api/backtests/runs/{run_id}/trades.csv?options_dataset_id=...`
- `GET /api/backtests/runs/{run_id}/report.md?options_dataset_id=...`

## Reproduction

From the project root:

```bash
PYTHONPATH=. MPLCONFIGDIR=/private/tmp/mpl PYTHONPYCACHEPREFIX=/private/tmp/pycache .venv/bin/pytest -p no:cacheprovider
cd frontend && npm test && npm run build
```

The synthetic sample is exercised by `tests/test_historical_strategy_backtest.py`. It validates spread payoffs, isolated run persistence, close-only labeling, backward spot alignment and the executable-quote gate; its generated trade values are test fixtures, not genuine market results.

Run the app using the existing commands in `backend/README.md`. Upload and validate separate historical-options and underlying-history files in **Data workspace**, then open **Strategy backtesting**. Use licensed quote data and the applicable historical lot-size specifications before choosing quote-based simulation.
