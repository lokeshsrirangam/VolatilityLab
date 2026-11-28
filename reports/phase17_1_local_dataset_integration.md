# Phase 17.1 — Existing Historical Data Integration

## Result classification

All results in this report are **indicative close-mark research**, not executable backtest results. The source has no historical bid/ask prices or displayed quote sizes. No quotes were fabricated. The one-unit position sizing and charges below are research assumptions; the dataset does not provide historical contract lot specifications.

## Source data inspected and used

| Dataset | Schema / coverage | Use |
| --- | --- | --- |
| `data/processed/options_clean/expiry=*/part-0.parquet` | 83 expiry partitions overall. Clean schema includes timestamp, OHLCV, volume, open interest, trading day, underlying, strike, option type, expiry, quality flags and synchronized spot fields. Cleaner summary reports 26,886,908 cleaned rows from 29,292,122 source rows. | The selected 2024-11-28 through 2026-06-03 period read 78 expiry partitions and 25,067,473 rows after Parquet date filters, then reduced them to 107,018 latest-per-session contract marks. |
| `data/raw/index/NIFTY.parquet` | 486,050 one-minute rows; 2021-05-24 through 2026-07-02; timestamp, OHLCV, trading day and symbol. | 160,965 rows were read for the selected dates plus the 45-day past-only context. All 107,018 option marks received a backward-only NIFTY match within 300 seconds. |
| `data/features/options_cleaning_summary.json`, `data/features/options_cleaning_audit_by_expiry.csv`, `data/features/options_session_coverage.csv` | 83 expiry audit entries; option dates begin 2021-05-07; 425 total option/spot overlap sessions from 2021-05-24 through 2026-06-03 (361 sessions from 2024-11-28 onward). Calls and puts are both represented. | Coverage, expiry, strike range and source-quality provenance. |

The tested interval contains option marks from **2024-11-28 through 2026-06-03**. The original cleaned dataset has 83 expiry files; the backtest selected the 78 partitions intersecting the requested interval. Available strikes overall span 10,000–31,000. The historical spot source continues to 2026-07-02, but the options/spot overlap used here ends 2026-06-03.

## Adapter and synchronization

`backend/app/services/local_parquet_data.py` reads one expiry partition at a time, pushes date/strike/type filters into Parquet, filters invalid or unsynchronized rows, and retains the latest observed option mark for each session/expiry/strike/type. It then reads only the selected spot interval plus 45 days of context. A backward `merge_asof` with a configurable five-minute default tolerance links each option mark to the latest spot timestamp at or before it. There is no nearest/future matching or price interpolation.

Local runs are stored separately under `data/processed/local_backtests/<run-id>/`; uploads and other user workspaces remain untouched. The Strategy Backtesting page now offers existing cleaned NIFTY Parquet as a selectable source, with date, expiry, strike range, option type and strategy filters. Forecast-based entries that require a saved upload-workspace forecast run are rejected for this local source rather than silently substituted.

## Backtest setup

- Evaluation dates: 2024-11-28 to 2026-06-03.
- Chronological split: 60% train / 20% calibration / 20% test; scored test dates: **2026-02-04 to 2026-06-03**, 74 daily rows.
- All strategies used the same data and split, `always` entry, one-session holding, nearest available expiry to the 20-calendar-day target, and existing Phase 17 strike selection/payoff logic.
- Position size: quantity 1 × lot size 1, starting capital ₹1,000,000. Lot size 1 is a normalization assumption, not a claim about historical exchange contract sizes.
- Costs: ₹20 per leg order on entry and exit; exchange, regulatory, taxes and slippage set to zero. This is only a partial hypothetical cost model.
- Metrics are based on the existing engine's daily mark-to-market output. Trade counts are modest, and Sharpe/CAGR values are descriptive only.

## Out-of-sample indicative results

| Strategy | Trades | Net P&L (₹) | Win rate | Profit factor | Return on starting capital | Sharpe | Max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Call | 29 | -1,519.20 | 34.5% | 0.366 | -0.152% | -3.825 | -0.153% |
| Long Put | 29 | -1,833.00 | 24.1% | 0.334 | -0.183% | -4.359 | -0.208% |
| Bull Call Spread | 24 | -1,655.85 | 4.2% | 0.100 | -0.166% | -10.038 | -0.166% |
| Bear Put Spread | 23 | -2,170.05 | 4.3% | 0.047 | -0.217% | -9.165 | -0.217% |
| Long Straddle | 29 | -3,352.20 | 20.7% | 0.117 | -0.335% | -8.098 | -0.335% |
| Long Strangle | 22 | -1,831.40 | 13.6% | 0.101 | -0.183% | -8.539 | -0.183% |
| Iron Condor | 19 | -3,055.40 | 0.0% | 0.000 | -0.306% | -16.182 | -0.306% |

These outcomes are not evidence of profitability or lack of profitability. They reflect indicative closes, short one-session holding periods, sparse daily snapshots, the selected test window, the one-unit normalization and the configured incomplete cost assumptions. There are not enough independent observations to support strategy rankings or robust performance conclusions.

## Artifacts and reproduction

Each strategy run has its own `metadata.json`, `metrics.csv`, `trades.csv`, `daily_pnl.csv` and `research_report.md` under `data/processed/local_backtests/<run-id>/`. API endpoints expose the catalog, local run/compare, paginated results and downloadable trade/report files.

From the project root, start the API with:

```bash
.venv/bin/uvicorn backend.app.main:app --reload
```

Then use **Strategy Backtesting → Existing cleaned NIFTY Parquet**, set the date interval, and choose **Compare all strategies**. The equivalent programmatic call is `backend.app.services.local_backtests.run_local_compare(config, STRATEGIES)`; use date bounds `2024-11-28` and `2026-06-03` and `execution_mode="indicative_close"` to reproduce this run.

## Validation and limitations

- Unit tests verify local filters and backward-only spot synchronization, including rejection when only a future spot print would be within tolerance.
- Existing Phase 17 tests continue to exercise trade construction, risk limits and result persistence.
- Raw and cleaned source datasets were read only; this integration did not download data.
- Bid/ask execution remains unavailable. Historical lot-size specifications and complete transaction charges are also unavailable in this dataset.
- The most recent options/spot overlap session is 2026-06-03, despite later spot-only coverage.
