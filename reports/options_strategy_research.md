# Phase 8 — Options Strategy Research and Backtesting

## Result and execution gate

Four payoff definitions are implemented: long call, long put, long straddle, and defined-risk iron condor. Their payoff diagrams use genuine observed one-minute candle closes from 2021-05-24 for 2021-05-27 expiry, with the observed NIFTY spot 15179.15. They are indicative theoretical expiry scenarios, before fees, and are not executable historical performance.

An executable options backtest was **not run**. The source contains 29,292,122 option bars but **zero files with bid/ask fields**. A candle close is not an observed fill. The execution helper requires timestamped non-crossed bid/ask quotes and raises an error when they are missing; it never fabricates a spread. Consequently trade, daily-P&L, and performance outputs are empty/marked not run, rather than zero-return results.

## Data quality

- Expiry files: **83**, filenames 2021-05-27 through 2026-06-09.
- Option bars: **29,292,122**, observed trading dates 2021-05-07 through 2026-06-03 (436 dates).
- NIFTY intraday spot: **1262 dates**, 2021-05-24 through 2026-07-02.
- Option/spot overlapping dates: **425**. Same-timestamp spot matches in raw option bars: **28,989,582**.
- Call bars: **14,209,543**; put bars: **15,082,579**; paired same-time strike observations: **6,662,916**.
- Per-expiry distinct strikes: **80–160**. Contract/time duplicate rows (all members of repeated keys): **4,807,559**; missing/nonpositive closes: **0/0**; missing volume/open interest: **0/0**; zero-volume / zero-open-interest rows: **147,336/16,311,785**.
- Paired IV/forecast context rows in the existing aligned file: **26**; horizon counts: `{1: 24, 5: 2}`. This is sparse context only and does not train a model or trigger trades. The 13 VRP observations are not used as a training dataset.
- Every observed expiry file has only OHLCV/close and open interest; there are no bid/ask quotes. Entry/exit close marks, spread, queue position, and fill probability are unavailable. Volume and OI describe activity/open positions but do not reveal executable depth.

The row-by-file audit is in `data/features/options_strategy_data_quality.csv`. Original source attribution: `bsakash137/india-index-options-1m`, fork relationship `thetrademarkk/india-index-options-1m`, CC-BY-NC-4.0 (non-commercial use only).

## Strategy definitions and entry research rules

| Strategy | Payoff / risk | Candidate research condition (not an order rule) |
|---|---|---|
| Long call | Pay debit; uncapped upside; breakeven strike + debit | Positive past return momentum; forecast/IV context may describe risk but does not select a profitable entry by itself. |
| Long put | Pay debit; maximum loss is premium; payoff capped by strike | Negative past return momentum; no directional edge is assumed. |
| Long straddle | Buy call and put at one strike; loss is total debit; two breakevens | Consider only as a volatility-magnitude hypothesis if forecast volatility exceeds IV; test forecast quality and costs separately. |
| Iron condor | Defined-risk short put spread plus short call spread; max gain is credit, max loss is wider wing less credit | Consider only as a range/IV-rich hypothesis in a suitable regime; high IV alone is not enough. |

Expiry selection must use an observed future expiry, never an already-expired contract; strike selection uses paired strikes from the available chain. Position sizing is integer contracts constrained by a stated risk budget and maximum loss. Contract lot size must be supplied from the applicable historical exchange specification; it is not hard-coded because lot sizes can change over time. No parameter optimization was performed.

## Pricing, forecasts, and Greeks

Black–Scholes, CRR binomial pricing, implied volatility, and analytical Black–Scholes Greeks already existed and were reused. This phase adds signed leg aggregation and tests the Greeks against finite differences. Delta estimates spot sensitivity; gamma measures how delta changes; theta is daily time decay; vega is per one volatility percentage point; rho is per one interest-rate percentage point. Long calls/puts have positive vega; the straddle generally has positive gamma and negative theta; an iron condor commonly has negative gamma/vega and positive theta until a large move or volatility rise overwhelms carry. Rate sensitivity is usually smaller for short-dated index options but is included.

GARCH, EGARCH, XGBoost, regimes, and alpha outputs are carried as research context only. Existing IV/forecast rows are horizon-aligned only where supplied by the Phase 4 pipeline, and are sparse. A variance spread is not treated as expected profit. The existing flat risk-free/dividend assumptions remain 5%/1% in IV features; this phase does not refit them.

## Performance and limitations

No strategy has a historical executable return, Sharpe, drawdown, win rate, turnover, margin path, or buy-and-hold comparison because the required fills do not exist. `options_strategy_metrics.csv` explicitly marks all four strategies `NOT_RUN_NO_EXECUTABLE_BID_ASK`; blank metrics are unknown, not zero. An execution cost configuration and bid/ask round-trip primitive are included for future quote data, but results cannot be meaningfully computed now. This is not a backtest and no profitability claim is made.

The dataset is suitable for: (1) payoff diagrams using actual observed marks, (2) option-chain/coverage research, (3) historical IV/forecast relationship checks on the sparse aligned sample, and (4) Greek and payoff validation. It is not suitable for claiming executable entry/exit prices or realistic performance from close marks alone. Transaction costs, exchange fees, taxes, spread, slippage, market impact, margin rules, and lot-size history would all need reliable historical inputs before a realistic backtest. Current daily OHLCV features can support close-time research, but a signal observed at a close cannot be filled at that same close without a timing assumption.

## Outputs and reproduction

The payoff layer is `src/strategies/options_payoffs.py`; executable quote gating and metric helpers are `src/backtesting/options_execution.py`; the audit/report runner is `src/backtesting/options_strategy_research.py`.

Run from the project root:

```bash
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m src.backtesting.options_strategy_research
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```
