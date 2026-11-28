# Phase 12 — Multi-Strategy Portfolio Research

## Reused components and missing inputs

Reused the Phase 8 payoff/Greek helpers, Phase 10 indicative strategy candidate datasets and synchronized options snapshots, Phase 7/6 alpha/regime labels, Phase 11 portfolio risk limits and model context. New code supplies the common candidate schema, causal signal lookup, non-overlapping walk-forward allocation, capital/risk scaling and comparisons.
No actual holdings, exchange lot history, executable bid/ask quotes, completed portfolio trades, or portfolio daily return series exist. Phase 8 trade and daily P&L files are empty, so no executable or actual portfolio backtest is possible.

## Strategy candidate interface

Built 3,305 historical candidate rows across 5 strategies. Long call/put candidates use paired nearest-ATM contracts from valid synchronized snapshots; straddle, strangle and iron-condor candidates reuse Phase 10 outputs. Each row includes entry condition, assumed exit-at-expiry condition, capital/max-loss per index unit, max profit, breakevens, Greeks, expiry, sizing note and price provenance. Candidate quantities are fractional research units because lot-size history is absent.

Each candidate is annotated with the prior-session volatility regime, latest prior-date Phase 7 alpha/forecast context, and latest same-expiry VRP signal strictly before entry. The alpha context includes prior volatility percentile and GARCH/EGARCH/XGBoost forecasts; it is carried for inspection, not used to create directional trades. Signal counts include: NO_PRIOR_SIGNAL: 3285, CONFLICTING_PRIOR_SIGNALS: 20. There are no usable lagged IV_CHEAP/IV_RICH observations in this sample, so the VRP override was not exercised. The risk-budget method uses documented regime-dependent budgets (and would adjust for a valid lagged VRP signal); these are configurable research assumptions, not learned from the full sample. Other methods use only past settled outcomes.

## Walk-forward allocation design

Five strategy returns are normalized by each candidate's maximum theoretical loss per underlying unit. Evaluation periods require all five candidates for the same entry date and expiry. A chronological purge keeps only trades whose entry is strictly after the previous selected expiry, preventing overlapping outcomes. The first 20 complete periods are calibration only; weights for each evaluated period use only the preceding 20 settled periods. All allocation methods share the same 62 out-of-sample periods.
Methods: equal capital (equal risk-capital shares); equal risk (inverse trailing standard deviation); volatility targeted (equal weights scaled down toward 10% prior per-period volatility); risk budget (configured volatility-regime shares, with an optional lagged VRP override). All weights obey maximum concentration 35%. Capital and Greek exposure caps reuse Phase 11 defaults; allocations are scaled to capital, maximum loss, delta, gamma and vega limits. These are research controls, not market standards.

## Allocation comparison

Every result below is **indicative historical candidate analysis**, not executable historical portfolio performance. It assumes expiry payoff from underlying settlement close and option candle-close premiums, fractional units, no costs, and sequential compounding of a notional ₹100,000 research bankroll.

| Method | periods | indicative total return | approximate Sharpe | max drawdown | mean capital use | mean concentration | turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| equal_capital | 62 | -28.5% | -0.91 | -43.5% | 4.0% | 20.0% | 0.02 |
| equal_risk | 62 | -31.4% | -1.27 | -43.4% | 3.6% | 33.2% | 0.01 |
| volatility_targeted | 62 | -28.5% | -0.91 | -43.5% | 4.0% | 20.0% | 0.02 |
| risk_budget | 62 | -24.8% | -0.88 | -37.5% | 3.6% | 35.0% | 0.01 |

These descriptive diagnostics do not establish profitability or a stable allocation edge. No method was consistently positive; the risk-budget result was less negative in this indicative sample, but that is not evidence of an edge. Equal-capital and volatility-targeted outcomes coincide because the target did not require additional leverage and Phase 11 exposure caps controlled scale. Annualized ratios are approximate because holding periods vary and observations are few. The 20-period warm-up and purging reduce look-ahead/overlap, but the sample remains short and close-only marks are not executable.

Mean strategy mix shares excluding unallocated cash:

| Method | long_call | long_put | long_straddle | long_strangle | iron_condor |
|---|---:|---:|---:|---:|---:|
| equal_capital | 20.0% | 20.0% | 20.0% | 20.0% | 20.0% |
| equal_risk | 21.6% | 16.1% | 33.1% | 17.9% | 11.4% |
| volatility_targeted | 20.0% | 20.0% | 20.0% | 20.0% | 20.0% |
| risk_budget | 15.4% | 13.9% | 35.0% | 21.6% | 14.2% |

Spearman correlation of candidate returns on the common purged periods:

| Strategy | long_call | long_put | long_straddle | long_strangle | iron_condor |
|---|---:|---:|---:|---:|---:|
| long_call | 1.00 | -0.86 | 0.12 | 0.01 | -0.00 |
| long_put | -0.86 | 1.00 | 0.40 | 0.45 | -0.27 |
| long_straddle | 0.12 | 0.40 | 1.00 | 0.88 | -0.54 |
| long_strangle | 0.01 | 0.45 | 0.88 | 1.00 | -0.34 |
| iron_condor | -0.00 | -0.27 | -0.54 | -0.34 | 1.00 |

Average allocated risk contributions across methods and OOS periods:

| Strategy | Mean capital allocated | Mean absolute delta | Mean absolute gamma | Mean absolute vega / IV pp |
|---|---:|---:|---:|---:|
| long_call | ₹763.22 | 2.0698 | 0.003837 | ₹49.25 |
| long_put | ₹689.70 | 2.0434 | 0.004602 | ₹52.54 |
| long_straddle | ₹1025.60 | 0.1192 | 0.005861 | ₹71.81 |
| long_strangle | ₹759.97 | 0.1812 | 0.008944 | ₹111.20 |
| iron_condor | ₹651.02 | 0.0528 | 0.003245 | ₹40.08 |

The correlation matrix uses only common OOS periods; positive or low correlation alone does not prove diversification after gaps, costs or mark bias.

## Result categories

- **Theoretical:** candidate payoff profiles and maximum gain/loss use existing payoff helpers.
- **Indicative historical mark analysis:** allocation outputs combine observed option candle closes with expiry index close payoff. No option exit quotes, intraperiod marks, fees or slippage are present.
- **Executable:** not available. The source has no bid/ask quotes, and Phase 8 trade/P&L outputs contain zero records. No prices were fabricated.

## Remaining limitations

- VRP signal coverage is sparse; no usable causal IV_CHEAP/IV_RICH signal aligned to the prior same-expiry observation was available in this candidate set. The risk budget is regime-aware, but its IV-signal override did not activate.
- No portfolio history exists for valid actual CAGR, Sharpe, Sortino, drawdown, turnover or capital utilization. Values above are explicitly indicative research diagnostics.
- Fractional per-index-unit sizing omits exchange lot size, margin, discrete fills, taxes, bid/ask, liquidity and trade overlap beyond the non-overlapping research schedule.
- Further work needs licensed historical bid/ask, contemporaneous NIFTY chain and spot, lot-size/margin history, real position/portfolio returns, and a larger point-in-time signal dataset.

No profitability or live-trading claim is made.

## Reproduction

```bash
.venv/bin/python -m src.portfolio.allocation_engine
PYTHONPATH=. .venv/bin/pytest
```
