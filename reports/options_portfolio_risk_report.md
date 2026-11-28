# Phase 11 — Options Portfolio Risk Report

## Portfolio and provenance

The project contains no actual portfolio holdings. For a reproducible demonstration, this report uses a hypothetical one-unit long ATM straddle assembled from the latest eligible paired NIFTY options snapshot (2026-05-13; expiry 2026-05-19). Option closes and IVs are observed indicative marks; quantities and lot size (one underlying unit) are hypothetical. Entry/current marks are set to those observed closes for the illustration. The marks are not executable bid/ask quotes.
Underlying spot: 23398.25; strike: 23400.00; observed option IVs: call 20.10%, put 16.93%. Risk-free rate 5% and dividend yield 1% follow the snapshot builder assumptions.

## Aggregate Greeks

Signed position quantity times lot size scales each option Greek. Totals: delta 0.029201; gamma 0.00144519; theta -36.9060 ₹/calendar day; vega 23.9244 ₹ per 1 IV percentage point; rho 0.0395 ₹ per 1 rate percentage point.
Aggregate Greek finite-difference check, maximum absolute discrepancy by measure: delta 1.45e-07, gamma 2.2e-09, theta_per_day 0.155, vega_per_1pct 2.43e-05, rho_per_1pct 1.51e-06.
Delta estimates small spot sensitivity; gamma measures how delta changes with spot; theta estimates one calendar day of time decay; vega measures sensitivity to a 1-point IV move; rho measures sensitivity to a 1-point rate move. They are local approximations and are not added to full-repricing scenario P&L.

## Scenario and stress results

Full Black-Scholes revaluation crosses the configured 9 spot shocks, 7 absolute IV shocks and elapsed calendar-day cases. Worst grid result is ₹-442.29 at spot shock +0%, IV shock -20 percentage points, with 5 calendar days elapsed. P&L is change from current mark, with the zero-shock/zero-time case anchored at zero. It reprices once and does not add Greek approximations, avoiding double counting. At expiry, marks are intrinsic value and IV shocks no longer affect value.

## Simulated VaR and Expected Shortfall

One-session scenario distributions are simulations, not historical outcomes. GBM uses current average IV, zero expected spot drift and the existing GBM terminal simulator. Separate GARCH, EGARCH and XGBoost forecast-volatility scenarios use the latest one-step forecast strictly before the option snapshot date as GBM sigma; each is a prior-origin volatility reference, not a same-date forecast. Merton uses the prior GARCH diffusion volatility plus explicit assumed jump parameters (3 jumps/year, mean log jump −5%, jump SD 12%). All options are repriced with their existing IV held fixed; price distribution and option-mark changes are separate assumptions.

| Model | Confidence | n | VaR loss | ES loss | Mean P&L |
|---|---:|---:|---:|---:|---:|
| GBM_CURRENT_IV | 95% | 10000 | ₹57.10 | ₹57.25 | ₹-0.88 |
| GBM_CURRENT_IV | 99% | 10000 | ₹57.32 | ₹57.32 | ₹-0.88 |
| GARCH_FORECAST_VOL_GBM | 95% | 10000 | ₹57.12 | ₹57.26 | ₹-5.89 |
| GARCH_FORECAST_VOL_GBM | 99% | 10000 | ₹57.32 | ₹57.32 | ₹-5.89 |
| MERTON_JUMP_DIFFUSION | 95% | 10000 | ₹57.07 | ₹57.24 | ₹18.36 |
| MERTON_JUMP_DIFFUSION | 99% | 10000 | ₹57.31 | ₹57.32 | ₹18.36 |
| EGARCH_FORECAST_VOL_GBM | 95% | 10000 | ₹57.08 | ₹57.24 | ₹14.39 |
| EGARCH_FORECAST_VOL_GBM | 99% | 10000 | ₹57.31 | ₹57.32 | ₹14.39 |
| XGBOOST_FORECAST_VOL_GBM | 95% | 10000 | ₹57.17 | ₹57.27 | ₹-19.14 |
| XGBOOST_FORECAST_VOL_GBM | 99% | 10000 | ₹57.32 | ₹57.32 | ₹-19.14 |

VaR is the loss quantile at the stated confidence. Expected Shortfall is the average loss in the tail beyond that quantile and describes severity beyond VaR.

## Historical risk

Historical portfolio VaR/ES, volatility, downside deviation and drawdown are unavailable: there is no portfolio return history. The existing Phase 8 options strategy daily P&L file has 0 rows. NIFTY spot returns and theoretical/indicative strategy payoffs are not substituted for actual portfolio returns.

## Research risk controls

- max_scenario_loss: observed 442.293 vs configured 50000 — **WITHIN_LIMIT** (research warning only).
- max_abs_delta: observed 0.0292007 vs configured 50 — **WITHIN_LIMIT** (research warning only).
- max_abs_gamma: observed 0.00144519 vs configured 0.02 — **WITHIN_LIMIT** (research warning only).
- max_abs_vega_per_1pct: observed 23.9244 vs configured 1000 — **WITHIN_LIMIT** (research warning only).
- max_capital_usage: observed 443.3 vs configured 100000 — **WITHIN_LIMIT** (research warning only).

## Limitations and additional requirements

- Heston's current function returns option price estimates but not terminal path samples, so it is not used to calculate portfolio VaR/ES. GARCH/EGARCH/XGBoost volatility scenarios are one-step forecast-vol GBM distributions, not recursive conditional-variance paths.
- Merton jump parameters are explicit illustrative assumptions, not fitted to a trading strategy or validated as risk-neutral parameters.
- Black-Scholes assumes European exercise and constant volatility/rates/yield. It does not model volatility smile dynamics, discrete dividends, liquidity gaps, margin, bid/ask, fees or execution.
- Professional risk requires actual positions, historical portfolio marks/returns, contemporaneous bid/ask, margin and capital rules, contract lot history, correlated multi-underlying factors, calibrated volatility/jump models and backtested limits.
- No profitability, live execution, or historical portfolio performance is claimed.

## Reproduction

```bash
.venv/bin/python -m src.risk.options_portfolio_risk
PYTHONPATH=. .venv/bin/pytest
```
