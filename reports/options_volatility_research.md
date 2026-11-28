# Phase 10 — Options Volatility Research

## Data and methods

Used 93,058 existing synchronized option snapshots (2021-05-24 00:00:00 to 2026-05-19 00:00:00) and 80,269 rows with a numeric IV. IV is expressed as annualized percent; variance is squared decimal volatility on an annualized basis. ATM is the nearest observed strike to synchronized spot, averaging call and put IV when both are available. Smile/term charts plot only observed marks; no strike or expiry interpolation is performed.

Forecast/realized targets are built from the next H observed NIFTY trading-session log returns as sqrt(252 × mean(r²)); forecasts and IV are annualized percent. Forecast date and option expiry must match exactly to one of H=(1, 5, 10, 20) exchange sessions using the actual NIFTY trading calendar. Realized outcomes are used only as evaluation labels. Overlapping target windows are excluded from the headline comparison by a chronological greedy non-overlap filter.

Pricing assumptions inherited from the snapshot builder: risk-free rate 5%, dividend yield 1%. Options use observed candle closes and are indicative marks. Greeks are reused from existing calculations (theta per calendar day, vega per 1 IV percentage point); strategy Greeks are aggregated per index unit.

## IV smile, skew and term structure

There are 1,011 date-expiry groups; 986 have multiple observed strikes, and 555 have both observed points within 10 delta points of 25-delta. Average observed 25-delta put-minus-call skew is 0.903 vol points (n=555); median is 0.490. A positive value means put IV exceeded call IV in this sample. These are descriptive marks, not an interpolated surface.

Term structure is shown only on dates with at least two observed expiries, using nearest-strike ATM marks. Sparse and irregular expiry coverage means it should not be read as a continuous surface.

## Implied versus realized volatility

Exact-maturity matches: 106 unique date-expiry-horizons (each joined to 4 forecast models); 424 model rows remain after the non-overlap filter. Coverage by horizon is {1.0: 77, 5.0: 28, 10.0: 1}; there are no exact 20-session matches.

Headline non-overlapping IV versus subsequent realized volatility (annualized variance; 95% normal-approximation CI):

| Horizon | n | Mean IV (%) | Mean realized (%) | Mean IV−RV variance | 95% CI |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 77 | 15.80 | 9.77 | 0.0129408 | [0.00456806, 0.0213135] |
| 5.0 | 28 | 13.64 | 11.62 | 0.00338801 | [-0.00215651, 0.00893252] |
| 10.0 | 1 | 34.16 | 13.57 | 0.0983117 | [nan, nan] |

Model forecast accuracy on matched origins (volatility percentage points):

| Model | Horizon | n | MAE | RMSE |
|---|---:|---:|---:|---:|
| EGARCH(1,1) | 1.0 | 77 | 7.77 | 9.06 |
| EGARCH(1,1) | 5.0 | 28 | 4.80 | 5.95 |
| EGARCH(1,1) | 10.0 | 1 | 7.92 | 7.92 |
| GARCH(1,1) | 1.0 | 77 | 7.37 | 8.75 |
| GARCH(1,1) | 5.0 | 28 | 5.49 | 6.95 |
| GARCH(1,1) | 10.0 | 1 | 10.61 | 10.61 |
| Rolling Historical Volatility (20d) | 1.0 | 77 | 7.53 | 9.23 |
| Rolling Historical Volatility (20d) | 5.0 | 28 | 5.81 | 7.48 |
| Rolling Historical Volatility (20d) | 10.0 | 1 | 15.08 | 15.08 |
| XGBoost | 1.0 | 77 | 6.17 | 8.00 |
| XGBoost | 5.0 | 28 | 4.91 | 6.06 |
| XGBoost | 10.0 | 1 | 2.60 | 2.60 |

By origin regime, independent IV−RV variance spread:

| Regime | n | Mean spread | 95% CI |
|---|---:|---:|---:|
| EXTREME_VOLATILITY | 10 | 0.0411615 | [0.00700243, 0.0753207] |
| HIGH_VOLATILITY | 36 | 0.0153285 | [0.00226448, 0.0283926] |
| LOW_VOLATILITY | 44 | 0.0049338 | [0.00188622, 0.00798138] |
| NORMAL_VOLATILITY | 16 | 0.000567965 | [-0.0179201, 0.0190561] |

By calendar year, independent IV−RV variance spread (a simple stability check):

| Year | Horizon | n | Mean spread |
|---:|---:|---:|---:|
| 2024 | 1.0 | 5 | 0.00160707 |
| 2025 | 1.0 | 52 | 0.0119876 |
| 2025 | 5.0 | 20 | 0.00302605 |
| 2026 | 1.0 | 20 | 0.0182525 |
| 2026 | 5.0 | 8 | 0.0042929 |
| 2026 | 10.0 | 1 | 0.0983117 |

Positive IV−RV means IV exceeded future realized volatility in that sample. IV−RV is independent of forecast model; forecast error is model-specific. Year-by-year estimates can be noisy. One-session and five-session coverage supports descriptive analysis, but the single 10-session match and zero 20-session matches do not support conclusions.

## Strategy research

Historical candidate entries use exact paired observed contracts where present. Long straddle uses the nearest paired ATM strike. Long strangle uses actual OTM call/put deltas nearest ±0.25, requiring each to be within 0.15 delta. Iron condor reuses the project’s existing paired-strike selector. One index unit is used because historical lot size is not part of this research calculation. Expiry P&L subtracts indicative entry premiums from intrinsic settlement value based on the observed NIFTY expiry close; this is not daily mark-to-market and assumes the indicative entry close could be obtained.

- Long ATM straddle: n=735; mean indicative expiry P&L ₹12.50 per index unit (95% normal-approximation CI ₹-26.21 to ₹51.21); median ₹-52.85; win fraction 40.8%.
  Exact-maturity context with XGBoost: n=105; mean entry IV 15.23%, forecast RV 10.83%, subsequently observed RV 10.27%. This subset is selected and does not establish a strategy effect.
  Regime mean P&L (n, ₹ per index unit): EXTREME_VOLATILITY (35, 43.96); HIGH_VOLATILITY (288, 56.72); LOW_VOLATILITY (250, -54.99); NORMAL_VOLATILITY (160, 23.29)
  Rows without an aligned Phase 6 regime label: 2.
- Long observed 25-delta OTM strangle: n=555; mean indicative expiry P&L ₹-27.80 per index unit (95% normal-approximation CI ₹-40.91 to ₹-14.69); median ₹-74.20; win fraction 26.5%.
  Exact-maturity context with XGBoost: n=105; mean entry IV 15.88%, forecast RV 10.83%, subsequently observed RV 10.27%. This subset is selected and does not establish a strategy effect.
  Regime mean P&L (n, ₹ per index unit): EXTREME_VOLATILITY (28, -121.21); HIGH_VOLATILITY (210, -34.11); LOW_VOLATILITY (195, -16.74); NORMAL_VOLATILITY (120, -22.91)
  Rows without an aligned Phase 6 regime label: 2.
- Defined-risk iron condor: n=545; mean indicative expiry P&L ₹0.99 per index unit (95% normal-approximation CI ₹-0.63 to ₹2.61); median ₹-6.95; win fraction 24.2%.
  Exact-maturity context with XGBoost: n=99; mean entry IV 15.77%, forecast RV 10.93%, subsequently observed RV 10.56%. This subset is selected and does not establish a strategy effect.
  Regime mean P&L (n, ₹ per index unit): EXTREME_VOLATILITY (28, -0.94); HIGH_VOLATILITY (205, 1.41); LOW_VOLATILITY (191, 0.76); NORMAL_VOLATILITY (119, 1.23)
  Rows without an aligned Phase 6 regime label: 2.

Explicit hypothetical payoff illustration (not observed prices): spot 100; ATM straddle premiums 4+4; strangle strikes 95/105 at premiums 2+2; iron-condor wings 90/110 and shorts 95/105 with premiums 0.5/2/2/0.5. Scenario rows are saved in `data/features/options_volatility_theoretical_examples.csv` and plotted separately.

Entry premium versus subsequent movement alone does not account for executable bid/ask, slippage, fees, changing IV, early exits, margin, or lot-size history. Strategy summaries therefore do not establish profitability. The short iron condor has bounded expiry loss only when all four long/short legs are present and correctly ordered; the existing payoff helper calculates its payoff profile.

## Result categories and limitations

- **Theoretical:** the separate payoff illustration uses explicit hypothetical premiums and terminal underlying levels; these assumptions are not market data.
- **Historical indicative-mark analysis:** the strategy CSVs calculate entry candle-close premium and expiry intrinsic payoff using index settlement close. They are not a quote-based backtest.
- **Executable historical backtest:** not run. The Phase 9 snapshots contain zero non-null bid and ask values; no actual historical quote data exists in the inspected inputs. No bid/ask was synthesized.
- Snapshot history ends 2026-05-19, while model forecasts continue beyond that date; future forecast rows are not evaluated without options observations.
- Confidence intervals are simple normal approximations and do not account for serial dependence; sample sizes, horizon grouping, and regime counts must be considered before inference.

## Reproduction

```bash
.venv/bin/python -m src.evaluation.options_volatility_research
PYTHONPATH=. .venv/bin/pytest
```
