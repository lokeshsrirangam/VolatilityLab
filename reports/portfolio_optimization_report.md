# Phase 19 — Portfolio Optimisation & Risk Management

## Data and separation

Reused the seven strategy summaries in `data/features/options_strategy_robustness_periods.csv`. Weights were estimated only from the two pre-holdout validation folds (`VALIDATION_FOLD_1` and `VALIDATION_FOLD_2`) and frozen before scoring `FINAL_TEST`. The final test was not used to fit weights.
The saved summaries cover a 2024-11-28–2026-06-03 options segment; validation folds span 2025-08-25–2026-02-03 and the final holdout spans 2026-02-04–2026-06-03. There are two validation observations per strategy and one final test aggregate, not aligned daily validation returns. Therefore covariance optimization is only an implementation check on two observations, not a reliable estimate; daily rebalancing and full daily risk metrics are not available.

## Allocation comparison

| Method | Holdout return on starting capital | Holdout P&L on ₹1,000,000 |
|---|---:|---:|
| equal_capital | 0.0205% | ₹205.36 |
| equal_risk | -0.0841% | ₹-841.05 |
| volatility_targeted | 0.0205% | ₹205.36 |
| risk_budget | -0.0845% | ₹-845.05 |
| minimum_variance | -0.0834% | ₹-834.17 |
| maximum_sharpe | 0.0327% | ₹326.60 |

All results are indicative close-mark research. The Phase 18 trades include its configured brokerage and charges; conservative and stress cases are separate scenario outputs. No genuine bid/ask series is available, so none of these are executable portfolio results.

## Cost scenarios

Frozen validation-derived weights applied to the existing strategy-level net P&L under each recorded cost case:

| Scenario | Allocation | Net P&L on ₹1,000,000 | Aggregate strategy trades |
|---|---|---:|---:|
| base | equal_capital | ₹205.36 | 96 |
| base | equal_risk | ₹-841.05 | 96 |
| base | volatility_targeted | ₹205.36 | 96 |
| base | risk_budget | ₹-845.05 | 96 |
| base | minimum_variance | ₹-834.17 | 96 |
| base | maximum_sharpe | ₹326.60 | 96 |
| CONSERVATIVE_COST | equal_capital | ₹-7,800.92 | 96 |
| CONSERVATIVE_COST | equal_risk | ₹-1,864.49 | 96 |
| CONSERVATIVE_COST | volatility_targeted | ₹-7,800.92 | 96 |
| CONSERVATIVE_COST | risk_budget | ₹-1,920.24 | 96 |
| CONSERVATIVE_COST | minimum_variance | ₹-1,668.37 | 96 |
| CONSERVATIVE_COST | maximum_sharpe | ₹-1,237.52 | 96 |
| STRESS_COST | equal_capital | ₹-19,179.41 | 86 |
| STRESS_COST | equal_risk | ₹-3,005.02 | 86 |
| STRESS_COST | volatility_targeted | ₹-19,179.41 | 86 |
| STRESS_COST | risk_budget | ₹-3,106.42 | 86 |
| STRESS_COST | minimum_variance | ₹-2,544.35 | 86 |
| STRESS_COST | maximum_sharpe | ₹-1,939.95 | 86 |

Cost scenarios are one aggregate period each and do not form portfolio equity curves.

## Risk, diversification and limitations

A regularized covariance and correlation matrix is saved from validation folds for inspection. With seven strategies and only two fold-level observations, correlations are mechanically unstable. Sharpe, Sortino, CAGR, drawdown, volatility, VaR and Expected Shortfall require daily portfolio returns and are left unavailable rather than inferred from a single test aggregate.
The reusable module contains constrained long-only allocation methods, pre-holdout walk-forward estimation, configurable rebalancing, transaction-cost deductions, gross/net portfolio P&L, capital utilization, Greek aggregation, risk-limit scaling and daily metrics for future aligned inputs. The saved fold summaries do not contain gross P&L or capital/margin utilization, so those values are not reported for this comparison. They also do not support actual daily allocation rebalancing, time-varying portfolio Greeks, or robust limits across the seven-strategy portfolio. Phase 12's five-strategy aggregate outputs are kept intact and are not mixed with this seven-strategy analysis.
No profitability claim is made. Existing inputs are indicative option candle closes, not executable bid/ask quotes.

## Charts

`portfolio_optimization_holdout.png`, `portfolio_optimization_correlation.png`, and `portfolio_optimization_cost_stress.png` are saved under `reports/`; the correlation image is explicitly caveated because it uses only two folds.

## Reproduction

```bash
.venv/bin/python -m src.portfolio.portfolio_optimization
PYTHONPATH=. .venv/bin/pytest
cd frontend && npm test && npm run build
```
