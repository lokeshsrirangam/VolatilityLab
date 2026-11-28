# NIFTY Volatility Forecast Evaluation

## Summary

Chronological walk-forward forecasts were evaluated from **2024-11-26** through target returns ending **2026-11-25**. The initial 80% of the return history estimates model parameters; parameters remain fixed over the evaluation period while each model's state updates only after the corresponding return is observed.

Forecasts are annualized volatility in percentage points. GARCH multi-step forecasts recursively apply the expected GARCH variance. EGARCH multi-step forecasts use 2,000 Student-t simulation paths per forecast origin with a fixed seed. The historical benchmark is the existing 20-session rolling sample standard deviation. Realized future volatility is the annualized root mean square of the next H daily log returns, in percentage-point units.

To prevent overlapping target returns from being reused in a horizon's score, each H-day metric uses forecast origins spaced H trading sessions apart. Forecast origins are dates at which all returns through that close are available; realized windows start on the next trading session.

## Metrics

Lower is better for all metrics. MAE and RMSE are measured in annualized volatility percentage points. QLIKE is computed on squared volatility (variance).

```text
                              model  horizon_days    MAE   RMSE  QLIKE  n_observations
                         GARCH(1,1)             1 7.3727 9.1442 6.0501             493
                        EGARCH(1,1)             1 7.5344 9.2023 6.0422             493
Rolling Historical Volatility (20d)             1 7.2422 9.2206 6.0915             493
                        EGARCH(1,1)             5 4.4813 5.6914 6.0549              98
                         GARCH(1,1)             5 4.5398 5.8958 6.0680              98
Rolling Historical Volatility (20d)             5 4.4654 6.0688 6.1023              98
                        EGARCH(1,1)            10 3.9643 4.7305 6.0701              49
                         GARCH(1,1)            10 3.6937 4.8229 6.0649              49
Rolling Historical Volatility (20d)            10 3.7598 5.2651 6.1105              49
                         GARCH(1,1)            20 3.8695 4.6561 6.0812              24
                        EGARCH(1,1)            20 4.2077 4.8316 6.1140              24
Rolling Historical Volatility (20d)            20 3.8683 5.4396 6.2004              24
```

## Best model by horizon

- **1 days:** lowest RMSE — GARCH(1,1) (9.1442); lowest QLIKE — EGARCH(1,1) (6.0422).
- **5 days:** lowest RMSE — EGARCH(1,1) (5.6914); lowest QLIKE — EGARCH(1,1) (6.0549).
- **10 days:** lowest RMSE — EGARCH(1,1) (4.7305); lowest QLIKE — GARCH(1,1) (6.0649).
- **20 days:** lowest RMSE — GARCH(1,1) (4.6561); lowest QLIKE — GARCH(1,1) (6.0812).

## Charts

- [Actual versus forecast volatility](volatility_actual_vs_forecast.png)
- [RMSE comparison](volatility_rmse_comparison.png)
- [Performance by horizon](volatility_performance_by_horizon.png)

## Validation and limitations

- Forecast dates precede every realized target window; duplicate model/date/horizon rows are rejected.
- Existing GARCH and EGARCH one-session CSV forecasts are checked against the fitted implementations and reused for the one-session comparison.
- The current evaluation split is chronological and does not refit parameters during the holdout. This measures fixed-parameter walk-forward performance, not periodic parameter re-estimation.
- Multi-session EGARCH estimates are simulation-based and have Monte Carlo error despite the fixed seed.
- Horizon scores use non-overlapping realized windows; sample sizes therefore decrease for longer horizons.
- Returns are daily NIFTY close-to-close log returns from `data/features/nifty_features.csv`; no intraday volatility proxy is available in this evaluation.
