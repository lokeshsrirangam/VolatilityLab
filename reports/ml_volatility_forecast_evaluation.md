# ML Volatility Forecast Evaluation

## Data and design

- Source: `data/features/nifty_features.csv`, 2466 trading-day rows, 2016-11-25 through 2026-11-25.
- Existing comparison holdout: 2024-11-26 through 2026-11-25.
- Training dataset: 2466 daily forecast-origin rows with one target column per horizon; saved to `data/features/ml_volatility_training_dataset.csv`.
- Training targets are future annualized RMS volatility: `sqrt(252 × mean(next H daily log return²)) × 100`, for H=1, 5, 10, and 20 trading sessions. Targets use the next H rows after the origin and match the existing evaluator's realized target values exactly.
- Available labeled target rows before feature warm-up: H1: 2,465, H5: 2,461, H10: 2,456, H20: 2,446. Forecast-origin features with missing warm-up values are excluded from each training refit.
- Inputs use only data available by the forecast close: current and lagged log returns, current absolute return, existing 20/60-session annualized volatility features, same-day high-low range percentage, and log volume. No future returns, future IV, future realized volatility, prices as raw levels, or VRP observations are model inputs.
- Missingness among the selected feature columns (%): log_return_t: 0.041%; log_return_lag_1: 0.081%; log_return_lag_2: 0.122%; log_return_lag_5: 0.243%; log_return_lag_10: 0.446%; log_return_lag_20: 0.852%; absolute_log_return_t: 0.041%; volatility_20d: 0.811%; volatility_60d: 2.433%; intraday_range_pct: 0.000%; log_volume: 0.000%.
- Models: Linear Regression, Ridge Regression, Random Forest, and XGBoost. Linear/Ridge use scaling fitted within each training window. Tree settings are fixed before evaluation.

## Chronological validation and leakage controls

The existing comparison's common forecast origins and realized windows are used for all ML and baseline scores. ML models refit at the first available origin of each calendar month. At every refit date, the expanding training set includes only rows whose entire target window ends strictly before that date. Forecast-origin features are then predicted. No random split, random cross-validation, or future target data is used in model fitting. Tree feature importances are averaged over monthly refits.

Training samples used at each monthly refit (minimum and maximum by model/horizon):

```text
                                 min   max
model             horizon_days            
Linear Regression 1             1911  2389
                  5             1907  2387
                  10            1902  2382
                  20            1892  2352
Random Forest     1             1911  2389
                  5             1907  2387
                  10            1902  2382
                  20            1892  2352
Ridge Regression  1             1911  2389
                  5             1907  2387
                  10            1902  2382
                  20            1892  2352
XGBoost           1             1911  2389
                  5             1907  2387
                  10            1902  2382
                  20            1892  2352
```

## Out-of-sample metrics

Lower is better. MAE/RMSE are annualized volatility percentage points; QLIKE uses squared volatility. Sample sizes follow the existing non-overlapping target windows.

```text
                              model  horizon_days    MAE   RMSE  QLIKE  n_observations
                            XGBoost             1 6.2934 8.5585 6.2281             493
                      Random Forest             1 6.4310 8.6797 6.2559             493
                   Ridge Regression             1 6.4138 8.7743 6.3341             493
                  Linear Regression             1 6.4151 8.7765 6.3356             493
                         GARCH(1,1)             1 7.3727 9.1442 6.0501             493
                        EGARCH(1,1)             1 7.5344 9.2023 6.0422             493
Rolling Historical Volatility (20d)             1 7.2422 9.2206 6.0915             493
                        EGARCH(1,1)             5 4.4813 5.6914 6.0549              98
                            XGBoost             5 4.2168 5.7560 6.0812              98
                      Random Forest             5 4.1658 5.8561 6.0936              98
                         GARCH(1,1)             5 4.5398 5.8958 6.0680              98
                   Ridge Regression             5 4.5092 5.9696 6.1199              98
                  Linear Regression             5 4.5126 5.9720 6.1202              98
Rolling Historical Volatility (20d)             5 4.4654 6.0688 6.1023              98
                            XGBoost            10 3.3892 4.3612 6.0389              49
                   Ridge Regression            10 3.5786 4.4733 6.0545              49
                  Linear Regression            10 3.5785 4.4747 6.0545              49
                        EGARCH(1,1)            10 3.9643 4.7305 6.0701              49
                      Random Forest            10 3.5156 4.7370 6.0710              49
                         GARCH(1,1)            10 3.6937 4.8229 6.0649              49
Rolling Historical Volatility (20d)            10 3.7598 5.2651 6.1105              49
                            XGBoost            20 3.1871 3.9483 6.0462              24
                      Random Forest            20 3.1723 4.1960 6.0797              24
                   Ridge Regression            20 3.7761 4.5210 6.1119              24
                  Linear Regression            20 3.7792 4.5247 6.1123              24
                         GARCH(1,1)            20 3.8695 4.6561 6.0812              24
                        EGARCH(1,1)            20 4.2077 4.8316 6.1140              24
Rolling Historical Volatility (20d)            20 3.8683 5.4396 6.2004              24
```

Best model by horizon (descriptive results on the shared sample):

- **1-session horizon:** best RMSE: XGBoost (8.5585); best QLIKE: EGARCH(1,1) (6.0422).
- **5-session horizon:** best RMSE: EGARCH(1,1) (5.6914); best QLIKE: EGARCH(1,1) (6.0549).
- **10-session horizon:** best RMSE: XGBoost (4.3612); best QLIKE: XGBoost (6.0389).
- **20-session horizon:** best RMSE: XGBoost (3.9483); best QLIKE: XGBoost (6.0462).

Best existing baseline by RMSE at each horizon: 1d: GARCH(1,1) RMSE 9.1442, QLIKE 6.0501; 5d: EGARCH(1,1) RMSE 5.6914, QLIKE 6.0549; 10d: EGARCH(1,1) RMSE 4.7305, QLIKE 6.0701; 20d: GARCH(1,1) RMSE 4.6561, QLIKE 6.0812.

The best ML model has lower RMSE than the best existing baseline at 1, 10, and 20 sessions, while EGARCH has the best RMSE at 5 sessions. For QLIKE, EGARCH leads at 1 and 5 sessions; XGBoost leads at 10 and 20 sessions. These rankings are descriptive, not statistically conclusive, especially at 10 sessions (49 scored origins) and 20 sessions (24 scored origins).

## Tree feature importance

Normalized impurity importance (Random Forest) and normalized gain importance (XGBoost), averaged over monthly refits:

```text
        model  horizon_days               feature importance
Random Forest             1    intraday_range_pct     0.2219
Random Forest             1        volatility_20d     0.1774
Random Forest             1      log_return_lag_1     0.1405
Random Forest             1            log_volume     0.0861
Random Forest             1          log_return_t     0.0690
Random Forest             5        volatility_20d     0.3485
Random Forest             5    intraday_range_pct     0.2198
Random Forest             5        volatility_60d     0.1164
Random Forest             5            log_volume     0.1141
Random Forest             5      log_return_lag_1     0.0419
Random Forest            10        volatility_20d     0.3804
Random Forest            10    intraday_range_pct     0.1547
Random Forest            10            log_volume     0.1429
Random Forest            10        volatility_60d     0.1410
Random Forest            10      log_return_lag_1     0.0374
Random Forest            20        volatility_20d     0.3628
Random Forest            20        volatility_60d     0.1950
Random Forest            20            log_volume     0.1716
Random Forest            20    intraday_range_pct     0.1013
Random Forest            20 absolute_log_return_t     0.0332
      XGBoost             1        volatility_20d     0.2667
      XGBoost             1    intraday_range_pct     0.2126
      XGBoost             1            log_volume     0.0857
      XGBoost             1        volatility_60d     0.0810
      XGBoost             1      log_return_lag_1     0.0668
      XGBoost             5        volatility_20d     0.3252
      XGBoost             5    intraday_range_pct     0.2413
      XGBoost             5            log_volume     0.0951
      XGBoost             5        volatility_60d     0.0922
      XGBoost             5      log_return_lag_1     0.0515
      XGBoost            10        volatility_20d     0.2851
      XGBoost            10    intraday_range_pct     0.1691
      XGBoost            10 absolute_log_return_t     0.1145
      XGBoost            10            log_volume     0.1071
      XGBoost            10      log_return_lag_1     0.0650
      XGBoost            20        volatility_20d     0.2358
      XGBoost            20    intraday_range_pct     0.1725
      XGBoost            20            log_volume     0.1449
      XGBoost            20        volatility_60d     0.0943
      XGBoost            20      log_return_lag_1     0.0658
```

These values describe this fitted model's use of the selected inputs; they are not causal effects.

## Outputs and limitations

- Forecast rows: `data/features/ml_volatility_oos_forecasts.csv`.
- Model comparison: `data/features/ml_volatility_model_comparison.csv`.
- Feature importance: `data/features/ml_volatility_feature_importance.csv`.
- Charts: `reports/ml_volatility_rmse_comparison.png`, `reports/ml_volatility_actual_vs_forecasts.png`, and model-specific feature-importance charts.
- Shared non-overlapping evaluation origins by horizon: H1: 493, H5: 98, H10: 49, H20: 24; the out-of-sample history is roughly two years and samples shrink at longer horizons.
- The models use daily close-to-close returns and daily OHLCV features; intraday volatility and dated historical option IV are not training inputs.
- Random Forest and XGBoost importance can be biased by correlated inputs. Use feature importance as a diagnostic, not an explanation of market causality.
- Results are historical forecasts and do not establish trading profitability.
