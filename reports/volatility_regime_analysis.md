# NIFTY Volatility Regime Analysis

## Method

The daily regime series uses the existing `volatility_20d` feature: the annualized standard deviation of the trailing 20 daily log returns, in percentage points. On each date, it is compared with the **25th, 50th, and 90th percentiles of the prior at most 1,260 trading-session values**, shifted so the current observation cannot enter its own thresholds. At least 252 valid prior values are required. Values below q25 are LOW, q25–q50 NORMAL, q50–q90 HIGH, and at/above q90 EXTREME. Initial dates without sufficient history remain unclassified.

For forecast anticipation, each horizon uses separate thresholds derived from the preceding historical H-session RMS volatility distribution. The thresholds are frozen as of the forecast origin and applied to both forecast volatility and the future realized H-session volatility. Thus, the actual future regime label is not defined using future thresholds. Forecast origins are matched by exact date and horizon; the origin must precede the first realized target date.

## Historical regime behavior

Classified daily sample: **2194 sessions**, 2017-12-28 through 2026-11-25. A duration is a consecutive run of same-regime trading sessions. Drawdown is the worst peak-to-trough percentage change in NIFTY close within each episode. Transition probability is the next-session regime frequency conditional on the current regime.

            regime  trading_days pct_observations average_daily_return_pct daily_return_std_pct average_realized_volatility_pct average_volume  transition_out_count transition_out_rate_per_day self_transition_probability  episode_count average_duration_days  max_duration_days average_episode_max_drawdown_pct worst_episode_max_drawdown_pct
    LOW_VOLATILITY           525           23.929                    0.032                0.538                           8.264     291376.762                    43                       0.082                       0.918             43                12.209                133                           -1.040                         -5.300
 NORMAL_VOLATILITY           441           20.100                    0.062                0.699                          10.833     311253.061                    74                       0.168                       0.832             74                 5.959                 26                           -0.872                         -6.810
   HIGH_VOLATILITY           904           41.203                    0.054                0.974                          15.138     405467.367                    55                       0.061                       0.939             56                16.143                 86                           -2.668                        -12.581
EXTREME_VOLATILITY           324           14.768                    0.027                1.969                          26.823     501564.506                    22                       0.068                       0.932             22                14.727                 70                           -3.589                        -32.672

Transition probability matrix (rows are current regime; columns are next regime):

```text
to_regime           LOW_VOLATILITY  NORMAL_VOLATILITY  HIGH_VOLATILITY  EXTREME_VOLATILITY
from_regime                                                                               
LOW_VOLATILITY               0.918              0.080            0.000               0.002
NORMAL_VOLATILITY            0.093              0.832            0.075               0.000
HIGH_VOLATILITY              0.002              0.035            0.939               0.023
EXTREME_VOLATILITY           0.000              0.000            0.068               0.932
```

Total observed switches: **194**; average regime episode duration: **11.25 sessions**. The diagonal of the transition matrix and average duration quantify persistence; off-diagonal probabilities show how quickly regimes change.

## Forecast anticipation

Models evaluated: GARCH, EGARCH, and Phase 5 XGBoost. All use the same Phase 5 non-overlapping evaluation origins. Classification uses four-class macro precision, recall, and F1; confusion counts are saved separately. “Sufficient” is a descriptive flag requiring at least 30 total cases and at least 5 cases from each actual class. Rows are still reported when this threshold is not met, but they should not be used for model ranking.

      model  horizon_days  n_observations accuracy macro_precision macro_recall macro_f1  sufficient_sample                         sample_note
EGARCH(1,1)             1             493    0.394           0.217        0.296    0.216               True           sufficient by preset rule
EGARCH(1,1)             5              98    0.418           0.343        0.389    0.339               True           sufficient by preset rule
EGARCH(1,1)            10              49    0.327           0.261        0.344    0.275              False small total or regime-class support
EGARCH(1,1)            20              24    0.333           0.228        0.444    0.301              False small total or regime-class support
 GARCH(1,1)             1             493    0.396           0.216        0.289    0.206               True           sufficient by preset rule
 GARCH(1,1)             5              98    0.418           0.325        0.379    0.333               True           sufficient by preset rule
 GARCH(1,1)            10              49    0.388           0.300        0.381    0.309              False small total or regime-class support
 GARCH(1,1)            20              24    0.333           0.153        0.244    0.188              False small total or regime-class support
    XGBoost             1             493    0.410           0.198        0.282    0.219               True           sufficient by preset rule
    XGBoost             5              98    0.347           0.174        0.276    0.212               True           sufficient by preset rule
    XGBoost            10              49    0.347           0.172        0.312    0.221              False small total or regime-class support
    XGBoost            20              24    0.292           0.388        0.239    0.211              False small total or regime-class support

Best model by horizon and actual future regime (highest class-specific F1 among models with at least 5 actual cases):

- H1, LOW_VOLATILITY: no model correctly identified this class (best F1=0.000).
- H1, NORMAL_VOLATILITY: XGBoost, F1=0.310, recall=0.267, n=135 actual cases.
- H1, HIGH_VOLATILITY: XGBoost, F1=0.566, recall=0.860, n=193 actual cases.
- H1, EXTREME_VOLATILITY: EGARCH(1,1), F1=0.312, recall=0.233, n=43 actual cases.
- H5, LOW_VOLATILITY: no model correctly identified this class (best F1=0.000).
- H5, NORMAL_VOLATILITY: GARCH(1,1), F1=0.393, recall=0.480, n=25 actual cases.
- H5, HIGH_VOLATILITY: GARCH(1,1), F1=0.574, recall=0.750, n=36 actual cases.
- H5, EXTREME_VOLATILITY: EGARCH(1,1), F1=0.500, recall=0.429, n=7 actual cases.
- H10, LOW_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.
- H10, NORMAL_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.
- H10, HIGH_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.
- H10, EXTREME_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.
- H20, LOW_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.
- H20, NORMAL_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.
- H20, HIGH_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.
- H20, EXTREME_VOLATILITY: no ranking; the horizon fails the preset sample-support rule.

Forecast error metrics by the actual future regime:

```text
      model  horizon_days      actual_regime    MAE   RMSE  QLIKE  n_observations
EGARCH(1,1)             1 EXTREME_VOLATILITY 13.514 16.441  9.571              43
EGARCH(1,1)             1    HIGH_VOLATILITY  3.968  4.975  6.325             193
EGARCH(1,1)             1     LOW_VOLATILITY 11.578 11.958  5.148             122
EGARCH(1,1)             1  NORMAL_VOLATILITY  7.074  7.651  5.322             135
EGARCH(1,1)             5 EXTREME_VOLATILITY  9.494 11.650  8.617               7
EGARCH(1,1)             5    HIGH_VOLATILITY  2.620  3.320  6.423              36
EGARCH(1,1)             5     LOW_VOLATILITY  6.240  6.727  5.310              30
EGARCH(1,1)             5  NORMAL_VOLATILITY  3.647  4.337  5.701              25
EGARCH(1,1)            10 EXTREME_VOLATILITY  7.213  7.838  7.982               4
EGARCH(1,1)            10    HIGH_VOLATILITY  2.401  3.130  6.426              16
EGARCH(1,1)            10     LOW_VOLATILITY  4.770  5.193  5.448              19
EGARCH(1,1)            10  NORMAL_VOLATILITY  3.636  4.261  5.918              10
EGARCH(1,1)            20 EXTREME_VOLATILITY  6.338  6.338  7.817               1
EGARCH(1,1)            20    HIGH_VOLATILITY  2.909  4.009  6.567               9
EGARCH(1,1)            20     LOW_VOLATILITY  4.803  4.990  5.504               9
EGARCH(1,1)            20  NORMAL_VOLATILITY  5.048  5.502  6.057               5
 GARCH(1,1)             1 EXTREME_VOLATILITY 14.026 17.114  9.989              43
 GARCH(1,1)             1    HIGH_VOLATILITY  4.199  5.237  6.365             193
 GARCH(1,1)             1     LOW_VOLATILITY 11.073 11.581  5.058             122
 GARCH(1,1)             1  NORMAL_VOLATILITY  6.447  7.186  5.242             135
 GARCH(1,1)             5 EXTREME_VOLATILITY 10.296 12.371  8.745               7
 GARCH(1,1)             5    HIGH_VOLATILITY  3.492  4.359  6.508              36
 GARCH(1,1)             5     LOW_VOLATILITY  5.591  6.230  5.241              30
 GARCH(1,1)             5  NORMAL_VOLATILITY  3.176  4.413  5.677              25
 GARCH(1,1)            10 EXTREME_VOLATILITY  8.369  9.068  8.149               4
 GARCH(1,1)            10    HIGH_VOLATILITY  2.370  3.479  6.438              16
 GARCH(1,1)            10     LOW_VOLATILITY  4.508  5.217  5.423              19
 GARCH(1,1)            10  NORMAL_VOLATILITY  2.394  3.164  5.854              10
 GARCH(1,1)            20 EXTREME_VOLATILITY  9.440  9.440  8.116               1
 GARCH(1,1)            20    HIGH_VOLATILITY  2.928  4.046  6.534               9
 GARCH(1,1)            20     LOW_VOLATILITY  4.231  4.608  5.456               9
 GARCH(1,1)            20  NORMAL_VOLATILITY  3.801  4.309  5.986               5
    XGBoost             1 EXTREME_VOLATILITY 18.974 21.191 13.320              43
    XGBoost             1    HIGH_VOLATILITY  4.188  5.467  6.638             193
    XGBoost             1     LOW_VOLATILITY  7.951  8.243  4.528             122
    XGBoost             1  NORMAL_VOLATILITY  3.767  4.508  4.919             135
    XGBoost             5 EXTREME_VOLATILITY 13.058 14.436  9.295               7
    XGBoost             5    HIGH_VOLATILITY  3.011  3.819  6.538              36
    XGBoost             5     LOW_VOLATILITY  4.927  5.619  5.154              30
    XGBoost             5  NORMAL_VOLATILITY  2.625  3.553  5.636              25
    XGBoost            10 EXTREME_VOLATILITY  9.136  9.379  8.087               4
    XGBoost            10    HIGH_VOLATILITY  2.778  3.439  6.499              16
    XGBoost            10     LOW_VOLATILITY  3.646  4.208  5.336              19
    XGBoost            10  NORMAL_VOLATILITY  1.580  2.335  5.819              10
    XGBoost            20 EXTREME_VOLATILITY  9.151  9.151  8.077               1
    XGBoost            20    HIGH_VOLATILITY  2.953  3.695  6.583               9
    XGBoost            20     LOW_VOLATILITY  3.048  3.672  5.358               9
    XGBoost            20  NORMAL_VOLATILITY  2.666  3.036  5.913               5
```

## Outputs

- Regimes and thresholds: `data/features/volatility_regimes.csv`.
- Regime statistics: `data/features/volatility_regime_statistics.csv`.
- Transition counts/probabilities: `data/features/volatility_regime_transitions.csv`.
- Horizon-specific as-of thresholds: `data/features/volatility_regime_thresholds_by_horizon.csv`.
- Aligned forecast predictions: `data/features/volatility_regime_predictions.csv`.
- Classification metrics: `data/features/volatility_regime_model_comparison.csv`.
- Confusion matrix counts: `data/features/volatility_regime_confusion_matrices.csv`.
- Forecast errors by actual regime: `data/features/volatility_regime_forecast_performance.csv`.
- Charts: `reports/volatility_regime_timeline.png`, `reports/volatility_regime_thresholds.png`, `reports/volatility_regime_transition_matrix.png`, `reports/volatility_regime_duration_distribution.png`, `reports/volatility_regime_actual_vs_predicted.png`, `reports/volatility_regime_model_comparison.png`, and `reports/volatility_regime_forecast_performance.png`.

## Limitations and validation

- Historical regimes are descriptive buckets based on a trailing volatility distribution, not structural market states. The 5-year window and percentile boundaries are research choices.
- Future-regime classification is horizon-specific and based on only {1: 493, 5: 98, 10: 49, 20: 24} non-overlapping origins. Longer horizons, especially 20 sessions, have small samples and may lack sufficient observations in one or more regimes.
- Extreme regimes are rare; per-regime precision/recall/F1 may be unstable or zero when a class is absent. Use the support and sufficient-sample fields alongside scores.
- Regime thresholds use only historical realized volatility at or before the forecast origin. No future returns, future IV, or target-window volatility enters the forecast features or origin thresholds.
- GARCH, EGARCH, and XGBoost forecasts and realized targets are reused from Phase 5; the VRP observations are not used.
