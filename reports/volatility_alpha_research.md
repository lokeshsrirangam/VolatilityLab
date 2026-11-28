# NIFTY Volatility Alpha Research

## Scope and alignment

This is a correlation and information-coefficient study, not a strategy or a profitability test. The NIFTY feature source spans **2016-11-25 through 2026-11-25**; alpha target origins run through **2026-11-23** because future target windows must be fully observed. Phase 5 OOS forecasts overlap **2024-11-26 to 2026-11-23**. The 13 matched VRP observations are not used. Only GARCH, EGARCH, and XGBoost forecasts from the Phase 5 out-of-sample file are used for forecast-derived signals; the one-session forecast CSV dates are target dates, so forecast origins are taken from Phase 5's explicit `forecast_date` instead.

Each observation is stamped at the close of its signal date. Return targets sum next H log returns; absolute-return targets sum their absolute values; future realized volatility is `sqrt(252 × mean(next H return²)) × 100`; volatility expansion is future realized volatility minus the existing 20-session realized-volatility feature at origin. Expansion-change target is intentionally missing during the initial 20-session RV warm-up; the other targets are complete wherever their future window exists. The outcome window starts on the next trading session. Origins are sampled every H sessions for full-history market-signal estimates, preventing overlapping target windows. Phase 5 forecast rows already use non-overlapping origins by horizon.

Forecast signals are evaluated only on their shared Phase 5 OOS dates. Market-only signals have both full-history descriptive estimates and results on the Phase 5 OOS dates. Annual blocks show IC stability over time. For correlation significance, the report includes nominal Pearson/Spearman p-values and HAC p-values for the ranked signal-target relationship; HAC lags scale with horizon. Multiple testing is not adjusted, so p-values remain exploratory.

## Candidate signals and redundancy

Signals include forecast levels and changes, signed/absolute GARCH-EGARCH and XGBoost-GARCH disagreement, Phase 6 predicted regime ordinal, past-only volatility percentile, regime transitions/persistence, 5/20-session momentum, intraday range, and log volume change.

Pairwise redundancy is measured using pre-Phase-5 data only; absolute Spearman correlation ≥0.80 is flagged. For a simple market-feature composite, component selection uses the same pre-test period and excludes signals correlated ≥0.80 with an already selected component. The selected components are standardized against past observations only and equally averaged. Composite results are evaluated only in the OOS period. Components selected by horizon: H1: rolling_volatility_percentile, intraday_range_pct, return_momentum_20d_pct, volume_change_log, H5: rolling_volatility_percentile, intraday_range_pct, return_momentum_20d_pct, volume_change_log, H10: rolling_volatility_percentile, intraday_range_pct, return_momentum_20d_pct, volume_change_log, H20: rolling_volatility_percentile, intraday_range_pct, return_momentum_20d_pct, volume_change_log.

Across 180 pre-Phase-5 signal-pair/horizon checks, 12 had absolute Spearman correlation at least 0.80. See the redundancy CSV for the pairwise values.

## Strongest associations

The largest absolute overall ICs by target and horizon are listed below. Forecast-derived signals here are OOS; market-only full-history rows are descriptive and should not be interpreted as a real-time backtest.

```text
       scope                              target  horizon_days                                  signal  n_observations spearman_ic spearman_hac_p_value
  PHASE5_OOS          future_absolute_return_pct             1              egarch_forecast_volatility             493       0.247               0.0000
  PHASE5_OOS          future_absolute_return_pct             1                          regime_ordinal             493       0.242               0.0000
FULL_HISTORY          future_absolute_return_pct             1           rolling_volatility_percentile            2193       0.241               0.0000
FULL_HISTORY          future_absolute_return_pct             5           rolling_volatility_percentile             438       0.447               0.0000
  PHASE5_OOS          future_absolute_return_pct             5                          regime_ordinal              98       0.425               0.0000
  PHASE5_OOS          future_absolute_return_pct             5              egarch_forecast_volatility              98       0.418               0.0000
  PHASE5_OOS          future_absolute_return_pct            10              egarch_forecast_volatility              49       0.505               0.0000
FULL_HISTORY          future_absolute_return_pct            10           rolling_volatility_percentile             218       0.499               0.0000
FULL_HISTORY          future_absolute_return_pct            10                      intraday_range_pct             246       0.485               0.0000
  PHASE5_OOS          future_absolute_return_pct            20          garch_predicted_regime_ordinal              24       0.597               0.0001
  PHASE5_OOS          future_absolute_return_pct            20             xgboost_forecast_volatility              24       0.595               0.0000
  PHASE5_OOS          future_absolute_return_pct            20  garch_egarch_disagreement_abs_relative              24       0.566               0.0000
  PHASE5_OOS      future_realized_volatility_pct             1              egarch_forecast_volatility             493       0.247               0.0000
  PHASE5_OOS      future_realized_volatility_pct             1                          regime_ordinal             493       0.242               0.0000
FULL_HISTORY      future_realized_volatility_pct             1           rolling_volatility_percentile            2193       0.241               0.0000
  PHASE5_OOS      future_realized_volatility_pct             5              egarch_forecast_volatility              98       0.476               0.0000
  PHASE5_OOS      future_realized_volatility_pct             5                          regime_ordinal              98       0.475               0.0000
FULL_HISTORY      future_realized_volatility_pct             5           rolling_volatility_percentile             438       0.443               0.0000
  PHASE5_OOS      future_realized_volatility_pct            10              egarch_forecast_volatility              49       0.601               0.0000
  PHASE5_OOS      future_realized_volatility_pct            10             xgboost_forecast_volatility              49       0.547               0.0000
  PHASE5_OOS      future_realized_volatility_pct            10           rolling_volatility_percentile              49       0.530               0.0000
  PHASE5_OOS      future_realized_volatility_pct            20          garch_predicted_regime_ordinal              24       0.632               0.0000
  PHASE5_OOS      future_realized_volatility_pct            20             xgboost_forecast_volatility              24       0.606               0.0000
  PHASE5_OOS      future_realized_volatility_pct            20               garch_forecast_volatility              24       0.589               0.0001
  PHASE5_OOS                   future_return_pct             1                      intraday_range_pct             493       0.156               0.0002
  PHASE5_OOS                   future_return_pct             1               garch_forecast_volatility             493       0.105               0.0232
  PHASE5_OOS                   future_return_pct             1           rolling_volatility_percentile             493       0.095               0.0422
  PHASE5_OOS                   future_return_pct             5        xgboost_predicted_regime_ordinal              98       0.151               0.0617
  PHASE5_OOS                   future_return_pct             5           rolling_volatility_percentile              98       0.088               0.3684
  PHASE5_OOS                   future_return_pct             5          garch_predicted_regime_ordinal              98       0.083               0.3984
  PHASE5_OOS                   future_return_pct            10                      intraday_range_pct              49       0.360               0.0109
  PHASE5_OOS                   future_return_pct            10 xgboost_garch_disagreement_abs_relative              49       0.305               0.0238
  PHASE5_OOS                   future_return_pct            10              egarch_forecast_volatility              49       0.210               0.0964
  PHASE5_OOS                   future_return_pct            20 xgboost_garch_disagreement_abs_relative              24       0.386               0.0230
  PHASE5_OOS                   future_return_pct            20   xgboost_garch_disagreement_pct_points              24      -0.356               0.0488
  PHASE5_OOS                   future_return_pct            20                regime_transition_change              24       0.346               0.0000
  PHASE5_OOS future_volatility_change_pct_points             1           rolling_volatility_percentile             493      -0.311               0.0000
FULL_HISTORY future_volatility_change_pct_points             1           rolling_volatility_percentile            2193      -0.302               0.0000
FULL_HISTORY future_volatility_change_pct_points             1                          regime_ordinal            2193      -0.291               0.0000
  PHASE5_OOS future_volatility_change_pct_points             5    garch_egarch_disagreement_pct_points              98      -0.369               0.0003
FULL_HISTORY future_volatility_change_pct_points             5           rolling_volatility_percentile             438      -0.344               0.0000
FULL_HISTORY future_volatility_change_pct_points             5                  return_momentum_5d_pct             489      -0.330               0.0000
FULL_HISTORY future_volatility_change_pct_points            10           rolling_volatility_percentile             218      -0.384               0.0000
  PHASE5_OOS future_volatility_change_pct_points            10       egarch_forecast_change_pct_points              48       0.380               0.0103
FULL_HISTORY future_volatility_change_pct_points            10                          regime_ordinal             218      -0.375               0.0000
  PHASE5_OOS future_volatility_change_pct_points            20             high_volatility_persistence              24      -0.454               0.0185
FULL_HISTORY future_volatility_change_pct_points            20                          regime_ordinal             109      -0.429               0.0000
FULL_HISTORY future_volatility_change_pct_points            20           rolling_volatility_percentile             109      -0.428               0.0000
```

Top signals on the shared Phase 5 OOS dates:

```text
                             target  horizon_days                                  signal  n_observations spearman_ic spearman_hac_p_value
         future_absolute_return_pct             1              egarch_forecast_volatility             493       0.247               0.0000
         future_absolute_return_pct             1                          regime_ordinal             493       0.242               0.0000
         future_absolute_return_pct             1         egarch_predicted_regime_ordinal             493       0.239               0.0000
         future_absolute_return_pct             5                          regime_ordinal              98       0.425               0.0000
         future_absolute_return_pct             5              egarch_forecast_volatility              98       0.418               0.0000
         future_absolute_return_pct             5             high_volatility_persistence              98       0.383               0.0012
         future_absolute_return_pct            10              egarch_forecast_volatility              49       0.505               0.0000
         future_absolute_return_pct            10                          regime_ordinal              49       0.462               0.0000
         future_absolute_return_pct            10           rolling_volatility_percentile              49       0.457               0.0002
         future_absolute_return_pct            20          garch_predicted_regime_ordinal              24       0.597               0.0001
         future_absolute_return_pct            20             xgboost_forecast_volatility              24       0.595               0.0000
         future_absolute_return_pct            20  garch_egarch_disagreement_abs_relative              24       0.566               0.0000
     future_realized_volatility_pct             1              egarch_forecast_volatility             493       0.247               0.0000
     future_realized_volatility_pct             1                          regime_ordinal             493       0.242               0.0000
     future_realized_volatility_pct             1         egarch_predicted_regime_ordinal             493       0.239               0.0000
     future_realized_volatility_pct             5              egarch_forecast_volatility              98       0.476               0.0000
     future_realized_volatility_pct             5                          regime_ordinal              98       0.475               0.0000
     future_realized_volatility_pct             5             high_volatility_persistence              98       0.432               0.0002
     future_realized_volatility_pct            10              egarch_forecast_volatility              49       0.601               0.0000
     future_realized_volatility_pct            10             xgboost_forecast_volatility              49       0.547               0.0000
     future_realized_volatility_pct            10           rolling_volatility_percentile              49       0.530               0.0000
     future_realized_volatility_pct            20          garch_predicted_regime_ordinal              24       0.632               0.0000
     future_realized_volatility_pct            20             xgboost_forecast_volatility              24       0.606               0.0000
     future_realized_volatility_pct            20               garch_forecast_volatility              24       0.589               0.0001
                  future_return_pct             1                      intraday_range_pct             493       0.156               0.0002
                  future_return_pct             1               garch_forecast_volatility             493       0.105               0.0232
                  future_return_pct             1           rolling_volatility_percentile             493       0.095               0.0422
                  future_return_pct             5        xgboost_predicted_regime_ordinal              98       0.151               0.0617
                  future_return_pct             5           rolling_volatility_percentile              98       0.088               0.3684
                  future_return_pct             5          garch_predicted_regime_ordinal              98       0.083               0.3984
                  future_return_pct            10                      intraday_range_pct              49       0.360               0.0109
                  future_return_pct            10 xgboost_garch_disagreement_abs_relative              49       0.305               0.0238
                  future_return_pct            10              egarch_forecast_volatility              49       0.210               0.0964
                  future_return_pct            20 xgboost_garch_disagreement_abs_relative              24       0.386               0.0230
                  future_return_pct            20   xgboost_garch_disagreement_pct_points              24      -0.356               0.0488
                  future_return_pct            20                regime_transition_change              24       0.346               0.0000
future_volatility_change_pct_points             1           rolling_volatility_percentile             493      -0.311               0.0000
future_volatility_change_pct_points             1                          regime_ordinal             493      -0.270               0.0000
future_volatility_change_pct_points             1               garch_forecast_volatility             493      -0.266               0.0001
future_volatility_change_pct_points             5    garch_egarch_disagreement_pct_points              98      -0.369               0.0003
future_volatility_change_pct_points             5           rolling_volatility_percentile              98      -0.329               0.0029
future_volatility_change_pct_points             5                 return_momentum_20d_pct              98      -0.301               0.0037
future_volatility_change_pct_points            10       egarch_forecast_change_pct_points              48       0.380               0.0103
future_volatility_change_pct_points            10                 return_momentum_20d_pct              49      -0.354               0.0100
future_volatility_change_pct_points            10    garch_egarch_disagreement_pct_points              49      -0.352               0.0021
future_volatility_change_pct_points            20             high_volatility_persistence              24      -0.454               0.0185
future_volatility_change_pct_points            20    garch_egarch_disagreement_pct_points              24      -0.412               0.0152
future_volatility_change_pct_points            20                 return_momentum_20d_pct              24      -0.407               0.0156
```

## IC stability

Annual Spearman IC mean, dispersion, and fraction of positive years for future realized volatility:

```text
       scope  horizon_days                                  signal  annual_blocks_with_ic ic_annual_mean ic_annual_std positive_ic_year_fraction
FULL_HISTORY             1             high_volatility_persistence                    9.0          0.113         0.095                     0.889
FULL_HISTORY             1                      intraday_range_pct                   11.0          0.123         0.185                     0.909
FULL_HISTORY             1                          regime_ordinal                    9.0          0.165         0.101                     1.000
FULL_HISTORY             1                regime_transition_change                    9.0          0.051         0.063                     0.889
FULL_HISTORY             1                 return_momentum_20d_pct                   10.0         -0.156         0.091                     0.100
FULL_HISTORY             1                  return_momentum_5d_pct                   11.0         -0.171         0.102                     0.000
FULL_HISTORY             1           rolling_volatility_percentile                    9.0          0.168         0.124                     0.889
FULL_HISTORY             1                transition_low_to_normal                    8.0          0.005         0.080                     0.500
FULL_HISTORY             1               transition_normal_to_high                    8.0          0.040         0.050                     0.625
FULL_HISTORY             1                       volume_change_log                   11.0          0.029         0.070                     0.636
FULL_HISTORY             5             high_volatility_persistence                    8.0          0.170         0.309                     0.750
FULL_HISTORY             5                      intraday_range_pct                   10.0          0.324         0.159                     1.000
FULL_HISTORY             5                          regime_ordinal                    9.0          0.322         0.258                     0.889
FULL_HISTORY             5                regime_transition_change                    9.0          0.081         0.126                     0.778
FULL_HISTORY             5                 return_momentum_20d_pct                   10.0         -0.264         0.160                     0.000
FULL_HISTORY             5                  return_momentum_5d_pct                   10.0         -0.270         0.196                     0.100
FULL_HISTORY             5           rolling_volatility_percentile                    9.0          0.326         0.268                     0.889
FULL_HISTORY             5                transition_low_to_normal                    4.0         -0.141         0.089                     0.000
FULL_HISTORY             5               transition_normal_to_high                    6.0          0.074         0.177                     0.667
FULL_HISTORY             5                       volume_change_log                   10.0          0.007         0.127                     0.700
FULL_HISTORY            10             high_volatility_persistence                    8.0          0.242         0.376                     0.750
FULL_HISTORY            10                      intraday_range_pct                   10.0          0.404         0.183                     1.000
FULL_HISTORY            10                          regime_ordinal                    9.0          0.326         0.324                     0.889
FULL_HISTORY            10                regime_transition_change                    8.0          0.089         0.209                     0.750
FULL_HISTORY            10                 return_momentum_20d_pct                   10.0         -0.309         0.171                     0.100
FULL_HISTORY            10                  return_momentum_5d_pct                   10.0         -0.192         0.149                     0.100
FULL_HISTORY            10           rolling_volatility_percentile                    9.0          0.353         0.365                     0.889
FULL_HISTORY            10                transition_low_to_normal                    4.0         -0.250         0.136                     0.000
FULL_HISTORY            10               transition_normal_to_high                    4.0         -0.087         0.214                     0.500
FULL_HISTORY            10                       volume_change_log                   10.0          0.058         0.190                     0.700
FULL_HISTORY            20             high_volatility_persistence                    8.0          0.268         0.392                     0.875
FULL_HISTORY            20                      intraday_range_pct                   10.0          0.392         0.236                     0.900
FULL_HISTORY            20                          regime_ordinal                    9.0          0.341         0.378                     0.889
FULL_HISTORY            20                regime_transition_change                    8.0          0.050         0.273                     0.500
FULL_HISTORY            20                 return_momentum_20d_pct                   10.0         -0.211         0.209                     0.200
FULL_HISTORY            20                  return_momentum_5d_pct                   10.0         -0.094         0.270                     0.300
FULL_HISTORY            20           rolling_volatility_percentile                    9.0          0.419         0.429                     0.889
FULL_HISTORY            20                transition_low_to_normal                    4.0         -0.384         0.091                     0.000
FULL_HISTORY            20               transition_normal_to_high                    2.0         -0.052         0.292                     0.500
FULL_HISTORY            20                       volume_change_log                   10.0         -0.021         0.349                     0.500
  PHASE5_OOS             1       egarch_forecast_change_pct_points                    3.0          0.131         0.102                     1.000
  PHASE5_OOS             1              egarch_forecast_volatility                    3.0          0.146         0.157                     0.667
  PHASE5_OOS             1         egarch_predicted_regime_ordinal                    1.0          0.321           NaN                     1.000
  PHASE5_OOS             1  garch_egarch_disagreement_abs_relative                    3.0          0.034         0.091                     0.667
  PHASE5_OOS             1    garch_egarch_disagreement_pct_points                    3.0         -0.015         0.084                     0.667
  PHASE5_OOS             1        garch_forecast_change_pct_points                    3.0          0.044         0.088                     0.333
  PHASE5_OOS             1               garch_forecast_volatility                    3.0          0.139         0.137                     1.000
  PHASE5_OOS             1          garch_predicted_regime_ordinal                    1.0          0.231           NaN                     1.000
  PHASE5_OOS             1             high_volatility_persistence                    3.0          0.248         0.114                     1.000
  PHASE5_OOS             1                      intraday_range_pct                    3.0          0.118         0.091                     1.000
  PHASE5_OOS             1                  market_feature_combo_z                    3.0          0.202         0.135                     1.000
  PHASE5_OOS             1                          regime_ordinal                    3.0          0.260         0.115                     1.000
  PHASE5_OOS             1                regime_transition_change                    3.0          0.102         0.114                     1.000
  PHASE5_OOS             1                 return_momentum_20d_pct                    3.0          0.051         0.225                     0.667
  PHASE5_OOS             1                  return_momentum_5d_pct                    3.0         -0.078         0.038                     0.000
  PHASE5_OOS             1           rolling_volatility_percentile                    3.0          0.178         0.087                     1.000
  PHASE5_OOS             1                transition_low_to_normal                    2.0          0.016         0.015                     1.000
  PHASE5_OOS             1               transition_normal_to_high                    2.0         -0.014         0.005                     0.000
  PHASE5_OOS             1                       volume_change_log                    3.0          0.030         0.041                     0.667
  PHASE5_OOS             1      xgboost_forecast_change_pct_points                    3.0          0.015         0.116                     0.333
  PHASE5_OOS             1             xgboost_forecast_volatility                    3.0          0.189         0.057                     1.000
  PHASE5_OOS             1 xgboost_garch_disagreement_abs_relative                    3.0         -0.034         0.148                     0.333
  PHASE5_OOS             1   xgboost_garch_disagreement_pct_points                    3.0         -0.002         0.183                     0.667
  PHASE5_OOS             1        xgboost_predicted_regime_ordinal                    3.0          0.083         0.048                     1.000
  PHASE5_OOS             5       egarch_forecast_change_pct_points                    2.0         -0.064         0.089                     0.000
  PHASE5_OOS             5              egarch_forecast_volatility                    2.0          0.466         0.073                     1.000
  PHASE5_OOS             5         egarch_predicted_regime_ordinal                    2.0          0.352         0.145                     1.000
  PHASE5_OOS             5  garch_egarch_disagreement_abs_relative                    2.0          0.176         0.126                     1.000
  PHASE5_OOS             5    garch_egarch_disagreement_pct_points                    2.0         -0.143         0.051                     0.000
  PHASE5_OOS             5        garch_forecast_change_pct_points                    2.0         -0.014         0.037                     0.500
  PHASE5_OOS             5               garch_forecast_volatility                    2.0          0.385         0.059                     1.000
  PHASE5_OOS             5          garch_predicted_regime_ordinal                    2.0          0.313         0.131                     1.000
  PHASE5_OOS             5             high_volatility_persistence                    2.0          0.343         0.004                     1.000
  PHASE5_OOS             5                      intraday_range_pct                    2.0          0.287         0.081                     1.000
  PHASE5_OOS             5                  market_feature_combo_z                    2.0          0.189         0.015                     1.000
  PHASE5_OOS             5                          regime_ordinal                    2.0          0.400         0.008                     1.000
  PHASE5_OOS             5                regime_transition_change                    2.0          0.074         0.043                     1.000
  PHASE5_OOS             5                 return_momentum_20d_pct                    2.0         -0.193         0.071                     0.000
  PHASE5_OOS             5                  return_momentum_5d_pct                    2.0          0.007         0.049                     0.500
  PHASE5_OOS             5           rolling_volatility_percentile                    2.0          0.384         0.045                     1.000
  PHASE5_OOS             5                transition_low_to_normal                    1.0         -0.203           NaN                     0.000
  PHASE5_OOS             5               transition_normal_to_high                    2.0          0.115         0.188                     0.500
  PHASE5_OOS             5                       volume_change_log                    2.0          0.040         0.155                     0.500
  PHASE5_OOS             5      xgboost_forecast_change_pct_points                    2.0         -0.036         0.302                     0.500
  PHASE5_OOS             5             xgboost_forecast_volatility                    2.0          0.366         0.079                     1.000
  PHASE5_OOS             5 xgboost_garch_disagreement_abs_relative                    2.0          0.219         0.198                     1.000
  PHASE5_OOS             5   xgboost_garch_disagreement_pct_points                    2.0         -0.167         0.184                     0.000
  PHASE5_OOS             5        xgboost_predicted_regime_ordinal                    2.0          0.223         0.061                     1.000
  PHASE5_OOS            10       egarch_forecast_change_pct_points                    2.0          0.162         0.312                     0.500
  PHASE5_OOS            10              egarch_forecast_volatility                    2.0          0.546         0.028                     1.000
  PHASE5_OOS            10         egarch_predicted_regime_ordinal                    2.0          0.381         0.033                     1.000
  PHASE5_OOS            10  garch_egarch_disagreement_abs_relative                    2.0          0.213         0.015                     1.000
  PHASE5_OOS            10    garch_egarch_disagreement_pct_points                    2.0         -0.203         0.008                     0.000
  PHASE5_OOS            10        garch_forecast_change_pct_points                    2.0          0.082         0.384                     0.500
  PHASE5_OOS            10               garch_forecast_volatility                    2.0          0.468         0.022                     1.000
  PHASE5_OOS            10          garch_predicted_regime_ordinal                    2.0          0.351         0.009                     1.000
  PHASE5_OOS            10             high_volatility_persistence                    2.0          0.318         0.083                     1.000
  PHASE5_OOS            10                      intraday_range_pct                    2.0          0.512         0.169                     1.000
  PHASE5_OOS            10                  market_feature_combo_z                    2.0          0.311         0.084                     1.000
  PHASE5_OOS            10                          regime_ordinal                    2.0          0.406         0.000                     1.000
  PHASE5_OOS            10                regime_transition_change                    2.0          0.201         0.256                     1.000
  PHASE5_OOS            10                 return_momentum_20d_pct                    2.0         -0.242         0.159                     0.000
  PHASE5_OOS            10                  return_momentum_5d_pct                    2.0         -0.097         0.067                     0.000
  PHASE5_OOS            10           rolling_volatility_percentile                    2.0          0.477         0.051                     1.000
  PHASE5_OOS            10                transition_low_to_normal                    0.0            NaN           NaN                       NaN
  PHASE5_OOS            10               transition_normal_to_high                    2.0          0.182         0.055                     1.000
  PHASE5_OOS            10                       volume_change_log                    2.0          0.261         0.196                     1.000
  PHASE5_OOS            10      xgboost_forecast_change_pct_points                    2.0          0.155         0.315                     0.500
  PHASE5_OOS            10             xgboost_forecast_volatility                    2.0          0.490         0.098                     1.000
  PHASE5_OOS            10 xgboost_garch_disagreement_abs_relative                    2.0          0.178         0.225                     1.000
  PHASE5_OOS            10   xgboost_garch_disagreement_pct_points                    2.0         -0.043         0.379                     0.500
  PHASE5_OOS            10        xgboost_predicted_regime_ordinal                    2.0          0.279         0.023                     1.000
  PHASE5_OOS            20       egarch_forecast_change_pct_points                    2.0          0.292         0.384                     1.000
  PHASE5_OOS            20              egarch_forecast_volatility                    2.0          0.549         0.202                     1.000
  PHASE5_OOS            20         egarch_predicted_regime_ordinal                    2.0          0.396         0.179                     1.000
  PHASE5_OOS            20  garch_egarch_disagreement_abs_relative                    2.0          0.533         0.265                     1.000
  PHASE5_OOS            20    garch_egarch_disagreement_pct_points                    2.0          0.010         0.125                     0.500
  PHASE5_OOS            20        garch_forecast_change_pct_points                    2.0          0.390         0.383                     1.000
  PHASE5_OOS            20               garch_forecast_volatility                    2.0          0.540         0.344                     1.000
  PHASE5_OOS            20          garch_predicted_regime_ordinal                    2.0          0.475         0.342                     1.000
  PHASE5_OOS            20             high_volatility_persistence                    2.0          0.359         0.163                     1.000
  PHASE5_OOS            20                      intraday_range_pct                    2.0          0.465         0.015                     1.000
  PHASE5_OOS            20                  market_feature_combo_z                    2.0          0.314         0.248                     1.000
  PHASE5_OOS            20                          regime_ordinal                    2.0          0.586         0.286                     1.000
  PHASE5_OOS            20                regime_transition_change                    1.0          0.290           NaN                     1.000
  PHASE5_OOS            20                 return_momentum_20d_pct                    2.0         -0.249         0.273                     0.000
  PHASE5_OOS            20                  return_momentum_5d_pct                    2.0          0.106         0.081                     1.000
  PHASE5_OOS            20           rolling_volatility_percentile                    2.0          0.598         0.341                     1.000
  PHASE5_OOS            20                transition_low_to_normal                    0.0            NaN           NaN                       NaN
  PHASE5_OOS            20               transition_normal_to_high                    1.0          0.290           NaN                     1.000
  PHASE5_OOS            20                       volume_change_log                    2.0          0.057         0.407                     0.500
  PHASE5_OOS            20      xgboost_forecast_change_pct_points                    2.0          0.448         0.059                     1.000
  PHASE5_OOS            20             xgboost_forecast_volatility                    2.0          0.634         0.340                     1.000
  PHASE5_OOS            20 xgboost_garch_disagreement_abs_relative                    2.0         -0.241         0.024                     0.000
  PHASE5_OOS            20   xgboost_garch_disagreement_pct_points                    2.0          0.195         0.196                     1.000
  PHASE5_OOS            20        xgboost_predicted_regime_ordinal                    2.0          0.335         0.313                     1.000

Stability readout: XGBoost forecast level vs future realized volatility had positive annual IC in H1 3/3, H5 2/2, H10 2/2, H20 2/2 available year blocks; EGARCH level: H1 2/3, H5 2/2, H10 2/2, H20 2/2; rolling volatility percentile vs future absolute return: H1 3/3, H5 2/2, H10 2/2, H20 2/2. Forecast-change signals are less stable; for example, XGBoost H5 change has opposing annual signs. Annual blocks after 2024 are short for the longer horizons, so positive signs are descriptive rather than proof of persistence.
```

## Performance across volatility regimes

The following rows show the strongest regime-specific associations with future realized volatility, grouped by regime at the signal date:

```text
              scope         evaluation_period  horizon_days                                  signal  n_observations spearman_ic
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY             1                      intraday_range_pct             324       0.364
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY             1                 return_momentum_20d_pct             324      -0.264
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY             5                      intraday_range_pct              64       0.569
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY             5                 return_momentum_20d_pct              64      -0.456
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY            10                      intraday_range_pct              34       0.557
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY            10                 return_momentum_20d_pct              34      -0.454
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY            20                      intraday_range_pct              17       0.551
FULL_HISTORY_REGIME REGIME:EXTREME_VOLATILITY            20                 return_momentum_20d_pct              17      -0.341
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY             1                  return_momentum_5d_pct             903      -0.210
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY             1                      intraday_range_pct             903       0.183
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY             5           rolling_volatility_percentile             178       0.297
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY             5                  return_momentum_5d_pct             178      -0.277
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY            10           rolling_volatility_percentile              84       0.428
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY            10                 return_momentum_20d_pct              84      -0.278
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY            20           rolling_volatility_percentile              43       0.518
FULL_HISTORY_REGIME    REGIME:HIGH_VOLATILITY            20                      intraday_range_pct              43       0.314
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY             1                      intraday_range_pct             525       0.094
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY             1                       volume_change_log             525       0.073
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY             5                  return_momentum_5d_pct             106      -0.155
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY             5                       volume_change_log             106       0.143
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY            10                      intraday_range_pct              50       0.196
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY            10                 return_momentum_20d_pct              50       0.094
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY            20                      intraday_range_pct              25       0.200
FULL_HISTORY_REGIME     REGIME:LOW_VOLATILITY            20           rolling_volatility_percentile              25       0.164
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY             1                  return_momentum_5d_pct             441      -0.131
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY             1                 return_momentum_20d_pct             441      -0.055
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY             5                  return_momentum_5d_pct              90      -0.255
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY             5                transition_low_to_normal              90      -0.206
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY            10                      intraday_range_pct              50       0.379
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY            10                transition_low_to_normal              50      -0.307
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY            20                transition_low_to_normal              24      -0.436
FULL_HISTORY_REGIME  REGIME:NORMAL_VOLATILITY            20           rolling_volatility_percentile              24       0.404
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY             1         egarch_predicted_regime_ordinal              24       0.626
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY             1                 return_momentum_20d_pct              24      -0.562
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY             5           rolling_volatility_percentile               5         NaN
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY             5                  return_momentum_5d_pct               5         NaN
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY            10           rolling_volatility_percentile               3         NaN
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY            10                  return_momentum_5d_pct               3         NaN
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY            20           rolling_volatility_percentile               1         NaN
  PHASE5_OOS_REGIME REGIME:EXTREME_VOLATILITY            20                  return_momentum_5d_pct               1         NaN
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY             1         egarch_predicted_regime_ordinal             209       0.189
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY             1              egarch_forecast_volatility             209       0.183
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY             5         egarch_predicted_regime_ordinal              43       0.320
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY             5    garch_egarch_disagreement_pct_points              43      -0.311
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY            10      xgboost_forecast_change_pct_points              20       0.466
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY            10         egarch_predicted_regime_ordinal              21       0.369
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY            20           rolling_volatility_percentile               9         NaN
  PHASE5_OOS_REGIME    REGIME:HIGH_VOLATILITY            20                  return_momentum_5d_pct               9         NaN
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY             1 xgboost_garch_disagreement_abs_relative             169      -0.247
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY             1   xgboost_garch_disagreement_pct_points             169       0.222
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY             5                 return_momentum_20d_pct              36      -0.397
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY             5    garch_egarch_disagreement_pct_points              36      -0.381
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY            10              egarch_forecast_volatility              18       0.721
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY            10                 return_momentum_20d_pct              18      -0.703
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY            20           rolling_volatility_percentile               9         NaN
  PHASE5_OOS_REGIME     REGIME:LOW_VOLATILITY            20                  return_momentum_5d_pct               9         NaN
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY             1        xgboost_predicted_regime_ordinal              91      -0.136
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY             1                  return_momentum_5d_pct              91       0.128
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY             5  garch_egarch_disagreement_abs_relative              14       0.670
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY             5 xgboost_garch_disagreement_abs_relative              14      -0.429
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY            10           rolling_volatility_percentile               7         NaN
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY            10                  return_momentum_5d_pct               7         NaN
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY            20           rolling_volatility_percentile               5         NaN
  PHASE5_OOS_REGIME  REGIME:NORMAL_VOLATILITY            20                  return_momentum_5d_pct               5         NaN
```

## Simple combined signal

An equal-weight average of selected past-standardized market signals was evaluated on shared Phase 5 OOS dates:

```text
                             target  horizon_days  n_observations spearman_ic spearman_hac_p_value
     future_realized_volatility_pct            20              24       0.490               0.0021
     future_realized_volatility_pct            10              49       0.468               0.0004
         future_absolute_return_pct            20              24       0.411               0.0130
         future_absolute_return_pct            10              49       0.389               0.0043
     future_realized_volatility_pct             5              98       0.310               0.0018
future_volatility_change_pct_points             5              98      -0.297               0.0007
         future_absolute_return_pct             5              98       0.291               0.0019
future_volatility_change_pct_points            20              24      -0.277               0.1271
future_volatility_change_pct_points             1             493      -0.248               0.0000
future_volatility_change_pct_points            10              49      -0.187               0.2150
```

Its IC is compared to constituent signals in the evaluation CSV. For future realized volatility: H1: composite 0.183 vs rolling_volatility_percentile 0.232; H5: composite 0.310 vs rolling_volatility_percentile 0.428; H10: composite 0.468 vs rolling_volatility_percentile 0.530; H20: composite 0.490 vs rolling_volatility_percentile 0.569. The composite did not exceed the strongest selected market component at these horizons; this run provides no evidence of incremental IC from combining these inputs.

## Hypothesis assessment

- **Volatility expansion:** OOS EGARCH forecast-level ICs against future absolute return are H1: IC=0.247, n=493, HAC p=1.39e-05; H5: IC=0.418, n=98, HAC p=2.08e-05; H10: IC=0.505, n=49, HAC p=1.637e-06; H20: IC=0.525, n=24, HAC p=0.000532. Positive forecast level associations support move-magnitude/risk forecasting. The strongest model forecast-change ICs against future volatility change are H1: egarch_forecast_change_pct_points (IC=0.226, n=492, HAC p=2.465e-06); H5: garch_forecast_change_pct_points (IC=0.092, n=97, HAC p=0.2346); H10: egarch_forecast_change_pct_points (IC=0.380, n=48, HAC p=0.01031); H20: xgboost_forecast_change_pct_points (IC=0.186, n=23, HAC p=0.4717); only H1 GARCH/EGARCH and H10 EGARCH show useful positive association, while other estimates are weak or underpowered.
- **Volatility contraction:** OOS rolling-volatility-percentile ICs against future volatility change are H1: IC=-0.311, n=493, HAC p=1.151e-06; H5: IC=-0.329, n=98, HAC p=0.002944; H10: IC=-0.293, n=49, HAC p=0.02524; H20: IC=-0.393, n=24, HAC p=0.01531. Their negative signs are consistent with mean reversion from elevated current volatility. Forecast contractions show some short-horizon persistence, but this evidence is not consistent across models and horizons.
- **Regime transitions and persistence:** among 493 one-session OOS origins, LOW-to-NORMAL occurred 7 times and NORMAL-to-HIGH occurred 9 times. These events are sparse and their ICs are mixed. High-volatility persistence ICs against future realized volatility are H1: IC=0.233, n=493, HAC p=4.021e-05; H5: IC=0.432, n=98, HAC p=0.0002111; H10: IC=0.414, n=49, HAC p=0.007123; H20: IC=0.379, n=24, HAC p=0.04849, which is the clearest evidence that elevated risk persists; H20 is based on only 24 origins.
- **Forecast disagreement:** absolute GARCH-EGARCH and XGBoost-GARCH disagreement ICs against future realized volatility are H1: GARCH-EGARCH IC=0.095, n=493, HAC p=0.06795; XGBoost-GARCH IC=0.016, n=493, HAC p=0.7787; H5: GARCH-EGARCH IC=0.136, n=98, HAC p=0.07616; XGBoost-GARCH IC=0.190, n=98, HAC p=0.05704; H10: GARCH-EGARCH IC=0.203, n=49, HAC p=0.1304; XGBoost-GARCH IC=0.139, n=49, HAC p=0.3329; H20: GARCH-EGARCH IC=0.581, n=24, HAC p=2.084e-06; XGBoost-GARCH IC=-0.043, n=24, HAC p=0.8437. Associations are generally weak for H1–H10; larger H20 estimates are inconclusive with only 24 origins.
- **Return versus magnitude:** OOS directional-return ICs for current realized-volatility percentile and 20-session momentum are H1: RV percentile IC=0.095, n=493, HAC p=0.0422; 20d momentum IC=-0.019, n=493, HAC p=0.6862; H5: RV percentile IC=0.088, n=98, HAC p=0.3684; 20d momentum IC=0.004, n=98, HAC p=0.9643; H10: RV percentile IC=0.100, n=49, HAC p=0.5064; 20d momentum IC=-0.092, n=49, HAC p=0.4597; H20: RV percentile IC=-0.046, n=24, HAC p=0.8292; 20d momentum IC=0.055, n=24, HAC p=0.7367. They are small/inconsistent compared with the magnitude associations. No stable directional-return edge is demonstrated.

## Limitations

- OOS forecast-derived signal samples are small at longer horizons: {1: 493, 5: 98, 10: 49, 20: 24}. Annual blocks are especially sparse for 10/20 sessions.
- Many signals and targets are tested; nominal and HAC significance are exploratory and not multiple-testing adjusted. Replication on a longer independent holdout is needed.
- IC is statistical association, not economic usefulness. No execution rules, turnover, slippage, fees, market impact, or transaction-cost-adjusted returns are modeled.
- OHLCV feature values are assumed known at the close. Forecast values are only taken from Phase 5 OOS forecasts. Candle closes in the options data are not used as executable quotes.
- Regime labels and forecast transitions reuse Phase 6 outputs; future labels are targets only, never signal inputs.

## Outputs

- Dataset: `data/features/volatility_alpha_dataset.csv`.
- Signals: `data/features/volatility_alpha_signals.csv`.
- Correlations/IC, annual stability, and regime breakdowns: `data/features/volatility_alpha_evaluation.csv`.
- Pre-test signal redundancy: `data/features/volatility_alpha_signal_redundancy.csv`.
- Charts: `reports/volatility_alpha_ic.png`, `reports/volatility_alpha_stability.png`, and `reports/volatility_alpha_regime_performance.png`.
