# Phase 18 — Strategy Optimisation and Robustness

All results use indicative historical option closes; they are not executable results or evidence of profitability.

- Continuous options segment selected: 2024-09-30 through 2026-06-03 (408 underlying sessions).
- Discontinuous coverage segments available in the selected source interval: 1.
- Initial past-data/training context: 2024-09-30 through 2025-07-24 (used for history features, not model refitting).
- Validation folds and final holdout: `[{"name": "VALIDATION_FOLD_1", "start": "2025-07-25", "end": "2025-10-24", "history_start": "2024-09-30", "history_end": "2025-10-24"}, {"name": "VALIDATION_FOLD_2", "start": "2025-10-27", "end": "2026-01-22", "history_start": "2024-09-30", "history_end": "2026-01-22"}, {"name": "FINAL_TEST", "start": "2026-01-23", "end": "2026-06-03", "history_start": "2024-09-30", "history_end": "2026-06-03"}]`.
- Candidate grid: 24 behavioral/parameter configurations per strategy; transaction costs are checked separately on the untouched final period.
- Parameter selection uses only the two validation folds. The final 20% holdout is evaluated after parameters are frozen.
- Forecast entries use materialized GARCH/EGARCH OOS forecasts, horizon 1, with forecast origins strictly before the entry session.

## Frozen choices, validation periods and final holdout

| strategy | selected_candidate | category | changes | validation_score | validation_trades | selection_rule |
| --- | --- | --- | --- | --- | --- | --- |
| long_call | garch_forecast_vol_above_iv_thr_0.02 | forecast_signal | {"entry_signal": "forecast_vol_above_iv", "forecast_horizon_sessions": 1, "forecast_model": "GARCH(1,1)", "signal_threshold": 0.02} | 3.96249999995435e-06 | 4 | median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades |
| long_put | risk_per_trade | position_sizing | {"position_sizing": "risk_per_trade"} | 0.014092262500000119 | 56 | median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades |
| bull_call_spread | garch_forecast_vol_above_iv_thr_0.02 | forecast_signal | {"entry_signal": "forecast_vol_above_iv", "forecast_horizon_sessions": 1, "forecast_model": "GARCH(1,1)", "signal_threshold": 0.02} | -0.00015271249999998515 | 4 | median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades |
| bear_put_spread | risk_per_trade | position_sizing | {"position_sizing": "risk_per_trade"} | 0.010416987499999919 | 49 | median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades |
| long_straddle | garch_forecast_vol_above_iv_thr_0.02 | forecast_signal | {"entry_signal": "forecast_vol_above_iv", "forecast_horizon_sessions": 1, "forecast_model": "GARCH(1,1)", "signal_threshold": 0.02} | -4.523749999993387e-05 | 4 | median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades |
| long_strangle | egarch_forecast_vol_below_iv_thr_0.02 | forecast_signal | {"entry_signal": "forecast_vol_below_iv", "forecast_horizon_sessions": 1, "forecast_model": "EGARCH(1,1)", "signal_threshold": 0.02} | -0.00016085000000004568 | 4 | median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades |
| iron_condor | risk_per_trade | position_sizing | {"position_sizing": "risk_per_trade"} | 0.001094350000000105 | 40 | median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades |

| strategy | period | candidate_id | cost_scenario | status | trade_count | total_net_pnl | return_on_starting_capital | cagr | sharpe_ratio | sortino_ratio | max_drawdown | profit_factor | win_rate | average_holding_sessions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long_call | VALIDATION_FOLD_1 | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 2 | 130.60000000000002 | 0.0001305999999998697 | 0.0005396381930775629 | 2.0937577423911327 | 28443.10436209855 | -2.0000000000020002e-05 |  | 1.0 | 1.0 |
| long_call | VALIDATION_FOLD_2 | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 2 | -38.25 | -3.825000000001744e-05 | -0.0001580069311730714 | -0.5181818220289658 | -0.20906656309565283 | -0.0001224396905780134 | 0.6876276031033075 | 0.5 | 1.0 |
| long_call | FINAL_TEST | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 9 | -559.7 | -0.0005597000000000518 | -0.00171905592306143 | -2.871281365040073 | -1.6565837889230068 | -0.0006113000000000923 | 0.2282129067843353 | 0.3333333333333333 | 1.0 |
| long_put | VALIDATION_FOLD_1 | risk_per_trade | base | COMPLETED | 28 | 43316.64999999998 | 0.04331665000000018 | 0.19146087090193076 | 2.276986039328839 | 5.221292022024207 | -0.026193669988251456 | 1.9210086803063893 | 0.4642857142857143 | 1.0 |
| long_put | VALIDATION_FOLD_2 | risk_per_trade | base | COMPLETED | 28 | 4350.799999999993 | 0.004350800000000099 | 0.018096604067495026 | 0.3396478420484431 | 0.556465391170423 | -0.03158338444875253 | 1.0834631410133437 | 0.4642857142857143 | 1.0 |
| long_put | FINAL_TEST | risk_per_trade | base | COMPLETED | 33 | 18127.700000000004 | 0.018127699999999747 | 0.05676314015693218 | 0.6355300494919452 | 1.365723558117746 | -0.03447389484295704 | 1.1992983543980935 | 0.36363636363636365 | 1.0 |
| bull_call_spread | VALIDATION_FOLD_1 | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 2 | -124.99999999999999 | -0.00012500000000004174 | -0.0005162923950927656 | -3.9986352464349793 | -3.145776973919545 | -0.00012500000000004174 | 0.0 | 0.0 | 1.0 |
| bull_call_spread | VALIDATION_FOLD_2 | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 2 | -161.95000000000002 | -0.0001619499999999663 | -0.0006688697324155335 | -3.978876660219411 | -2.968184807821841 | -0.0001619499999999663 | 0.0 | 0.0 | 1.0 |
| bull_call_spread | FINAL_TEST | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 9 | -734.35 | -0.0007343500000001058 | -0.0022550654777878654 | -8.136514254671345 | -15.983247471656819 | -0.0007343500000001058 | 0.0 | 0.0 | 1.0 |
| bear_put_spread | VALIDATION_FOLD_1 | risk_per_trade | base | COMPLETED | 24 | 8386.999999999982 | 0.008386999999999922 | 0.03510559496714327 | 0.6619880945955979 | 0.8920944102738972 | -0.022555852721791503 | 1.17056298801463 | 0.4583333333333333 | 1.0 |
| bear_put_spread | VALIDATION_FOLD_2 | risk_per_trade | base | COMPLETED | 25 | 16506.949999999964 | 0.01650694999999991 | 0.06997569966248829 | 1.4027698322326647 | 1.9915820222442016 | -0.020591672644041714 | 1.441379411768637 | 0.6 | 1.0 |
| bear_put_spread | FINAL_TEST | risk_per_trade | base | COMPLETED | 27 | -17688.899999999958 | -0.017688899999999896 | -0.05337054852594503 | -0.9518786714613455 | -1.182583916371111 | -0.03144888927470357 | 0.7596830716831591 | 0.3333333333333333 | 1.0 |
| long_straddle | VALIDATION_FOLD_1 | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 2 | -63.2 | -6.319999999992998e-05 | -0.00026106269253822756 | -1.817787626149865 | -1.4387896693438915 | -6.319999999992998e-05 | 0.0 | 0.0 | 1.0 |
| long_straddle | VALIDATION_FOLD_2 | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 2 | 8.65000000000002 | 8.650000000054447e-06 | 3.5734910155849064e-05 | 0.20109468149440712 | 8166.194344524589 | -4.974999999995955e-05 | 1.8871794871794891 | 0.5 | 1.0 |
| long_straddle | FINAL_TEST | garch_forecast_vol_above_iv_thr_0.02 | base | COMPLETED | 9 | -466.60000000000014 | -0.0004665999999999837 | -0.0014332480236607381 | -2.486560939961011 | -4.064226640305123 | -0.0004665999999999837 | 0.3608656941305389 | 0.2222222222222222 | 1.0 |
| long_strangle | VALIDATION_FOLD_1 | egarch_forecast_vol_below_iv_thr_0.02 | base | COMPLETED | 2 | -161.10000000000002 | -0.0001611000000000251 | -0.0006653600326592679 | -4.170459960416204 | -98.18376469946956 | -0.0001611000000000251 | 0.0 | 0.0 | 1.0 |
| long_strangle | VALIDATION_FOLD_2 | egarch_forecast_vol_below_iv_thr_0.02 | base | COMPLETED | 2 | -160.1 | -0.00016010000000010738 | -0.0006612309621614187 | -4.170257088734848 | -68.10192051204334 | -0.00016010000000010738 | 0.0 | 0.0 | 1.0 |
| long_strangle | FINAL_TEST | egarch_forecast_vol_below_iv_thr_0.02 | base | COMPLETED | 8 | -640.3999999999999 | -0.0006404000000000964 | -0.001966752381014625 | -3.492304148693522 | -2.990126442149184 | -0.0007922296207092394 | 0.1917713131823059 | 0.125 | 1.0 |
| iron_condor | VALIDATION_FOLD_1 | risk_per_trade | base | COMPLETED | 20 | -3219.399999999967 | -0.0032193999999999834 | -0.013232935717048755 | -0.3924003407097004 | -0.43777259041518546 | -0.0144409256935486 | 0.8909042235050342 | 0.5 | 1.0 |
| iron_condor | VALIDATION_FOLD_2 | risk_per_trade | base | COMPLETED | 20 | 14035.599999999999 | 0.01403560000000037 | 0.05926999644218278 | 1.830901833665818 | 2.4464033484581797 | -0.008217466351286506 | 1.6722948295145648 | 0.65 | 1.0 |
| iron_condor | FINAL_TEST | risk_per_trade | base | COMPLETED | 23 | -24818.799999999857 | -0.024818799999999808 | -0.07432757775104792 | -1.9488379746239504 | -1.9352547280263386 | -0.03896864999999994 | 0.5466670563350968 | 0.391304347826087 | 1.0 |

## Final holdout under higher costs

| strategy | period | candidate_id | cost_scenario | status | trade_count | total_net_pnl | return_on_starting_capital | cagr | sharpe_ratio | sortino_ratio | max_drawdown | profit_factor | win_rate | average_holding_sessions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long_call | CONSERVATIVE_COST | garch_forecast_vol_above_iv_thr_0.02 | CONSERVATIVE_COST | COMPLETED | 9 | -937.7 | -0.0009377000000000413 | -0.002878912092855068 | -4.3681576572746215 | -2.7666654417833834 | -0.000968300000000033 | 0.05052652895909271 | 0.2222222222222222 | 1.0 |
| long_call | STRESS_COST | garch_forecast_vol_above_iv_thr_0.02 | STRESS_COST | COMPLETED | 9 | -1333.7000000000003 | -0.0013337000000001042 | -0.004093024097335807 | -5.493988824882958 | -3.9348223162569456 | -0.0013423000000000185 | 0.0 | 0.0 | 1.0 |
| long_put | CONSERVATIVE_COST | risk_per_trade | CONSERVATIVE_COST | COMPLETED | 33 | 3689.700000000007 | 0.003689699999999796 | 0.011382503741697025 | 0.16588681119730522 | 0.35047388885167113 | -0.045954715389123435 | 1.0365768066347198 | 0.3333333333333333 | 1.0 |
| long_put | STRESS_COST | risk_per_trade | STRESS_COST | COMPLETED | 23 | 1612.25 | 0.0016122499999999818 | 0.004963004787485348 | 0.09875202931029319 | 0.17130310677313237 | -0.04053562861174742 | 1.019676474698232 | 0.2608695652173913 | 1.0 |
| bull_call_spread | CONSERVATIVE_COST | garch_forecast_vol_above_iv_thr_0.02 | CONSERVATIVE_COST | COMPLETED | 9 | -1490.35 | -0.0014903500000000847 | -0.0045730280901917775 | -8.309414722627396 | -32.43612312779055 | -0.0014903500000000847 | 0.0 | 0.0 | 1.0 |
| bull_call_spread | STRESS_COST | garch_forecast_vol_above_iv_thr_0.02 | STRESS_COST | COMPLETED | 9 | -2282.3500000000004 | -0.0022823500000000996 | -0.0069974705699312745 | -8.34242698130204 | -49.665046663562634 | -0.0022823500000000996 | 0.0 | 0.0 | 1.0 |
| bear_put_spread | CONSERVATIVE_COST | risk_per_trade | CONSERVATIVE_COST | COMPLETED | 27 | -63628.89999999996 | -0.06362889999999988 | -0.18293833804171467 | -3.469598821374441 | -4.277603527752112 | -0.06362889999999988 | 0.3933200165903101 | 0.2962962962962963 | 1.0 |
| bear_put_spread | STRESS_COST | risk_per_trade | STRESS_COST | COMPLETED | 27 | -153348.89999999997 | -0.1533488999999999 | -0.4004526129559113 | -7.821378012381164 | -9.528602324617287 | -0.1533488999999999 | 0.10854702295587818 | 0.18518518518518517 | 1.0 |
| long_straddle | CONSERVATIVE_COST | garch_forecast_vol_above_iv_thr_0.02 | CONSERVATIVE_COST | COMPLETED | 9 | -1222.6000000000004 | -0.0012225999999999626 | -0.003752498935362669 | -5.288228895975828 | -10.648271525494458 | -0.0012225999999999626 | 0.07241758658624481 | 0.2222222222222222 | 1.0 |
| long_straddle | STRESS_COST | garch_forecast_vol_above_iv_thr_0.02 | STRESS_COST | COMPLETED | 9 | -2014.6000000000004 | -0.0020145999999999775 | -0.006178289939856918 | -6.712653122363903 | -17.540066948552983 | -0.0020145999999999775 | 0.0 | 0.0 | 1.0 |
| long_strangle | CONSERVATIVE_COST | egarch_forecast_vol_below_iv_thr_0.02 | CONSERVATIVE_COST | COMPLETED | 8 | -1312.4 | -0.0013124000000001024 | -0.004027744980064973 | -5.577102105837026 | -6.124297591017996 | -0.001380256211590547 | 0.04922664541601771 | 0.125 | 1.0 |
| long_strangle | STRESS_COST | egarch_forecast_vol_below_iv_thr_0.02 | STRESS_COST | COMPLETED | 8 | -2016.4 | -0.0020164000000001403 | -0.006183798558066833 | -6.569056948394368 | -9.401685231872904 | -0.0020164000000001403 | 0.0 | 0.0 | 1.0 |
| iron_condor | CONSERVATIVE_COST | risk_per_trade | CONSERVATIVE_COST | COMPLETED | 12 | -170159.84999999986 | -0.1701598499999999 | -0.4362895389374454 | -8.576553434593439 | -8.547549506649267 | -0.1701598499999999 | 0.0 | 0.0 | 1.0 |
| iron_condor | STRESS_COST | risk_per_trade | STRESS_COST | COMPLETED | 1 | -29815.19999999999 | -0.02981519999999993 | -0.08882555636071021 | -2.364950592117958 | -0.8257589880775418 | -0.02981519999999993 | 0.0 | 0.0 | 1.0 |

Higher charges and slippage reduce all seven selected configurations. The positive base-cost long-put result does not survive either higher-cost scenario. The other six strategies are negative on the final period even at the base cost setting.

## Results by market regime

| strategy | period | regime | trade_count | net_pnl | win_rate | profit_factor |
| --- | --- | --- | --- | --- | --- | --- |
| long_call | FINAL_TEST | HIGH_VOLATILITY | 4 | -318.0 | 0.5 | 0.2341962673088501 |
| long_call | FINAL_TEST | NORMAL_VOLATILITY | 5 | -241.7 | 0.2 | 0.22019680593644136 |
| long_put | FINAL_TEST | HIGH_VOLATILITY | 11 | -18796.25 | 0.45454545454545453 | 0.3868795401983906 |
| long_put | FINAL_TEST | NORMAL_VOLATILITY | 22 | 36923.95 | 0.3181818181818182 | 1.6123283400413593 |
| bull_call_spread | FINAL_TEST | HIGH_VOLATILITY | 4 | -330.65 | 0.0 | 0.0 |
| bull_call_spread | FINAL_TEST | NORMAL_VOLATILITY | 5 | -403.7 | 0.0 | 0.0 |
| bear_put_spread | FINAL_TEST | HIGH_VOLATILITY | 6 | -18526.15 | 0.16666666666666666 | 0.18257909517895 |
| bear_put_spread | FINAL_TEST | NORMAL_VOLATILITY | 21 | 837.2499999999975 | 0.38095238095238093 | 1.0164352288074372 |
| long_straddle | FINAL_TEST | HIGH_VOLATILITY | 4 | -184.05 | 0.25 | 0.47157622739018096 |
| long_straddle | FINAL_TEST | NORMAL_VOLATILITY | 5 | -282.55 | 0.2 | 0.2598559266535691 |
| long_strangle | FINAL_TEST | HIGH_VOLATILITY | 2 | -213.8 | 0.0 | 0.0 |
| long_strangle | FINAL_TEST | NORMAL_VOLATILITY | 6 | -426.6 | 0.16666666666666666 | 0.2626393570132227 |
| iron_condor | FINAL_TEST | HIGH_VOLATILITY | 6 | -23.250000000000227 | 0.5 | 0.9972455217514927 |
| iron_condor | FINAL_TEST | NORMAL_VOLATILITY | 17 | -24795.549999999803 | 0.35294117647058826 | 0.4645352930251875 |

No strategy demonstrates robustness across all validation periods, the untouched holdout, regimes and higher-cost scenarios. Risk-sized long puts were positive across the two validation folds and the base-cost final period, but turned negative under both higher-cost replays and showed sharply different outcomes between high and normal volatility labels. Bear put spreads were positive in validation but negative in the final holdout. These sample sizes are not enough to infer persistence.

## Interpretation of the earlier negative results

The Phase 17.1 baseline was close-based, one-session holding, nearest expiry to 20 days, and one assumed unit. A one-session horizon can realize premium decay and mark changes without allowing an option thesis to reach expiry. Long-premium strategies also require realized movement or an IV increase to overcome premium and per-leg charges. Multi-leg strategies incur multiple entry/exit charges. Close marks can be asynchronous and do not include the actual bid/ask spread, so they can overstate attainable exits.
The saved baseline ledgers are summarized in `options_strategy_negative_pnl_diagnostics.csv`. Gross P&L before configured charges and transaction costs are reported separately; costs explain only the portion represented by that explicit model. The data does not include reliable historical bid/ask, so actual spread costs cannot be measured.

| strategy | gross_pnl | transaction_cost | net_pnl | cost_as_share_of_abs_gross |
| --- | --- | --- | --- | --- |
| long_call | -359.2000000000005 | 1160.0 | -1519.2000000000007 | 3.2293986636971 |
| bear_put_spread | -330.04999999999984 | 1840.0 | -2170.05 | 5.574912891986066 |
| bull_call_spread | 264.15000000000003 | 1920.0 | -1655.85 | 7.268597387847813 |
| long_put | -672.9999999999999 | 1160.0 | -1833.0 | 1.7236255572065382 |
| iron_condor | -15.399999999999913 | 3040.0 | -3055.4 | 197.4025974025985 |
| long_straddle | -1032.2000000000005 | 2320.0 | -3352.2000000000003 | 2.2476264289866292 |
| long_strangle | -71.4 | 1760.0 | -1831.4 | 24.64985994397759 |

## Limits

The candidate set is deliberately bounded and one-factor-at-a-time; it does not search every parameter combination. The selection score is a small-sample validation ranking, not an optimizer for live use. Several fold/regime buckets may contain few or no trades. Regimes use the existing engine's past-only labels and may be unclassified. Lot size and some charges are assumptions. Results remain indicative close-mark research.

Charts: `options_strategy_robustness_heatmap.png`, `options_strategy_robustness_equity.png`, `options_strategy_robustness_drawdown.png`.

Reproduction: `PYTHONPATH=. .venv/bin/python -c 'from backend.app.services.strategy_robustness import run_local_robustness; from src.backtesting.historical_strategy_backtest import STRATEGIES; run_local_robustness({"start_date":"2024-11-28","end_date":"2026-06-03"}, STRATEGIES)'`.
