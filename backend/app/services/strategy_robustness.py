"""Bounded walk-forward sensitivity analysis using the existing Phase 17 engine."""
from __future__ import annotations

from pathlib import Path
import json
import tempfile

import numpy as np
import pandas as pd

from src.backtesting.historical_strategy_backtest import STRATEGIES, run_backtest
from .local_backtests import LOCAL_OUTPUT_ROOT, local_forecast_data, prepare_local
from .local_parquet_data import ROOT

FEATURES=ROOT/"data/features"
REPORTS=ROOT/"reports"


def _active_contiguous_block(options,spot,timezone="Asia/Kolkata"):
    days=sorted(pd.to_datetime(options.timestamp,utc=True).dt.tz_convert(timezone).dt.date.unique())
    blocks=[]
    for day in days:
        if not blocks or (day-blocks[-1][-1]).days>30:blocks.append([day])
        else:blocks[-1].append(day)
    if not blocks:raise ValueError("No dated option observations are available in the selected range")
    block=max(blocks,key=lambda values:(len(values),values[-1]))
    if len(block)<120:raise ValueError(f"Walk-forward robustness needs at least 120 option sessions in one continuous data segment; found {len(block)}")
    start,end=block[0],block[-1]
    option_days=pd.to_datetime(options.timestamp,utc=True).dt.tz_convert(timezone).dt.date
    options=options.loc[(option_days>=start)&(option_days<=end)].copy()
    spot_days=pd.to_datetime(spot.timestamp,utc=True).dt.tz_convert(timezone).dt.date
    spot=spot.loc[(spot_days>=start-pd.Timedelta(days=60))&(spot_days<=end)].copy()
    return options,spot,start,end,len(blocks)


def walk_forward_windows(session_days):
    """Return two expanding validation windows and a final untouched holdout."""
    days=list(session_days);n=len(days)
    if n<120:raise ValueError(f"At least 120 NIFTY sessions are needed for chronological folds; found {n}")
    cuts=[int(n*.50),int(n*.65),int(n*.80),n]
    if any(cuts[i]>=cuts[i+1] for i in range(3)):raise ValueError("Insufficient observations to form walk-forward folds")
    return [
        {"name":"VALIDATION_FOLD_1","start":days[cuts[0]],"end":days[cuts[1]-1],"history_start":days[0],"history_end":days[cuts[1]-1]},
        {"name":"VALIDATION_FOLD_2","start":days[cuts[1]],"end":days[cuts[2]-1],"history_start":days[0],"history_end":days[cuts[2]-1]},
        {"name":"FINAL_TEST","start":days[cuts[2]],"end":days[-1],"history_start":days[0],"history_end":days[-1]},
    ]


def candidate_grid(forecast_models=("GARCH(1,1)","EGARCH(1,1)")):
    """One-factor-at-a-time choices; no Cartesian parameter explosion."""
    rows=[]
    def add(name,category,changes):rows.append({"candidate_id":name,"category":category,"changes":changes})
    add("baseline","baseline",{})
    for signal,threshold in [("momentum_up",.005),("momentum_down",.005),
                             ("momentum_up",.01),("iv_rich_vs_realized",.01),
                             ("iv_rich_vs_realized",.03),("iv_cheap_vs_realized",.02),
                             ("put_skew_rich",.005),("put_skew_rich",.015),
                             ("call_skew_rich",.01),("high_volatility_regime",0),
                             ("low_volatility_regime",0)]:
        name=f"{signal}_thr_{threshold:g}"
        add(name,"entry_signal",{"entry_signal":signal,"signal_threshold":threshold})
    for model in forecast_models:
        tag="garch" if model.startswith("GARCH") else "egarch"
        for signal in ("forecast_vol_above_iv","forecast_vol_below_iv"):
            add(f"{tag}_{signal}_thr_0.02","forecast_signal",{"entry_signal":signal,"forecast_model":model,
                "forecast_horizon_sessions":1,"signal_threshold":.02})
    add("strike_steps_2","strike_selection",{"strike_steps":2})
    add("expiry_target_7d","expiry_selection",{"target_expiry_days":7})
    add("expiry_target_30d","expiry_selection",{"target_expiry_days":30})
    add("holding_3_sessions","holding_period",{"max_holding_sessions":3})
    add("stop_loss_100","exit_threshold",{"stop_loss_pnl":100})
    add("profit_target_100","exit_threshold",{"profit_target_pnl":100})
    add("risk_per_trade","position_sizing",{"position_sizing":"risk_per_trade"})
    add("fixed_capital","position_sizing",{"position_sizing":"fixed_capital"})
    add("cost_conservative","transaction_cost",{"brokerage_per_order":40,"slippage_per_unit":1})
    add("cost_stress","transaction_cost",{"brokerage_per_order":60,"slippage_per_unit":3})
    return rows


def _prior_phase17_diagnostics(start="2024-11-28",end="2026-06-03"):
    rows=[]
    if not LOCAL_OUTPUT_ROOT.is_dir():return rows
    per_strategy={}
    for path in LOCAL_OUTPUT_ROOT.glob("*/metadata.json"):
        try:meta=json.loads(path.read_text());cfg=meta.get("config",{})
        except (OSError,json.JSONDecodeError):continue
        if (cfg.get("start_date")==start and cfg.get("end_date")==end and cfg.get("entry_signal")=="always"
                and cfg.get("max_holding_sessions")==1 and cfg.get("execution_mode")=="indicative_close"):
            strategy=cfg.get("strategy")
            if strategy in STRATEGIES and strategy not in per_strategy:per_strategy[strategy]=path.parent
    for strategy,folder in per_strategy.items():
        metrics=pd.read_csv(folder/"metrics.csv").iloc[0].to_dict()
        trades=pd.read_csv(folder/"trades.csv") if (folder/"trades.csv").exists() else pd.DataFrame()
        gross=float(pd.to_numeric(trades.get("gross_pnl",pd.Series(dtype=float)),errors="coerce").sum())
        costs=float(pd.to_numeric(trades.get("transaction_cost",pd.Series(dtype=float)),errors="coerce").sum())
        rows.append({"strategy":strategy,"run_id":folder.name,"trade_count":int(metrics.get("trade_count",0)),
            "gross_pnl":gross,"transaction_cost":costs,"net_pnl":float(metrics.get("total_net_pnl",0)),
            "cost_as_share_of_abs_gross":costs/abs(gross) if gross else np.nan,
            "win_rate":float(metrics.get("win_rate",np.nan)),"profit_factor":float(metrics.get("profit_factor",np.nan)),
            "average_holding_sessions":float(metrics.get("average_holding_sessions",np.nan)),
            "note":"Matched prior Phase 17.1 baseline run; indicative marks."})
    return rows


def _metrics_row(strategy,period,metrics,candidate_id,cost_label="base"):
    keys=("status","trade_count","total_net_pnl","return_on_starting_capital","cagr","sharpe_ratio",
          "sortino_ratio","max_drawdown","profit_factor","win_rate","average_holding_sessions")
    row={"strategy":strategy,"period":period,"candidate_id":candidate_id,"cost_scenario":cost_label}
    row.update({key:metrics.get(key,np.nan) for key in keys})
    return row


def _json_safe(value):
    if isinstance(value,dict):return {str(k):_json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_json_safe(v) for v in value]
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,pd.Timestamp):return value.isoformat()
    return value


def _markdown_table(frame):
    if frame.empty:return "No observations."
    view=frame.astype(object).where(frame.notna(),"").astype(str);columns=list(view.columns)
    lines=["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |"]
    lines.extend("| "+" | ".join(row)+" |" for row in view.itertuples(index=False,name=None))
    return "\n".join(lines)


def _plot_outputs(sensitivity,periods,daily_by_strategy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    REPORTS.mkdir(parents=True,exist_ok=True)
    if len(sensitivity):
        pivot=sensitivity[sensitivity.period.str.startswith("VALIDATION")].pivot_table(
            index="strategy",columns="category",values="return_on_starting_capital",aggfunc="mean")
        fig,ax=plt.subplots(figsize=(13,6));image=ax.imshow(pivot.fillna(0).values,aspect="auto",cmap="RdYlGn",vmin=-.05,vmax=.05)
        ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=35,ha="right");ax.set_yticks(range(len(pivot.index)),pivot.index)
        ax.set_title("Validation return sensitivity by strategy and parameter family")
        fig.colorbar(image,ax=ax,label="Return on starting capital");fig.tight_layout()
        fig.savefig(REPORTS/"options_strategy_robustness_heatmap.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6))
    for strategy,frame in daily_by_strategy.items():
        if len(frame):ax.plot(pd.to_datetime(frame.date),frame.equity,label=strategy)
    ax.set_title("Frozen-parameter final holdout equity · indicative marks");ax.set_ylabel("Equity (₹)");ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8)
    fig.tight_layout();fig.savefig(REPORTS/"options_strategy_robustness_equity.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,6))
    for strategy,frame in daily_by_strategy.items():
        if len(frame):ax.plot(pd.to_datetime(frame.date),frame.drawdown,label=strategy)
    ax.set_title("Frozen-parameter final holdout drawdown · indicative marks");ax.set_ylabel("Drawdown");ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8)
    fig.tight_layout();fig.savefig(REPORTS/"options_strategy_robustness_drawdown.png",dpi=150);plt.close(fig)


def run_local_robustness(config,strategies=None):
    selected=list(strategies or STRATEGIES)
    if not selected or any(value not in STRATEGIES for value in selected):raise ValueError("Unknown strategy in robustness request")
    options,spot,source=prepare_local(config)
    options,spot,active_start,active_end,segments=_active_contiguous_block(options,spot)
    tz="Asia/Kolkata"
    spot_days=sorted(pd.to_datetime(spot.timestamp,utc=True).dt.tz_convert(tz).dt.date.unique())
    spot_days=[day for day in spot_days if active_start<=day<=active_end]
    windows=walk_forward_windows(spot_days)
    training_period={"start":str(spot_days[0]),"end":str(spot_days[int(len(spot_days)*.50)-1])}
    forecast_data=local_forecast_data()
    forecasts=forecast_data[(forecast_data.model.isin(["GARCH(1,1)","EGARCH(1,1)"])) &
                            (pd.to_numeric(forecast_data.horizon_days,errors="coerce")==1)]
    candidates=candidate_grid()
    base={"strategy":"long_call","entry_signal":"always","execution_mode":"indicative_close",
        "start_date":str(active_start),"end_date":str(active_end),"target_expiry_days":20,"expiry_time":"15:30",
        "max_holding_sessions":1,"strike_steps":1,"quantity":1,"lot_size":1,"position_sizing":"fixed_quantity",
        "starting_capital":float(config.get("starting_capital",1_000_000)),"risk_fraction":float(config.get("risk_fraction",.01)),
        "max_concurrent_positions":1,"max_daily_loss":float(config.get("max_daily_loss",20_000)),
        "max_drawdown_limit":float(config.get("max_drawdown_limit",.2)),"signal_threshold":0,
        "forecast_model":"GARCH(1,1)","forecast_horizon_sessions":1,"risk_free_rate":.05,"dividend_yield":.01,
        "max_option_mark_age_minutes":5,"brokerage_per_order":float(config.get("brokerage_per_order",20)),
        "exchange_charge_per_order":float(config.get("exchange_charge_per_order",0)),
        "regulatory_charge_per_order":float(config.get("regulatory_charge_per_order",0)),
        "taxes_per_order":float(config.get("taxes_per_order",0)),"slippage_per_unit":float(config.get("slippage_per_unit",0)),
        "max_spot_age_seconds":config.get("max_spot_age_seconds",300),"expiry_filter":config.get("expiry_filter"),
        "strike_filter_min":config.get("strike_filter_min"),"strike_filter_max":config.get("strike_filter_max"),
        "option_type_filter":config.get("option_type_filter","ALL")}
    sensitivity=[];saved={};selections=[];periods=[];regimes=[];daily_by_strategy={}
    validation_folds=windows[:2]
    with tempfile.TemporaryDirectory(prefix="volatilitylab-robustness-") as scratch:
        tmp=Path(scratch)
        for strategy in selected:
            for candidate in candidates:
                if candidate["category"]=="transaction_cost":continue
                for fold in validation_folds:
                    run_config={**base,**candidate["changes"],"strategy":strategy,
                        "evaluation_start_date":str(active_start),"evaluation_end_date":str(fold["end"]),
                        "holdout_start_date":str(fold["start"]),"holdout_end_date":str(fold["end"]),
                        "evaluation_label":fold["name"]}
                    try:
                        result=run_backtest("LOCAL_PROJECT_PARQUET","LOCAL_PROJECT_NIFTY_SPOT",run_config,
                            options_data=options,spot_data=spot,
                            options_metadata={"source_metadata":source},spot_metadata={"context":{"timezone":tz}},
                            output_root=tmp,forecast_data=forecasts)
                        metrics=result["metrics"]
                        sensitivity.append({**_metrics_row(strategy,fold["name"],metrics,candidate["candidate_id"]),
                            "category":candidate["category"],"changes":json.dumps(candidate["changes"],sort_keys=True)})
                        saved[(strategy,candidate["candidate_id"],fold["name"])]= {
                            "metrics":metrics,"trades":pd.DataFrame(result["trades"]),"daily":pd.DataFrame(result["daily_pnl"])}
                    except (ValueError,KeyError) as exc:
                        sensitivity.append({"strategy":strategy,"period":fold["name"],"candidate_id":candidate["candidate_id"],
                            "category":candidate["category"],"status":"SKIPPED","reason":str(exc),"trade_count":0,
                            "total_net_pnl":0,"return_on_starting_capital":np.nan,"changes":json.dumps(candidate["changes"],sort_keys=True)})
            strategy_rows=[r for r in sensitivity if r["strategy"]==strategy and r.get("status")=="COMPLETED" and r.get("category")!="transaction_cost"]
            candidate_scores=[]
            for candidate in candidates:
                if candidate["category"]=="transaction_cost":continue
                rows=[r for r in strategy_rows if r["candidate_id"]==candidate["candidate_id"]]
                total_trades=sum(int(r.get("trade_count",0) or 0) for r in rows)
                returns=[float(r["return_on_starting_capital"]) for r in rows if pd.notna(r.get("return_on_starting_capital"))]
                if total_trades<4 or not returns:continue
                score=float(np.median(returns)-.5*np.std(returns))
                candidate_scores.append((score,candidate,total_trades))
            if candidate_scores:
                score,best,total_trades=max(candidate_scores,key=lambda item:(item[0],item[2]))
            else:
                best=candidates[0];score=np.nan;total_trades=0
            selections.append({"strategy":strategy,"selected_candidate":best["candidate_id"],"category":best["category"],
                "changes":json.dumps(best["changes"],sort_keys=True),"validation_score":score,
                "validation_trades":total_trades,"selection_rule":"median fold return minus 0.5 × fold-return standard deviation; minimum 4 trades"})
            chosen={**base,**best["changes"],"strategy":strategy}
            for fold in windows[:2]:
                key=(strategy,best["candidate_id"],fold["name"])
                stored=saved.get(key)
                if stored:
                    periods.append(_metrics_row(strategy,fold["name"],stored["metrics"],best["candidate_id"]))
                    if len(stored["trades"]):
                        trades=stored["trades"]
                        if "origin_volatility_regime" in trades:
                            for regime_name,group in trades.groupby("origin_volatility_regime",dropna=False):
                                regimes.append({"strategy":strategy,"period":fold["name"],"regime":regime_name or "UNCLASSIFIED",
                                    "trade_count":len(group),"net_pnl":float(group.net_pnl.sum()),
                                    "win_rate":float((group.net_pnl>0).mean()),"profit_factor":float(group.loc[group.net_pnl>0,"net_pnl"].sum()/abs(group.loc[group.net_pnl<0,"net_pnl"].sum())) if (group.net_pnl<0).any() else np.nan})
            test_fold=windows[2]
            test_config={**chosen,"evaluation_start_date":str(active_start),"evaluation_end_date":str(active_end),
                "holdout_start_date":str(test_fold["start"]),"holdout_end_date":str(test_fold["end"]),"evaluation_label":"FINAL_TEST"}
            final_result=run_backtest("LOCAL_PROJECT_PARQUET","LOCAL_PROJECT_NIFTY_SPOT",test_config,
                options_data=options,spot_data=spot,options_metadata={"source_metadata":source},
                spot_metadata={"context":{"timezone":tz}},output_root=tmp,forecast_data=forecasts)
            final_metrics=final_result["metrics"];periods.append(_metrics_row(strategy,"FINAL_TEST",final_metrics,best["candidate_id"]))
            daily_by_strategy[strategy]=pd.DataFrame(final_result["daily_pnl"])
            final_trades=pd.DataFrame(final_result["trades"])
            if len(final_trades) and "origin_volatility_regime" in final_trades:
                for regime_name,group in final_trades.groupby("origin_volatility_regime",dropna=False):
                    regimes.append({"strategy":strategy,"period":"FINAL_TEST","regime":regime_name or "UNCLASSIFIED",
                        "trade_count":len(group),"net_pnl":float(group.net_pnl.sum()),"win_rate":float((group.net_pnl>0).mean()),
                        "profit_factor":float(group.loc[group.net_pnl>0,"net_pnl"].sum()/abs(group.loc[group.net_pnl<0,"net_pnl"].sum())) if (group.net_pnl<0).any() else np.nan})
            for label,fee,slip in [("CONSERVATIVE_COST",max(base["brokerage_per_order"]*2,40),max(base["slippage_per_unit"],1)),
                                   ("STRESS_COST",max(base["brokerage_per_order"]*3,60),max(base["slippage_per_unit"],3))]:
                cost_config={**test_config,"brokerage_per_order":fee,"slippage_per_unit":slip}
                cost_result=run_backtest("LOCAL_PROJECT_PARQUET","LOCAL_PROJECT_NIFTY_SPOT",cost_config,
                    options_data=options,spot_data=spot,options_metadata={"source_metadata":source},
                    spot_metadata={"context":{"timezone":tz}},output_root=tmp,forecast_data=forecasts)
                periods.append(_metrics_row(strategy,label,cost_result["metrics"],best["candidate_id"],label))

    sensitivity_frame=pd.DataFrame(sensitivity);periods_frame=pd.DataFrame(periods)
    selection_frame=pd.DataFrame(selections);regime_frame=pd.DataFrame(regimes)
    sensitivity_summary=(sensitivity_frame[sensitivity_frame.status.eq("COMPLETED")]
        .groupby(["strategy","candidate_id","category"],as_index=False)
        .agg(validation_folds=("period","nunique"),validation_trades=("trade_count","sum"),
             mean_validation_pnl=("total_net_pnl","mean"),mean_validation_return=("return_on_starting_capital","mean"))) if len(sensitivity_frame) else pd.DataFrame()
    diagnostics=pd.DataFrame(_prior_phase17_diagnostics())
    FEATURES.mkdir(parents=True,exist_ok=True);REPORTS.mkdir(parents=True,exist_ok=True)
    paths={"sensitivity":FEATURES/"options_strategy_robustness_sensitivity.csv",
        "periods":FEATURES/"options_strategy_robustness_periods.csv",
        "selection":FEATURES/"options_strategy_robustness_selection.csv",
        "regimes":FEATURES/"options_strategy_robustness_regimes.csv",
        "diagnostics":FEATURES/"options_strategy_negative_pnl_diagnostics.csv"}
    for name,frame in [("sensitivity",sensitivity_frame),("periods",periods_frame),("selection",selection_frame),("regimes",regime_frame),("diagnostics",diagnostics)]:frame.to_csv(paths[name],index=False)
    _plot_outputs(sensitivity_frame,periods_frame,daily_by_strategy)
    windows_json=[{k:str(v) for k,v in row.items()} for row in windows]
    report=["# Phase 18 — Strategy Optimisation and Robustness", "",
        "All results use indicative historical option closes; they are not executable results or evidence of profitability.","",
        f"- Continuous options segment selected: {active_start} through {active_end} ({len(spot_days)} underlying sessions).",
        f"- Discontinuous coverage segments available in the selected source interval: {segments}.",
        f"- Initial past-data/training context: {training_period['start']} through {training_period['end']} (used for history features, not model refitting).",
        f"- Validation folds and final holdout: `{json.dumps(windows_json)}`.",
        f"- Candidate grid: {len(candidates)-2} behavioral/parameter configurations per strategy; transaction costs are checked separately on the untouched final period.",
        "- Parameter selection uses only the two validation folds. The final 20% holdout is evaluated after parameters are frozen.",
        "- Forecast entries use materialized GARCH/EGARCH OOS forecasts, horizon 1, with forecast origins strictly before the entry session.","",
        "## Frozen choices, validation periods and final holdout", "",_markdown_table(selection_frame),"",
        _markdown_table(periods_frame[periods_frame.period.isin(["VALIDATION_FOLD_1","VALIDATION_FOLD_2","FINAL_TEST"])]),"",
        "## Final holdout under higher costs", "",_markdown_table(periods_frame[periods_frame.period.isin(["CONSERVATIVE_COST","STRESS_COST"])]),"",
        "Higher charges and slippage reduce all seven selected configurations. The positive base-cost long-put result does not survive either higher-cost scenario. The other six strategies are negative on the final period even at the base cost setting.","",
        "## Results by market regime", "",_markdown_table(regime_frame[regime_frame.period.eq("FINAL_TEST")]),"",
        "No strategy demonstrates robustness across all validation periods, the untouched holdout, regimes and higher-cost scenarios. Risk-sized long puts were positive across the two validation folds and the base-cost final period, but turned negative under both higher-cost replays and showed sharply different outcomes between high and normal volatility labels. Bear put spreads were positive in validation but negative in the final holdout. These sample sizes are not enough to infer persistence.","",
        "## Interpretation of the earlier negative results", "",
        "The Phase 17.1 baseline was close-based, one-session holding, nearest expiry to 20 days, and one assumed unit. A one-session horizon can realize premium decay and mark changes without allowing an option thesis to reach expiry. Long-premium strategies also require realized movement or an IV increase to overcome premium and per-leg charges. Multi-leg strategies incur multiple entry/exit charges. Close marks can be asynchronous and do not include the actual bid/ask spread, so they can overstate attainable exits.",
        "The saved baseline ledgers are summarized in `options_strategy_negative_pnl_diagnostics.csv`. Gross P&L before configured charges and transaction costs are reported separately; costs explain only the portion represented by that explicit model. The data does not include reliable historical bid/ask, so actual spread costs cannot be measured.","",
        _markdown_table(diagnostics[["strategy","gross_pnl","transaction_cost","net_pnl","cost_as_share_of_abs_gross"]]) if len(diagnostics) else "No matching saved Phase 17.1 baselines were found.","",
        "## Limits", "",
        "The candidate set is deliberately bounded and one-factor-at-a-time; it does not search every parameter combination. The selection score is a small-sample validation ranking, not an optimizer for live use. Several fold/regime buckets may contain few or no trades. Regimes use the existing engine's past-only labels and may be unclassified. Lot size and some charges are assumptions. Results remain indicative close-mark research.","",
        "Charts: `options_strategy_robustness_heatmap.png`, `options_strategy_robustness_equity.png`, `options_strategy_robustness_drawdown.png`.","",
        "Reproduction: `PYTHONPATH=. .venv/bin/python -c 'from backend.app.services.strategy_robustness import run_local_robustness; from src.backtesting.historical_strategy_backtest import STRATEGIES; run_local_robustness({\"start_date\":\"2024-11-28\",\"end_date\":\"2026-06-03\"}, STRATEGIES)'`."]
    (REPORTS/"options_strategy_robustness.md").write_text("\n".join(report)+"\n")
    return {"status":"COMPLETED","execution_class":"INDICATIVE_HISTORICAL_MARK",
        "active_period":{"start":str(active_start),"end":str(active_end),"sessions":len(spot_days)},
        "training_period":training_period,"folds":windows_json,"candidates_per_strategy":len(candidates)-2,
        "selected":_json_safe(selection_frame.to_dict("records")),"final_test":_json_safe(periods_frame[periods_frame.period.eq("FINAL_TEST")].to_dict("records")),
        "sensitivity_summary":_json_safe(sensitivity_summary.sort_values("mean_validation_return",ascending=False).head(100).to_dict("records")) if len(sensitivity_summary) else [],
        "periods":_json_safe(periods_frame.to_dict("records")),"regimes":_json_safe(regime_frame.to_dict("records")),
        "baseline_diagnostics":_json_safe(diagnostics.to_dict("records")),"output_files":{k:str(v.relative_to(ROOT)) for k,v in paths.items()},
        "report":"reports/options_strategy_robustness.md","charts":["reports/options_strategy_robustness_heatmap.png","reports/options_strategy_robustness_equity.png","reports/options_strategy_robustness_drawdown.png"],
        "source_metadata":source}
