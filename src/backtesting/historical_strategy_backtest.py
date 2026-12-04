"""Workspace-isolated historical option strategy simulation.

Close-only runs are indicative mark research. Executable mode is gated on
validated bid/ask and size fields plus an explicit lot-size assumption.
"""
from __future__ import annotations

from datetime import datetime, timezone
from bisect import bisect_left
from pathlib import Path
from uuid import UUID, uuid4
import json
import math

import numpy as np
import pandas as pd

from src.backtesting.options_execution import ExecutionCosts, simulate_multileg_fill
from src.strategies.options_payoffs import OptionLeg, payoff_at_expiry, payoff_profile, aggregate_greeks
from src.pricing.implied_volatility import calculate_iv
from backend.app.services.workspaces import _dir, _metadata, _write_metadata
from backend.app.services.historical_research import load_dataset

STRATEGIES = ("long_call", "long_put", "bull_call_spread", "bear_put_spread",
              "long_straddle", "long_strangle", "iron_condor")
SIGNALS = ("always", "momentum_up", "momentum_down", "iv_rich_vs_realized", "iv_cheap_vs_realized",
           "forecast_vol_above_iv", "forecast_vol_below_iv", "high_volatility_regime",
           "low_volatility_regime", "put_skew_rich", "call_skew_rich")
EXECUTION_MODES = ("indicative_close", "executable_quotes")


def _json_safe(value):
    """Replace non-finite metric values with JSON null for strict API clients."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def strategy_catalog():
    return {"strategies": [
        {"id": name, "category": "directional" if name in STRATEGIES[:4] else "volatility",
         "legs": {"long_call": 1, "long_put": 1, "bull_call_spread": 2, "bear_put_spread": 2,
                  "long_straddle": 2, "long_strangle": 2, "iron_condor": 4}[name],
         "risk": "defined debit" if name in {"long_call", "long_put", "bull_call_spread", "bear_put_spread", "long_straddle", "long_strangle"} else "defined risk"}
        for name in STRATEGIES], "entry_signals": list(SIGNALS), "execution_modes": list(EXECUTION_MODES),
        "note": "Indicative close marks are not executable fills. Strategy selection is configurable research, not an order."}


def _normalize_types(frame):
    x=frame.copy()
    x["option_type"]=x.option_type.astype(str).str.upper().map({"CALL":"CALL","CE":"CALL","PUT":"PUT","PE":"PUT"})
    x["timestamp"]=pd.to_datetime(x.timestamp,utc=True,errors="coerce")
    x["expiry"]=pd.to_datetime(x.expiry,utc=True,errors="coerce").dt.normalize()
    x["strike"]=pd.to_numeric(x.strike,errors="coerce")
    if "market_price" in x:x["mark"]=pd.to_numeric(x.market_price,errors="coerce")
    elif "close" in x:x["mark"]=pd.to_numeric(x.close,errors="coerce")
    elif {"bid_price","ask_price"}.issubset(x):
        bid=pd.to_numeric(x.bid_price,errors="coerce");ask=pd.to_numeric(x.ask_price,errors="coerce")
        x["mark"]=np.where((bid>0)&(ask>=bid),(bid+ask)/2,np.nan)
    else:raise ValueError("Validated options upload has no mapped market price, close, or valid quote pair")
    if "close" in x:x["mark"]=x.mark.fillna(pd.to_numeric(x.close,errors="coerce"))
    if {"bid_price","ask_price"}.issubset(x):
        bid=pd.to_numeric(x.bid_price,errors="coerce");ask=pd.to_numeric(x.ask_price,errors="coerce")
        mid=pd.Series(np.where((bid>0)&(ask>=bid),(bid+ask)/2,np.nan),index=x.index)
        x["mark"]=x.mark.fillna(mid)
    return x.dropna(subset=["timestamp","expiry","strike","option_type","mark"])


def _legs(strategy, chain, spot, cfg):
    """Select strikes and build signed legs only from contracts in the chain."""
    calls=chain[chain.option_type.eq("CALL")]; puts=chain[chain.option_type.eq("PUT")]
    both=sorted(set(calls.strike).intersection(puts.strike))
    if not both: raise ValueError("No paired call/put strikes at entry timestamp")
    atm=min(both,key=lambda k:(abs(float(k)-spot),float(k)))
    below=[k for k in both if k<atm]; above=[k for k in both if k>atm]
    n=max(1,int(cfg.get("strike_steps",1)))
    def px(side,k):
        rows=chain[(chain.option_type==side)&(chain.strike==k)]
        return rows.iloc[-1]
    def leg(side,k,q):
        row=px(side,k)
        premium=float(row.mark)
        if cfg.get("execution_mode")=="executable_quotes":
            quote_col="ask_price" if q>0 else "bid_price"
            premium=float(row[quote_col])
            if not np.isfinite(premium) or premium<=0:raise ValueError("A selected strategy leg has no valid side-appropriate executable quote")
        return {"option_type":"call" if side=="CALL" else "put","strike":float(k),"quantity":q,
                "premium":premium,"contract_id":str(row.contract_id),"expiry":row.expiry,
                "entry_row":row}
    if strategy=="long_call": selected=[leg("CALL",atm,1)]
    elif strategy=="long_put": selected=[leg("PUT",atm,1)]
    elif strategy=="long_straddle": selected=[leg("CALL",atm,1),leg("PUT",atm,1)]
    elif strategy=="bull_call_spread":
        if not above: raise ValueError("No higher strike for bull call spread")
        selected=[leg("CALL",atm,1),leg("CALL",above[min(n-1,len(above)-1)],-1)]
    elif strategy=="bear_put_spread":
        if not below: raise ValueError("No lower strike for bear put spread")
        selected=[leg("PUT",atm,1),leg("PUT",below[max(0,len(below)-n)],-1)]
    elif strategy=="long_strangle":
        if not below or not above: raise ValueError("No OTM put and call strikes for strangle")
        selected=[leg("PUT",below[max(0,len(below)-n)],1),leg("CALL",above[min(n-1,len(above)-1)],1)]
    elif strategy=="iron_condor":
        if len(below)<2 or len(above)<2: raise ValueError("Iron condor requires two paired wing strikes on both sides")
        wing=min(n,len(below)-1,len(above)-1)
        selected=[leg("PUT",below[-wing-1],1),leg("PUT",below[-wing],-1),
                  leg("CALL",above[wing-1],-1),leg("CALL",above[wing],1)]
    else: raise ValueError(f"Unsupported strategy {strategy}")
    return selected


def _entry_allowed(signal, spot_history, iv, rv, threshold, forecast=np.nan, regime=None, skew=np.nan):
    if signal=="always":return True
    if signal=="momentum_up":return len(spot_history)>1 and spot_history.iloc[-1]/spot_history.iloc[-2]-1>threshold
    if signal=="momentum_down":return len(spot_history)>1 and spot_history.iloc[-1]/spot_history.iloc[-2]-1< -threshold
    if signal=="iv_rich_vs_realized":return np.isfinite(iv) and np.isfinite(rv) and iv-rv>=threshold
    if signal=="iv_cheap_vs_realized":return np.isfinite(iv) and np.isfinite(rv) and rv-iv>=threshold
    if signal=="forecast_vol_above_iv":return np.isfinite(iv) and np.isfinite(forecast) and forecast-iv>=threshold
    if signal=="forecast_vol_below_iv":return np.isfinite(iv) and np.isfinite(forecast) and iv-forecast>=threshold
    if signal=="high_volatility_regime":return regime=="HIGH_VOLATILITY"
    if signal=="low_volatility_regime":return regime=="LOW_VOLATILITY"
    if signal=="put_skew_rich":return np.isfinite(skew) and skew>=threshold
    if signal=="call_skew_rich":return np.isfinite(skew) and -skew>=threshold
    return False


def _prior_forecast_value(forecast_map, entry_day, forecast_dates=None):
    """Use the latest saved OOS forecast whose origin session precedes entry."""
    forecast_dates=sorted(forecast_map) if forecast_dates is None else forecast_dates
    index=bisect_left(forecast_dates,entry_day)-1
    return float(forecast_map[forecast_dates[index]]) if index>=0 else np.nan


def _expiry_timestamp(expiry, timezone_name, expiry_time):
    """Interpret date-only expiries at the explicitly configured local close."""
    value=pd.Timestamp(f"{pd.Timestamp(expiry).date()} {expiry_time}")
    return value.tz_localize(timezone_name,ambiguous="NaT",nonexistent="NaT").tz_convert("UTC")


def run_backtest(options_dataset_id, underlying_dataset_id, config, *, options_data=None, spot_data=None,
                 options_metadata=None, spot_metadata=None, output_root=None, forecast_data=None):
    strategy=config["strategy"]; signal=config.get("entry_signal","always")
    mode=config.get("execution_mode","indicative_close")
    if strategy not in STRATEGIES or signal not in SIGNALS or mode not in EXECUTION_MODES:
        raise ValueError("Unsupported strategy, entry signal, or execution mode")
    if options_data is None or spot_data is None:
        options,om=load_dataset(options_dataset_id,"historical_options")
        spot,sm=load_dataset(underlying_dataset_id,"underlying_history")
    else:
        options=options_data.copy();spot=spot_data.copy()
        om=dict(options_metadata or {});sm=dict(spot_metadata or {})
    symbols=set(options.underlying.dropna().astype(str).str.upper()) & set(spot.underlying.dropna().astype(str).str.upper())
    symbol=str(config.get("underlying") or (next(iter(symbols)) if len(symbols)==1 else "")).upper()
    if not symbol or symbol not in symbols:raise ValueError("Select one underlying symbol present in both validated datasets")
    options=_normalize_types(options[options.underlying.astype(str).str.upper().eq(symbol)])
    forecast_map={}
    research_run_id=config.get("research_run_id")
    if signal in {"forecast_vol_above_iv","forecast_vol_below_iv"}:
        model=str(config.get("forecast_model","GARCH(1,1)"));horizon=int(config.get("forecast_horizon_sessions",5))
        if forecast_data is not None:
            forecast_frame=forecast_data.copy()
            if "model" in forecast_frame:forecast_frame=forecast_frame[forecast_frame.model.astype(str).eq(model)]
            if "horizon_days" in forecast_frame:forecast_frame=forecast_frame[pd.to_numeric(forecast_frame.horizon_days,errors="coerce").eq(horizon)]
        else:
            if not research_run_id:raise ValueError("Select a completed same-workspace OOS research run for forecast-based entry signals")
            try:rid=str(UUID(str(research_run_id)))
            except ValueError as exc:raise ValueError("research_run_id must identify a saved historical research run") from exc
            rf=_dir(options_dataset_id)/"research_runs"/rid
            if not rf.is_dir():raise ValueError("Selected forecast run is not present in this options workspace")
            rmeta=_metadata(rf)
            if rmeta.get("status")!="COMPLETED" or rmeta.get("underlying_dataset_id")!=underlying_dataset_id:
                raise ValueError("Forecast run must be completed and use the selected underlying dataset")
            fpath=rf/"forecasts.csv"
            if not fpath.exists():raise ValueError("Selected research run has no OOS forecasts")
            forecast_frame=pd.read_csv(fpath)
            forecast_frame=forecast_frame[(forecast_frame.model==model)&(forecast_frame.horizon_days==horizon)].copy()
        if forecast_frame.empty:raise ValueError("Selected run has no OOS forecast rows for the requested model and horizon")
        origin_column="forecast_date" if "forecast_date" in forecast_frame else "origin_day"
        forecast_frame["origin_day"]=pd.to_datetime(forecast_frame[origin_column],errors="coerce").dt.date
        forecast_map={r.origin_day:(float(r.forecast_volatility)/100 if float(r.forecast_volatility)>3 else float(r.forecast_volatility))
                      for r in forecast_frame.itertuples() if pd.notna(r.origin_day) and np.isfinite(float(r.forecast_volatility))}
    forecast_dates=sorted(forecast_map)
    spot=spot[spot.underlying.astype(str).str.upper().eq(symbol)].copy()
    spot["timestamp"]=pd.to_datetime(spot.timestamp,utc=True,errors="coerce")
    spot["close"]=pd.to_numeric(spot.close,errors="coerce")
    spot=spot.dropna(subset=["timestamp","close"]).sort_values("timestamp")
    timezone_name=(sm.get("context") or {}).get("timezone","Asia/Kolkata")
    options["session"]=options.timestamp.dt.tz_convert(timezone_name).dt.date
    spot["session"]=spot.timestamp.dt.tz_convert(timezone_name).dt.date
    chain_keys=["session","expiry","strike","option_type"]
    options=options.sort_values("timestamp").drop_duplicates(chain_keys,keep="last")
    options["contract_id"]=options.underlying.astype(str)+"|"+options.expiry.dt.strftime("%Y-%m-%d")+"|"+options.strike.astype(str)+"|"+options.option_type
    option_sessions={day:rows for day,rows in options.groupby("session",sort=False)}
    daily_spot=spot.sort_values("timestamp").groupby("session",as_index=False).tail(1).sort_values("timestamp").reset_index(drop=True)
    dates=list(daily_spot.session)
    # Normalize timestamp resolution before comparing epoch values. Mixed
    # datetime64[us]/[ns] resolutions otherwise make as-of lookups select future rows.
    spot_times=spot.timestamp.astype("datetime64[ns, UTC]").array.asi8;spot_values=spot.close.to_numpy()
    def spot_asof(timestamp):
        t=pd.Timestamp(timestamp);t=t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        j=int(np.searchsorted(spot_times,t.value,side="right")-1)
        if j<0:raise ValueError("No prior underlying observation exists at the option timestamp")
        return float(spot_values[j])
    start_value=config.get("evaluation_start_date",config.get("start_date"))
    end_value=config.get("evaluation_end_date",config.get("end_date"))
    eval_start=pd.Timestamp(start_value).date() if start_value else dates[0]
    eval_end=pd.Timestamp(end_value).date() if end_value else dates[-1]
    if eval_start>eval_end:raise ValueError("start_date must not be after end_date")
    evaluation_dates=[d for d in dates if eval_start<=d<=eval_end]
    if len(evaluation_dates)<5:raise ValueError("At least five underlying sessions are required in the selected evaluation date range")
    train_end_position=int(len(evaluation_dates)*.60);test_start_position=int(len(evaluation_dates)*.80)
    if test_start_position>=len(evaluation_dates)-1:raise ValueError("Insufficient trading sessions for a chronological 60/20/20 split and a test trade window")
    partition_label=str(config.get("evaluation_label","OUT_OF_SAMPLE_TEST"))
    holdout_start=pd.Timestamp(config.get("holdout_start_date",evaluation_dates[test_start_position])).date()
    holdout_end=pd.Timestamp(config.get("holdout_end_date",evaluation_dates[-1])).date()
    scored_dates=[d for d in evaluation_dates if holdout_start<=d<=holdout_end]
    if not scored_dates or holdout_start>holdout_end:raise ValueError("The requested validation/test window has no underlying sessions inside the evaluation range")
    test_start_index=dates.index(scored_dates[0]);test_end_index=dates.index(scored_dates[-1])+1
    holding=int(config.get("max_holding_sessions",1))
    if not 1<=holding<=252: raise ValueError("max_holding_sessions must be 1..252")
    target_expiry_days=int(config.get("target_expiry_days",20)); capital=float(config.get("starting_capital",1_000_000))
    qty=int(config.get("quantity",1)); lot=int(config.get("lot_size",1)); budget=float(config.get("risk_fraction",.01))
    sizing=str(config.get("position_sizing","fixed_quantity"))
    if sizing not in {"fixed_quantity","risk_per_trade","fixed_capital"}:raise ValueError("position_sizing must be fixed_quantity, risk_per_trade, or fixed_capital")
    if min(capital,qty,lot)<=0 or not 0<budget<=1:raise ValueError("capital, quantity, lot size and risk fraction are invalid")
    threshold=float(config.get("signal_threshold",0.0)); fee=float(config.get("brokerage_per_order",20))
    exchange=float(config.get("exchange_charge_per_order",0)); regulatory=float(config.get("regulatory_charge_per_order",0))
    taxes=float(config.get("taxes_per_order",0)); slippage=float(config.get("slippage_per_unit",0.0))
    if min(fee,exchange,regulatory,taxes,slippage)<0:raise ValueError("Costs must be specified as nonnegative amounts")
    has_quotes={"bid_price","ask_price"}.issubset(options.columns) and options.bid_price.notna().any() and options.ask_price.notna().any()
    has_sizes={"bid_quantity","ask_quantity"}.issubset(options.columns) and options.bid_quantity.notna().any() and options.ask_quantity.notna().any()
    if mode=="executable_quotes" and not (has_quotes and has_sizes):
        raise ValueError("Executable mode requires genuine validated bid/ask and quote-size fields; no close-to-quote substitution is allowed")
    max_concurrent=int(config.get("max_concurrent_positions",1)); max_daily_loss=float(config.get("max_daily_loss",capital*.02)); max_dd=float(config.get("max_drawdown_limit",.2))
    if max_concurrent<1 or max_daily_loss<=0 or not 0<max_dd<1:raise ValueError("Risk limits are invalid")
    if max_concurrent!=1:raise ValueError("This first backtest version serializes positions; maximum concurrent positions must be 1")
    test_dates=dates[test_start_index:test_end_index]
    trade_rows=[];daily_rows=[];daily_pnl_map={d:0.0 for d in test_dates};daily_cost_map={d:0.0 for d in test_dates};daily_exposure_map={d:0.0 for d in test_dates}
    cursor=test_start_index;equity=capital;peak=capital;blocked_reason=None
    while cursor<test_end_index-1:
        entry_day=dates[cursor]
        if equity<=0 or equity<=peak*(1-max_dd):blocked_reason="MAX_DRAWDOWN";break
        mark=option_sessions.get(entry_day,pd.DataFrame())
        if mark.empty:cursor+=1;continue
        decision_time=mark.timestamp.max()
        quote_age=pd.Timedelta(minutes=float(config.get("max_option_mark_age_minutes",5)))
        mark=mark[mark.timestamp.ge(decision_time-quote_age)&mark.timestamp.le(decision_time)]
        # Signal history is cut at the actual option decision timestamp; a
        # later underlying close from the same session must not enter momentum.
        history=daily_spot.loc[daily_spot.timestamp.le(decision_time),"close"]
        spot_px=spot_asof(decision_time)
        exps=sorted(e for e in mark.expiry.unique() if pd.Timestamp(e).date()>entry_day)
        if not exps:cursor+=1;continue
        expiry=min(exps,key=lambda e:(abs((pd.Timestamp(e).date()-entry_day).days-target_expiry_days),e))
        expiry_ts=_expiry_timestamp(expiry,timezone_name,str(config.get("expiry_time","15:30")))
        chain=mark[mark.expiry.eq(expiry)].copy()
        try: selected=_legs(strategy,chain,spot_px,config)
        except ValueError:cursor+=1;continue
        # IV/realized-vol rule inputs are both annualized decimal volatility known at origin.
        # Entry signals use completed sessions strictly before the option decision.
        history=daily_spot.loc[daily_spot.session.map(lambda d:d<entry_day),"close"]
        rv=float(history.pct_change().dropna().tail(20).std(ddof=1)*np.sqrt(252)) if len(history)>2 else np.nan
        iv=np.nan
        atm_leg=next((l for l in selected if l["quantity"]>0),None)
        if atm_leg:
            years=max((expiry_ts-pd.Timestamp(atm_leg["entry_row"].timestamp)).total_seconds()/86400/365,1/36500)
            try:
                iv=calculate_iv(atm_leg["premium"],spot_px,atm_leg["strike"],years,
                    float(config.get("risk_free_rate",.05)),float(config.get("dividend_yield",.01)),atm_leg["option_type"])
            except (ValueError,RuntimeError):iv=np.nan
        rv_series=(history.pct_change().rolling(20).std(ddof=1)*np.sqrt(252)).dropna()
        regime=None
        if len(rv_series)>=30 and np.isfinite(rv):
            past_distribution=rv_series.iloc[:-1].tail(252)
            if len(past_distribution)>=25:
                if rv>=past_distribution.quantile(.9):regime="HIGH_VOLATILITY"
                elif rv<=past_distribution.quantile(.25):regime="LOW_VOLATILITY"
                else:regime="NORMAL_VOLATILITY"
        skew=np.nan
        paired=chain[chain.strike.isin(set(chain[chain.option_type.eq("CALL")].strike)&set(chain[chain.option_type.eq("PUT")].strike))]
        if not paired.empty:
            strike=min(paired.strike.unique(),key=lambda k:abs(float(k)-spot_px))
            t=max((expiry_ts-decision_time).total_seconds()/86400/365,1/36500)
            iv_side={}
            for side,label in [("CALL","call"),("PUT","put")]:
                row=paired[(paired.strike==strike)&(paired.option_type==side)]
                if row.empty:continue
                try:iv_side[label]=calculate_iv(float(row.iloc[-1].mark),spot_px,float(strike),t,float(config.get("risk_free_rate",.05)),float(config.get("dividend_yield",.01)),label)
                except (ValueError,RuntimeError):pass
            if set(iv_side)=={"call","put"}:skew=iv_side["put"]-iv_side["call"]
        # Forecasts are date-level (after close); use only a prior-session forecast
        # because today's options snapshot can precede the underlying close.
        forecast_value=_prior_forecast_value(forecast_map,entry_day,forecast_dates) if forecast_map else np.nan
        if not _entry_allowed(signal,history,iv,rv,threshold,forecast_value,regime,skew):cursor+=1;continue
        strategy_legs=tuple(OptionLeg(l["option_type"],l["strike"],l["quantity"],l["premium"]) for l in selected)
        profile=payoff_profile(strategy,strategy_legs)
        max_loss_per_lot=float(profile["max_loss"])
        if sizing=="fixed_quantity":trade_qty=qty
        elif sizing=="risk_per_trade":trade_qty=int(np.floor(capital*budget/max(max_loss_per_lot*lot,1e-12)))
        else:
            debit=max(0.,sum(l.quantity*l.premium for l in strategy_legs))*lot
            trade_qty=int(np.floor(capital*budget/max(debit if debit>0 else max_loss_per_lot*lot,1e-12)))
        if trade_qty<1 or max_loss_per_lot*lot*trade_qty>capital*budget:cursor+=1;continue
        years=max((expiry_ts-decision_time).total_seconds()/86400/365,1/36500)
        greeks={"delta":np.nan,"gamma":np.nan,"theta_per_day":np.nan,"vega_per_1pct":np.nan,"rho_per_1pct":np.nan}
        if np.isfinite(iv):
            try:greeks=aggregate_greeks(strategy_legs,spot_px,years,float(config.get("risk_free_rate",.05)),iv,
                float(config.get("dividend_yield",.01)),lot_size=lot,contracts=trade_qty)
            except (ValueError,TypeError):pass
        max_exposure_fraction=config.get("max_exposure_fraction")
        if max_exposure_fraction is not None:
            if not np.isfinite(greeks["delta"]) or abs(greeks["delta"]*spot_px)>capital*float(max_exposure_fraction):cursor+=1;continue
        greek_limits={"delta":"max_abs_delta","gamma":"max_abs_gamma","vega_per_1pct":"max_abs_vega"}
        if any(config.get(limit) is not None for limit in greek_limits.values()):
            if any(not np.isfinite(greeks[key]) for key in greek_limits):cursor+=1;continue
            if any(config.get(limit) is not None and abs(greeks[key])>float(config[limit]) for key,limit in greek_limits.items()):cursor+=1;continue
        expiry_idx=dates.index(expiry.date()) if expiry.date() in dates else len(dates)-1
        last_idx=min(cursor+holding,expiry_idx,test_end_index-1)
        if last_idx<=cursor:cursor+=1;continue
        # Evaluate exits using each completed session mark in sequence. Thresholds
        # are fixed at entry; no later observation is used to revise a threshold.
        profit_target=config.get("profit_target_pnl"); stop_loss=config.get("stop_loss_pnl")
        order_count=2*len(selected); per_order_cost=fee+exchange+regulatory+taxes
        entry_cost=len(selected)*per_order_cost+trade_qty*lot*len(selected)*slippage
        exit_cost=entry_cost
        mark_path=[];mark_path_valid=True;previous_mark_pnl=0.0;risk_exit_reason=None;mtm_peak=peak
        exit_idx=last_idx
        for candidate_idx in range(cursor+1,last_idx+1):
            candidate=option_sessions.get(dates[candidate_idx],pd.DataFrame())
            candidate=candidate[candidate.expiry.eq(expiry)] if not candidate.empty else candidate
            if not candidate.empty:
                candidate_decision=candidate.timestamp.max()
                candidate=candidate[candidate.timestamp.ge(candidate_decision-quote_age)&candidate.timestamp.le(candidate_decision)]
            mark_pnl=0.; complete=True;gross_mark_value=0.0
            for l in selected:
                m=candidate[candidate.contract_id.eq(l["contract_id"])]
                if m.empty:complete=False;break
                observed=m.iloc[-1]
                exit_mark=float(observed.mark)
                if mode=="executable_quotes":
                    exit_mark=float(observed.bid_price if l["quantity"]>0 else observed.ask_price)
                mark_pnl+=l["quantity"]*trade_qty*lot*(exit_mark-l["premium"])
                gross_mark_value+=abs(l["quantity"]*trade_qty*lot)*exit_mark
            if not complete or not np.isfinite(mark_pnl):mark_path_valid=False;break
            day_move=mark_pnl-previous_mark_pnl
            mark_path.append((dates[candidate_idx],mark_pnl,gross_mark_value))
            previous_mark_pnl=mark_pnl
            if day_move<=-max_daily_loss:risk_exit_reason="MAX_DAILY_LOSS"
            else:
                mtm_equity=equity+mark_pnl-entry_cost;mtm_peak=max(mtm_peak,mtm_equity)
                if mtm_equity<=mtm_peak*(1-max_dd):risk_exit_reason="MAX_DRAWDOWN"
            if ((profit_target is not None and mark_pnl>=float(profit_target)) or
                (stop_loss is not None and mark_pnl<=-abs(float(stop_loss))) or risk_exit_reason):
                exit_idx=candidate_idx;break
        if not mark_path_valid or not mark_path or mark_path[-1][0]!=dates[exit_idx]:cursor+=1;continue
        exit_day=dates[exit_idx]; exit_chain=option_sessions.get(exit_day,pd.DataFrame())
        exit_chain=exit_chain[exit_chain.expiry.eq(expiry)] if not exit_chain.empty else exit_chain
        if exit_chain.empty:cursor+=1;continue
        exit_decision=exit_chain.timestamp.max()
        exit_chain=exit_chain[exit_chain.timestamp.ge(exit_decision-quote_age)&exit_chain.timestamp.le(exit_decision)]
        exit_spot=spot_asof(exit_decision); legs=list(strategy_legs); valid=True;gross=0.;turnover=0.
        for leg in selected:
            erow=leg["entry_row"]; xid=leg["contract_id"]
            xrow=exit_chain[exit_chain.contract_id.eq(xid)]
            if xrow.empty or pd.isna(xrow.iloc[-1].mark):valid=False;break
            xrow=xrow.iloc[-1];signed=leg["quantity"]*trade_qty*lot
            if mode=="indicative_close":
                pnl=signed*(float(xrow.mark)-leg["premium"]);gross+=pnl;turnover+=(float(xrow.mark)+leg["premium"])*abs(signed)
            else:
                # Match fills to the precise canonical contract and preserve the native quote helper's as-of and size rules.
                qrows=pd.concat([pd.DataFrame([erow]),pd.DataFrame([xrow])],ignore_index=True)
                qrows["timestamp"]=pd.to_datetime(qrows.timestamp,utc=True)
                qrows["bid_size"]=pd.to_numeric(qrows.bid_quantity,errors="coerce");qrows["ask_size"]=pd.to_numeric(qrows.ask_quantity,errors="coerce")
                units=abs(signed);side="buy" if signed>0 else "sell"
                efill=simulate_multileg_fill(pd.DataFrame([{"contract_id":xid,"side":side,"requested_contracts":trade_qty,"lot_size":lot}]),qrows.assign(contract_id=xid),erow.timestamp,
                     costs=ExecutionCosts(slippage_per_unit=slippage,capital=capital),max_quote_age=pd.Timedelta(days=1))
                eprice=float(efill.iloc[0].fill_price)
                exit_side="sell" if signed>0 else "buy"
                xfill=simulate_multileg_fill(pd.DataFrame([{"contract_id":xid,"side":exit_side,"requested_contracts":trade_qty,"lot_size":lot}]),qrows.assign(contract_id=xid),xrow.timestamp,
                     costs=ExecutionCosts(slippage_per_unit=slippage,capital=capital),max_quote_age=pd.Timedelta(days=1))
                if int(efill.iloc[0].filled_contracts)<trade_qty or int(xfill.iloc[0].filled_contracts)<trade_qty:valid=False;break
                xprice=float(xfill.iloc[0].fill_price)
                gross+=signed*(xprice-eprice);turnover+=(xprice+eprice)*abs(signed)
        if not valid:cursor+=1;continue
        costs=entry_cost+exit_cost
        net=float(gross-costs)
        if strategy in {"bull_call_spread","bear_put_spread"}:
            max_loss=max_loss_per_lot*trade_qty*lot
        else:
            max_loss=max_loss_per_lot*trade_qty*lot
        # Risk-per-trade gate uses theoretical maximum loss before admission.
        if max_loss>capital*budget:cursor+=1;continue
        if mode=="indicative_close":
            # Close-mark cost model only; zero spread is not assumed. Brokerage and explicit slippage remain deducted.
            costs=entry_cost+exit_cost;net=float(gross-costs)
        # Daily portfolio P&L includes mark-to-market changes while a position is
        # open, with entry and exit costs booked on their corresponding sessions.
        daily_pnl_map[entry_day]-=entry_cost
        daily_cost_map[entry_day]+=entry_cost
        daily_exposure_map[entry_day]=sum(abs(l["quantity"]*trade_qty*lot)*l["premium"] for l in selected)
        prior_mark=0.0
        for mark_day,mark_pnl,marked_value in mark_path:
            daily_pnl_map[mark_day]+=mark_pnl-prior_mark
            daily_exposure_map[mark_day]=marked_value
            prior_mark=mark_pnl
        daily_pnl_map[exit_day]-=exit_cost
        daily_cost_map[exit_day]+=exit_cost
        equity+=net;peak=max(peak,equity)
        trade_id=str(uuid4())
        trade_rows.append({"trade_id":trade_id,"strategy":strategy,"signal":signal,"entry_timestamp":decision_time,
            "entry_session":str(entry_day),"exit_timestamp":xrow.timestamp,"exit_session":str(exit_day),"expiry":str(expiry.date()),
            "holding_sessions":int(exit_idx-cursor),
            "underlying":symbol,"entry_spot":spot_px,"exit_spot":exit_spot,"contracts":trade_qty,"lot_size":lot,"position_sizing":sizing,
            "legs":json.dumps([{k:v for k,v in l.items() if k!="entry_row"} for l in selected],default=str),
            "execution_class":"INDICATIVE_HISTORICAL_MARK" if mode=="indicative_close" else "HISTORICAL_BID_ASK_SIMULATION",
            "gross_pnl":float(gross),"transaction_cost":float(costs),"net_pnl":net,"capital_after":equity,
            "exposure":float(turnover/2),"capital_utilization":float(turnover/2/capital),
            "risk_limit_status":"PASSED","evaluation_partition":partition_label,"entry_iv":iv,"entry_put_call_iv_skew":skew,"trailing_realized_volatility":rv,"origin_volatility_regime":regime,
            "forecast_volatility_at_entry":forecast_value,"max_loss_estimate":float(max_loss),
            "max_profit_estimate":profile["max_profit"],"breakevens":json.dumps(profile["breakevens"]),
            **{f"entry_{key}":float(value) if np.isfinite(value) else np.nan for key,value in greeks.items()},
            "assumption_note":"Candle close mark; non-executable" if mode=="indicative_close" else "Bid/ask with supplied size; lot size supplied by user"})
        if risk_exit_reason:blocked_reason=risk_exit_reason;break
        if net<=-max_daily_loss:blocked_reason="MAX_DAILY_LOSS";break
        cursor=exit_idx+1
    if blocked_reason: pass
    trades=pd.DataFrame(trade_rows)
    final_daily_equity=capital;daily_peak=capital
    for session in test_dates:
        pnl=float(daily_pnl_map.get(session,0.0));final_daily_equity+=pnl;daily_peak=max(daily_peak,final_daily_equity)
        daily_rows.append({"date":pd.Timestamp(session),"strategy":strategy,"gross_pnl":pnl+float(daily_cost_map.get(session,0.0)),"transaction_cost":float(daily_cost_map.get(session,0.0)),
            "net_pnl":pnl,"equity":final_daily_equity,"drawdown":final_daily_equity/daily_peak-1,
            "exposure":float(daily_exposure_map.get(session,0.0)),"capital_utilization":float(daily_exposure_map.get(session,0.0)/capital),
            "mark_type":"INDICATIVE_CLOSE" if mode=="indicative_close" else "BID_ASK_LIQUIDATION_MARK"})
    daily=pd.DataFrame(daily_rows)
    daily_returns=(daily.net_pnl/(capital+daily.net_pnl.cumsum().shift(1,fill_value=0))) if len(daily) else pd.Series(dtype=float)
    dd=float(daily.drawdown.min()) if len(daily) else np.nan
    trade_pnl=trades.net_pnl if len(trades) else pd.Series(dtype=float)
    wins=trade_pnl[trade_pnl>0];losses=trade_pnl[trade_pnl<0]
    metrics={"strategy":strategy,"execution_class":"INDICATIVE_HISTORICAL_MARK" if mode=="indicative_close" else "HISTORICAL_BID_ASK_SIMULATION",
        "status":"COMPLETED" if len(trades) else "NO_VALID_TRADES","evaluation_partition":partition_label,"trade_count":len(trades),"total_net_pnl":float(trades.net_pnl.sum()) if len(trades) else 0.,
        "win_rate":float((trade_pnl>0).mean()) if len(trades) else np.nan,
        "average_winning_trade":float(wins.mean()) if len(wins) else np.nan,"average_losing_trade":float(losses.mean()) if len(losses) else np.nan,
        "average_holding_sessions":float(trades.holding_sessions.mean()) if len(trades) else np.nan,
        "profit_factor":float(trades.loc[trades.net_pnl>0,"net_pnl"].sum()/abs(trades.loc[trades.net_pnl<0,"net_pnl"].sum())) if len(trades) and (trades.net_pnl<0).any() else np.nan,
        "return_on_starting_capital":float((final_daily_equity/capital)-1),"max_drawdown":dd if len(daily) else np.nan,
        "starting_capital":capital,"mean_exposure":float(trades.exposure.mean()) if len(trades) else np.nan,
        "mean_capital_utilization":float(trades.capital_utilization.mean()) if len(trades) else np.nan,
        "transaction_cost_assumptions":{"brokerage_per_order":fee,"exchange_charge_per_order":exchange,
            "regulatory_charge_per_order":regulatory,"taxes_per_order":taxes,"slippage_per_unit":slippage},
        "warning":"Indicative marks are not executable fills" if mode=="indicative_close" else "Simulated historical bid/ask fills; contract lot size is an explicit user assumption"}
    for greek in ("delta","gamma","theta_per_day","vega_per_1pct","rho_per_1pct"):
        col=f"entry_{greek}"
        metrics[f"mean_{greek}"]=float(trades[col].mean()) if len(trades) and col in trades else np.nan
        metrics[f"max_abs_{greek}"]=float(trades[col].abs().max()) if len(trades) and col in trades else np.nan
    if len(daily)>=60:
        daily_std=float(daily_returns.std(ddof=1));downside=daily_returns[daily_returns<0]
        metrics["daily_annualized_volatility"]=daily_std*np.sqrt(252) if daily_std>0 else np.nan
        metrics["sharpe_ratio"]=float(daily_returns.mean()/daily_std*np.sqrt(252)) if daily_std>0 else np.nan
        downside_std=float(downside.std(ddof=1)) if len(downside)>1 else np.nan
        metrics["sortino_ratio"]=float(daily_returns.mean()/downside_std*np.sqrt(252)) if np.isfinite(downside_std) and downside_std>0 else np.nan
        years=len(daily)/252
        metrics["cagr"]=float((final_daily_equity/capital)**(1/years)-1) if years>0 and final_daily_equity>0 else np.nan
    else:
        metrics.update({"daily_annualized_volatility":np.nan,"sharpe_ratio":np.nan,"sortino_ratio":np.nan,"cagr":np.nan})
    metrics = _json_safe(metrics)
    run_id=str(uuid4())
    folder=(Path(output_root)/run_id) if output_root is not None else (_dir(options_dataset_id)/"research_runs"/"backtests"/run_id)
    folder.mkdir(parents=True,exist_ok=False)
    trades.to_csv(folder/"trades.csv",index=False);daily.to_csv(folder/"daily_pnl.csv",index=False);pd.DataFrame([metrics]).to_csv(folder/"metrics.csv",index=False)
    meta={"run_id":run_id,"run_type":"options_strategy_backtest","workspace_id":options_dataset_id,"options_dataset_id":options_dataset_id,
          "underlying_dataset_id":underlying_dataset_id,"options_sha256":om.get("sha256"),"underlying_sha256":sm.get("sha256"),"config":config,
          "data_source_metadata":om.get("source_metadata"),"source_is_synthetic":False,
          "execution_class":metrics["execution_class"],"status":metrics["status"],"created_at":datetime.now(timezone.utc).isoformat(),"trade_count":len(trades),"risk_stop_reason":blocked_reason,
          "chronological_split":{"train_fraction":.6,"calibration_fraction":.2,"test_fraction":.2,
            "evaluation_start":str(evaluation_dates[0]),"evaluation_end":str(evaluation_dates[-1]),
            "train_start":str(evaluation_dates[0]),"train_end":str(evaluation_dates[max(train_end_position-1,0)]),
            "calibration_start":str(evaluation_dates[train_end_position]) if train_end_position<len(evaluation_dates) else None,
            "calibration_end":str(evaluation_dates[max(test_start_position-1,0)]),"test_start":str(scored_dates[0]),"test_end":str(scored_dates[-1]),
            "score_only_test_partition":True,"overlapping_positions":False}}
    _write_metadata(folder,meta)
    report=("# Historical Options Strategy Backtest\n\n"
        f"- Run: `{run_id}`\n- Options workspace: `{options_dataset_id}` · SHA-256 `{om.get('sha256')}`\n"
        f"- Underlying workspace: `{underlying_dataset_id}` · SHA-256 `{sm.get('sha256')}`\n"
        f"- Result class: **{metrics['execution_class']}**\n- Strategy: `{strategy}` · entry rule `{signal}`\n"
        f"- Trade count: {len(trades)} · net P&L: {metrics['total_net_pnl']:.2f}\n\n"
        "## Configuration\n\n```json\n"+json.dumps(config,indent=2,default=str)+"\n```\n\n"
        "## Metrics\n\n```json\n"+json.dumps(metrics,indent=2,default=str)+"\n```\n\n"
        "## Interpretation and limits\n\n"
        "Close-only marks are indicative and cannot be described as executable historical fills. No bid/ask is synthesized. "
        "Entry and exit option marks are selected from the same contract, spot is joined backward as-of the decision timestamp, "
        "and forecast-based signals consume only saved out-of-sample predictions at or before the origin. Costs and lot size are user assumptions.\n")
    (folder/"research_report.md").write_text(report)
    meta["artifacts"]=["metadata.json","metrics.csv","trades.csv","daily_pnl.csv","research_report.md"]
    _write_metadata(folder,meta)
    return {"run":meta,"metrics":metrics,"trade_count":len(trades),
            "trades":json.loads(trades.head(100).to_json(orient="records",date_format="iso")),
            "daily_pnl":json.loads(daily.tail(500).to_json(orient="records",date_format="iso")),
            "label":metrics["warning"],"pagination":{"trade_limit":100,"daily_limit":500}}


def get_backtest(options_dataset_id,run_id,limit=100,offset=0):
    try:run_id=str(UUID(str(run_id)))
    except ValueError as exc:raise FileNotFoundError("Backtest run not found") from exc
    folder=_dir(options_dataset_id)/"research_runs"/"backtests"/run_id
    if not folder.is_dir():raise FileNotFoundError("Backtest run not found in selected options workspace")
    meta=json.loads((folder/"metadata.json").read_text())
    if meta.get("run_type")!="options_strategy_backtest":raise FileNotFoundError("Backtest run not found")
    read=lambda name:pd.read_csv(folder/name) if (folder/name).exists() else pd.DataFrame()
    trades=read("trades.csv");daily=read("daily_pnl.csv")
    return {"run":meta,"metrics":read("metrics.csv").to_dict("records"),"trade_count":len(trades),
        "trades":trades.iloc[offset:offset+limit].to_dict("records"),"daily_pnl":daily.tail(500).to_dict("records"),
        "label":meta.get("execution_class"),"pagination":{"limit":limit,"offset":offset}}


def get_local_backtest(run_id,limit=100,offset=0):
    try:run_id=str(UUID(str(run_id)))
    except ValueError as exc:raise FileNotFoundError("Backtest run not found") from exc
    folder=Path(__file__).resolve().parents[2]/"data"/"processed"/"local_backtests"/run_id
    if not folder.is_dir():raise FileNotFoundError("Local Parquet backtest run not found")
    meta=json.loads((folder/"metadata.json").read_text())
    if meta.get("run_type")!="options_strategy_backtest" or meta.get("data_source_metadata") is None:
        raise FileNotFoundError("Local Parquet backtest run not found")
    read=lambda name:pd.read_csv(folder/name) if (folder/name).exists() else pd.DataFrame()
    trades=read("trades.csv");daily=read("daily_pnl.csv")
    return {"run":meta,"metrics":read("metrics.csv").to_dict("records"),"trade_count":len(trades),
        "trades":trades.iloc[offset:offset+limit].to_dict("records"),"daily_pnl":daily.tail(500).to_dict("records"),
        "label":meta.get("execution_class"),"pagination":{"limit":limit,"offset":offset}}
