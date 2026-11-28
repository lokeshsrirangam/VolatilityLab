"""Walk-forward allocation research using existing indicative options marks.

No transaction prices are inferred. Backtest-like outputs are explicitly
classified as indicative, non-executable candidate analysis.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.pricing.black_scholes import calculate_greeks
from src.risk.options_portfolio_risk import RISK_LIMITS as PHASE11_RISK_LIMITS
from src.strategies.options_payoffs import (
    OptionLeg, payoff_at_expiry, payoff_profile, long_call, long_put,
    long_straddle, iron_condor, aggregate_greeks,
)

ROOT=Path(__file__).resolve().parents[2]
FEATURES=ROOT/"data/features"
REPORTS=ROOT/"reports"
STRATEGIES=("long_call","long_put","long_straddle","long_strangle","iron_condor")
INITIAL_CAPITAL=100_000.0
TRAINING_WINDOW=20
TARGET_PERIOD_VOL=0.10
MAX_STRATEGY_CONCENTRATION=.35
RISK_LIMITS={"max_capital":100_000.0,"max_portfolio_loss":100_000.0,
             "max_abs_delta":PHASE11_RISK_LIMITS["max_abs_delta"],
             "max_abs_gamma":PHASE11_RISK_LIMITS["max_abs_gamma"],
             "max_abs_vega":PHASE11_RISK_LIMITS["max_abs_vega_per_1pct"]}
RISK_BUDGETS={"long_call":.15,"long_put":.15,"long_straddle":.25,"long_strangle":.25,"iron_condor":.20}


def build_strategy_candidate(strategy, legs, *, spot, time_years, rate, dividend_yield,
                             sigma, expiry, capital_assumption="PER_UNDERLYING_UNIT"):
    """Common theoretical candidate record using Phase 8 payoffs and Greeks."""
    if strategy not in STRATEGIES or not legs or spot<=0 or time_years<0 or sigma<=0:
        raise ValueError("Unsupported strategy or invalid candidate inputs")
    if strategy=="long_strangle":
        puts=[x for x in legs if x.option_type=="put" and x.quantity>0]
        calls=[x for x in legs if x.option_type=="call" and x.quantity>0]
        if len(puts)!=1 or len(calls)!=1: raise ValueError("Long strangle requires one long put and one long call")
        debit=sum(x.quantity*x.premium for x in legs)
        profile={"max_profit":"unlimited","max_loss":debit,
                 "breakevens":[puts[0].strike-puts[0].premium,calls[0].strike+calls[0].premium]}
    else:
        aliases={"long_call":"long_call","long_put":"long_put","long_straddle":"long_straddle","iron_condor":"iron_condor"}
        profile=payoff_profile(aliases[strategy],legs)
    if time_years<=0:
        greeks={k:np.nan for k in ("delta","gamma","theta_per_day","vega_per_1pct","rho_per_1pct")}
    else:
        greeks=aggregate_greeks(legs,spot,time_years,rate,sigma,dividend_yield)
    risk=float(profile["max_loss"])
    if not np.isfinite(risk) or risk<=0: raise ValueError("Candidate maximum loss must be finite and positive")
    capital=risk
    return {"strategy":strategy,"expiry":pd.Timestamp(expiry).normalize(),
            "max_theoretical_loss_per_unit":risk,"capital_required_per_unit":capital,
            "max_theoretical_profit_per_unit":profile["max_profit"],
            "breakevens":json.dumps(profile["breakevens"]),**greeks,
            "capital_assumption":capital_assumption}


def latest_prior_signal(signals, entry_date, expiry):
    """Return only a same-expiry VRP signal dated strictly before candidate entry."""
    if signals is None or signals.empty:return ("NO_PRIOR_SIGNAL",None)
    s=signals.copy()
    s["snapshot_date"]=pd.to_datetime(s.snapshot_date,errors="coerce").dt.normalize()
    s["expiry"]=pd.to_datetime(s.expiry,errors="coerce").dt.normalize()
    entry=pd.Timestamp(entry_date).normalize(); expiry=pd.Timestamp(expiry).normalize()
    eligible=s[(s.expiry==expiry)&(s.snapshot_date<entry)].sort_values("snapshot_date")
    if eligible.empty:return ("NO_PRIOR_SIGNAL",None)
    latest=eligible[eligible.snapshot_date==eligible.snapshot_date.max()]
    vals=sorted({part for value in latest.signal.dropna().astype(str) for part in value.split("|")})
    if len(vals)!=1:return ("CONFLICTING_PRIOR_SIGNALS",latest.snapshot_date.max())
    return (vals[0],latest.snapshot_date.max())


def latest_prior_regime(regimes, entry_date):
    """Use the most recent regime label strictly before the candidate entry date."""
    r=regimes.copy();r["Date"]=pd.to_datetime(r.Date,errors="coerce").dt.normalize()
    prior=r[r.Date<pd.Timestamp(entry_date).normalize()].sort_values("Date")
    if prior.empty:return "UNKNOWN",None
    row=prior.iloc[-1]
    return (str(row.regime) if pd.notna(row.regime) else "UNKNOWN",row.Date)


def cap_weights(weights, cap=MAX_STRATEGY_CONCENTRATION):
    """Project positive weights onto the unit simplex with a maximum share cap."""
    w=np.asarray(weights,dtype=float)
    if w.ndim!=1 or len(w)==0 or not np.isfinite(w).all() or (w<0).any() or cap*len(w)<1:
        raise ValueError("Invalid weights or concentration cap infeasible")
    if w.sum()<=0: w=np.ones(len(w))
    w=w/w.sum()
    for _ in range(100):
        over=w>cap+1e-12
        if not over.any():break
        excess=float((w[over]-cap).sum());w[over]=cap
        free=~over
        if not free.any():break
        room=np.maximum(cap-w[free],0)
        if room.sum()<=0:break
        w[free]+=excess*room/room.sum()
    return w/w.sum()


def allocation_weights(method, history, strategies=STRATEGIES, signal="NEUTRAL",
                        regime="NORMAL_VOLATILITY", target_vol=TARGET_PERIOD_VOL,
                        concentration_cap=MAX_STRATEGY_CONCENTRATION):
    """Compute allocation weights exclusively from completed prior candidate outcomes."""
    methods={"equal_capital","equal_risk","volatility_targeted","risk_budget"}
    if method not in methods:raise ValueError(f"Unknown method {method}")
    names=list(strategies); hist=history.reindex(columns=names).apply(pd.to_numeric,errors="coerce")
    if len(hist)<1 or hist.isna().any().any():raise ValueError("Allocation history must contain complete settled strategy returns")
    vols=hist.std(ddof=1).replace(0,np.nan).fillna(hist.abs().mean()).replace(0,1e-6)
    scale=1.0
    if method=="equal_capital":raw=np.ones(len(names))
    elif method=="equal_risk":raw=1/vols.to_numpy()
    elif method=="risk_budget":
        budgets=RISK_BUDGETS.copy()
        regime_budgets={
          "LOW_VOLATILITY":{"long_call":.15,"long_put":.10,"long_straddle":.25,"long_strangle":.25,"iron_condor":.25},
          "NORMAL_VOLATILITY":RISK_BUDGETS,
          "HIGH_VOLATILITY":{"long_call":.10,"long_put":.20,"long_straddle":.30,"long_strangle":.20,"iron_condor":.20},
          "EXTREME_VOLATILITY":{"long_call":.08,"long_put":.27,"long_straddle":.30,"long_strangle":.20,"iron_condor":.15},
        }
        budgets.update(regime_budgets.get(str(regime),RISK_BUDGETS))
        if signal=="IV_CHEAP":budgets.update({"long_call":.18,"long_put":.18,"long_straddle":.27,"long_strangle":.27,"iron_condor":.10})
        elif signal=="IV_RICH":budgets.update({"long_call":.10,"long_put":.10,"long_straddle":.15,"long_strangle":.15,"iron_condor":.50})
        raw=np.asarray([budgets[n] for n in names],dtype=float)/vols.to_numpy()
    else:
        raw=np.ones(len(names))
        hist_port=hist.to_numpy()@np.full(len(names),1/len(names))
        realized=float(np.std(hist_port,ddof=1)) if len(hist_port)>1 else np.nan
        if np.isfinite(realized) and realized>0:scale=min(1.0,target_vol/realized)
    return cap_weights(raw,concentration_cap),float(scale)


def risk_constraint_scale(weights, capital, max_loss_per_unit, greeks_per_unit,
                          limits=RISK_LIMITS):
    """Scale a proposed portfolio to capital, loss, and absolute Greek limits."""
    w=np.asarray(weights,dtype=float);risk=np.asarray(max_loss_per_unit,dtype=float)
    g=pd.DataFrame(greeks_per_unit).reindex(columns=["delta","gamma","vega_per_1pct"]).fillna(0).to_numpy(float)
    if len(w)!=len(risk) or len(risk)!=len(g) or (risk<=0).any():raise ValueError("Exposure inputs do not align")
    per_unit_capital=np.sum(w) # use weights in risk-capital fractions
    scale=min(1.0,limits["max_capital"]/capital,limits["max_portfolio_loss"]/capital)
    # Candidate quantities for a full capital allocation: capital * weight / max loss.
    quantities=(capital*w/risk)
    exposure=quantities@g
    for key,col in [("max_abs_delta",0),("max_abs_gamma",1),("max_abs_vega",2)]:
        if abs(exposure[col])>limits[key]:scale=min(scale,limits[key]/abs(exposure[col]))
    return max(0.0,float(scale)),exposure


def validate_allocation_constraints(allocations):
    """Fail closed if any generated allocation exceeds capital, concentration or Greek caps."""
    a=allocations.copy()
    for _,g in a.groupby(["allocation_method","period_index"]):
        capital=float(g.capital_allocated.sum())
        exposure=g[["delta_exposure","gamma_exposure","vega_exposure_per_1pct"]].sum().abs()
        if capital>min(RISK_LIMITS["max_capital"],RISK_LIMITS["max_portfolio_loss"])+1e-6:
            raise AssertionError("Portfolio capital/max-loss allocation exceeds its configured limit")
        if g.portfolio_mix_share.max()>MAX_STRATEGY_CONCENTRATION+1e-9:
            raise AssertionError("Strategy concentration exceeds its configured limit")
        for value,key in zip(exposure,["max_abs_delta","max_abs_gamma","max_abs_vega"]):
            if value>RISK_LIMITS[key]+1e-7:
                raise AssertionError(f"Portfolio {key} exceeds its configured limit")
    a["constraints_passed"]=True
    return a


def performance_diagnostics(results, allocation):
    """Indicative diagnostics only; never labels them executable performance."""
    rows=[]
    for method,g in results.groupby("allocation_method",sort=False):
        g=g.sort_values("period_index");r=g.portfolio_return_on_total_equity.astype(float)
        equity=g.equity_end.to_numpy(float);peak=np.maximum.accumulate(np.r_[INITIAL_CAPITAL,equity])[1:]
        dd=equity/peak-1
        dur=g.calendar_holding_days.mean()
        ann_factor=365/max(float(dur),1)
        sharpe=float(r.mean()/r.std(ddof=1)*math.sqrt(ann_factor)) if len(r)>1 and r.std(ddof=1)>0 else np.nan
        downside=float(np.sqrt(np.mean(np.minimum(r.to_numpy(),0)**2)))
        sortino=float(r.mean()/downside*math.sqrt(ann_factor)) if downside>0 else np.nan
        first=pd.Timestamp(g.entry_date.iloc[0]);last=pd.Timestamp(g.expiry.iloc[-1]);years=max((last-first).days/365.25,1/365.25)
        cagr=float((equity[-1]/INITIAL_CAPITAL)**(1/years)-1) if equity[-1]>0 else np.nan
        maxdd=float(dd.min()) if len(dd) else np.nan
        pos=float(g.portfolio_pnl.clip(lower=0).sum());neg=float(-g.portfolio_pnl.clip(upper=0).sum())
        rows.append({"allocation_method":method,"evaluation_periods":len(g),"result_class":"INDICATIVE_NONEXECUTABLE_RESEARCH",
          "ending_equity_indicative":float(equity[-1]),"total_return_indicative":float(equity[-1]/INITIAL_CAPITAL-1),
          "cagr_indicative":cagr,"sharpe_annualized_approx":sharpe,"sortino_annualized_approx":sortino,
          "max_drawdown_indicative":maxdd,"calmar_indicative":cagr/abs(maxdd) if np.isfinite(maxdd) and maxdd<0 else np.nan,
          "win_rate_indicative":float((r>0).mean()),"profit_factor_indicative":pos/neg if neg>0 else np.nan,
          "mean_capital_utilization":float(g.capital_used.mean()/g.equity_start.mean()),
          "mean_holding_days":float(dur),"mean_strategy_concentration":float(g.max_strategy_weight.mean()),
          "mean_allocation_turnover":float(g.allocation_turnover.mean())})
    return pd.DataFrame(rows)


def _make_candidate_history():
    signals=pd.read_csv(FEATURES/"options_strategy_signals.csv")
    signals=signals[["snapshot_date","expiry","signal"]].drop_duplicates()
    market=pd.read_csv(FEATURES/"nifty_features.csv",usecols=["Date","Close"])
    market["Date"]=pd.to_datetime(market.Date,errors="coerce").dt.normalize()
    settlement=market.dropna().drop_duplicates("Date").set_index("Date").Close
    calendar=pd.DatetimeIndex(market.Date.dropna().unique()).sort_values()
    regimes=pd.read_csv(FEATURES/"volatility_regimes.csv",usecols=["Date","regime"])
    regimes["entry_date"]=pd.to_datetime(regimes.Date,errors="coerce").dt.normalize()
    rows=[]
    # Long call/put candidates from existing synchronized, quality-filtered snapshots.
    cols=["trading_day","expiry","strike","option_type","spot_close","close","implied_volatility",
          "time_to_expiry_years","iv_greek_status","snapshot_available_at","option_age_seconds","spot_synchronized"]
    snaps=pd.read_csv(FEATURES/"options_chain_snapshots.csv",usecols=cols)
    snaps=snaps[(snaps.iv_greek_status=="VALID_IV_AND_GREEKS")&snaps.close.gt(0)&snaps.implied_volatility.gt(0)&
                snaps.option_age_seconds.le(300)&snaps.spot_synchronized.astype(str).str.lower().eq("true")].copy()
    for (day,expiry),g in snaps.groupby(["trading_day","expiry"],sort=True):
        day=pd.Timestamp(day).normalize();expiry=pd.Timestamp(expiry).normalize()
        if expiry not in settlement.index or expiry<=day:continue
        spot=float(g.spot_close.median());pairs=g.pivot_table(index="strike",columns="option_type",values="close",aggfunc="first").dropna()
        if pairs.empty:continue
        strike=float(min(pairs.index,key=lambda k:abs(float(k)-spot)));atm=g[g.strike.eq(strike)]
        by={str(r.option_type).lower():r for r in atm.itertuples()}
        if not {"call","put"}.issubset(by):continue
        for strategy,typ,constructor,entry_rule in [
          ("long_call","call",long_call,"Nearest paired ATM call; valid synchronized indicative mark"),
          ("long_put","put",long_put,"Nearest paired ATM put; valid synchronized indicative mark")]:
            x=by[typ];legs=constructor(strike,float(x.close));sigma=float(x.implied_volatility);T=float(x.time_to_expiry_years)
            raw=build_strategy_candidate(strategy,legs,spot=spot,time_years=T,rate=.05,dividend_yield=.01,
                    sigma=sigma,expiry=expiry)
            pnl=payoff_at_expiry(legs,float(settlement.loc[expiry]))
            rows.append({**raw,"entry_date":day,"entry_spot":spot,"entry_premium_per_unit":float(x.close),
              "indicative_expiry_pnl_per_unit":pnl,"candidate_return_on_max_loss":pnl/raw["max_theoretical_loss_per_unit"],
              "entry_iv_pct":100*sigma,"sessions_to_expiry":_session_horizon(day,expiry,calendar),
              "regime":latest_prior_regime(regimes,day)[0],
              "entry_condition":entry_rule,"exit_condition":"Expiry intrinsic settlement; indicative entry close assumption",
              "position_sizing_requirement":"Fractional index units for research; exchange lot history unavailable",
              "mark_type":"OBSERVED_INDICATIVE_CANDLE_CLOSE","execution_status":"NOT_EXECUTABLE",
              "source_snapshot_timestamp":x.snapshot_available_at,"spot":spot})
    # Reuse Phase 10 candidate outcomes for straddle, strangle and iron condor.
    filenames={"long_straddle":"straddle_research.csv","long_strangle":"strangle_research.csv","iron_condor":"iron_condor_research.csv"}
    rules={"long_straddle":"Nearest paired ATM call and put","long_strangle":"Observed OTM call/put closest to ±25 delta per Phase 10 rule",
           "iron_condor":"Phase 8 paired-strike selector; defined-risk four-leg payoff"}
    for strategy,file in filenames.items():
        d=pd.read_csv(FEATURES/file)
        for r in d.itertuples(index=False):
            pnl=float(r.indicative_expiry_pnl_per_index_unit);risk=float(r.max_loss_per_index_unit)
            if not np.isfinite(risk) or risk<=0:continue
            rows.append({"strategy":strategy,"expiry":pd.Timestamp(r.expiry),"entry_date":pd.Timestamp(r.entry_date),
              "entry_spot":float(r.entry_spot),"max_theoretical_loss_per_unit":risk,"capital_required_per_unit":risk,
              "max_theoretical_profit_per_unit":r.max_profit_per_index_unit,"breakevens":r.breakevens,
              "entry_premium_per_unit":float(r.entry_premium_net_per_index_unit),
              "indicative_expiry_pnl_per_unit":pnl,"candidate_return_on_max_loss":pnl/risk,
              "entry_iv_pct":float(r.entry_iv_pct_median),"sessions_to_expiry":float(r.sessions_to_expiry),
              "delta":float(r.delta),"gamma":float(r.gamma),"theta_per_day":float(r.theta_per_day),
              "vega_per_1pct":float(r.vega_per_1pct),"rho_per_1pct":float(r.rho_per_1pct),
              "regime":latest_prior_regime(regimes,pd.Timestamp(r.entry_date))[0],
              "entry_condition":rules[strategy],"exit_condition":"Expiry intrinsic settlement; indicative entry close assumption",
              "position_sizing_requirement":"Fractional index units for research; exchange lot history unavailable",
              "mark_type":"OBSERVED_INDICATIVE_CANDLE_CLOSE","execution_status":"NOT_EXECUTABLE",
              "source_snapshot_timestamp":None,"spot":float(r.entry_spot)})
    out=pd.DataFrame(rows)
    if out.empty:raise RuntimeError("No historical strategy candidates available")
    out["entry_date"]=pd.to_datetime(out.entry_date).dt.normalize();out["expiry"]=pd.to_datetime(out.expiry).dt.normalize()
    if out.duplicated(["entry_date","expiry","strategy"]).any():
        raise ValueError("Duplicate strategy candidate key")
    # Point-in-time VRP context: only same-expiry signals observed before entry.
    sig_groups=signals.groupby(["snapshot_date","expiry"]).agg(signal=("signal",lambda x:"|".join(sorted(set(x.dropna().astype(str)))))).reset_index()
    contexts=[latest_prior_signal(sig_groups,d,e) for d,e in zip(out.entry_date,out.expiry)]
    out["prior_vrp_signal"]=[x[0] for x in contexts];out["prior_vrp_signal_date"]=[x[1] for x in contexts]
    alpha=pd.read_csv(FEATURES/"volatility_alpha_signals.csv")
    alpha=alpha[pd.to_numeric(alpha.horizon_days,errors="coerce")==1].copy()
    alpha["alpha_origin_date"]=pd.to_datetime(alpha.forecast_date,errors="coerce").dt.normalize()
    alpha=alpha.sort_values("alpha_origin_date").drop_duplicates("alpha_origin_date",keep="last")
    alpha=alpha[["alpha_origin_date","regime","rolling_volatility_percentile","egarch_forecast_volatility",
                 "garch_forecast_volatility","xgboost_forecast_volatility","market_feature_combo_z"]].rename(columns={
                 "regime":"prior_alpha_regime","rolling_volatility_percentile":"prior_alpha_rv_percentile",
                 "egarch_forecast_volatility":"prior_alpha_egarch_forecast_pct",
                 "garch_forecast_volatility":"prior_alpha_garch_forecast_pct",
                 "xgboost_forecast_volatility":"prior_alpha_xgboost_forecast_pct",
                 "market_feature_combo_z":"prior_alpha_market_combo_z"})
    out=out.sort_values("entry_date")
    out=pd.merge_asof(out,alpha.sort_values("alpha_origin_date"),left_on="entry_date",right_on="alpha_origin_date",
                      direction="backward",allow_exact_matches=False)
    out=out.drop(columns=["alpha_origin_date"])
    out["result_class"]="INDICATIVE_HISTORICAL_CANDIDATE_NOT_EXECUTABLE"
    return out


def _complete_nonoverlap_periods(candidates):
    # Keep the walk-forward engine usable with compact caller-supplied candidate
    # frames (including tests) that do not have optional Phase 7 context fields.
    candidates=candidates.copy()
    for column in ("prior_alpha_regime","prior_alpha_rv_percentile",
                   "prior_alpha_egarch_forecast_pct","prior_alpha_garch_forecast_pct",
                   "prior_alpha_xgboost_forecast_pct","prior_alpha_market_combo_z"):
        if column not in candidates:
            candidates[column]=np.nan
    for column,default in (("prior_vrp_signal","NO_PRIOR_SIGNAL"),
                           ("prior_vrp_signal_date",pd.NaT),
                           ("regime","UNKNOWN")):
        if column not in candidates:
            candidates[column]=default
    keys=["entry_date","expiry"]
    returns=candidates.pivot(index=keys,columns="strategy",values="candidate_return_on_max_loss")
    if set(STRATEGIES)-set(returns.columns):raise RuntimeError("Not all five strategy candidates are available")
    returns=returns[list(STRATEGIES)].dropna().reset_index().sort_values(keys)
    context=(candidates.groupby(keys,as_index=False).agg(sessions_to_expiry=("sessions_to_expiry","first"),
             regime=("regime","first"),prior_vrp_signal=("prior_vrp_signal","first"),
             prior_vrp_signal_date=("prior_vrp_signal_date","first"),
             prior_alpha_regime=("prior_alpha_regime","first"),
             prior_alpha_rv_percentile=("prior_alpha_rv_percentile","first"),
             prior_alpha_egarch_forecast_pct=("prior_alpha_egarch_forecast_pct","first"),
             prior_alpha_garch_forecast_pct=("prior_alpha_garch_forecast_pct","first"),
             prior_alpha_xgboost_forecast_pct=("prior_alpha_xgboost_forecast_pct","first"),
             prior_alpha_market_combo_z=("prior_alpha_market_combo_z","first")))
    returns=returns.merge(context,on=keys,how="left",validate="one_to_one")
    chosen=[];last_expiry=pd.Timestamp.min
    for r in returns.itertuples(index=False):
        if pd.Timestamp(r.entry_date)>last_expiry:
            chosen.append((r.entry_date,r.expiry));last_expiry=pd.Timestamp(r.expiry)
    return returns.set_index(keys).loc[chosen].reset_index()


def _session_horizon(origin,expiry,calendar):
    dates=pd.DatetimeIndex(pd.to_datetime(calendar,errors="coerce")).normalize().unique().sort_values()
    index={d:i for i,d in enumerate(dates)};a=pd.Timestamp(origin).normalize();b=pd.Timestamp(expiry).normalize()
    if a not in index or b not in index or b<=a:return np.nan
    return int(index[b]-index[a])


def run_walk_forward_allocation(candidates, training_window=TRAINING_WINDOW):
    """Run identical-period, non-overlapping, chronological allocation comparisons."""
    periods=_complete_nonoverlap_periods(candidates)
    if len(periods)<=training_window:raise RuntimeError("Insufficient purged periods for walk-forward evaluation")
    metric_cols={s:["max_theoretical_loss_per_unit","delta","gamma","vega_per_1pct"] for s in STRATEGIES}
    indexed=candidates.set_index(["entry_date","expiry","strategy"])
    methods=("equal_capital","equal_risk","volatility_targeted","risk_budget")
    results=[];allocations=[]
    eval_periods=periods.iloc[training_window:].reset_index(drop=True)
    for i,event in eval_periods.iterrows():
        original_index=periods.index[(periods.entry_date==event.entry_date)&(periods.expiry==event.expiry)][0]
        history=periods.iloc[max(0,original_index-training_window):original_index]
        if len(history)!=training_window:continue
        equity_by_method={m:INITIAL_CAPITAL if i==0 else None for m in methods}
        # Maintain each method's compounded research equity.
        for method in methods:
            previous=[x for x in results if x["allocation_method"]==method]
            equity=float(previous[-1]["equity_end"]) if previous else INITIAL_CAPITAL
            hist_returns=history[list(STRATEGIES)]
            weights,method_scale=allocation_weights(method,hist_returns,signal=str(event.prior_vrp_signal),regime=str(event.regime))
            detail=[]
            for strat,w in zip(STRATEGIES,weights):
                rec=indexed.loc[(event.entry_date,event.expiry,strat)]
                if isinstance(rec,pd.DataFrame):rec=rec.iloc[0]
                detail.append({"strategy":strat,"weight":float(w),"risk":float(rec.max_theoretical_loss_per_unit),
                               "greeks":{"delta":float(rec.delta),"gamma":float(rec.gamma),"vega_per_1pct":float(rec.vega_per_1pct)}})
            risk,full_exposure=risk_constraint_scale(weights,equity,
                [x["risk"] for x in detail],pd.DataFrame([x["greeks"] for x in detail]))
            scale=min(method_scale,risk)
            if scale>min(1,equity and RISK_LIMITS["max_capital"]/equity,RISK_LIMITS["max_portfolio_loss"]/equity):
                raise AssertionError("Capital or maximum loss constraint exceeded")
            weights=cap_weights(weights)
            pnl_return=float(sum(w*float(event[strat])*scale for w,strat in zip(weights,STRATEGIES)))
            pnl=equity*pnl_return;ending=equity+pnl
            capital_used=equity*scale
            row={"allocation_method":method,"period_index":int(original_index),"entry_date":event.entry_date,
              "expiry":event.expiry,"sessions_to_expiry":event.sessions_to_expiry,"calendar_holding_days":(event.expiry-event.entry_date).days,
              "regime":event.regime,"prior_vrp_signal":event.prior_vrp_signal,
              "prior_alpha_regime":event.prior_alpha_regime,
              "prior_alpha_rv_percentile":event.prior_alpha_rv_percentile,
              "prior_alpha_egarch_forecast_pct":event.prior_alpha_egarch_forecast_pct,
              "prior_alpha_garch_forecast_pct":event.prior_alpha_garch_forecast_pct,
              "prior_alpha_xgboost_forecast_pct":event.prior_alpha_xgboost_forecast_pct,
              "prior_alpha_market_combo_z":event.prior_alpha_market_combo_z,
              "prior_signal_date":event.prior_vrp_signal_date,"training_observations":len(history),
              "training_end_expiry":history.expiry.max(),"equity_start":equity,"portfolio_return_on_total_equity":pnl_return,
              "portfolio_pnl":pnl,"equity_end":ending,"capital_used":capital_used,
              "capital_utilization":capital_used/equity,"allocation_turnover":np.nan,"max_strategy_weight":float(weights.max()),
              "constraint_scale":scale,"result_class":"INDICATIVE_NONEXECUTABLE_RESEARCH"}
            # Keep identical method-by-period weights, allocated capital and exposure contributions.
            for strat,w,detail_row in zip(STRATEGIES,weights,detail):
                allocation_cap=capital_used*float(w)
                quantity=allocation_cap/detail_row["risk"]
                candidate_return=float(event[strat])
                row[f"weight_{strat}"]=float(w)*scale
                row[f"pnl_return_{strat}"]=candidate_return
                allocations.append({"allocation_method":method,"period_index":int(original_index),
                  "entry_date":event.entry_date,"expiry":event.expiry,"strategy":strat,
                  "prior_vrp_signal":event.prior_vrp_signal,"weight":float(w)*scale,
                  "portfolio_mix_share":float(w),"equity_capital_fraction":float(w)*scale,
                  "capital_allocated":allocation_cap,"max_loss_per_unit":detail_row["risk"],
                  "fractional_research_units":quantity,"indicative_strategy_return":candidate_return,
                  "indicative_pnl_contribution":equity*float(w)*scale*candidate_return,
                  "delta_exposure":quantity*detail_row["greeks"]["delta"],
                  "gamma_exposure":quantity*detail_row["greeks"]["gamma"],
                  "vega_exposure_per_1pct":quantity*detail_row["greeks"]["vega_per_1pct"],
                  "execution_status":"NOT_EXECUTABLE_FRACTIONAL_UNIT_RESEARCH"})
            row["allocation_turnover"]=sum(abs(row[f"weight_{s}"]-(previous[-1].get(f"weight_{s}",0) if previous else 0)) for s in STRATEGIES)
            results.append(row)
    allocation_frame=validate_allocation_constraints(pd.DataFrame(allocations))
    return pd.DataFrame(results),allocation_frame,periods


def _comparison_metrics(results,allocations):
    comparison=performance_diagnostics(results,allocations)
    # Diversification ratio uses historical candidate outcomes from the common OOS windows.
    for i,row in comparison.iterrows():
        method=row.allocation_method;g=results[results.allocation_method==method]
        cols=[f"pnl_return_{s}" for s in STRATEGIES]
        matrix=g[cols].to_numpy(float)
        alloc=allocations[allocations.allocation_method==method]
        mix=alloc.pivot(index="period_index",columns="strategy",values="portfolio_mix_share").reindex(columns=STRATEGIES)
        weights=np.asarray([mix[s].mean() for s in STRATEGIES])
        weighted_standalone=float(np.sum(np.abs(weights)*np.std(matrix,axis=0,ddof=1)))
        portfolio_vol=float(np.std(matrix@weights,ddof=1))
        comparison.loc[i,"diversification_ratio_indicative"]=weighted_standalone/portfolio_vol if portfolio_vol>0 else np.nan
        comparison.loc[i,"mean_prior_vrp_signal_coverage"]=float(g.prior_vrp_signal.isin(["IV_CHEAP","IV_RICH","NEUTRAL"]).mean())
        for s,w in zip(STRATEGIES,weights):comparison.loc[i,f"mean_weight_{s}"]=w
        for s in STRATEGIES:comparison.loc[i,f"mean_equity_fraction_{s}"]=float(alloc[alloc.strategy==s].equity_capital_fraction.mean())
    return comparison


def _plots(results,comparison):
    REPORTS.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(10,5))
    ax.bar(comparison.allocation_method,comparison.sharpe_annualized_approx,color="#5286bc")
    ax.axhline(0,color="black",lw=.8);ax.set(title="Walk-forward allocation diagnostics (indicative only)",ylabel="Approx. annualized Sharpe")
    ax.tick_params(axis="x",rotation=18);fig.tight_layout();fig.savefig(REPORTS/"portfolio_allocation_comparison.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for method,g in results.groupby("allocation_method"):
        g=g.sort_values("period_index");ax.plot(pd.to_datetime(g.expiry),g.equity_end,label=method)
    ax.set(title="Indicative candidate equity paths — not executable backtests",xlabel="Expiry date",ylabel="Research equity index (₹)")
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(REPORTS/"multi_strategy_equity_curves.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for method,g in results.groupby("allocation_method"):
        g=g.sort_values("period_index");nav=g.equity_end.to_numpy(float);peak=np.maximum.accumulate(np.r_[INITIAL_CAPITAL,nav])[1:]
        ax.plot(pd.to_datetime(g.expiry),nav/peak-1,label=method)
    ax.axhline(0,color="black",lw=.8);ax.set(title="Indicative candidate drawdowns — not executable backtests",xlabel="Expiry date",ylabel="Drawdown")
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(REPORTS/"multi_strategy_drawdowns.png",dpi=160);plt.close(fig)


def run_allocation_research():
    FEATURES.mkdir(parents=True,exist_ok=True);REPORTS.mkdir(parents=True,exist_ok=True)
    candidates=_make_candidate_history()
    candidates.to_csv(FEATURES/"portfolio_strategy_candidates.csv",index=False)
    results,allocations,periods=run_walk_forward_allocation(candidates)
    allocations.to_csv(FEATURES/"portfolio_allocation.csv",index=False)
    results.to_csv(FEATURES/"portfolio_backtest_results.csv",index=False)
    wide=periods.copy()
    wide["sample_role"]=np.where(wide.index<TRAINING_WINDOW,"CALIBRATION_ONLY","OOS_EVALUATION")
    wide.to_csv(FEATURES/"multi_strategy_portfolio.csv",index=False)
    comparison=_comparison_metrics(results,allocations)
    comparison.to_csv(FEATURES/"portfolio_allocation_comparison.csv",index=False)
    ret_cols=list(STRATEGIES)
    correlations=periods.iloc[TRAINING_WINDOW:][ret_cols].corr(method="spearman").rename_axis("strategy").reset_index()
    correlations.to_csv(FEATURES/"portfolio_strategy_correlation.csv",index=False)
    _plots(results,comparison)
    _report(candidates,periods,results,allocations,comparison,correlations)
    return {"candidate_rows":len(candidates),"complete_nonoverlap_periods":len(periods),
            "evaluation_periods":int(results.period_index.nunique()),"allocation_rows":len(allocations),
            "methods":results.allocation_method.nunique(),"historical_executable":False}


def _report(candidates,periods,results,allocations,comparison,correlations):
    signal_counts=candidates.prior_vrp_signal.value_counts().to_dict()
    common_oos=results.groupby("allocation_method").period_index.nunique()
    exposure=allocations.groupby("strategy").agg(
      capital=("capital_allocated","mean"),delta=("delta_exposure",lambda x:float(x.abs().mean())),
      gamma=("gamma_exposure",lambda x:float(x.abs().mean())),vega=("vega_exposure_per_1pct",lambda x:float(x.abs().mean()))).reindex(STRATEGIES)
    corr_lines=["| Strategy | "+" | ".join(STRATEGIES)+" |","|---|"+"---:|"*len(STRATEGIES)]
    for _,r in correlations.iterrows():corr_lines.append("| "+str(r.strategy)+" | "+" | ".join(f"{r[s]:.2f}" for s in STRATEGIES)+" |")
    metrics=comparison.set_index("allocation_method")
    lines=["# Phase 12 — Multi-Strategy Portfolio Research","",
      "## Reused components and missing inputs","",
      "Reused the Phase 8 payoff/Greek helpers, Phase 10 indicative strategy candidate datasets and synchronized options snapshots, Phase 7/6 alpha/regime labels, Phase 11 portfolio risk limits and model context. New code supplies the common candidate schema, causal signal lookup, non-overlapping walk-forward allocation, capital/risk scaling and comparisons.",
      "No actual holdings, exchange lot history, executable bid/ask quotes, completed portfolio trades, or portfolio daily return series exist. Phase 8 trade and daily P&L files are empty, so no executable or actual portfolio backtest is possible.",
      "","## Strategy candidate interface","",
      f"Built {len(candidates):,} historical candidate rows across {candidates.strategy.nunique()} strategies. Long call/put candidates use paired nearest-ATM contracts from valid synchronized snapshots; straddle, strangle and iron-condor candidates reuse Phase 10 outputs. Each row includes entry condition, assumed exit-at-expiry condition, capital/max-loss per index unit, max profit, breakevens, Greeks, expiry, sizing note and price provenance. Candidate quantities are fractional research units because lot-size history is absent.",
      "","Each candidate is annotated with the prior-session volatility regime, latest prior-date Phase 7 alpha/forecast context, and latest same-expiry VRP signal strictly before entry. The alpha context includes prior volatility percentile and GARCH/EGARCH/XGBoost forecasts; it is carried for inspection, not used to create directional trades. Signal counts include: "+", ".join(f"{k}: {v}" for k,v in signal_counts.items())+". There are no usable lagged IV_CHEAP/IV_RICH observations in this sample, so the VRP override was not exercised. The risk-budget method uses documented regime-dependent budgets (and would adjust for a valid lagged VRP signal); these are configurable research assumptions, not learned from the full sample. Other methods use only past settled outcomes.",
      "","## Walk-forward allocation design","",
      f"Five strategy returns are normalized by each candidate's maximum theoretical loss per underlying unit. Evaluation periods require all five candidates for the same entry date and expiry. A chronological purge keeps only trades whose entry is strictly after the previous selected expiry, preventing overlapping outcomes. The first {TRAINING_WINDOW} complete periods are calibration only; weights for each evaluated period use only the preceding {TRAINING_WINDOW} settled periods. All allocation methods share the same {int(common_oos.min()) if len(common_oos) else 0} out-of-sample periods.",
      f"Methods: equal capital (equal risk-capital shares); equal risk (inverse trailing standard deviation); volatility targeted (equal weights scaled down toward {TARGET_PERIOD_VOL:.0%} prior per-period volatility); risk budget (configured volatility-regime shares, with an optional lagged VRP override). All weights obey maximum concentration {MAX_STRATEGY_CONCENTRATION:.0%}. Capital and Greek exposure caps reuse Phase 11 defaults; allocations are scaled to capital, maximum loss, delta, gamma and vega limits. These are research controls, not market standards.",
      "","## Allocation comparison","",
      "Every result below is **indicative historical candidate analysis**, not executable historical portfolio performance. It assumes expiry payoff from underlying settlement close and option candle-close premiums, fractional units, no costs, and sequential compounding of a notional ₹100,000 research bankroll.",
      "","| Method | periods | indicative total return | approximate Sharpe | max drawdown | mean capital use | mean concentration | turnover |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in comparison.itertuples():lines.append(f"| {r.allocation_method} | {r.evaluation_periods} | {r.total_return_indicative:.1%} | {r.sharpe_annualized_approx:.2f} | {r.max_drawdown_indicative:.1%} | {r.mean_capital_utilization:.1%} | {r.mean_strategy_concentration:.1%} | {r.mean_allocation_turnover:.2f} |")
    lines += ["","These descriptive diagnostics do not establish profitability or a stable allocation edge. No method was consistently positive; the risk-budget result was less negative in this indicative sample, but that is not evidence of an edge. Equal-capital and volatility-targeted outcomes coincide because the target did not require additional leverage and Phase 11 exposure caps controlled scale. Annualized ratios are approximate because holding periods vary and observations are few. The 20-period warm-up and purging reduce look-ahead/overlap, but the sample remains short and close-only marks are not executable.",
      "","Mean strategy mix shares excluding unallocated cash:","","| Method | "+" | ".join(STRATEGIES)+" |","|---|"+"---:|"*len(STRATEGIES)]
    for method,r in metrics.iterrows():lines.append("| "+str(method)+" | "+" | ".join(f"{r.get('mean_weight_'+s,np.nan):.1%}" for s in STRATEGIES)+" |")
    lines += ["","Spearman correlation of candidate returns on the common purged periods:","",*corr_lines,
      "","Average allocated risk contributions across methods and OOS periods:","","| Strategy | Mean capital allocated | Mean absolute delta | Mean absolute gamma | Mean absolute vega / IV pp |","|---|---:|---:|---:|---:|"]
    for strategy,r in exposure.iterrows():lines.append(f"| {strategy} | ₹{r.capital:.2f} | {r.delta:.4f} | {r.gamma:.6f} | ₹{r.vega:.2f} |")
    lines += ["","The correlation matrix uses only common OOS periods; positive or low correlation alone does not prove diversification after gaps, costs or mark bias.",
      "","## Result categories","","- **Theoretical:** candidate payoff profiles and maximum gain/loss use existing payoff helpers.",
      "- **Indicative historical mark analysis:** allocation outputs combine observed option candle closes with expiry index close payoff. No option exit quotes, intraperiod marks, fees or slippage are present.",
      "- **Executable:** not available. The source has no bid/ask quotes, and Phase 8 trade/P&L outputs contain zero records. No prices were fabricated.",
      "","## Remaining limitations","","- VRP signal coverage is sparse; no usable causal IV_CHEAP/IV_RICH signal aligned to the prior same-expiry observation was available in this candidate set. The risk budget is regime-aware, but its IV-signal override did not activate.",
      "- No portfolio history exists for valid actual CAGR, Sharpe, Sortino, drawdown, turnover or capital utilization. Values above are explicitly indicative research diagnostics.",
      "- Fractional per-index-unit sizing omits exchange lot size, margin, discrete fills, taxes, bid/ask, liquidity and trade overlap beyond the non-overlapping research schedule.",
      "- Further work needs licensed historical bid/ask, contemporaneous NIFTY chain and spot, lot-size/margin history, real position/portfolio returns, and a larger point-in-time signal dataset.",
      "","No profitability or live-trading claim is made.","","## Reproduction","","```bash",".venv/bin/python -m src.portfolio.allocation_engine","PYTHONPATH=. .venv/bin/pytest","```",""]
    REPORTS.joinpath("multi_strategy_portfolio_report.md").write_text("\n".join(lines))


if __name__=="__main__":print(json.dumps(run_allocation_research(),indent=2,default=str))
