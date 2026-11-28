"""Research portfolio risk: Greeks, full repricing scenarios and simulated VaR/ES.

This module accepts explicitly described option positions. The bundled example
is a hypothetical one-unit ATM straddle using observed indicative close marks;
it is not a record of actual holdings or executable quotes.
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

from src.models.merton_jump_diffusion import simulate_merton_terminal
from src.models.monte_carlo import simulate_gbm_terminal
from src.pricing.black_scholes import black_scholes_price, calculate_greeks

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/features"
REPORTS = ROOT / "reports"
POSITIONS_PATH = FEATURES / "portfolio_positions.csv"
GREEKS_PATH = FEATURES / "portfolio_greeks.csv"
SCENARIO_PATH = FEATURES / "portfolio_scenario_results.csv"
VAR_PATH = FEATURES / "portfolio_var_es.csv"
SUMMARY_PATH = FEATURES / "portfolio_risk_summary.csv"
PRICE_SHOCKS = (-10, -5, -2, -1, 0, 1, 2, 5, 10)
VOL_SHOCKS_PP = (-20, -10, -5, 0, 5, 10, 20)
ELAPSED_CALENDAR_DAYS = (0, 1, 5, 10, 20)
N_SIMULATIONS = 10_000
SEED = 20261127
RISK_LIMITS = {"max_scenario_loss": 50_000.0, "max_abs_delta": 50.0,
               "max_abs_gamma": 0.02, "max_abs_vega_per_1pct": 1_000.0,
               "max_capital_usage": 100_000.0}
POSITION_COLUMNS = ["portfolio_id", "position_id", "underlying", "strike", "expiry",
                    "option_type", "quantity", "lot_size", "entry_price", "current_mark",
                    "implied_volatility", "risk_free_rate", "dividend_yield", "time_to_expiry_years",
                    "spot", "mark_type", "position_status", "capital_usage", "as_of_date"]


def validate_positions(positions: pd.DataFrame) -> pd.DataFrame:
    """Validate canonical signed option positions without inferring missing fields."""
    missing = set(POSITION_COLUMNS) - set(positions.columns)
    if missing:
        raise ValueError(f"Missing position fields: {sorted(missing)}")
    p = positions.copy()
    if p.empty:
        raise ValueError("At least one position is required")
    if p.position_id.astype(str).duplicated().any():
        raise ValueError("position_id must be unique")
    p["option_type"] = p.option_type.astype(str).str.lower()
    if not p.option_type.isin(["call", "put"]).all():
        raise ValueError("option_type must be call or put; signed quantity sets long/short")
    for col in ("strike", "quantity", "lot_size", "entry_price", "current_mark", "implied_volatility",
                "risk_free_rate", "dividend_yield", "time_to_expiry_years", "spot"):
        p[col] = pd.to_numeric(p[col], errors="coerce")
    if "capital_usage" not in p:
        p["capital_usage"] = np.nan
    else:
        p["capital_usage"] = pd.to_numeric(p.capital_usage, errors="coerce")
    if (p.strike <= 0).any() or (p.spot <= 0).any() or (p.quantity == 0).any() or (p.lot_size <= 0).any():
        raise ValueError("Strike/spot/lot size must be positive and quantity nonzero")
    if (p.current_mark < 0).any() or (p.entry_price < 0).any() or (p.implied_volatility <= 0).any():
        raise ValueError("Option marks and premiums must be nonnegative; IV must be positive")
    if (p.time_to_expiry_years < 0).any():
        raise ValueError("Time to expiry cannot be negative")
    p["expiry"] = pd.to_datetime(p.expiry, errors="coerce").dt.normalize()
    p["as_of_date"] = pd.to_datetime(p.as_of_date, errors="coerce").dt.normalize()
    if p[["expiry", "as_of_date"]].isna().any().any():
        raise ValueError("expiry and as_of_date must be valid dates")
    if (p.expiry < p.as_of_date).any():
        raise ValueError("Expired positions cannot be marked as live positions")
    required_numeric=["strike","quantity","lot_size","entry_price","current_mark","implied_volatility",
                      "risk_free_rate","dividend_yield","time_to_expiry_years","spot"]
    if not np.isfinite(p[required_numeric].to_numpy()).all():
        raise ValueError("Required position numeric fields must be finite")
    if (p.capital_usage.dropna()<0).any():
        raise ValueError("capital_usage must be nonnegative when supplied")
    return p


def finite_difference_greeks(S, K, T, r, sigma, option_type, q=0.0,
                             spot_bump=None, time_bump=1/3650):
    """Numerical Greeks with the same units as the project's analytical function."""
    if T <= 0:
        raise ValueError("Finite-difference Greeks require positive time to expiry")
    h = spot_bump or max(S * 1e-4, 1e-3)
    v0 = black_scholes_price(S, K, T, r, sigma, option_type, q)
    up = black_scholes_price(S+h, K, T, r, sigma, option_type, q)
    down = black_scholes_price(S-h, K, T, r, sigma, option_type, q)
    delta = (up-down)/(2*h)
    gamma = (up-2*v0+down)/(h*h)
    short_t = max(T-time_bump, 1e-10)
    theta = (black_scholes_price(S,K,short_t,r,sigma,option_type,q)-v0) / ((T-short_t)*365)
    vega = (black_scholes_price(S,K,T,r,sigma+.01,option_type,q)-
            black_scholes_price(S,K,T,r,sigma-.01,option_type,q))/2
    rho = (black_scholes_price(S,K,T,r+.01,sigma,option_type,q)-
           black_scholes_price(S,K,T,r-.01,sigma,option_type,q))/2
    return {"delta":delta,"gamma":gamma,"theta_per_day":theta,
            "vega_per_1pct":vega,"rho_per_1pct":rho}


def historical_var_es(returns, levels=(.95, .99)):
    """Historical VaR/ES from an explicitly supplied portfolio return/P&L series."""
    values = pd.to_numeric(pd.Series(returns), errors="coerce").dropna().to_numpy(float)
    if len(values) == 0:
        return [{"confidence": float(level), "observations": 0, "var_loss": np.nan,
                 "expected_shortfall_loss": np.nan} for level in levels]
    losses = -values
    rows=[]
    for level in levels:
        var=float(np.quantile(losses, level, method="linear"))
        tail=losses[losses >= var]
        rows.append({"confidence":float(level),"observations":len(values),"var_loss":var,
                     "expected_shortfall_loss":float(tail.mean()) if len(tail) else var})
    return rows


def latest_prior_forecast(forecasts, as_of_date, model, horizon_days=1):
    """Select only forecast origins strictly before an observation timestamp's date."""
    f=forecasts.copy()
    f["forecast_date"]=pd.to_datetime(f.forecast_date,errors="coerce").dt.normalize()
    as_of=pd.Timestamp(as_of_date).normalize()
    eligible=f[(f.model==model)&(pd.to_numeric(f.horizon_days,errors="coerce")==int(horizon_days))
               &(f.forecast_date<as_of)].sort_values("forecast_date")
    return None if eligible.empty else eligible.iloc[-1]


def _value(S,K,T,r,sigma,option_type,q):
    if T <= 0:
        return max(S-K,0.0) if option_type == "call" else max(K-S,0.0)
    return black_scholes_price(S,K,T,r,sigma,option_type,q)


def _portfolio_greeks(positions):
    p=validate_positions(positions)
    rows=[]; totals={key:0.0 for key in ("delta","gamma","theta_per_day","vega_per_1pct","rho_per_1pct")}
    for x in p.itertuples(index=False):
        if x.time_to_expiry_years <= 0:
            analytical={key:np.nan for key in totals}; numeric={key:np.nan for key in totals}
        else:
            analytical=calculate_greeks(x.spot,x.strike,x.time_to_expiry_years,x.risk_free_rate,
                                        x.implied_volatility,x.dividend_yield)[x.option_type]
            numeric=finite_difference_greeks(x.spot,x.strike,x.time_to_expiry_years,x.risk_free_rate,
                                              x.implied_volatility,x.option_type,x.dividend_yield)
        scale=x.quantity*x.lot_size
        row={"portfolio_id":x.portfolio_id,"position_id":x.position_id,"underlying":x.underlying,
             "option_type":x.option_type,"strike":x.strike,"expiry":x.expiry.date().isoformat(),
             "quantity":x.quantity,"lot_size":x.lot_size,"signed_units":scale,
             "current_mark":x.current_mark,"mark_type":x.mark_type,
             "position_value":x.current_mark*scale}
        for key in totals:
            row[key]=float(analytical[key]*scale) if np.isfinite(analytical[key]) else np.nan
            row[f"fd_{key}"]=float(numeric[key]*scale) if np.isfinite(numeric[key]) else np.nan
            if np.isfinite(row[key]): totals[key]+=row[key]
        rows.append(row)
    rows.append({"portfolio_id":p.portfolio_id.iloc[0],"position_id":"TOTAL","underlying":"|".join(p.underlying.unique()),
                 "option_type":"PORTFOLIO","strike":np.nan,"expiry":"MULTIPLE" if p.expiry.nunique()>1 else p.expiry.iloc[0].date().isoformat(),
                 "quantity":np.nan,"lot_size":np.nan,"signed_units":np.nan,
                 "current_mark":np.nan,"mark_type":"MIXED","position_value":sum(x.current_mark*x.quantity*x.lot_size for x in p.itertuples())})
    for key,value in totals.items(): rows[-1][key]=value
    for key in totals: rows[-1][f"fd_{key}"]=sum(float(x[f"fd_{key}"]) for x in rows[:-1] if np.isfinite(x.get(f"fd_{key}",np.nan)))
    return pd.DataFrame(rows)


def build_scenario_results(positions, price_shocks=PRICE_SHOCKS, vol_shocks_pp=VOL_SHOCKS_PP,
                           elapsed_days=ELAPSED_CALENDAR_DAYS):
    """Full Black-Scholes revaluation relative to current mark; no Greek P&L is added."""
    p=validate_positions(positions)
    portfolio_id=str(p.portfolio_id.iloc[0]); rows=[]
    for elapsed in elapsed_days:
        group=[]
        for shock in price_shocks:
            for vshock in vol_shocks_pp:
                pos_rows=[]
                for x in p.itertuples(index=False):
                    base=_value(x.spot,x.strike,x.time_to_expiry_years,x.risk_free_rate,
                                x.implied_volatility,x.option_type,x.dividend_yield)
                    t=max(0.0,x.time_to_expiry_years-float(elapsed)/365)
                    scenario_spot=x.spot*(1+float(shock)/100)
                    sigma=max(.0001,x.implied_volatility+float(vshock)/100)
                    val=_value(scenario_spot,x.strike,t,x.risk_free_rate,sigma,x.option_type,x.dividend_yield)
                    pnl=(val-base)*x.quantity*x.lot_size
                    record={"portfolio_id":portfolio_id,"as_of_date":x.as_of_date.date().isoformat(),
                            "position_id":x.position_id,"row_type":"POSITION","underlying":x.underlying,
                            "option_type":x.option_type,"strike":x.strike,"expiry":x.expiry.date().isoformat(),
                            "quantity":x.quantity,"lot_size":x.lot_size,"mark_type":x.mark_type,
                            "price_shock_pct":float(shock),"iv_shock_pp":float(vshock),
                            "elapsed_calendar_days":int(elapsed),"remaining_time_years":t,
                            "scenario_spot":scenario_spot,"scenario_iv":sigma,
                            "current_mark":x.current_mark,"scenario_theoretical_mark":val,
                            "mark_adjusted_scenario_value":x.current_mark+(val-base),"scenario_pnl":pnl,
                            "stress_scenario":bool(abs(shock)>=5 or abs(vshock)>=10)}
                    pos_rows.append(record); rows.append(record)
                pnl_sum=sum(x["scenario_pnl"] for x in pos_rows)
                total={"portfolio_id":portfolio_id,"as_of_date":p.as_of_date.iloc[0].date().isoformat(),
                       "position_id":"TOTAL","row_type":"PORTFOLIO","underlying":"|".join(p.underlying.unique()),
                       "option_type":"PORTFOLIO","strike":np.nan,"expiry":"MULTIPLE" if p.expiry.nunique()>1 else p.expiry.iloc[0].date().isoformat(),
                       "quantity":np.nan,"lot_size":np.nan,"mark_type":"MIXED",
                       "price_shock_pct":float(shock),"iv_shock_pp":float(vshock),"elapsed_calendar_days":int(elapsed),
                       "remaining_time_years":min(max(0,x.time_to_expiry_years-float(elapsed)/365) for x in p.itertuples()),
                       "scenario_spot":float(p.spot.iloc[0])*(1+float(shock)/100),"scenario_iv":np.nan,
                       "current_mark":np.nan,"scenario_theoretical_mark":np.nan,"mark_adjusted_scenario_value":np.nan,
                       "scenario_pnl":pnl_sum,"stress_scenario":bool(abs(shock)>=5 or abs(vshock)>=10)}
                rows.append(total); group.append(total)
    return pd.DataFrame(rows)


def _sample_portfolio():
    """Select latest eligible observed paired ATM marks; position units remain hypothetical."""
    path=FEATURES/"options_chain_snapshots.csv"
    cols=["trading_day","expiry","strike","option_type","spot_close","close","implied_volatility",
          "time_to_expiry_years","iv_greek_status","snapshot_available_at","bid","ask",
          "option_age_seconds","spot_synchronized"]
    d=pd.read_csv(path,usecols=cols)
    d=d[(d.iv_greek_status=="VALID_IV_AND_GREEKS") & d.close.gt(0) & d.implied_volatility.gt(0)
        & d.option_age_seconds.le(300) & d.spot_synchronized.astype(str).str.lower().eq("true")].copy()
    market=pd.read_csv(FEATURES/"nifty_features.csv",usecols=["Date"])
    dates=pd.to_datetime(market.Date,errors="coerce").dropna().dt.normalize()
    candidates=[]
    for (day,expiry),g in d.groupby(["trading_day","expiry"],sort=True):
        horizon=_session_horizon(day,expiry,dates)
        if horizon is None or not 4<=horizon<=8: continue
        spot=float(g.spot_close.median())
        pair=g.pivot_table(index="strike",columns="option_type",values="close",aggfunc="first").dropna()
        if pair.empty: continue
        strike=min(pair.index,key=lambda z:abs(float(z)-spot))
        legs=g[g.strike.eq(strike)]
        if {"CALL","PUT"}.issubset(set(legs.option_type.astype(str).str.upper())):
            candidates.append((pd.Timestamp(day),pd.Timestamp(expiry),float(strike),spot,legs,horizon))
    if not candidates:
        raise RuntimeError("No paired ATM options with 4–8 observed trading sessions to expiry")
    day,expiry,strike,spot,legs,horizon=max(candidates,key=lambda z:z[0])
    forecasts=pd.read_csv(FEATURES/"ml_volatility_oos_forecasts.csv")
    fc=latest_prior_forecast(forecasts,day,"GARCH(1,1)",1)
    refs={"garch_volatility_reference_pct":np.nan if fc is None else float(fc.forecast_volatility)}
    for model,key in [("GARCH(1,1)","garch_volatility_reference_pct"),
                      ("EGARCH(1,1)","egarch_volatility_reference_pct"),
                      ("XGBoost","xgboost_volatility_reference_pct")]:
        mf=latest_prior_forecast(forecasts,day,model,1)
        refs[key]=np.nan if mf is None else float(mf.forecast_volatility)
    rows=[]
    for _,x in legs.iterrows():
        typ=str(x.option_type).lower()
        if typ not in {"call","put"}: continue
        rows.append({"portfolio_id":"illustrative_observed_atm_straddle","position_id":f"{typ.upper()}_{day.date()}",
          "underlying":"NIFTY","strike":strike,"expiry":expiry,"option_type":typ,"quantity":1,"lot_size":1,
          "entry_price":float(x.close),"current_mark":float(x.close),"implied_volatility":float(x.implied_volatility),
          "risk_free_rate":.05,"dividend_yield":.01,"time_to_expiry_years":float(x.time_to_expiry_years),
          "spot":spot,"mark_type":"OBSERVED_INDICATIVE_CANDLE_CLOSE","position_status":"HYPOTHETICAL_RESEARCH_POSITION",
          "capital_usage":float(x.close),"as_of_date":day,"snapshot_timestamp":x.snapshot_available_at,
          "bid":x.bid,"ask":x.ask,"forecast_reference_origin":None if fc is None else fc.forecast_date,
          **refs,"expiry_horizon_sessions":horizon})
    return pd.DataFrame(rows)


def _session_horizon(origin,expiry,calendar):
    ds=pd.DatetimeIndex(pd.to_datetime(pd.Series(calendar),errors="coerce").dropna().dt.normalize().unique()).sort_values()
    positions={x:i for i,x in enumerate(ds)}
    a,b=pd.Timestamp(origin).normalize(),pd.Timestamp(expiry).normalize()
    if a not in positions or b not in positions or b<=a:return None
    return positions[b]-positions[a]


def _scenario_greeks_and_limits(positions,greeks,scenarios):
    p=validate_positions(positions); total=greeks[greeks.position_id=="TOTAL"].iloc[0]
    cap=float(p.capital_usage.sum()) if p.capital_usage.notna().all() else np.nan
    worst=float(scenarios[scenarios.row_type=="PORTFOLIO"].scenario_pnl.min())
    checks=[("max_scenario_loss",max(0,-worst),RISK_LIMITS["max_scenario_loss"]),
            ("max_abs_delta",abs(float(total.delta)),RISK_LIMITS["max_abs_delta"]),
            ("max_abs_gamma",abs(float(total.gamma)),RISK_LIMITS["max_abs_gamma"]),
            ("max_abs_vega_per_1pct",abs(float(total.vega_per_1pct)),RISK_LIMITS["max_abs_vega_per_1pct"]),
            ("max_capital_usage",cap,RISK_LIMITS["max_capital_usage"])]
    rows=[]
    for key,value,limit in checks:
        rows.append({"record_type":"LIMIT_CONTROL","metric":key,"observed_value":value,
                     "configured_limit":limit,"status":"UNAVAILABLE" if not np.isfinite(value) else ("WARNING" if value>limit else "WITHIN_LIMIT"),
                     "note":"Research control only; no order blocking"})
    rows += [{"record_type":"PORTFOLIO_METRIC","metric":k,"observed_value":v,"configured_limit":np.nan,
              "status":"ILLUSTRATIVE_NOT_ACTUAL_HOLDINGS","note":note} for k,v,note in [
        ("worst_grid_scenario_pnl",worst,"Full revaluation across configured finite shock grid"),
        ("capital_usage",cap,"Sum of user-supplied position capital usage; not margin"),
        ("historical_var_95",np.nan,"No actual portfolio return history exists"),
        ("historical_var_99",np.nan,"No actual portfolio return history exists"),
        ("historical_es_95",np.nan,"No actual portfolio return history exists"),
        ("historical_es_99",np.nan,"No actual portfolio return history exists"),
        ("historical_daily_volatility",np.nan,"No actual portfolio return history exists"),
        ("historical_max_drawdown",np.nan,"No actual portfolio return history exists"),
        ("historical_downside_deviation",np.nan,"No actual portfolio return history exists"),
    ]]
    return pd.DataFrame(rows)


def _mc_portfolio_pnl(positions, terminal_spots, elapsed_years=1/365):
    p=validate_positions(positions); result=np.zeros(len(terminal_spots),dtype=float)
    for x in p.itertuples(index=False):
        base=_value(x.spot,x.strike,x.time_to_expiry_years,x.risk_free_rate,x.implied_volatility,x.option_type,x.dividend_yield)
        t=max(0,x.time_to_expiry_years-elapsed_years)
        vals=np.fromiter((_value(float(s),x.strike,t,x.risk_free_rate,x.implied_volatility,x.option_type,x.dividend_yield)
                          for s in terminal_spots),dtype=float,count=len(terminal_spots))
        result+=(vals-base)*x.quantity*x.lot_size
    return result


def _simulate_var_es(positions):
    p=validate_positions(positions); s0=float(p.spot.iloc[0]); iv=float(p.implied_volatility.mean())
    def get_sigma(column):
        if column not in p or not p[column].notna().any():return np.nan
        return float(p[column].dropna().iloc[0]/100)
    garch=get_sigma("garch_volatility_reference_pct")
    egarch=get_sigma("egarch_volatility_reference_pct")
    xgb=get_sigma("xgboost_volatility_reference_pct")
    T=1/252; rows=[]; scenario_defs=[]
    # The existing GBM simulator is used with zero price drift (r=q=0) as a risk distribution.
    scenario_defs.append(("GBM_CURRENT_IV",simulate_gbm_terminal(s0,T,0,0,iv,N_SIMULATIONS,SEED),
                          "Zero-drift GBM; current observed IV held constant"))
    if np.isfinite(garch):
        scenario_defs.append(("GARCH_FORECAST_VOL_GBM",simulate_gbm_terminal(s0,T,0,0,garch,N_SIMULATIONS,SEED+1),
                              "Existing prior-origin GARCH one-step annualized forecast used as GBM sigma"))
        scenario_defs.append(("MERTON_JUMP_DIFFUSION",simulate_merton_terminal(s0,T,0,0,garch,3.0,-.05,.12,
                              n_paths=N_SIMULATIONS,steps=1,seed=SEED+2),
                              "GARCH forecast diffusion; assumed jump intensity 3/year, mean log jump -5%, jump SD 12%"))
    if np.isfinite(egarch):
        scenario_defs.append(("EGARCH_FORECAST_VOL_GBM",simulate_gbm_terminal(s0,T,0,0,egarch,N_SIMULATIONS,SEED+3),
                              "Existing prior-origin EGARCH one-step annualized forecast used as GBM sigma"))
    if np.isfinite(xgb):
        scenario_defs.append(("XGBOOST_FORECAST_VOL_GBM",simulate_gbm_terminal(s0,T,0,0,xgb,N_SIMULATIONS,SEED+4),
                              "Existing prior-origin XGBoost one-step annualized forecast used as GBM sigma"))
    for model,terminal,assumption in scenario_defs:
        pnl=_mc_portfolio_pnl(p,terminal,T)
        for row in historical_var_es(pnl):
            rows.append({"risk_method":"SIMULATED_ONE_SESSION","model":model,"confidence":row["confidence"],
                         "observations":row["observations"],"var_loss":row["var_loss"],
                         "expected_shortfall_loss":row["expected_shortfall_loss"],
                         "mean_pnl":float(np.mean(pnl)),"pnl_std":float(np.std(pnl,ddof=1)),
                         "assumptions":assumption,"seed":SEED})
    for level in (.95,.99):
        rows.append({"risk_method":"HISTORICAL_PORTFOLIO","model":"UNAVAILABLE",
                     "confidence":level,"observations":0,"var_loss":np.nan,"expected_shortfall_loss":np.nan,
                     "mean_pnl":np.nan,"pnl_std":np.nan,"assumptions":"No genuine historical portfolio return series; strategy daily P&L file is empty",
                     "seed":np.nan})
    return pd.DataFrame(rows)


def _make_charts(positions,greeks,scenarios):
    REPORTS.mkdir(parents=True,exist_ok=True)
    portfolio=scenarios[(scenarios.row_type=="PORTFOLIO")&(scenarios.elapsed_calendar_days==1)]
    grid=portfolio.pivot(index="price_shock_pct",columns="iv_shock_pp",values="scenario_pnl")
    fig,ax=plt.subplots(figsize=(10,6)); im=ax.imshow(grid.values,aspect="auto",origin="lower",cmap="RdYlGn")
    ax.set_xticks(range(len(grid.columns)),[f"{x:+g}" for x in grid.columns]);ax.set_yticks(range(len(grid.index)),[f"{x:+g}%" for x in grid.index])
    ax.set(xlabel="Implied-volatility shock (percentage points)",ylabel="Underlying price shock",title="Portfolio full-revaluation P&L — after one calendar day")
    fig.colorbar(im,ax=ax,label="P&L per unit position (₹)");fig.tight_layout();fig.savefig(REPORTS/"portfolio_scenario_heatmap.png",dpi=160);plt.close(fig)
    total=greeks[greeks.position_id=="TOTAL"].iloc[0]
    labels=["Delta","Gamma","Theta/day","Vega/1 IV pp","Rho/1 pp"]
    keys=["delta","gamma","theta_per_day","vega_per_1pct","rho_per_1pct"]
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].bar(labels,[total[k] for k in keys],color=["#3b82f6" if total[k]>=0 else "#ef4444" for k in keys]);axes[0].axhline(0,color="black",lw=.8);axes[0].tick_params(axis="x",rotation=25);axes[0].set_title("Aggregate analytical Greeks")
    pos=greeks[greeks.position_id!="TOTAL"]
    x=np.arange(len(pos));width=.16
    for i,(label,key) in enumerate(zip(labels,keys)):
        axes[1].bar(x+(i-2)*width,pos[key],width,label=label)
    axes[1].set_xticks(x,pos.position_id,rotation=20);axes[1].set_title("Position Greek contribution");axes[1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(REPORTS/"portfolio_greeks_exposure.png",dpi=160);plt.close(fig)
    stress=portfolio[(portfolio.price_shock_pct.abs()>=5)|(portfolio.iv_shock_pp.abs()>=10)].copy()
    stress=stress.sort_values("scenario_pnl").head(12)
    fig,ax=plt.subplots(figsize=(10,5)); labels=[f"S {r.price_shock_pct:+g}% / IV {r.iv_shock_pp:+g}pp" for r in stress.itertuples()]
    ax.barh(labels,stress.scenario_pnl,color=["#ef4444" if x<0 else "#22c55e" for x in stress.scenario_pnl]);ax.axvline(0,color="black",lw=.8)
    ax.set(title="Largest losses among configured stress scenarios",xlabel="Full-revaluation P&L (₹)");fig.tight_layout();fig.savefig(REPORTS/"portfolio_stress_test.png",dpi=160);plt.close(fig)


def run_risk_analysis():
    FEATURES.mkdir(parents=True,exist_ok=True);REPORTS.mkdir(parents=True,exist_ok=True)
    positions=_sample_portfolio();positions=validate_positions(positions)
    positions.to_csv(POSITIONS_PATH,index=False)
    greeks=_portfolio_greeks(positions);greeks.to_csv(GREEKS_PATH,index=False)
    scenarios=build_scenario_results(positions);scenarios.to_csv(SCENARIO_PATH,index=False)
    var_es=_simulate_var_es(positions);var_es.to_csv(VAR_PATH,index=False)
    summary=_scenario_greeks_and_limits(positions,greeks,scenarios);summary.to_csv(SUMMARY_PATH,index=False)
    _make_charts(positions,greeks,scenarios)
    _write_report(positions,greeks,scenarios,var_es,summary)
    return {"portfolio_as_of":str(positions.as_of_date.iloc[0].date()),"positions":len(positions),
            "greek_rows":len(greeks),"scenario_rows":len(scenarios),"mc_rows":len(var_es),
            "worst_scenario_pnl":float(scenarios[scenarios.row_type=="PORTFOLIO"].scenario_pnl.min()),
            "bidask_available":bool(positions[["bid","ask"]].notna().any().any())}


def _write_report(p,greeks,scenarios,var_es,summary):
    total=greeks[greeks.position_id=="TOTAL"].iloc[0]
    port=scenarios[scenarios.row_type=="PORTFOLIO"]
    worst=port.loc[port.scenario_pnl.idxmin()]
    sims=var_es[var_es.risk_method=="SIMULATED_ONE_SESSION"]
    checks=summary[summary.record_type=="LIMIT_CONTROL"]
    fd_errors={key:abs(float(total[key])-float(total[f"fd_{key}"])) for key in
               ("delta","gamma","theta_per_day","vega_per_1pct","rho_per_1pct")}
    lines=["# Phase 11 — Options Portfolio Risk Report","",
      "## Portfolio and provenance","",
      f"The project contains no actual portfolio holdings. For a reproducible demonstration, this report uses a hypothetical one-unit long ATM straddle assembled from the latest eligible paired NIFTY options snapshot ({p.as_of_date.iloc[0].date()}; expiry {p.expiry.iloc[0].date()}). Option closes and IVs are observed indicative marks; quantities and lot size (one underlying unit) are hypothetical. Entry/current marks are set to those observed closes for the illustration. The marks are not executable bid/ask quotes.",
      f"Underlying spot: {p.spot.iloc[0]:.2f}; strike: {p.strike.iloc[0]:.2f}; observed option IVs: {', '.join(f'{r.option_type} {r.implied_volatility:.2%}' for r in p.itertuples())}. Risk-free rate 5% and dividend yield 1% follow the snapshot builder assumptions.",
      "","## Aggregate Greeks","",
      f"Signed position quantity times lot size scales each option Greek. Totals: delta {total.delta:.6f}; gamma {total.gamma:.8f}; theta {total.theta_per_day:.4f} ₹/calendar day; vega {total.vega_per_1pct:.4f} ₹ per 1 IV percentage point; rho {total.rho_per_1pct:.4f} ₹ per 1 rate percentage point.",
      "Aggregate Greek finite-difference check, maximum absolute discrepancy by measure: " + ", ".join(f"{k} {v:.3g}" for k,v in fd_errors.items()) + ".",
      "Delta estimates small spot sensitivity; gamma measures how delta changes with spot; theta estimates one calendar day of time decay; vega measures sensitivity to a 1-point IV move; rho measures sensitivity to a 1-point rate move. They are local approximations and are not added to full-repricing scenario P&L.",
      "","## Scenario and stress results","",
      f"Full Black-Scholes revaluation crosses the configured 9 spot shocks, 7 absolute IV shocks and elapsed calendar-day cases. Worst grid result is ₹{worst.scenario_pnl:.2f} at spot shock {worst.price_shock_pct:+g}%, IV shock {worst.iv_shock_pp:+g} percentage points, with {int(worst.elapsed_calendar_days)} calendar days elapsed. P&L is change from current mark, with the zero-shock/zero-time case anchored at zero. It reprices once and does not add Greek approximations, avoiding double counting. At expiry, marks are intrinsic value and IV shocks no longer affect value.",
      "","## Simulated VaR and Expected Shortfall","",
      "One-session scenario distributions are simulations, not historical outcomes. GBM uses current average IV, zero expected spot drift and the existing GBM terminal simulator. Separate GARCH, EGARCH and XGBoost forecast-volatility scenarios use the latest one-step forecast strictly before the option snapshot date as GBM sigma; each is a prior-origin volatility reference, not a same-date forecast. Merton uses the prior GARCH diffusion volatility plus explicit assumed jump parameters (3 jumps/year, mean log jump −5%, jump SD 12%). All options are repriced with their existing IV held fixed; price distribution and option-mark changes are separate assumptions.",
      "","| Model | Confidence | n | VaR loss | ES loss | Mean P&L |","|---|---:|---:|---:|---:|---:|"]
    for r in sims.itertuples(): lines.append(f"| {r.model} | {r.confidence:.0%} | {r.observations} | ₹{r.var_loss:.2f} | ₹{r.expected_shortfall_loss:.2f} | ₹{r.mean_pnl:.2f} |")
    hist=var_es[var_es.risk_method=="HISTORICAL_PORTFOLIO"]
    lines += ["","VaR is the loss quantile at the stated confidence. Expected Shortfall is the average loss in the tail beyond that quantile and describes severity beyond VaR.",
      "","## Historical risk","",
      f"Historical portfolio VaR/ES, volatility, downside deviation and drawdown are unavailable: there is no portfolio return history. The existing Phase 8 options strategy daily P&L file has {len(pd.read_csv(FEATURES/'options_strategy_daily_pnl.csv')) if (FEATURES/'options_strategy_daily_pnl.csv').exists() else 0} rows. NIFTY spot returns and theoretical/indicative strategy payoffs are not substituted for actual portfolio returns.",
      "","## Research risk controls",""]
    for r in checks.itertuples(): lines.append(f"- {r.metric}: observed {r.observed_value:.6g} vs configured {r.configured_limit:.6g} — **{r.status}** (research warning only).")
    lines += ["","## Limitations and additional requirements","",
      "- Heston's current function returns option price estimates but not terminal path samples, so it is not used to calculate portfolio VaR/ES. GARCH/EGARCH/XGBoost volatility scenarios are one-step forecast-vol GBM distributions, not recursive conditional-variance paths.",
      "- Merton jump parameters are explicit illustrative assumptions, not fitted to a trading strategy or validated as risk-neutral parameters.",
      "- Black-Scholes assumes European exercise and constant volatility/rates/yield. It does not model volatility smile dynamics, discrete dividends, liquidity gaps, margin, bid/ask, fees or execution.",
      "- Professional risk requires actual positions, historical portfolio marks/returns, contemporaneous bid/ask, margin and capital rules, contract lot history, correlated multi-underlying factors, calibrated volatility/jump models and backtested limits.",
      "- No profitability, live execution, or historical portfolio performance is claimed.",
      "","## Reproduction","","```bash",".venv/bin/python -m src.risk.options_portfolio_risk","PYTHONPATH=. .venv/bin/pytest","```",""]
    REPORTS.joinpath("options_portfolio_risk_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    print(json.dumps(run_risk_analysis(),indent=2,default=str))
