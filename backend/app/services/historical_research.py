"""Workspace-isolated historical feature, IV and walk-forward research."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
from fastapi import HTTPException

from src.evaluation.forecast_metrics import calculate_volatility_metrics
from src.features.build_features import calculate_features
from src.models.garch_model import fit_garch, generate_horizon_forecasts as generate_garch_horizons
from src.models.egarch_model import fit_egarch, generate_horizon_forecasts as generate_egarch_horizons
from src.pricing.black_scholes import black_scholes_price, calculate_greeks
from src.pricing.implied_volatility import calculate_iv
from src.models.ml.volatility_models import FEATURE_COLUMNS, feature_importance, load_ml_inputs, make_estimator

from .workspaces import WORKSPACE_ROOT, _dir, _metadata, _write_metadata

SUPPORTED_MODELS=("Rolling Historical Volatility (20d)","GARCH(1,1)","EGARCH(1,1)","XGBoost")
SUPPORTED_HORIZONS=(1,5,10,20)
MAX_RESEARCH_OPTION_ROWS=100_000


def load_dataset(dataset_id: str, expected_kind: str):
    folder=_dir(dataset_id);meta=_metadata(folder)
    if meta.get("dataset_kind")!=expected_kind:
        raise HTTPException(422,f"Dataset {dataset_id} is {meta.get('dataset_kind')}, expected {expected_kind}")
    if meta.get("status") not in {"VALIDATED_FOR_HISTORICAL_RESEARCH"}:
        raise HTTPException(409,f"Validate {expected_kind} dataset {dataset_id} before historical research")
    if meta.get("source_type")=="huggingface_reference":
        from .hosted_datasets import load_hosted_dataset
        frame,loaded_meta=load_hosted_dataset(meta)
        meta.update(loaded_meta)
        _write_metadata(folder,meta)
        return frame,meta
    path=folder/"validated_dataset.parquet"
    if not path.exists():raise HTTPException(409,"Validated canonical dataset is missing; validate the upload again")
    return pd.read_parquet(path),meta


def compatibility(options_dataset_id: str, underlying_dataset_id: str):
    if options_dataset_id==underlying_dataset_id:
        raise HTTPException(422,"Options and underlying datasets must be distinct uploads")
    options,om=load_dataset(options_dataset_id,"historical_options")
    underlying,um=load_dataset(underlying_dataset_id,"underlying_history")
    osymbols=set(options.underlying.dropna().astype(str).str.upper().unique())
    ssymbols=set(underlying.underlying.dropna().astype(str).str.upper().unique())
    common=sorted(osymbols&ssymbols)
    otz=(om.get("context") or {}).get("timezone","Asia/Kolkata");stz=(um.get("context") or {}).get("timezone","Asia/Kolkata")
    compatible=bool(common) and otz==stz
    warnings=[]
    if not common:warnings.append("Underlying symbols do not match. No observations will be combined.")
    if otz!=stz:warnings.append(f"Timestamp parsing assumptions differ ({otz} vs {stz}); revalidate both uploads with the same timezone before combining them.")
    return {"compatible":compatible,"options_dataset_id":options_dataset_id,"underlying_dataset_id":underlying_dataset_id,
        "options_rows":len(options),"underlying_rows":len(underlying),"options_symbols":sorted(osymbols),"underlying_symbols":sorted(ssymbols),
        "matching_symbols":common,"options_range":[options.timestamp.min().isoformat(),options.timestamp.max().isoformat()],
        "underlying_range":[underlying.timestamp.min().isoformat(),underlying.timestamp.max().isoformat()],
        "options_timestamp_timezone":otz,"underlying_timestamp_timezone":stz,
        "options_sha256":om.get("sha256"),"underlying_sha256":um.get("sha256"),"warnings":warnings}


def preview_features(options_dataset_id: str, underlying_dataset_id: str, assumptions: dict):
    compatible=compatibility(options_dataset_id,underlying_dataset_id)
    if not compatible["compatible"]:raise HTTPException(422,compatible["warnings"])
    chosen=str(assumptions.get("underlying") or "").upper()
    if len(compatible["matching_symbols"])>1 and chosen not in compatible["matching_symbols"]:
        raise HTTPException(422,{"underlying_required":compatible["matching_symbols"]})
    if chosen and chosen not in compatible["matching_symbols"]:
        raise HTTPException(422,{"underlying_not_shared":chosen,"matching_symbols":compatible["matching_symbols"]})
    options,_=load_dataset(options_dataset_id,"historical_options")
    spot,_=load_dataset(underlying_dataset_id,"underlying_history")
    symbols=[chosen] if chosen else compatible["matching_symbols"]
    options=options[options.underlying.astype(str).str.upper().isin(symbols)]
    spot=spot[spot.underlying.astype(str).str.upper().isin(symbols)]
    matched,daily=_prepare_options(options,spot,assumptions)
    feature_columns=[c for c in daily.columns if c not in {"underlying","session_date","Date","close","open","high","low","volume"}]
    option_columns=[c for c in matched.columns if c not in options.columns]
    return {"options_dataset_id":options_dataset_id,"underlying_dataset_id":underlying_dataset_id,
        "backward_only_matching":True,"options_rows":len(options),"matched_rows":int(matched.sync_status.eq("MATCHED_BACKWARD_ASOF").sum()),
        "unmatched_rows":int(matched.sync_status.ne("MATCHED_BACKWARD_ASOF").sum()),"daily_feature_rows":len(daily),
        "daily_features":feature_columns,"option_features":option_columns,"iv_greeks_status":"Calculated in the persisted research run",
        "daily_preview":json.loads(daily.tail(40).to_json(orient="records",date_format="iso",double_precision=6)),
        "synchronized_options_preview":json.loads(matched.head(40).to_json(orient="records",date_format="iso",double_precision=6)),
        "label":"Past-only features preview; IV, Greeks, model forecasts and full outputs are generated and persisted when the research run starts."}


def _session_date(ts, timezone_name):
    return ts.dt.tz_convert(timezone_name).dt.strftime("%Y-%m-%d")


def _daily_market(spot: pd.DataFrame, timezone_name: str):
    frame=spot.copy().sort_values("timestamp")
    frame["session_date"]=_session_date(frame.timestamp,timezone_name)
    agg={"close":"last"}
    if "open" in frame:agg["open"]="first"
    if "high" in frame:agg["high"]="max"
    if "low" in frame:agg["low"]="min"
    if "volume" in frame:agg["volume"]="sum"
    daily=frame.groupby(["underlying","session_date"],as_index=False).agg(agg)
    daily["Date"]=pd.to_datetime(daily.session_date)
    daily=daily.sort_values(["underlying","Date"])
    for _,idx in daily.groupby("underlying").groups.items():
        close=daily.loc[idx,"close"].astype(float)
        lr=np.log(close/close.shift(1))
        daily.loc[idx,"log_return"]=lr.to_numpy()
        for window in (5,10,20,60):
            daily.loc[idx,f"realized_volatility_{window}d"]=(lr.rolling(window,min_periods=window).std(ddof=1)*np.sqrt(252)*100).to_numpy()
        if {"high","low"}.issubset(daily):
            daily.loc[idx,"intraday_range_pct"]=((daily.loc[idx,"high"]-daily.loc[idx,"low"])/close*100).to_numpy()
        if "volume" in daily:
            daily.loc[idx,"volume_change_pct"]=daily.loc[idx,"volume"].pct_change(fill_method=None).to_numpy()*100
    # Map only completed prior-session features to option observations.
    past=daily.copy()
    numeric=[c for c in daily.columns if c.endswith("d") or c in {"log_return","intraday_range_pct","volume_change_pct"}]
    for _,idx in past.groupby("underlying").groups.items():
        past.loc[idx,numeric]=past.loc[idx,numeric].shift(1).to_numpy()
    return daily,past


def _prepare_options(options, spot, assumptions):
    timezone_name=assumptions.get("timezone","Asia/Kolkata")
    max_age=float(assumptions.get("max_spot_age_minutes",5))
    if not np.isfinite(max_age) or max_age<0 or max_age>7*24*60:
        raise HTTPException(422,"max_spot_age_minutes must be between 0 and 10080")
    options=options.copy();spot=spot.copy()
    symbols=set(options.underlying.dropna().astype(str).str.upper())&set(spot.underlying.dropna().astype(str).str.upper())
    options=options[options.underlying.astype(str).str.upper().isin(symbols)].copy()
    spot=spot[spot.underlying.astype(str).str.upper().isin(symbols)].copy()
    if options.empty or spot.empty:raise HTTPException(422,"No matching underlying symbols between the selected datasets")
    options=options.sort_values(["timestamp","underlying"])
    spot=spot.sort_values(["timestamp","underlying"])
    matched=pd.merge_asof(options,spot[["underlying","timestamp","close"]].rename(columns={"timestamp":"spot_timestamp","close":"spot_close"}).sort_values(["spot_timestamp","underlying"]),
        left_on="timestamp",right_on="spot_timestamp",by="underlying",direction="backward",tolerance=pd.Timedelta(minutes=max_age),allow_exact_matches=True)
    matched["spot_age_seconds"]=(matched.timestamp-matched.spot_timestamp).dt.total_seconds()
    matched["sync_status"]=np.where(matched.spot_timestamp.notna(),"MATCHED_BACKWARD_ASOF","UNMATCHED_NO_PRIOR_SPOT_WITHIN_TOLERANCE")
    daily,past=_daily_market(spot,timezone_name)
    matched["session_date"]=_session_date(matched.timestamp,timezone_name)
    past_features=past.drop(columns=["Date","close"],errors="ignore")
    past_features=past_features.rename(columns={c:f"underlying_{c}" for c in past_features.columns if c not in {"underlying","session_date"}})
    matched=matched.merge(past_features,on=["underlying","session_date"],how="left",validate="many_to_one")
    contract=["underlying","expiry","strike","option_type"]
    if "volume" in matched:
        matched=matched.sort_values(contract+["timestamp"])
        matched["volume_change_pct_prior"]=matched.groupby(contract).volume.transform(lambda s:s.pct_change(fill_method=None).shift(1)*100)
    if "open_interest" in matched:
        matched["open_interest_change_pct_prior"]=matched.groupby(contract).open_interest.transform(lambda s:s.pct_change(fill_method=None).shift(1)*100)
    return matched,daily


def _option_analytics(frame, assumptions, options_meta):
    context=options_meta.get("context") or {}
    rate=float(assumptions.get("risk_free_rate",context.get("risk_free_rate",.05)))
    dividend=float(assumptions.get("dividend_yield",context.get("dividend_yield",.01)))
    timezone_name=assumptions.get("timezone",context.get("timezone","Asia/Kolkata"))
    expiry_time=str(assumptions.get("expiry_time",context.get("expiry_time","15:30")))
    basis=assumptions.get("price_basis","market_price")
    if basis not in {"market_price","mid"}:raise HTTPException(422,"price_basis must be market_price or mid")
    for name,val in (("risk_free_rate",rate),("dividend_yield",dividend)):
        if not np.isfinite(val) or not -1<val<1:raise HTTPException(422,f"{name} must be a decimal between -1 and 1")
    if basis=="mid" and not {"bid_price","ask_price"}.issubset(frame.columns):
        raise HTTPException(422,"Select midpoint only when both bid and ask columns are mapped")
    frame=frame.copy()
    if basis=="mid":frame["selected_market_mark"]=(frame.bid_price+frame.ask_price)/2
    else:frame["selected_market_mark"]=frame.market_price if "market_price" in frame else np.nan
    try:clock=pd.Timestamp("1970-01-01T"+expiry_time).time()
    except Exception as exc:raise HTTPException(422,"expiry_time must be a local clock time such as 15:30") from exc
    rows=[]
    for row in frame.itertuples(index=False):
        values=row._asdict(); spot=values.get("spot_close");price=values.get("selected_market_mark");status="VALID";reason=None
        if not np.isfinite(spot) or spot<=0:status="NO_MATCHED_SPOT";reason="No backward-matched underlying spot"
        if status=="VALID" and (not np.isfinite(price) or price<=0):status="INVALID_MARK";reason="No positive selected market mark"
        try:
            local_expiry=pd.Timestamp(values["expiry"]).strftime("%Y-%m-%d")
            expiry_ts=pd.Timestamp(f"{local_expiry} {clock}",tz=timezone_name).tz_convert("UTC")
            years=(expiry_ts-values["timestamp"]).total_seconds()/(365.0*24*3600)
            if years<=0:status="EXPIRED_OR_NONPOSITIVE_MATURITY";reason="Observation timestamp is at or after assumed expiry time"
        except Exception:
            years=np.nan;status="INVALID_EXPIRY";reason="Expiry timestamp cannot be constructed"
        result={**values,"time_to_expiry_years":years,"risk_free_rate_assumption":rate,"dividend_yield_assumption":dividend,
            "expiry_time_assumption":expiry_time,"price_basis":basis,"price_class":"USER_SUPPLIED_INDICATIVE_MARK_NOT_EXECUTABLE" if basis=="market_price" else "USER_SUPPLIED_MID_NOT_EXECUTABLE"}
        if status=="VALID":
            try:
                kind=str(values["option_type"]).lower();strike=float(values["strike"])
                iv=calculate_iv(float(price),float(spot),strike,years,rate,dividend,kind)
                if not np.isfinite(iv) or iv<=0 or iv>5:raise ValueError("Implied volatility outside solver research bounds")
                model_price=black_scholes_price(float(spot),strike,years,rate,iv,kind,dividend)
                greek=calculate_greeks(float(spot),strike,years,rate,iv,dividend)[kind]
                result.update({"implied_volatility":iv,"implied_volatility_pct":iv*100,"theoretical_black_scholes_price":model_price,
                    "delta":greek["delta"],"gamma":greek["gamma"],"theta_per_calendar_day":greek["theta_per_day"],
                    "vega_per_1pct_iv":greek["vega_per_1pct"],"rho_per_1pct":greek["rho_per_1pct"],"iv_status":"VALID"})
            except (ValueError,TypeError,OverflowError,KeyError) as exc:
                status="INVALID_FOR_IV";reason=str(exc)
        result["iv_status"]=result.get("iv_status",status);result["iv_error"]=reason
        rows.append(result)
    out=pd.DataFrame(rows)
    if not out.empty:
        out=out.sort_values(["timestamp","expiry","strike","option_type"])
        out["implied_volatility_change"]=(out.groupby(["underlying","expiry","strike","option_type"]).implied_volatility.diff() if "implied_volatility" in out else np.nan)
        valid=out[out.iv_status.eq("VALID")].copy()
        if not valid.empty:
            valid["abs_moneyness"]=(valid.strike/valid.spot_close-1).abs()
            nearest=valid.sort_values("abs_moneyness").groupby(["timestamp","expiry"],as_index=False).first()
            atm=nearest[["timestamp","expiry","implied_volatility_pct"]].rename(columns={"implied_volatility_pct":"atm_implied_volatility_pct"})
            out=out.merge(atm,on=["timestamp","expiry"],how="left",validate="many_to_one")
            pairs=valid.pivot_table(index=["timestamp","expiry","strike"],columns="option_type",values="implied_volatility_pct",aggfunc="first")
            if {"CALL","PUT"}.issubset(pairs.columns):
                skew=(pairs["PUT"]-pairs["CALL"]).rename("put_call_iv_skew_pp").reset_index()
                out=out.merge(skew,on=["timestamp","expiry","strike"],how="left",validate="many_to_one")
    return out


def _score_forecasts(daily, models, horizons, run_folder):
    run_folder=Path(run_folder);run_folder.mkdir(parents=True,exist_ok=True)
    if not daily.empty and daily.underlying.nunique()>1:
        raise HTTPException(422,"Forecast engine currently requires one matched underlying symbol per run")
    daily=daily.sort_values("Date").drop_duplicates("Date").set_index("Date")
    prices=pd.to_numeric(daily.close,errors="coerce")
    returns=(np.log(prices/prices.shift(1))*100).dropna()
    if returns.index.has_duplicates or not returns.index.is_monotonic_increasing:
        raise HTTPException(422,"Underlying daily returns must have unique chronological dates")
    split=int(len(returns)*.8);train=returns.iloc[:split];test=returns.iloc[split:]
    max_h=max(horizons)
    if len(train)<100 or len(test)<max(2*max_h,20):
        pd.DataFrame(columns=["model","horizon_days","feature","importance"]).to_csv(run_folder/"feature_importance.csv",index=False)
        return pd.DataFrame(columns=["model","forecast_date","horizon_days","forecast_volatility","realized_volatility","realized_start_date","realized_end_date"]),pd.DataFrame(),{"status":"INSUFFICIENT_SAMPLE","training_returns":len(train),"test_returns":len(test),"required_training":100,"required_test_at_least":max(2*max_h,20)}
    origin_positions_by_h={h:list(range(split-1,len(returns)-h+1,h)) for h in horizons}
    origins_by_h={h:[returns.index[i] for i in positions] for h,positions in origin_positions_by_h.items()}
    if not any(origins_by_h.values()):
        pd.DataFrame(columns=["model","horizon_days","feature","importance"]).to_csv(run_folder/"feature_importance.csv",index=False)
        return pd.DataFrame(columns=["model","forecast_date","horizon_days","forecast_volatility","realized_volatility","realized_start_date","realized_end_date"]),pd.DataFrame(),{"status":"INSUFFICIENT_SAMPLE","training_returns":len(train),"test_returns":len(test)}
    forecast_map={};errors=[]
    try:
        if any(m in models for m in ("GARCH(1,1)","EGARCH(1,1)")):
            if "GARCH(1,1)" in models:
                fit=fit_garch(train)
                gh=generate_garch_horizons(fit,train,test,horizons)
                forecast_map["GARCH(1,1)"]=gh
            if "EGARCH(1,1)" in models:
                fit=fit_egarch(train,returns)
                eh=generate_egarch_horizons(fit,[train.index[-1],*test.index],horizons,simulations=2000,seed=20261126)
                forecast_map["EGARCH(1,1)"]=eh
    except Exception as exc:errors.append(f"GARCH/EGARCH estimation failed: {exc}")
    rows=[];importance_rows=[]
    # Existing feature builder provides close-to-close log return and rolling realized volatility.
    for horizon in horizons:
        for origin_idx,origin in zip(origin_positions_by_h[horizon],origins_by_h[horizon]):
            target=returns.iloc[origin_idx+1:origin_idx+1+horizon]
            if len(target)<horizon:continue
            actual=float(np.sqrt(252*np.mean(np.square(target.to_numpy()))))
            if "Rolling Historical Volatility (20d)" in models:
                hist=returns.iloc[:origin_idx+1].tail(20)
                if len(hist)>=20:
                    rows.append({"model":"Rolling Historical Volatility (20d)","forecast_date":origin,"horizon_days":horizon,
                        "forecast_volatility":float(hist.std(ddof=1)*np.sqrt(252)),"realized_volatility":actual,
                        "realized_start_date":target.index[0],"realized_end_date":target.index[-1]})
            for model in ("GARCH(1,1)","EGARCH(1,1)"):
                if model not in forecast_map:continue
                match=forecast_map[model]
                selected=match[(pd.to_datetime(match.forecast_date)==origin)&(match.horizon_days==horizon)]
                if not selected.empty:
                    rows.append({"model":model,"forecast_date":origin,"horizon_days":horizon,
                        "forecast_volatility":float(selected.iloc[0].forecast_volatility),"realized_volatility":actual,
                        "realized_start_date":target.index[0],"realized_end_date":target.index[-1]})
    if "XGBoost" in models:
        try:
            # XGBoost uses the established feature builder and estimator. It is
            # supported only with OHLCV inputs and sufficient matured daily targets.
            if not {"open","high","low","volume"}.issubset(daily.columns):
                errors.append("XGBoost unavailable: underlying upload must map OHLCV fields")
            else:
                model_data=daily.reset_index().rename(columns={"close":"Close","open":"Open","high":"High","low":"Low","volume":"Volume"})
                features_raw=calculate_features(model_data.set_index("Date"))
                tmp=run_folder/"_ml_input.csv";features_raw.to_csv(tmp,index_label="Date")
                features,targets=load_ml_inputs(tmp);tmp.unlink(missing_ok=True)
                for horizon in horizons:
                    target_frame=targets[horizon];h_origins=origins_by_h[horizon];positions=origin_positions_by_h[horizon]
                    if not h_origins:continue
                    first_origin=h_origins[0]
                    training=target_frame.join(features,how="inner")
                    training=training[(training.index<first_origin)&(training.target_end_date<first_origin)&training.target_realized_volatility.notna()&training[FEATURE_COLUMNS].notna().all(axis=1)]
                    if len(training)<100:
                        errors.append(f"XGBoost H{horizon}: only {len(training)} matured training rows; requires 100")
                        continue
                    estimator=make_estimator("XGBoost");estimator.fit(training[FEATURE_COLUMNS],training.target_realized_volatility)
                    importance=feature_importance(estimator,"XGBoost")
                    if importance is not None:
                        importance_rows.extend({"model":"XGBoost","horizon_days":horizon,"feature":feature,"importance":float(value)}
                            for feature,value in zip(FEATURE_COLUMNS,importance))
                    for origin_idx,when in zip(positions,h_origins):
                        if when not in features.index or features.loc[[when],FEATURE_COLUMNS].isna().any().any():continue
                        future=returns.iloc[origin_idx+1:origin_idx+1+horizon]
                        if len(future)<horizon:continue
                        actual=float(np.sqrt(252*np.mean(np.square(future.to_numpy()))))
                        pred=max(float(estimator.predict(features.loc[[when],FEATURE_COLUMNS])[0]),1e-6)
                        rows.append({"model":"XGBoost","forecast_date":when,"horizon_days":horizon,"forecast_volatility":pred,
                            "realized_volatility":actual,"realized_start_date":future.index[0],"realized_end_date":future.index[-1]})
        except Exception as exc:errors.append(f"XGBoost unavailable for this dataset: {exc}")
    forecasts=pd.DataFrame(rows,columns=["model","forecast_date","horizon_days","forecast_volatility","realized_volatility","realized_start_date","realized_end_date"])
    pd.DataFrame(importance_rows,columns=["model","horizon_days","feature","importance"]).to_csv(run_folder/"feature_importance.csv",index=False)
    if forecasts.empty:return forecasts,pd.DataFrame(columns=["model","horizon_days","MAE","RMSE","QLIKE","n_observations","forecast_bias"]),{"status":"INSUFFICIENT_OR_INCOMPATIBLE","training_returns":len(train),"test_returns":len(test),"warnings":errors}
    if (forecasts.forecast_date>=forecasts.realized_start_date).any():raise HTTPException(500,"Look-ahead detected in model forecast origins")
    if forecasts.duplicated(["model","forecast_date","horizon_days"]).any():raise HTTPException(500,"Duplicate model forecast observations")
    metrics=[]
    for (model,horizon),group in forecasts.groupby(["model","horizon_days"],sort=True):
        values=calculate_volatility_metrics(group.realized_volatility,group.forecast_volatility)
        values["forecast_bias"]=float((group.forecast_volatility-group.realized_volatility).mean())
        values["sample_status"]="LIMITED_SAMPLE" if values["n_observations"]<30 else "ADEQUATE_FOR_DESCRIPTIVE_COMPARISON"
        metrics.append({"model":model,"horizon_days":int(horizon),**values})
    limited=metrics and any(row["n_observations"]<30 for row in metrics)
    warnings=errors+( ["At least one model/horizon metric uses fewer than 30 non-overlapping forecast windows; interpret as limited descriptive evidence."] if limited else [])
    return forecasts,pd.DataFrame(metrics),{"status":"COMPLETED","training_returns":len(train),"test_returns":len(test),"training_start":str(train.index.min().date()),"training_end":str(train.index.max().date()),"test_start":str(test.index.min().date()),"test_end":str(test.index.max().date()),"warnings":warnings,"train_fraction":.8,"overlapping_scored_windows":False}


def _safe_csv(frame,path):
    frame.to_csv(path,index=False)


def run_research(options_dataset_id: str, underlying_dataset_id: str, models: list[str], horizons: list[int], assumptions: dict):
    if not models or any(model not in SUPPORTED_MODELS for model in models):
        raise HTTPException(422,{"supported_models":list(SUPPORTED_MODELS)})
    if not horizons or any(int(h) not in SUPPORTED_HORIZONS for h in horizons):
        raise HTTPException(422,{"supported_horizons":list(SUPPORTED_HORIZONS)})
    compat=compatibility(options_dataset_id,underlying_dataset_id)
    if not compat["compatible"]:raise HTTPException(422,compat["warnings"])
    selected_symbol=str(assumptions.get("underlying") or "").upper()
    if len(compat["matching_symbols"])>1 and selected_symbol not in compat["matching_symbols"]:
        raise HTTPException(422,{"underlying_required":compat["matching_symbols"]})
    if selected_symbol and selected_symbol not in compat["matching_symbols"]:
        raise HTTPException(422,{"underlying_not_shared":selected_symbol,"matching_symbols":compat["matching_symbols"]})
    options,om=load_dataset(options_dataset_id,"historical_options")
    spot,um=load_dataset(underlying_dataset_id,"underlying_history")
    if len(options)>MAX_RESEARCH_OPTION_ROWS:raise HTTPException(413,f"Research is limited to {MAX_RESEARCH_OPTION_ROWS:,} option observations per run")
    symbols=[selected_symbol] if selected_symbol else compat["matching_symbols"]
    options=options[options.underlying.astype(str).str.upper().isin(symbols)].copy()
    spot=spot[spot.underlying.astype(str).str.upper().isin(symbols)].copy()
    run_id=str(uuid4());run_folder=_dir(options_dataset_id)/"research_runs"/run_id;run_folder.mkdir(parents=True)
    now=datetime.now(timezone.utc).isoformat()
    meta={"run_id":run_id,"workspace_id":options_dataset_id,"status":"RUNNING","started_at":now,"completed_at":None,"options_dataset_id":options_dataset_id,
        "underlying_dataset_id":underlying_dataset_id,"options_sha256":om.get("sha256"),"underlying_sha256":um.get("sha256"),
        "options_source_id":om.get("source_id"),"options_license_tag":om.get("license_tag"),
        "underlying_source_id":um.get("source_id"),"underlying_license_tag":um.get("license_tag"),
        "options_mapping":om.get("mapping"),"underlying_mapping":um.get("mapping"),"market_assumptions":assumptions,
        "feature_configuration":{"day_count_convention":"ACT/365","daily_sessions":["log_return","annualized realized volatility 5/10/20/60 sessions"],
            "conditional_features":["prior-session intraday range","prior-session volume change","prior-session option volume/open-interest change"],
            "options_features":["historical implied volatility","IV change","observed ATM IV","same-timestamp same-strike put-call IV skew","Black-Scholes Greeks"]},
        "models_requested":models,"horizons_requested":[int(h) for h in horizons],"model_configuration":{"chronological_train_fraction":.8,"scored_windows":"non-overlapping","egarch_simulations":2000,"xgboost_matured_minimum":100},"warnings":[]}
    _write_metadata(run_folder,meta)
    try:
        matched,daily=_prepare_options(options,spot,assumptions)
        sync_counts=matched.sync_status.value_counts().to_dict()
        option_analytics=_option_analytics(matched,assumptions,om)
        forecasts,metrics,forecast_status=_score_forecasts(daily,models,sorted(set(map(int,horizons))),run_folder)
        validation={"options_rows_input":len(options),"spot_rows_input":len(spot),"matched_option_rows":int(matched.sync_status.eq("MATCHED_BACKWARD_ASOF").sum()),
            "option_contract_count":int(options[[c for c in ["underlying","expiry","strike","option_type"] if c in options]].drop_duplicates().shape[0]),
            "available_expiry_count":int(options.expiry.nunique()),
            "unmatched_option_rows":int(matched.sync_status.ne("MATCHED_BACKWARD_ASOF").sum()),"sync_success_rate":float(matched.sync_status.eq("MATCHED_BACKWARD_ASOF").mean()) if len(matched) else 0,
            "max_spot_age_minutes":float(assumptions.get("max_spot_age_minutes",5)),"spot_age_seconds_max":float(matched.spot_age_seconds.max()) if matched.spot_age_seconds.notna().any() else None,
            "invalid_iv_rows":int(option_analytics.iv_status.ne("VALID").sum()) if len(option_analytics) else 0,"valid_iv_rows":int(option_analytics.iv_status.eq("VALID").sum()) if len(option_analytics) else 0,
            "duplicate_rows_removed_options":int(om.get("validation",{}).get("exact_duplicate_rows_removed",0)),"duplicate_rows_removed_spot":int(um.get("validation",{}).get("exact_duplicate_rows_removed",0)),
            "conflicting_duplicate_rows_excluded_options":int(om.get("validation",{}).get("conflicting_duplicate_rows_excluded",0)),
            "conflicting_duplicate_rows_excluded_spot":int(um.get("validation",{}).get("conflicting_duplicate_rows_excluded",0)),
            "options_quality_report":om.get("validation"),"underlying_quality_report":um.get("validation"),
            "options_range":[str(options.timestamp.min()),str(options.timestamp.max())],"underlying_range":[str(spot.timestamp.min()),str(spot.timestamp.max())],
            "matched_symbols":compat["matching_symbols"],"forecast":forecast_status,"synchronization_counts":sync_counts,
            "daily_feature_rows":len(daily),"features_generated":[c for c in daily.columns if c not in {"underlying","session_date","Date","close","open","high","low","volume"}],
            "option_feature_rows":len(option_analytics),"option_feature_columns":[c for c in option_analytics.columns if c not in matched.columns]}
        if validation["unmatched_option_rows"]:meta["warnings"].append(f"{validation['unmatched_option_rows']} option observations had no prior spot within tolerance")
        invalid=option_analytics[option_analytics.iv_status.ne("VALID")]["iv_error"].value_counts(dropna=False).head(20).to_dict() if len(option_analytics) else {}
        validation["invalid_iv_reasons"]={str(k):int(v) for k,v in invalid.items()}
        option_analytics.to_parquet(run_folder/"option_analytics.parquet",index=False)
        valid_iv=option_analytics[option_analytics.iv_status.eq("VALID")].copy()
        if not valid_iv.empty:
            term=valid_iv.groupby(["timestamp","expiry"],as_index=False).agg(
                atm_implied_volatility_pct=("atm_implied_volatility_pct","first"),
                observed_median_iv_pct=("implied_volatility_pct","median"),
                time_to_expiry_years=("time_to_expiry_years","first"))
            term["maturity_days"]=term.time_to_expiry_years*365
        else:term=pd.DataFrame(columns=["timestamp","expiry","atm_implied_volatility_pct","observed_median_iv_pct","time_to_expiry_years","maturity_days"])
        term.to_csv(run_folder/"iv_term_structure.csv",index=False)
        matched.to_parquet(run_folder/"synchronized_options.parquet",index=False)
        daily.to_parquet(run_folder/"underlying_features.parquet",index=False)
        _safe_csv(forecasts,run_folder/"forecasts.csv");_safe_csv(metrics,run_folder/"metrics.csv")
        (run_folder/"validation.json").write_text(json.dumps(validation,indent=2,default=str))
        metric_text=metrics.to_string(index=False) if not metrics.empty else "No supported model produced evaluation rows for the selected sample."
        report=("# Workspace historical research run\n\n"
            f"- Run ID: `{run_id}`\n- Options dataset: `{options_dataset_id}` ({om.get('sha256')})\n"
            f"- Underlying dataset: `{underlying_dataset_id}` ({um.get('sha256')})\n- Status: {forecast_status.get('status')}\n"
            f"- Matched backward-only option rows: {validation['matched_option_rows']:,} / {validation['options_rows_input']:,}\n"
            f"- Valid implied-volatility observations: {validation['valid_iv_rows']:,}\n"
            f"- Pricing: existing Black-Scholes, IV solver and Greeks; option closes/midpoints are indicative and not executable.\n"
            f"- Forecast split: chronological 80/20; scored windows are non-overlapping; future target begins after forecast origin.\n\n"
            "## Metrics\n\n```text\n"+metric_text+"\n```\n\n"
            "## Warnings and limitations\n\n"+("\n".join(f"- {w}" for w in meta['warnings']+forecast_status.get('warnings',[])) or "- No warnings recorded.")+"\n")
        (run_folder/"research_report.md").write_text(report)
        meta.update({"status":"COMPLETED","completed_at":datetime.now(timezone.utc).isoformat(),"validation":validation,
            "forecast_status":forecast_status,"metrics":metrics.to_dict(orient="records"),"artifacts":["metadata.json","validation.json","research_report.md","underlying_features.parquet","synchronized_options.parquet","option_analytics.parquet","iv_term_structure.csv","forecasts.csv","metrics.csv","feature_importance.csv"],"warnings":meta["warnings"]+forecast_status.get("warnings",[])})
        _write_metadata(run_folder,meta)
        return get_run(options_dataset_id,run_id,include_data=True)
    except Exception as exc:
        meta.update({"status":"FAILED","completed_at":datetime.now(timezone.utc).isoformat(),"error":str(exc)})
        _write_metadata(run_folder,meta)
        if isinstance(exc,HTTPException):raise
        raise HTTPException(422,f"Historical research failed: {exc}") from exc


def get_run(dataset_id: str, run_id: str, include_data=False):
    try:UUID(str(run_id))
    except ValueError as exc:raise HTTPException(404,"Research run not found") from exc
    folder=_dir(dataset_id)/"research_runs"/str(run_id)
    if not folder.is_dir():raise HTTPException(404,"Research run not found in this dataset workspace")
    meta=_metadata(folder)
    result={"run":meta}
    if include_data and meta.get("status")=="COMPLETED":
        metrics=pd.read_csv(folder/"metrics.csv") if (folder/"metrics.csv").exists() else pd.DataFrame()
        forecasts=pd.read_csv(folder/"forecasts.csv",parse_dates=["forecast_date","realized_start_date","realized_end_date"]) if (folder/"forecasts.csv").exists() else pd.DataFrame()
        term=pd.read_csv(folder/"iv_term_structure.csv") if (folder/"iv_term_structure.csv").exists() else pd.DataFrame()
        importance=pd.read_csv(folder/"feature_importance.csv") if (folder/"feature_importance.csv").exists() else pd.DataFrame()
        result.update({"metrics":json.loads(metrics.to_json(orient="records",double_precision=8)),"forecasts":json.loads(forecasts.head(2500).to_json(orient="records",date_format="iso",double_precision=8)),"forecasts_truncated":len(forecasts)>2500,
            "option_analytics_preview":json.loads(pd.read_parquet(folder/"option_analytics.parquet").head(1000).to_json(orient="records",date_format="iso",double_precision=8)) if (folder/"option_analytics.parquet").exists() else [],
            "iv_term_structure":json.loads(term.tail(1000).to_json(orient="records",date_format="iso",double_precision=8)),"feature_importance":json.loads(importance.to_json(orient="records",double_precision=8)),
            "result_label":"Historical marks and theoretical prices; not executable performance"})
    return result


def list_runs(dataset_id: str):
    root=_dir(dataset_id)/"research_runs"
    if not root.exists():return []
    output=[]
    for path in sorted(root.iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
        if path.is_dir() and (path/"metadata.json").exists():output.append(_metadata(path))
    return output[:100]
