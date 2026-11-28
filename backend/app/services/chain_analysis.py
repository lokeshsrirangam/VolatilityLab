"""Current-chain analytics wired to VolatilityLab's existing pricing functions."""
from __future__ import annotations

from pathlib import Path
import json

import pandas as pd
from fastapi import HTTPException

from src.pricing.black_scholes import black_scholes_price, calculate_greeks
from src.pricing.implied_volatility import calculate_iv

from .workspaces import _dir, _metadata, _write_metadata, load_valid_chain

MAX_ANALYSIS_ROWS=10_000


def _valuation_time(value):
    try:stamp=pd.Timestamp(value)
    except Exception as exc:raise HTTPException(422,"valuation_datetime must be a valid date/time") from exc
    if stamp.tzinfo is None:stamp=stamp.tz_localize("Asia/Kolkata")
    return stamp.tz_convert("UTC")


def analyze_chain(dataset_id, expiry, price_basis="market_price"):
    if price_basis not in {"market_price","mid"}:raise HTTPException(422,"price_basis must be market_price or mid")
    chain,metadata=load_valid_chain(dataset_id)
    if len(chain)>MAX_ANALYSIS_ROWS:
        raise HTTPException(413,f"Current chain analysis is limited to {MAX_ANALYSIS_ROWS:,} rows")
    context=metadata.get("context") or {}
    mapping=metadata.get("mapping") or {}
    if price_basis=="mid" and not (mapping.get("bid_price") and mapping.get("ask_price")):
        raise HTTPException(422,"Map bid and ask columns before selecting quoted midpoint")
    available=sorted(chain.expiry.dropna().dt.strftime("%Y-%m-%d").unique().tolist()) if "expiry" in chain else []
    selected=expiry or (available[0] if len(available)==1 else None)
    if not selected:raise HTTPException(422,{"expiry_required":True,"available_expiries":available})
    try:selected_day=pd.Timestamp(selected).strftime("%Y-%m-%d")
    except Exception as exc:raise HTTPException(422,"expiry is invalid") from exc
    if selected_day not in available:raise HTTPException(422,{"expiry_not_in_dataset":selected_day,"available_expiries":available})
    chain=chain[chain.expiry.dt.strftime("%Y-%m-%d").eq(selected_day)].copy()
    if chain.empty:raise HTTPException(422,"Selected expiry has no valid chain rows")
    valuation=_valuation_time(context.get("valuation_datetime"))
    try:
        expiry_clock=pd.Timestamp("1970-01-01T"+str(context.get("expiry_time","15:30:00"))).time()
        spot=float(context["spot"]);rate=float(context.get("risk_free_rate",.05));dividend=float(context.get("dividend_yield",.01))
    except Exception as exc:raise HTTPException(422,"Workspace market context is incomplete or invalid") from exc
    expiry_ts=pd.Timestamp(selected_day).tz_localize("Asia/Kolkata")+pd.Timedelta(hours=expiry_clock.hour,minutes=expiry_clock.minute,seconds=expiry_clock.second)
    years=(expiry_ts.tz_convert("UTC")-valuation).total_seconds()/(365.0*24*3600)
    if years<=0:raise HTTPException(422,"Selected expiry must be after the valuation timestamp")
    rows=[];quality={}
    for row in chain.itertuples(index=False):
        option_type=str(row.option_type).lower()
        market_price=float(row.market_price) if pd.notna(row.market_price) else float("nan")
        if price_basis=="mid":
            bid=float(row.bid_price) if pd.notna(row.bid_price) else float("nan")
            ask=float(row.ask_price) if pd.notna(row.ask_price) else float("nan")
            market_price=(bid+ask)/2 if bid>0 and ask>=bid else float("nan")
        result={"underlying":context.get("underlying"),"expiry":selected_day,"strike":float(row.strike),
                "option_type":str(row.option_type),"spot":spot,"time_to_expiry_years":years,
                "uploaded_market_price":float(row.market_price) if pd.notna(row.market_price) else None,
                "bid_price":float(row.bid_price) if hasattr(row,"bid_price") and pd.notna(row.bid_price) else None,
                "ask_price":float(row.ask_price) if hasattr(row,"ask_price") and pd.notna(row.ask_price) else None,
                "price_basis":price_basis,"analysis_status":"VALID","source_id":metadata.get("source_id")}
        try:
            if pd.isna(market_price) or market_price<=0:raise ValueError("Missing or invalid selected market mark")
            iv=calculate_iv(market_price,spot,float(row.strike),years,rate,dividend,option_type)
            theoretical=black_scholes_price(spot,float(row.strike),years,rate,iv,option_type,dividend)
            greek=calculate_greeks(spot,float(row.strike),years,rate,iv,dividend)[option_type]
            result.update({"selected_market_mark":market_price,"black_scholes_model_price":theoretical,
                "implied_volatility":iv,"implied_volatility_pct":iv*100,"delta":greek["delta"],
                "gamma":greek["gamma"],"theta_per_calendar_day":greek["theta_per_day"],
                "vega_per_1pct_iv":greek["vega_per_1pct"],"rho_per_1pct":greek["rho_per_1pct"],
                "price_class":"USER_UPLOADED_MARK_NOT_EXECUTABLE" if price_basis=="market_price" else "USER_UPLOADED_MID_NOT_EXECUTABLE"})
        except (ValueError,TypeError,OverflowError) as exc:
            result.update({"analysis_status":"INVALID_FOR_IV","analysis_error":str(exc),
                           "price_class":"USER_UPLOADED_MARK_NOT_EXECUTABLE"})
            quality[str(exc)]=quality.get(str(exc),0)+1
        rows.append(result)
    result_frame=pd.DataFrame(rows).sort_values(["option_type","strike"])
    valid=int(result_frame.analysis_status.eq("VALID").sum())
    invalid=len(result_frame)-valid
    directory=_dir(dataset_id);result_frame.to_parquet(directory/"chain_analysis.parquet",index=False)
    analysis={"expiry":selected_day,"price_basis":price_basis,"valuation_datetime":valuation.isoformat(),
        "expiry_timestamp_assumption":expiry_ts.isoformat(),"spot":spot,"risk_free_rate":rate,
        "dividend_yield":dividend,"input_rows":len(result_frame),"valid_iv_rows":valid,
        "invalid_for_iv_rows":invalid,"invalid_reasons":quality,
        "result_class":"USER_UPLOADED_MARK_ANALYSIS_NOT_EXECUTABLE","model":"Existing Black-Scholes / IV / Greeks functions"}
    metadata["analysis"]=analysis;_write_metadata(directory,metadata)
    return {"summary":analysis,"available_expiries":available,
            "data":json.loads(result_frame.head(5000).to_json(orient="records",double_precision=8)),
            "truncated":len(result_frame)>5000,
            "label":"IV and Greeks use user-supplied market marks, which are not executable quotes; Black–Scholes values are theoretical. No fill is implied."}
