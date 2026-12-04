"""Run Phase 17's existing engine against filtered project Parquet data."""
from __future__ import annotations
from pathlib import Path
from uuid import UUID
import pandas as pd

from src.backtesting.historical_strategy_backtest import STRATEGIES, run_backtest, get_local_backtest
from .local_parquet_data import ROOT, load_local_parquet
from .dataset_files import get_dataset_file
import pandas as pd

LOCAL_OUTPUT_ROOT=ROOT/"data/processed/local_backtests"


def prepare_local(config):
    loaded=load_local_parquet(start_date=config.get("start_date"),end_date=config.get("end_date"),
        expiry=config.get("expiry_filter"),strike_min=config.get("strike_filter_min"),
        strike_max=config.get("strike_filter_max"),option_type=config.get("option_type_filter","ALL"),
        max_spot_age_seconds=config.get("max_spot_age_seconds",300))
    source_meta={**loaded.metadata,"cleaning_summary":"data/features/options_cleaning_summary.json",
        "options_partition_schema":"timestamp,trading_day,expiry_date,strike,option_type,close,underlying",
        "spot_schema":"timestamp,close,symbol","market_data_source_is_synthetic":False}
    return loaded.options,loaded.spot,source_meta


def local_forecast_data():
    """Read materialized prior-origin forecast columns only; no refitting occurs."""
    path=get_dataset_file("data/features/volatility_forecast_comparison.csv")
    if not path:raise ValueError("Saved project volatility forecasts are unavailable")
    frame=pd.read_csv(path)
    needed={"model","forecast_date","horizon_days","forecast_volatility"}
    if not needed.issubset(frame):raise ValueError("Saved forecast comparison file lacks required origin/model/horizon columns")
    frame=frame[frame.model.isin(["GARCH(1,1)","EGARCH(1,1)"])].copy()
    frame["forecast_date"]=pd.to_datetime(frame.forecast_date,errors="coerce").dt.date
    frame["forecast_volatility"]=pd.to_numeric(frame.forecast_volatility,errors="coerce")
    # Exclude realized targets and scoring columns from the entry-signal path.
    return frame[["model","forecast_date","horizon_days","forecast_volatility"]].dropna(subset=["forecast_date","forecast_volatility"])


def run_local_one(config,prepared=None,forecast_data=None):
    options,spot,source_meta=prepared or prepare_local(config)
    sm={"context":{"timezone":"Asia/Kolkata"},"source_id":"VolatilityLab local NIFTY Parquet","license_tag":"Inherited source metadata; see reports/options_data_quality_report.md"}
    om={"source_id":"data/processed/options_clean","license_tag":"Inherited project data source metadata","source_metadata":source_meta}
    if forecast_data is None and str(config.get("entry_signal","always")).startswith("forecast_"):
        forecast_data=local_forecast_data()
    return run_backtest("LOCAL_PROJECT_PARQUET","LOCAL_PROJECT_NIFTY_SPOT",config,
        options_data=options,spot_data=spot,options_metadata=om,spot_metadata=sm,output_root=LOCAL_OUTPUT_ROOT,
        forecast_data=forecast_data)


def run_local_compare(config,strategies=None):
    selected=list(strategies or STRATEGIES)
    if not selected or any(strategy not in STRATEGIES for strategy in selected):raise ValueError("Unknown strategy in comparison request")
    prepared=prepare_local(config);results=[]
    forecasts=local_forecast_data() if str(config.get("entry_signal","always")).startswith("forecast_") else None
    for strategy in selected:
        run_config={**config,"strategy":strategy}
        try:
            result=run_local_one(run_config,prepared=prepared,forecast_data=forecasts)
            results.append({"run":result["run"],"metrics":result["metrics"],"trade_count":result["trade_count"],"label":result["label"]})
        except (ValueError,KeyError) as exc:
            results.append({"strategy":strategy,"status":"SKIPPED","reason":str(exc),"source_is_synthetic":False})
    return {"comparison":"All requested strategies use the same filtered local Parquet observations, date split, costs, and risk assumptions.",
        "source_metadata":prepared[2],"results":results}


def local_history():
    from .local_parquet_data import local_catalog
    return local_catalog()


def read_local_run(run_id,limit=100,offset=0):
    return get_local_backtest(run_id,limit=limit,offset=offset)


def local_run_folder(run_id):
    try:run_id=str(UUID(str(run_id)))
    except ValueError as exc:raise FileNotFoundError("Local backtest run not found") from exc
    path=LOCAL_OUTPUT_ROOT/run_id
    if not path.is_dir() or not (path/"metadata.json").exists():raise FileNotFoundError("Local backtest run not found")
    return path
