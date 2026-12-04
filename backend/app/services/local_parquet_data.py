"""Filtered adapter for the project's partitioned cleaned NIFTY Parquet data."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
from .dataset_files import get_dataset_file
from .hf_dataset_manifest import partition_entries, read_manifest

ROOT=Path(__file__).resolve().parents[3]
OPTIONS_ROOT=ROOT/"data/processed/options_clean"
SPOT_PATH=ROOT/"data/raw/index/NIFTY.parquet"
SUMMARY_PATH=ROOT/"data/features/options_cleaning_summary.json"
AUDIT_PATH=ROOT/"data/features/options_cleaning_audit_by_expiry.csv"
MAX_EOD_SNAPSHOTS=100_000
MAX_UNSCOPED_CALENDAR_DAYS=45


def _date(value, name):
    if value in (None, ""): return None
    parsed=pd.to_datetime(value,errors="coerce")
    if pd.isna(parsed): raise ValueError(f"{name} must be a valid ISO date")
    return parsed.date()


def local_catalog():
    manifest=read_manifest()
    spot_path=get_dataset_file("data/raw/index/NIFTY.parquet")
    if not manifest or not spot_path:
        return {"available":False,"reason":"Cleaned options partitions or NIFTY spot Parquet are missing."}
    audit_path=get_dataset_file("data/features/options_cleaning_audit_by_expiry.csv")
    summary_path=get_dataset_file("data/features/options_cleaning_summary.json")
    coverage_path=get_dataset_file("data/features/options_session_coverage.csv")
    audit=pd.read_csv(audit_path) if audit_path else pd.DataFrame()
    summary={}
    if summary_path:
        import json
        summary=json.loads(summary_path.read_text())
    spot_meta=pq.ParquetFile(spot_path).metadata
    spot_file=pq.ParquetFile(spot_path)
    expiries=sorted(item["expiry"] for item in manifest.get("partitions",[]) if item.get("expiry"))
    overlap=pd.read_csv(coverage_path) if coverage_path else pd.DataFrame()
    common=overlap[overlap.has_options.astype(bool)&overlap.has_spot.astype(bool)] if not overlap.empty else pd.DataFrame()
    shared_days=sorted(pd.to_datetime(common.trading_day,errors="coerce").dt.date.dropna().unique()) if len(common) else []
    recommendations=[]
    for item in manifest.get("partitions",[]):
        if not item.get("expiry"):continue
        first=pd.to_datetime(item.get("min_timestamp"),errors="coerce")
        last=pd.to_datetime(item.get("max_timestamp"),errors="coerce")
        if pd.isna(first) or pd.isna(last):continue
        sessions=[day for day in shared_days if first.date()<=day<=last.date()]
        if sessions:
            recommendations.append({"expiry":item["expiry"],"start_date":str(sessions[0]),"end_date":str(sessions[-1]),
                "overlap_sessions":len(sessions),"rows":int(item.get("rows",0))})
    recommended=max((item for item in recommendations if item["overlap_sessions"]>=5),
        key=lambda item:(item["end_date"],item["expiry"]),default=None)
    blocks=[]
    for day in shared_days:
        if not blocks or (day-blocks[-1][-1]).days>30:blocks.append([day])
        else:blocks[-1].append(day)
    active_block=max(blocks,key=lambda block:(len(block),block[-1])) if blocks else []
    return {"available":True,"source":"huggingface_cached_parquet","options_path":"data/processed/options_clean/",
        "manifest_license":manifest.get("license"),
        "spot_path":"data/raw/index/NIFTY.parquet","expiry_count":len(expiries),"expiries":expiries,
        "clean_option_rows":int(summary.get("clean_rows",0)),"raw_rows_scanned_by_cleaner":int(summary.get("raw_rows",0)),
        "option_sessions":int(summary.get("observed_option_days",0)),"spot_options_overlap_sessions":int(len(common)),
        "overlap_start":str(common.trading_day.min()) if len(common) else None,
        "overlap_end":str(common.trading_day.max()) if len(common) else None,
        "robustness_start":str(active_block[0]) if active_block else None,
        "robustness_end":str(active_block[-1]) if active_block else None,
        "recommended_backtest":recommended,
        "options_timestamp_start":str(pd.to_datetime(audit.min_timestamp,errors="coerce").min()) if len(audit) and "min_timestamp" in audit else None,
        "options_timestamp_end":str(pd.to_datetime(audit.max_timestamp,errors="coerce").max()) if len(audit) and "max_timestamp" in audit else None,
        "spot_timestamp_start":str(spot_meta.row_group(0).column(0).statistics.min) if spot_meta.num_row_groups and spot_meta.row_group(0).column(0).statistics else None,
        "spot_timestamp_end":str(spot_meta.row_group(spot_meta.num_row_groups-1).column(0).statistics.max) if spot_meta.num_row_groups and spot_meta.row_group(spot_meta.num_row_groups-1).column(0).statistics else None,
        "call_rows":int(audit.calls.sum()) if len(audit) and "calls" in audit else None,
        "put_rows":int(audit.puts.sum()) if len(audit) and "puts" in audit else None,
        "bid_ask_available":bool(summary.get("bid_ask_available",False)),
        "execution_class":"INDICATIVE_CLOSE_ONLY","spot_row_count":int(spot_meta.num_rows),
        "strike_min":int(audit.strike_min.min()) if len(audit) else None,
        "strike_max":int(audit.strike_max.max()) if len(audit) else None,
        "note":"Close marks only. Date selection filters Parquet row groups; one expiry partition is read at a time and reduced to one latest mark per session/contract."}


@dataclass
class LocalParquetLoad:
    options: pd.DataFrame
    spot: pd.DataFrame
    metadata: dict


def load_local_parquet(start_date=None,end_date=None,expiry=None,strike_min=None,strike_max=None,option_type="ALL",
                       spot_lookback_days=45,max_eod_snapshots=MAX_EOD_SNAPSHOTS,max_spot_age_seconds=300):
    """Load filtered daily option marks and backward-synchronizable spot data.

    Reads one expiry file at a time, pushes timestamp filters into Parquet,
    and reduces intraday records before concatenating them. Spot contains only
    the selected period plus prior sessions needed by past-only features.
    """
    start=_date(start_date,"start_date");end=_date(end_date,"end_date")
    if start and end and start>end:raise ValueError("start_date must be on or before end_date")
    if start and end and not expiry and (end-start).days>MAX_UNSCOPED_CALENDAR_DAYS:
        raise ValueError(f"Select one expiry or limit an all-expiry backtest to {MAX_UNSCOPED_CALENDAR_DAYS} calendar days; broad scans can exceed the hosted service memory limit")
    side=str(option_type or "ALL").upper()
    if side not in {"ALL","CALL","PUT","CE","PE"}:raise ValueError("option_type must be ALL, CALL, PUT, CE, or PE")
    side={"CE":"CALL","PE":"PUT"}.get(side,side)
    if strike_min is not None and strike_max is not None and float(strike_min)>float(strike_max):raise ValueError("strike_min must not exceed strike_max")
    local_partitions=sorted(OPTIONS_ROOT.glob("expiry=*/part-*.parquet")) if OPTIONS_ROOT.is_dir() else []
    if local_partitions:
        entries=[{"expiry":p.parent.name.split("=",1)[-1],"path":str(p)} for p in local_partitions]
        if expiry:
            entries=[item for item in entries if item["expiry"]==str(expiry)]
    else:
        if not read_manifest():raise ValueError("Historical options manifest is unavailable; configure the public dataset or install local data")
        entries=partition_entries(start=start,end=end,expiry=expiry)
    if expiry and not entries:raise ValueError(f"No cleaned Parquet partition for expiry {expiry}")
    if not entries:raise ValueError("No cleaned options Parquet partitions match the selected date range")
    if not expiry and not start and not end:
        raise ValueError("Select an expiry or date range so the service does not fetch the entire options archive")
    # The cleaned partitions use the IANA zone; raw spot uses fixed +05:30.
    start_ts=pd.Timestamp(start.isoformat(),tz="Asia/Kolkata") if start else None
    end_ts=(pd.Timestamp(end.isoformat(),tz="Asia/Kolkata")+pd.Timedelta(days=1)) if end else None
    columns=["timestamp","trading_day","expiry","expiry_date","strike","option_type","close","underlying",
             "ohlc_valid","spot_synchronized","spot_age_seconds"]
    snapshots=[];snapshot_count=0;rows_read=0;rows_quality_filtered=0;files_read=[]
    for entry in entries:
        path=Path(entry["path"]) if local_partitions else get_dataset_file(entry["path"],required=True)
        filters=[]
        if start_ts is not None:filters.append(("timestamp",">=",start_ts))
        if end_ts is not None:filters.append(("timestamp","<",end_ts))
        if strike_min is not None:filters.append(("strike",">=",float(strike_min)))
        if strike_max is not None:filters.append(("strike","<=",float(strike_max)))
        table=pq.read_table(path,columns=columns,filters=filters or None)
        if not table.num_rows:continue
        rows_read+=table.num_rows;frame=table.to_pandas()
        # Cleaned project Parquet stores canonical CALL/PUT values; older local
        # fixtures and raw-derived partitions can still contain CE/PE.
        frame["option_type"]=frame.option_type.astype(str).str.upper().replace({"CE":"CALL","PE":"PUT"})
        if side!="ALL":frame=frame[frame.option_type.eq(side)]
        good=frame.ohlc_valid.fillna(False)&frame.spot_synchronized.fillna(False)&frame.close.notna()&(frame.close>0)
        rows_quality_filtered+=int((~good).sum());frame=frame.loc[good].copy()
        if frame.empty:continue
        # The cleaned source records a backward-only spot match for each bar.
        # Keep end-of-session option marks only, which is the engine's sampling basis.
        frame["session"]=pd.to_datetime(frame.trading_day,errors="coerce").dt.date
        frame=frame.sort_values("timestamp").groupby(["session","expiry_date","strike","option_type"],sort=False,as_index=False).tail(1)
        if len(frame):
            selected_columns=(
                ["timestamp","expiry","expiry_date","strike","option_type","close","underlying","spot_timestamp","spot_close","spot_age_seconds"]
                if "spot_timestamp" in frame else
                ["timestamp","expiry","expiry_date","strike","option_type","close","underlying","spot_age_seconds"]
            )
            selected=frame[selected_columns]
            snapshots.append(selected);snapshot_count+=len(selected)
        files_read.append(entry["path"])
        if snapshot_count>max_eod_snapshots:
            raise ValueError(f"Filtered result exceeds {max_eod_snapshots:,} end-of-session contract rows; narrow the date range or select one expiry")
    if not snapshots:raise ValueError("No options marks match the selected date/expiry/strike/type filters after quality checks")
    options=pd.concat(snapshots,ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    options=options.drop(columns=[c for c in ["spot_timestamp","spot_close","spot_age_seconds"] if c in options])
    options["expiry"]=options.expiry.astype(str)
    options["option_type"]=options.option_type.astype(str).str.upper().map({"CE":"CALL","CALL":"CALL","PE":"PUT","PUT":"PUT"})
    options["underlying"]=options.underlying.astype(str).str.upper()
    spot_start=(pd.Timestamp(start.isoformat())-pd.Timedelta(days=int(spot_lookback_days))).date() if start else None
    spot_start_ts=pd.Timestamp(spot_start.isoformat(),tz="+05:30") if spot_start else None
    spot_end_ts=(pd.Timestamp(end.isoformat(),tz="+05:30")+pd.Timedelta(days=1)) if end else None
    spot_filters=[]
    if spot_start_ts is not None:spot_filters.append(("timestamp",">=",spot_start_ts))
    if spot_end_ts is not None:spot_filters.append(("timestamp","<",spot_end_ts))
    spot_path=SPOT_PATH if SPOT_PATH.is_file() else get_dataset_file("data/raw/index/NIFTY.parquet",required=True)
    sp=pq.read_table(spot_path,columns=["timestamp","close","symbol"],filters=spot_filters or None).to_pandas()
    sp=sp.rename(columns={"symbol":"underlying"}).dropna(subset=["timestamp","close"])
    sp["underlying"]=sp.underlying.astype(str).str.upper()
    # Synchronize each selected option snapshot only to an underlying print at
    # or before that timestamp. No nearest/future match is permitted.
    left=options.sort_values("timestamp").copy()
    right=sp.rename(columns={"timestamp":"spot_timestamp","close":"spot_close"}).sort_values("spot_timestamp")
    left["timestamp"]=pd.to_datetime(left.timestamp,utc=True)
    right["spot_timestamp"]=pd.to_datetime(right.spot_timestamp,utc=True)
    right=right[right.underlying.isin(left.underlying.unique())]
    matched=pd.merge_asof(left,right[["spot_timestamp","spot_close","underlying"]],
        left_on="timestamp",right_on="spot_timestamp",by="underlying",direction="backward",
        tolerance=pd.Timedelta(seconds=float(max_spot_age_seconds)))
    matched["spot_age_seconds"]=(matched.timestamp-matched.spot_timestamp).dt.total_seconds()
    unmatched=int(matched.spot_timestamp.isna().sum())
    max_spot_age=float(matched.spot_age_seconds.max()) if matched.spot_age_seconds.notna().any() else None
    options=matched.dropna(subset=["spot_timestamp","spot_close"]).copy().reset_index(drop=True)
    if options.empty:raise ValueError("No options marks have a prior NIFTY spot print within the configured age tolerance")
    options_first=pd.to_datetime(options.timestamp,utc=True).min();options_last=pd.to_datetime(options.timestamp,utc=True).max()
    meta={"dataset_kind":"local_project_parquet" if local_partitions else "huggingface_cached_parquet","options_source":"data/processed/options_clean/",
        "spot_source":"data/raw/index/NIFTY.parquet","expiry_filter":expiry,"start_date":str(start) if start else None,
        "end_date":str(end) if end else None,"strike_min":strike_min,"strike_max":strike_max,"option_type_filter":side,
        "partition_files_read":files_read,"partition_count_read":len(files_read),"option_rows_read_after_parquet_filters":int(rows_read),
        "invalid_or_unsynchronized_rows_removed":rows_quality_filtered,"end_of_session_contract_marks":len(options),
        "backward_spot_matches":len(options),"unmatched_or_stale_spot_rows":unmatched,
        "spot_tolerance_seconds":float(max_spot_age_seconds),"spot_rows_read":len(sp),"option_timestamp_range":[options_first.isoformat(),options_last.isoformat()],
        "spot_timestamp_range":[pd.to_datetime(sp.timestamp,utc=True).min().isoformat(),pd.to_datetime(sp.timestamp,utc=True).max().isoformat()],
        "max_existing_spot_age_seconds":max_spot_age,"price_basis":"cleaned option candle close; indicative only",
        "bid_ask_available":False,"source_is_synthetic":False}
    return LocalParquetLoad(options=options,spot=sp,metadata=meta)
