"""Isolated user-upload workspace storage, schema mapping and validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import UUID
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fastapi import HTTPException

ROOT=Path(__file__).resolve().parents[3]
WORKSPACE_ROOT=ROOT/"data/user_workspaces"
MAX_UPLOAD_BYTES=50*1024*1024
MAX_CURRENT_CHAIN_ROWS=100_000
MAX_HISTORICAL_ROWS=200_000
KINDS={"current_chain","historical_options","underlying_history"}

ALIASES={
 "underlying":["underlying","symbol","ticker","instrument"],
 "timestamp":["timestamp","datetime","date","trading_day","quote_time"],
 "expiry":["expiry","expiry_date","expiration","expiration_date"],
 "strike":["strike","strike_price","exercise_price"],
 "option_type":["option_type","right","call_put","cp","ce_pe","type"],
 "market_price":["market_price","option_close","close","ltp","last_traded_price","last","premium","price"],
 "open":["open","open_price"],"high":["high","high_price"],
 "low":["low","low_price"],"close":["close","close_price","spot_close"],
 "volume":["volume","traded_volume"],"open_interest":["open_interest","oi"],
 "bid_price":["bid_price","bid","best_bid"],"ask_price":["ask_price","ask","best_ask"],
 "bid_quantity":["bid_quantity","bid_qty","bid_size"],"ask_quantity":["ask_quantity","ask_qty","ask_size"],
}
OPTION_MAP={"CALL":"CALL","C":"CALL","CE":"CALL","PUT":"PUT","P":"PUT","PE":"PUT"}


def _dir(dataset_id):
    try: UUID(str(dataset_id))
    except ValueError as exc: raise HTTPException(404,"Unknown dataset workspace") from exc
    path=WORKSPACE_ROOT/str(dataset_id)
    if not path.is_dir():
        # Hosted Hugging Face references have stable UUIDs but no copied local
        # source file. Create only a small per-reference metadata folder so
        # saved run artifacts can use the same workspace-isolated layout.
        from .hosted_datasets import hosted_reference
        reference=hosted_reference(str(dataset_id))
        if reference is None:raise HTTPException(404,"Unknown dataset workspace")
        path.mkdir(parents=True,exist_ok=True)
        _write_metadata(path,reference)
    return path


def _metadata(path):
    p=path/"metadata.json"
    if not p.exists():raise HTTPException(404,"Workspace metadata is missing")
    return json.loads(p.read_text())


def _write_metadata(path,data):
    tmp=path/"metadata.json.tmp"
    tmp.write_text(json.dumps(data,indent=2,default=str))
    tmp.replace(path/"metadata.json")


def _preview(path):
    if path.suffix.lower()==".csv":
        columns=list(pd.read_csv(path,nrows=0).columns)
        sample=pd.read_csv(path,nrows=10,low_memory=False)
    else:
        parquet=pq.ParquetFile(path)
        columns=list(parquet.schema_arrow.names)
        try:sample=next(parquet.iter_batches(batch_size=10)).to_pandas()
        except StopIteration:sample=pd.DataFrame(columns=columns)
    return columns,json.loads(sample.to_json(orient="records",date_format="iso",double_precision=6))


def create_upload(filename, dataset_kind, source_id, license_tag, byte_iter):
    if dataset_kind not in KINDS:raise HTTPException(422,f"dataset_kind must be one of {sorted(KINDS)}")
    clean_name=Path(filename.replace("\\","/")).name
    suffix=Path(clean_name).suffix.lower()
    if suffix not in {".csv",".parquet",".pq"}:raise HTTPException(415,"Upload CSV or Parquet files only")
    WORKSPACE_ROOT.mkdir(parents=True,exist_ok=True)
    from uuid import uuid4
    dataset_id=str(uuid4()); directory=WORKSPACE_ROOT/dataset_id;directory.mkdir(parents=False)
    target=directory/("source"+suffix); digest=hashlib.sha256();size=0
    try:
        with target.open("wb") as stream:
            for chunk in byte_iter:
                if not chunk:continue
                size+=len(chunk)
                if size>MAX_UPLOAD_BYTES:raise HTTPException(413,f"Maximum upload size is {MAX_UPLOAD_BYTES//1024//1024} MB")
                digest.update(chunk);stream.write(chunk)
        if size==0:raise HTTPException(400,"Uploaded file is empty")
        columns,preview=_preview(target)
    except Exception:
        import shutil;shutil.rmtree(directory,ignore_errors=True);raise
    normalized={str(c).strip().lower():c for c in columns}
    suggested={canonical:next((normalized[a] for a in aliases if a in normalized),None) for canonical,aliases in ALIASES.items()}
    metadata={"dataset_id":dataset_id,"original_filename":clean_name,"stored_filename":target.name,
        "dataset_kind":dataset_kind,"source_id":source_id or "USER_SUPPLIED_UNSPECIFIED",
        "license_tag":license_tag or "UNSPECIFIED_USER_UPLOAD","uploaded_at":datetime.now(timezone.utc).isoformat(),
        "file_size_bytes":size,"sha256":digest.hexdigest(),"format":suffix.lstrip("."),
        "status":"UPLOADED_NEEDS_SCHEMA_MAPPING","row_count":None,"mapping":None,"context":None}
    _write_metadata(directory,metadata)
    return {"metadata":metadata,"columns":columns,"suggested_mapping":suggested,"preview":preview}


def _read_csv_chunks(path, columns=None, chunk_size=50_000):
    # Chunking keeps historical uploads from being copied wholesale into API memory.
    return pd.read_csv(path,usecols=columns,chunksize=chunk_size,low_memory=False)


def _source_chunks(path, source_columns):
    if path.suffix.lower()==".csv":
        return _read_csv_chunks(path,columns=list(set(source_columns)),chunk_size=50_000)
    parquet=pq.ParquetFile(path)
    def batches():
        for batch in parquet.iter_batches(batch_size=50_000,columns=list(set(source_columns))):
            yield batch.to_pandas()
    return batches()


def _normalize_chunk(raw,mapping,context,kind):
    x=pd.DataFrame(index=raw.index)
    for field,source in mapping.items():
        if source and source in raw:x[field]=raw[source]
    if "underlying" not in x or x.underlying.isna().all():x["underlying"]=context.get("underlying")
    if kind=="current_chain" and ("timestamp" not in x or x.timestamp.isna().all()):
        x["timestamp"]=context.get("valuation_datetime")
    if "expiry" not in x or x.expiry.isna().all():x["expiry"]=context.get("expiry")
    x["underlying"]=x.underlying.astype("string").str.strip().str.upper()
    if "timestamp" in x:
        parsed=pd.to_datetime(x.timestamp,errors="coerce")
        try:
            if parsed.dt.tz is None:
                parsed=parsed.dt.tz_localize(context.get("timezone","Asia/Kolkata"),ambiguous="NaT",nonexistent="NaT")
            x["timestamp"]=parsed.dt.tz_convert("UTC")
        except (AttributeError,TypeError):
            x["timestamp"]=pd.to_datetime(x.timestamp,errors="coerce",utc=True)
    if "expiry" in x:x["expiry"]=pd.to_datetime(x.expiry,errors="coerce",utc=True).dt.normalize()
    for col in ["strike","market_price","bid_price","ask_price","bid_quantity","ask_quantity","volume","open_interest","open","high","low","close"]:
        if col in x:x[col]=pd.to_numeric(x[col],errors="coerce")
    if "option_type" in x:
        x["option_type"]=x.option_type.astype("string").str.strip().str.upper().map(OPTION_MAP)
    reasons=pd.Series("VALID",index=x.index,dtype="string")
    def mark(mask,reason):
        mask=mask.reindex(x.index,fill_value=False).fillna(False)
        reasons.loc[(reasons=="VALID")&mask]=reason
    if "underlying" in x:mark(x.underlying.isna()|x.underlying.astype("string").str.strip().eq(""),"MISSING_UNDERLYING")
    if kind=="underlying_history":
        if "timestamp" in x:mark(x.timestamp.isna(),"INVALID_TIMESTAMP")
        if "close" in x:mark(x.close.isna()|(x.close<=0),"INVALID_CLOSE")
        for col in ["open","high","low"]:
            if col in x:mark(x[col].notna()&(x[col]<=0),f"INVALID_{col.upper()}")
        if {"high","low"}.issubset(x):mark(x.high.notna()&x.low.notna()&(x.high<x.low),"HIGH_BELOW_LOW")
        if {"open","high","low"}.issubset(x):mark(x.open.notna()&x.high.notna()&x.low.notna()&((x.open<x.low)|(x.open>x.high)),"OPEN_OUTSIDE_RANGE")
        if {"close","high","low"}.issubset(x):mark(x.close.notna()&x.high.notna()&x.low.notna()&((x.close<x.low)|(x.close>x.high)),"CLOSE_OUTSIDE_RANGE")
    else:
        if "timestamp" in x:mark(x.timestamp.isna(),"INVALID_TIMESTAMP")
        if "expiry" in x:mark(x.expiry.isna(),"INVALID_EXPIRY")
        if "strike" in x:mark(x.strike.isna()|(x.strike<=0),"INVALID_STRIKE")
        if "option_type" in x:mark(x.option_type.isna(),"INVALID_OPTION_TYPE")
        if "market_price" in x:mark(x.market_price.isna()|(x.market_price<=0),"INVALID_MARKET_PRICE")
        for col in ["open","high","low","close"]:
            if col in x:mark(x[col].isna()|(x[col]<=0),f"INVALID_{col.upper()}")
        if {"high","low"}.issubset(x):mark(x.high.notna()&x.low.notna()&(x.high<x.low),"HIGH_BELOW_LOW")
        if {"open","high","low"}.issubset(x):mark(x.open.notna()&x.high.notna()&x.low.notna()&((x.open<x.low)|(x.open>x.high)),"OPEN_OUTSIDE_RANGE")
        if {"close","high","low"}.issubset(x):mark(x.close.notna()&x.high.notna()&x.low.notna()&((x.close<x.low)|(x.close>x.high)),"CLOSE_OUTSIDE_RANGE")
        if "bid_price" in x or "ask_price" in x:
            bid=x.bid_price if "bid_price" in x else pd.Series(np.nan,index=x.index)
            ask=x.ask_price if "ask_price" in x else pd.Series(np.nan,index=x.index)
            both=bid.notna()&ask.notna()
            mark(both&((bid<=0)|(ask<=0)|(ask<bid)),"INVALID_BID_ASK")
            mark(bid.notna()^ask.notna(),"INCOMPLETE_BID_ASK_PAIR")
        if "bid_quantity" in x:mark(x.bid_quantity.notna()&(x.bid_quantity<0),"NEGATIVE_BID_QUANTITY")
        if "ask_quantity" in x:mark(x.ask_quantity.notna()&(x.ask_quantity<0),"NEGATIVE_ASK_QUANTITY")
        for col in ["volume","open_interest"]:
            if col in x:mark(x[col].notna()&(x[col]<0),f"NEGATIVE_{col.upper()}")
        if "timestamp" in x and "expiry" in x:
            mark(x.timestamp.notna()&x.expiry.notna()&(x.timestamp.dt.date>x.expiry.dt.date),"EXPIRY_BEFORE_OBSERVATION")
    x["quality_reason"]=reasons
    x["data_kind"]=kind
    return x


def validate_mapping(dataset_id,mapping,context):
    directory=_dir(dataset_id);metadata=_metadata(directory)
    kind=metadata["dataset_kind"];path=directory/metadata["stored_filename"]
    columns,_=_preview(path)
    allowed=set(columns)
    mapping={str(k):str(v) if v else None for k,v in mapping.items()}
    invalid={k:v for k,v in mapping.items() if v and v not in allowed}
    if invalid:raise HTTPException(422,{"invalid_mapping_columns":invalid})
    if kind=="current_chain":
        required=["strike","option_type","market_price"]
        if not mapping.get("expiry") and not context.get("expiry"):required.append("expiry")
        if not context.get("underlying"):required.append("underlying")
        if not context.get("valuation_datetime"):required.append("valuation_datetime")
        try:
            spot=float(context.get("spot",0));rate=float(context.get("risk_free_rate",0.05));dividend=float(context.get("dividend_yield",0.01))
            if not np.isfinite(spot) or spot<=0:required.append("positive_spot")
            if not np.isfinite(rate) or not -1<rate<1:required.append("risk_free_rate_between_-1_and_1")
            if not np.isfinite(dividend) or not -1<dividend<1:required.append("dividend_yield_between_-1_and_1")
            valuation=pd.Timestamp(context.get("valuation_datetime"))
            if pd.isna(valuation):required.append("valid_market_context")
        except Exception:required.append("valid_market_context")
        missing=[field for field in required if not mapping.get(field) and field not in {"underlying","valuation_datetime","positive_spot","risk_free_rate_between_-1_and_1","dividend_yield_between_-1_and_1","valid_market_context"}]
        if missing:raise HTTPException(422,{"missing_required_mapping":missing})
        if any(k in required for k in ["underlying","valuation_datetime","positive_spot","risk_free_rate_between_-1_and_1","dividend_yield_between_-1_and_1","valid_market_context"]):
            raise HTTPException(422,{"invalid_market_context":required})
    elif kind=="historical_options":
        required=["timestamp","expiry","strike","option_type"]
        if not (mapping.get("market_price") or (mapping.get("bid_price") and mapping.get("ask_price"))):
            required.append("market_price_or_bid_ask")
        missing=[f for f in required if not mapping.get(f)]
        if missing:raise HTTPException(422,{"missing_required_mapping":missing})
        if not mapping.get("underlying") and not context.get("underlying"):
            raise HTTPException(422,{"missing_underlying":"Map the underlying column or provide the underlying assumption"})
    elif kind=="underlying_history":
        missing=[f for f in ["timestamp","close"] if not mapping.get(f)]
        if missing:raise HTTPException(422,{"missing_required_mapping":missing})
        if not mapping.get("underlying") and not context.get("underlying"):
            raise HTTPException(422,{"missing_underlying":"Map the underlying column or provide the underlying assumption"})

    cols=[v for v in mapping.values() if v]
    counts={};missing_counts={};total=0;sample=[];accepted_current=[];accepted_historical=[];row_count=None;date_min=None;date_max=None
    chunks=_source_chunks(path,cols)
    for chunk in chunks:
        total+=len(chunk)
        if kind=="current_chain" and total>MAX_CURRENT_CHAIN_ROWS:
            raise HTTPException(413,f"Current-chain analysis is limited to {MAX_CURRENT_CHAIN_ROWS:,} rows; upload a filtered chain snapshot")
        if kind!="current_chain" and total>MAX_HISTORICAL_ROWS:
            raise HTTPException(413,f"Historical workspace validation is limited to {MAX_HISTORICAL_ROWS:,} rows per upload in this research increment")
        normalized=_normalize_chunk(chunk,mapping,context,kind)
        if "timestamp" in normalized:
            observed=normalized.timestamp.dropna()
            if not observed.empty:
                date_min=observed.min() if date_min is None else min(date_min,observed.min())
                date_max=observed.max() if date_max is None else max(date_max,observed.max())
        counts.update({k:counts.get(k,0)+int(v) for k,v in normalized.quality_reason.value_counts(dropna=False).items()})
        missing_counts.update({k:missing_counts.get(k,0)+int(v) for k,v in normalized.isna().sum().items()})
        if len(sample)<10:sample.extend(json.loads(normalized.head(10-len(sample)).to_json(orient="records",date_format="iso",double_precision=6)))
        if kind=="current_chain":accepted_current.append(normalized[normalized.quality_reason.eq("VALID")])
        elif kind in {"historical_options","underlying_history"}:accepted_historical.append(normalized[normalized.quality_reason.eq("VALID")])
    row_count=total
    accepted=pd.concat(accepted_current,ignore_index=True) if accepted_current else pd.DataFrame()
    duplicates_removed=0;conflicts=0
    if kind=="current_chain" and not accepted.empty:
        key=[c for c in ["timestamp","expiry","strike","option_type"] if c in accepted]
        if key:
            exact=accepted.duplicated(keep="first")
            duplicates_removed=int(exact.sum());accepted=accepted[~exact]
            repeated=accepted.duplicated(key,keep=False)
            if repeated.any():
                compared=[c for c in ["market_price","bid_price","ask_price"] if c in accepted]
                dup=accepted.loc[repeated].groupby(key,dropna=False)[compared].nunique(dropna=False)
                bad_keys=set(dup.index[dup.gt(1).any(axis=1)].tolist())
                if bad_keys:
                    conflict_mask=accepted.set_index(key).index.isin(bad_keys)
                    conflicts=int(conflict_mask.sum());accepted=accepted.loc[~conflict_mask]
    accepted_dataset=pd.concat(accepted_historical,ignore_index=True) if accepted_historical else pd.DataFrame()
    if kind in {"historical_options","underlying_history"} and not accepted_dataset.empty:
        key=( ["underlying","timestamp","expiry","strike","option_type"] if kind=="historical_options"
              else ["underlying","timestamp"] )
        key=[c for c in key if c in accepted_dataset]
        duplicates_removed=int(accepted_dataset.duplicated(keep="first").sum())
        accepted_dataset=accepted_dataset.drop_duplicates(keep="first")
        repeated=accepted_dataset.duplicated(key,keep=False)
        if repeated.any():
            candidates=( ["market_price","bid_price","ask_price"] if kind=="historical_options"
                         else ["open","high","low","close","volume"] )
            compared=[c for c in candidates if c in accepted_dataset]
            dup=accepted_dataset.loc[repeated].groupby(key,dropna=False)[compared].nunique(dropna=False)
            bad=dup.index[dup.gt(1).any(axis=1)].tolist()
            if bad:
                conflicting=accepted_dataset.set_index(key).index.isin(bad)
                conflicts=int(conflicting.sum());accepted_dataset=accepted_dataset.loc[~conflicting]
    total_invalid=sum(v for k,v in counts.items() if k!="VALID")
    warnings=[]
    if not (mapping.get("bid_price") and mapping.get("ask_price")):warnings.append("No complete bid/ask pair mapped; market prices are user-supplied marks, not executable quotes.")
    if conflicts:warnings.append(f"{conflicts} rows in conflicting duplicate contract keys were excluded.")
    validation={"dataset_id":dataset_id,"dataset_kind":kind,"row_count":row_count,
        "valid_rows":len(accepted) if kind=="current_chain" else len(accepted_dataset) if kind in {"historical_options","underlying_history"} else counts.get("VALID",0),
        "invalid_rows":total_invalid,"quality_counts":counts,"missing_values_by_canonical_field":missing_counts,"exact_duplicate_rows_removed":duplicates_removed,
        "conflicting_duplicate_rows_excluded":conflicts,"warnings":warnings,
        "date_range":[date_min.isoformat(),date_max.isoformat()] if date_min is not None else None,
        "expiry_values":sorted(accepted.expiry.dropna().dt.strftime("%Y-%m-%d").unique().tolist()) if kind=="current_chain" and "expiry" in accepted else [],
        "preview":json.loads(accepted.head(10).to_json(orient="records",date_format="iso",double_precision=6)) if kind=="current_chain" and not accepted.empty else json.loads(accepted_dataset.head(10).to_json(orient="records",date_format="iso",double_precision=6)) if kind in {"historical_options","underlying_history"} and not accepted_dataset.empty else sample,
        "status":"READY_FOR_CURRENT_CHAIN_ANALYSIS" if kind=="current_chain" and not accepted.empty else "VALIDATED_FOR_HISTORICAL_RESEARCH" if kind!="current_chain" and not accepted_dataset.empty else "NO_VALID_CHAIN_ROWS" if kind=="current_chain" else "NO_VALID_HISTORICAL_ROWS"}
    if kind=="current_chain" and not accepted.empty:
        accepted.to_parquet(directory/"validated_chain.parquet",index=False)
    if kind in {"historical_options","underlying_history"} and not accepted_dataset.empty:
        accepted_dataset.to_parquet(directory/"validated_dataset.parquet",index=False)
    metadata.update({"dataset_kind":kind,"status":validation["status"],"row_count":row_count,"mapping":mapping,"context":context,"validation":validation})
    _write_metadata(directory,metadata)
    return validation


def workspace_info(dataset_id):
    directory=_dir(dataset_id);metadata=_metadata(directory)
    public={k:v for k,v in metadata.items() if k not in {"stored_filename"}}
    if metadata.get("source_type")=="huggingface_reference":
        public["columns"]=list((metadata.get("mapping") or {}).values())
        public["preview"]=[]
        public["suggested_mapping"]=metadata.get("mapping") or {}
        return public
    path=directory/metadata["stored_filename"]
    columns,preview=_preview(path)
    normalized={str(c).strip().lower():c for c in columns}
    suggested={canonical:next((normalized[a] for a in aliases if a in normalized),None) for canonical,aliases in ALIASES.items()}
    public.update({"columns":columns,"preview":preview,"suggested_mapping":suggested})
    return public


def load_valid_chain(dataset_id):
    directory=_dir(dataset_id);metadata=_metadata(directory)
    if metadata.get("dataset_kind")!="current_chain" or metadata.get("status")!="READY_FOR_CURRENT_CHAIN_ANALYSIS":
        raise HTTPException(409,"Validate a current-chain dataset before analysis")
    file=directory/"validated_chain.parquet"
    if not file.exists():raise HTTPException(409,"Validated chain data is missing")
    return pd.read_parquet(file),metadata


def list_workspaces():
    if not WORKSPACE_ROOT.exists():return []
    out=[]
    for path in sorted(WORKSPACE_ROOT.iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
        if path.is_dir() and (path/"metadata.json").exists():
            data=_metadata(path);out.append({k:v for k,v in data.items() if k!="stored_filename"})
    return out[:100]
