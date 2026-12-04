"""Virtual workspace adapters for the existing public HF reference dataset."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pandas as pd
import pyarrow.parquet as pq

from .dataset_files import get_dataset_file
from .hf_dataset_manifest import read_manifest

HOSTED_SOURCE = "huggingface_reference"
TIMEZONE = "Asia/Kolkata"


def _repo_id() -> str:
    return os.environ.get("VOLATILITYLAB_HF_DATASET_ID", "").strip()


def _reference_id(kind: str, key: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"volatilitylab:{_repo_id()}:{kind}:{key}"))


def _shared_days() -> list:
    path = get_dataset_file("data/features/options_session_coverage.csv")
    if path is None:
        return []
    coverage = pd.read_csv(path, usecols=["trading_day", "has_options", "has_spot"])
    paired = coverage[coverage.has_options.astype(bool) & coverage.has_spot.astype(bool)]
    return sorted(pd.to_datetime(paired.trading_day, errors="coerce").dt.date.dropna().unique())


def _expiry_entries(manifest: dict) -> list[dict]:
    entries = [entry for entry in manifest.get("partitions", []) if entry.get("expiry") and entry.get("path")]
    shared = _shared_days()
    for item in entries:
        first = pd.to_datetime(item.get("min_timestamp"), errors="coerce")
        last = pd.to_datetime(item.get("max_timestamp"), errors="coerce")
        lo = first.date() if not pd.isna(first) else None
        hi = last.date() if not pd.isna(last) else None
        item["reference_id"] = _reference_id("options", item["expiry"])
        item["overlap_sessions"] = int(sum(lo <= day <= hi for day in shared)) if lo is not None and hi is not None else 0
    return entries


def hosted_reference(dataset_id: str) -> dict | None:
    """Resolve a deterministic dataset ID without creating or downloading files."""
    repo_id = _repo_id()
    manifest = read_manifest() if repo_id else {}
    if not manifest:
        return None
    if dataset_id == _reference_id("spot", "NIFTY"):
        spot = manifest.get("spot") or {}
        if not spot.get("path"):
            return None
        return _spot_metadata(repo_id, manifest, spot)
    for entry in _expiry_entries(manifest):
        if dataset_id == entry["reference_id"]:
            return _options_metadata(repo_id, manifest, entry)
    return None


def list_hosted_references() -> list[dict]:
    repo_id = _repo_id()
    manifest = read_manifest() if repo_id else {}
    if not manifest:
        return []
    entries = _expiry_entries(manifest)
    # Put the newest expiry with at least five overlapping sessions first. The
    # Historical Research page uses the first available option dataset as its
    # initial selection, so this avoids defaulting to a one-session partition.
    recommended = max((x for x in entries if x["overlap_sessions"] >= 5),
                      key=lambda x: (x.get("max_timestamp", ""), x["expiry"]), default=None)
    ordered = ([recommended] if recommended else []) + [x for x in sorted(entries, key=lambda y: y["expiry"], reverse=True) if x is not recommended]
    output = [_options_metadata(repo_id, manifest, entry) for entry in ordered]
    output.append(_spot_metadata(repo_id, manifest, manifest.get("spot") or {}))
    return output


def _base_metadata(repo_id: str, manifest: dict, dataset_id: str, name: str,
                   kind: str, path: str, row_count: int | None, date_range,
                   mapping: dict, *, expiry: str | None = None) -> dict:
    validation = {"valid_rows": None, "row_count": row_count, "date_range": date_range,
                  "source_rows": row_count, "status": "HOSTED_REFERENCE_NOT_YET_LOADED"}
    return {"dataset_id": dataset_id, "original_filename": name, "stored_filename": None,
            "dataset_kind": kind, "status": "VALIDATED_FOR_HISTORICAL_RESEARCH",
            "source_type": HOSTED_SOURCE, "source_id": repo_id,
            "source_path": path, "license_tag": manifest.get("license", "UNSPECIFIED"),
            "attribution": manifest.get("attribution"), "uploaded_at": None,
            "file_size_bytes": None, "sha256": None, "hash_status": "COMPUTED_WHEN_DATASET_IS_READ",
            "format": "parquet", "row_count": row_count, "expiry": expiry,
            "overlap_sessions": None, "mapping": mapping,
            "context": {"underlying": "NIFTY", "timezone": TIMEZONE},
            "validation": validation, "hosted_repo_id": repo_id}


def _options_metadata(repo_id: str, manifest: dict, entry: dict) -> dict:
    first = pd.to_datetime(entry.get("min_timestamp"), errors="coerce")
    last = pd.to_datetime(entry.get("max_timestamp"), errors="coerce")
    date_range = [str(first.date()), str(last.date())] if not pd.isna(first) and not pd.isna(last) else None
    meta = _base_metadata(repo_id, manifest, entry["reference_id"],
        f"Hosted NIFTY options · expiry {entry['expiry']}", "historical_options",
        entry["path"], int(entry.get("rows", 0)), date_range,
        {"underlying": "underlying", "timestamp": "timestamp", "expiry": "expiry",
         "strike": "strike", "option_type": "option_type", "market_price": "close",
         "volume": "volume", "open_interest": "open_interest"}, expiry=entry["expiry"])
    meta["overlap_sessions"] = entry.get("overlap_sessions", 0)
    meta["validation"]["status"] = "CLEANED_PARQUET_REFERENCE"
    meta["validation"]["valid_rows"] = None
    return meta


def _spot_metadata(repo_id: str, manifest: dict, spot: dict) -> dict:
    return _base_metadata(repo_id, manifest, _reference_id("spot", "NIFTY"),
        "Hosted NIFTY spot · historical Parquet", "underlying_history",
        spot.get("path", "data/raw/index/NIFTY.parquet"), int(spot.get("rows", 0)), None,
        {"underlying": "symbol", "timestamp": "timestamp", "open": "open",
         "high": "high", "low": "low", "close": "close", "volume": "volume"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_hosted_dataset(reference: dict) -> tuple[pd.DataFrame, dict]:
    """Read a selected HF Parquet source into the canonical research schema.

    Options references are one expiry partition, reduced to one valid close mark
    per session and contract. The complete multi-year options archive is never
    loaded into one request.
    """
    path = get_dataset_file(reference["source_path"], required=True)
    meta = dict(reference)
    meta["sha256"] = _sha256(path)
    if meta["dataset_kind"] == "underlying_history":
        columns = ["timestamp", "open", "high", "low", "close", "volume", "symbol"]
        frame = pq.read_table(path, columns=columns).to_pandas()
        frame = frame.rename(columns={"symbol": "underlying"})
        frame["underlying"] = frame.underlying.astype("string").str.upper()
        frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="coerce", utc=True)
        frame = frame.dropna(subset=["timestamp", "close"])
        dates = frame.timestamp.dt.tz_convert(TIMEZONE).dt.date
        meta["validation"] = {**meta.get("validation", {}), "valid_rows": int(len(frame)),
            "date_range": [str(dates.min()), str(dates.max())], "status": "HOSTED_PARQUET_READABLE"}
        return frame, meta

    parquet = pq.ParquetFile(path)
    available = set(parquet.schema_arrow.names)
    wanted = ["timestamp", "trading_day", "expiry", "strike", "option_type", "close",
              "volume", "open_interest", "underlying", "ohlc_valid", "spot_synchronized"]
    columns = [column for column in wanted if column in available]
    frame = pq.read_table(path, columns=columns).to_pandas()
    for quality_column in ("ohlc_valid", "spot_synchronized"):
        if quality_column in frame:
            frame = frame[frame[quality_column].fillna(False)]
    frame = frame.dropna(subset=["timestamp", "expiry", "strike", "option_type", "close"])
    frame = frame[pd.to_numeric(frame.close, errors="coerce").gt(0)].copy()
    frame["option_type"] = frame.option_type.astype(str).str.upper().replace({"CE": "CALL", "PE": "PUT"})
    frame["underlying"] = frame.underlying.astype("string").str.upper()
    frame["timestamp"] = pd.to_datetime(frame.timestamp, errors="coerce", utc=True)
    frame["expiry"] = pd.to_datetime(frame.expiry, errors="coerce", utc=True)
    frame["market_price"] = pd.to_numeric(frame.close, errors="coerce")
    frame["strike"] = pd.to_numeric(frame.strike, errors="coerce")
    frame["session_date"] = pd.to_datetime(frame.trading_day, errors="coerce").dt.date
    frame = frame.dropna(subset=["timestamp", "expiry", "strike", "option_type", "market_price", "session_date"])
    frame = frame.sort_values("timestamp").groupby(
        ["session_date", "expiry", "strike", "option_type"], sort=False, as_index=False).tail(1)
    frame = frame.drop(columns=[c for c in ("ohlc_valid", "spot_synchronized", "session_date") if c in frame])
    if len(frame) > 100_000:
        raise ValueError(f"Selected expiry contains {len(frame):,} end-of-session contract marks; narrow the hosted reference before research")
    dates = frame.timestamp.dt.tz_convert(TIMEZONE).dt.date
    meta["validation"] = {**meta.get("validation", {}), "valid_rows": int(len(frame)),
        "row_count": int(len(frame)), "date_range": [str(dates.min()), str(dates.max())],
        "status": "HOSTED_PARQUET_READABLE", "sampling": "Last valid observed candle close per trading session and contract"}
    return frame.reset_index(drop=True), meta
