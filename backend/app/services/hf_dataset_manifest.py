"""Read dataset partition metadata without downloading Parquet partitions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .dataset_files import get_dataset_file

MANIFEST_NAME = "data/processed/options_clean/manifest.json"


def read_manifest() -> dict:
    path = get_dataset_file(MANIFEST_NAME)
    if path is None:
        return {}
    try:
        content = json.loads(Path(path).read_text())
        if content.get("schema_version") != 1 or not isinstance(content.get("partitions"), list):
            raise ValueError("unsupported manifest schema")
        return content
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def partition_entries(start=None, end=None, expiry=None) -> list[dict]:
    entries = read_manifest().get("partitions", [])
    if expiry:
        entries = [item for item in entries if item.get("expiry") == str(expiry)]
    start_ts = pd.Timestamp(start).date() if start else None
    end_ts = pd.Timestamp(end).date() if end else None
    if start_ts or end_ts:
        def overlaps(item):
            first = pd.to_datetime(item.get("min_timestamp"), errors="coerce")
            last = pd.to_datetime(item.get("max_timestamp"), errors="coerce")
            if pd.isna(first) or pd.isna(last):
                return False
            return not ((end_ts and first.date() > end_ts) or (start_ts and last.date() < start_ts))
        entries = [item for item in entries if overlaps(item)]
    return entries
