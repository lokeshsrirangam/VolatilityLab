"""Build a small index for selective downloads from the VolatilityLab data repo."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OPTIONS_ROOT = ROOT / "data/processed/options_clean"
AUDIT_PATH = ROOT / "data/features/options_cleaning_audit_by_expiry.csv"
SPOT_PATH = ROOT / "data/raw/index/NIFTY.parquet"


def build_manifest() -> Path:
    audit = pd.read_csv(AUDIT_PATH)
    by_expiry = {Path(str(row.source_file)).stem: row for row in audit.itertuples(index=False)}
    partitions = []
    schema = None
    for file in sorted(OPTIONS_ROOT.glob("expiry=*/part-*.parquet")):
        expiry = file.parent.name.split("=", 1)[1]
        parquet = pq.ParquetFile(file)
        if schema is None:
            schema = [
                {"name": field.name, "type": str(field.type), "nullable": field.nullable}
                for field in parquet.schema_arrow
            ]
        audit_row = by_expiry.get(expiry)
        partitions.append({
            "expiry": expiry,
            "path": file.relative_to(ROOT).as_posix(),
            "size_bytes": file.stat().st_size,
            "rows": parquet.metadata.num_rows,
            "min_timestamp": str(audit_row.min_timestamp) if audit_row is not None else None,
            "max_timestamp": str(audit_row.max_timestamp) if audit_row is not None else None,
        })
    if not partitions or not SPOT_PATH.is_file():
        raise FileNotFoundError("Cleaned expiry partitions and NIFTY spot Parquet are required")
    spot = pq.ParquetFile(SPOT_PATH)
    manifest = {
        "schema_version": 1,
        "license": "cc-by-nc-4.0",
        "attribution": "Source dataset: bsakash137/india-index-options-1m (CC-BY-NC-4.0), https://huggingface.co/datasets/bsakash137/india-index-options-1m. Cleaned NIFTY-only derivatives and project-generated features.",
        "source": "https://huggingface.co/datasets/bsakash137/india-index-options-1m",
        "price_basis": "Indicative OHLC candle marks; no historical bid/ask quotes.",
        "options_schema": schema,
        "partitions": partitions,
        "spot": {"path": "data/raw/index/NIFTY.parquet", "size_bytes": SPOT_PATH.stat().st_size,
                 "rows": spot.metadata.num_rows},
    }
    path = OPTIONS_ROOT / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


if __name__ == "__main__":
    result = build_manifest()
    print(f"Wrote {result.relative_to(ROOT)}")
