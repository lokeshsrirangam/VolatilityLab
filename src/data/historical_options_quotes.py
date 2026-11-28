"""Provider-neutral historical options quote schema and quality gate.

No provider endpoint or credential is assumed. Adapters convert licensed vendor
files into the canonical schema; only verified rows are written to the quote
archive. Synthetic examples belong exclusively in tests.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
QUOTE_ROOT = ROOT / "data/processed/historical_options_quotes"
FEATURES = ROOT / "data/features"
REPORTS = ROOT / "reports"

CANONICAL_COLUMNS = [
    "exchange", "underlying", "timestamp", "expiry", "strike", "option_type",
    "bid_price", "ask_price", "bid_quantity", "ask_quantity",
    "last_traded_price", "volume", "open_interest", "contract_id", "source_id",
    "source_file", "source_record_id", "source_timestamp", "ingested_at",
    "license_tag",
]
CONTRACT_FIELDS = ["exchange", "underlying", "expiry", "strike", "option_type"]
QUOTE_KEY = ["contract_id", "timestamp", "source_id"]
OPTION_MAP = {"CE": "CALL", "CALL": "CALL", "PE": "PUT", "PUT": "PUT"}


def canonical_contract_id(exchange, underlying, expiry, strike, option_type):
    """Stable cross-provider contract key; exchange/underlying kept explicit."""
    strike = float(strike)
    if not np.isfinite(strike) or strike <= 0:
        raise ValueError("strike must be finite and positive")
    side = OPTION_MAP.get(str(option_type).strip().upper())
    if side is None:
        raise ValueError("option_type must identify CALL/PUT or CE/PE")
    return "|".join((str(exchange).strip().upper(), str(underlying).strip().upper(),
                     pd.Timestamp(expiry).strftime("%Y-%m-%d"), f"{strike:g}", side))


class HistoricalQuoteAdapter(ABC):
    """Adapter boundary: map a licensed source file/frame to canonical rows."""
    @abstractmethod
    def read(self, source, *, source_id, column_map, license_tag=None):
        """Return the adapter's source frame. Does not download from a vendor."""

    def normalize(self, source, *, source_id, column_map, license_tag=None,
                  exchange="NSE", ingested_at=None):
        raw = self.read(source, source_id=source_id, column_map=column_map,
                        license_tag=license_tag)
        # column_map maps canonical field -> source column; no implicit vendor aliases.
        out = pd.DataFrame(index=raw.index)
        for field in CANONICAL_COLUMNS:
            source_col = column_map.get(field)
            out[field] = raw[source_col] if source_col and source_col in raw else pd.NA
        if out["exchange"].isna().all():
            out["exchange"] = exchange
        out["source_id"] = source_id
        out["source_file"] = str(source) if isinstance(source, (str, Path)) else "in_memory_source"
        out["source_record_id"] = raw.index.astype(str)
        out["license_tag"] = license_tag
        now = pd.Timestamp.now(tz="UTC") if ingested_at is None else pd.Timestamp(ingested_at)
        out["ingested_at"] = now
        return out[CANONICAL_COLUMNS]


class DelimitedQuoteAdapter(HistoricalQuoteAdapter):
    """Generic CSV/TSV adapter; vendor format must be explicitly mapped."""
    def read(self, source, *, source_id, column_map, license_tag=None):
        if isinstance(source, pd.DataFrame):
            return source.copy()
        return pd.read_csv(source, sep=None, engine="python")


def _normalize_types(frame):
    x = frame.copy()
    for col in CANONICAL_COLUMNS:
        if col not in x:
            x[col] = pd.NA
    x = x[CANONICAL_COLUMNS]
    x["timestamp"] = pd.to_datetime(x.timestamp, errors="coerce", utc=True)
    x["source_timestamp"] = pd.to_datetime(x.source_timestamp, errors="coerce", utc=True)
    x["ingested_at"] = pd.to_datetime(x.ingested_at, errors="coerce", utc=True)
    x["expiry"] = pd.to_datetime(x.expiry, errors="coerce").dt.normalize()
    x["strike"] = pd.to_numeric(x.strike, errors="coerce")
    for col in ["bid_price", "ask_price", "bid_quantity", "ask_quantity",
                "last_traded_price", "volume", "open_interest"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for col in ["exchange", "underlying", "source_id", "contract_id"]:
        x[col] = x[col].astype("string").str.strip()
    x["exchange"] = x.exchange.str.upper()
    x["underlying"] = x.underlying.str.upper()
    x["option_type"] = x.option_type.astype("string").str.strip().str.upper().map(OPTION_MAP)
    return x


def validate_quotes(frame, *, max_quote_age="5min", reference_time=None):
    """Validate rows, collapse exact duplicates, quarantine conflicting keys.

    When reference_time is supplied, rows older than max_quote_age at that
    point-in-time are marked stale. Historical datasets without a single
    reference clock retain rows and receive age=None; execution applies its own
    as-of freshness check.
    """
    x = _normalize_types(frame)
    x["expected_contract_id"] = [
        canonical_contract_id(e, u, exp, k, typ) if pd.notna(e) and pd.notna(u)
        and pd.notna(exp) and pd.notna(k) and pd.notna(typ) else pd.NA
        for e, u, exp, k, typ in zip(x.exchange, x.underlying, x.expiry, x.strike, x.option_type)
    ]
    x["contract_id_valid"] = x.contract_id.eq(x.expected_contract_id)
    x["quote_age_seconds"] = np.nan
    if reference_time is not None:
        reference = pd.Timestamp(reference_time)
        if reference.tzinfo is None:
            reference = reference.tz_localize("UTC")
        reference = reference.tz_convert("UTC")
        x["quote_age_seconds"] = (reference - x.timestamp).dt.total_seconds()
    max_age = pd.Timedelta(max_quote_age).total_seconds()
    x["quality_reason"] = "VALID"
    checks = [
        (x.timestamp.isna(), "INVALID_TIMESTAMP"),
        (x.expected_contract_id.isna(), "INVALID_CONTRACT_FIELDS"),
        (~x.contract_id_valid, "CONTRACT_ID_MISMATCH"),
        (x.bid_price.isna() | (x.bid_price <= 0), "BID_NOT_POSITIVE"),
        (x.ask_price.isna() | (x.ask_price <= 0), "ASK_NOT_POSITIVE"),
        (x.ask_price.lt(x.bid_price) & x.ask_price.notna() & x.bid_price.notna(), "CROSSED_MARKET"),
        (x.bid_quantity.lt(0) | x.ask_quantity.lt(0), "NEGATIVE_QUOTE_SIZE"),
        (x.volume.lt(0) | x.open_interest.lt(0), "NEGATIVE_VOLUME_OR_OI"),
        (x.quote_age_seconds < 0, "FUTURE_TIMESTAMP"),
        (x.quote_age_seconds > max_age, "STALE_QUOTE"),
    ]
    for mask, reason in checks:
        x.loc[(x.quality_reason == "VALID") & mask.fillna(False), "quality_reason"] = reason

    # Exact repeated quote rows: keep the earliest source-record id deterministically.
    dedup_cols = [c for c in CANONICAL_COLUMNS if c not in {"source_record_id", "ingested_at"}]
    exact_dup = x.duplicated(dedup_cols, keep=False)
    x["exact_duplicate"] = exact_dup
    x["duplicate_extra"] = False
    ordered = x.sort_values(["source_record_id", "ingested_at"], kind="stable", na_position="last")
    exact_keep_idx = ordered.drop_duplicates(dedup_cols, keep="first").index
    x.loc[exact_dup & ~x.index.isin(exact_keep_idx), "duplicate_extra"] = True

    valid_key = x["quality_reason"].eq("VALID") & ~x.duplicate_extra
    distinct = x.loc[valid_key]
    conflicting_keys = set()
    for key, group in distinct.groupby(QUOTE_KEY, dropna=False, sort=False):
        if len(group) > 1:
            compared = group[["bid_price", "ask_price", "bid_quantity", "ask_quantity",
                              "last_traded_price", "volume", "open_interest"]].astype("string")
            if len(compared.drop_duplicates()) > 1:
                conflicting_keys.add(key)
    if conflicting_keys:
        is_conflict = x.apply(lambda r: (r.contract_id, r.timestamp, r.source_id) in conflicting_keys, axis=1)
        x.loc[is_conflict & x.quality_reason.eq("VALID"), "quality_reason"] = "CONFLICTING_DUPLICATE_QUARANTINED"

    accepted = x[x.quality_reason.eq("VALID") & ~x.duplicate_extra].copy()
    # Exact duplicate extra rows excluded from accepted but not mislabeled as quote-quality failures.
    quarantine = x[~x.quality_reason.eq("VALID")].copy()
    stats = {
        "input_rows": len(x), "accepted_rows": len(accepted),
        "quarantined_rows": int((~x.quality_reason.eq("VALID")).sum()),
        "exact_duplicate_extra_rows": int(x.duplicate_extra.sum()),
        "conflicting_key_groups": len(conflicting_keys),
        "missing_bid_rows": int(x.bid_price.isna().sum()),
        "missing_ask_rows": int(x.ask_price.isna().sum()),
        "missing_bid_quantity_rows": int(x.bid_quantity.isna().sum()),
        "missing_ask_quantity_rows": int(x.ask_quantity.isna().sum()),
        "source_ids": int(x.source_id.nunique(dropna=True)),
        "quote_start_utc": x.timestamp.min(), "quote_end_utc": x.timestamp.max(),
    }
    counts = x.groupby("quality_reason", dropna=False).size().rename("rows").reset_index()
    return accepted[CANONICAL_COLUMNS], quarantine, counts, stats


def quote_coverage(accepted):
    cols = ["source_id", "exchange", "underlying", "expiry", "option_type"]
    if accepted.empty:
        return pd.DataFrame(columns=cols + ["contracts", "quotes", "first_timestamp", "last_timestamp"])
    x = _normalize_types(accepted)
    return x.groupby(cols, dropna=False).agg(
        contracts=("contract_id", "nunique"), quotes=("contract_id", "size"),
        first_timestamp=("timestamp", "min"), last_timestamp=("timestamp", "max")
    ).reset_index()


def write_empty_execution_outputs():
    FEATURES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=["trade_id", "strategy", "contract_id", "entry_timestamp", "exit_timestamp",
                          "side", "requested_contracts", "filled_contracts", "entry_fill", "exit_fill",
                          "gross_pnl", "transaction_cost", "net_pnl", "execution_status", "source_id"]
                 ).to_csv(FEATURES / "executable_strategy_trades.csv", index=False)
    pd.DataFrame(columns=["date", "portfolio_id", "gross_pnl", "transaction_cost", "net_pnl", "equity",
                          "margin", "capital_utilization", "execution_status"]
                 ).to_csv(FEATURES / "executable_portfolio_returns.csv", index=False)
    pd.DataFrame([{"result_class": "NOT_RUN_NO_GENUINE_BID_ASK_QUOTES", "strategy": s,
                   "number_of_trades": 0, "metrics_status": "NOT_COMPUTABLE_NO_EXECUTABLE_TRADES"}
                  for s in ["long_call", "long_put", "long_straddle", "long_strangle", "iron_condor"]
                 ]).to_csv(FEATURES / "executable_strategy_metrics.csv", index=False)


def inspect_local_quote_coverage():
    """Audit existing local quote inputs and write Phase 13 status artifacts."""
    QUOTE_ROOT.mkdir(parents=True, exist_ok=True)
    # The archive is empty unless populated by a licensed, documented adapter.
    # Only source imports are ingested; generated canonical/quarantine files are
    # outputs and must not be re-read as fresh vendor input on reruns.
    files = sorted(p for p in QUOTE_ROOT.glob("*") if p.is_file()
                   and p.name not in {"quotes.parquet", "quarantine.parquet"}
                   and p.suffix.lower() in {".csv", ".parquet"})
    quote_frames = []
    for path in files:
        d = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        quote_frames.append(d)
    if quote_frames:
        incoming = pd.concat(quote_frames, ignore_index=True)
        accepted, quarantine, counts, stats = validate_quotes(incoming)
        if len(accepted):
            accepted.to_parquet(QUOTE_ROOT / "quotes.parquet", index=False)
        if len(quarantine):
            quarantine.to_parquet(QUOTE_ROOT / "quarantine.parquet", index=False)
    else:
        stats = {"input_rows": 0, "accepted_rows": 0, "quarantined_rows": 0,
                 "exact_duplicate_extra_rows": 0, "conflicting_key_groups": 0,
                 "missing_bid_rows": 0, "missing_ask_rows": 0,
                 "missing_bid_quantity_rows": 0, "missing_ask_quantity_rows": 0,
                 "source_ids": 0, "quote_start_utc": None, "quote_end_utc": None}
        counts = pd.DataFrame([{"quality_reason":"NO_GENUINE_QUOTE_FILES_FOUND", "rows":0}])
    FEATURES.mkdir(parents=True, exist_ok=True)
    counts.to_csv(FEATURES / "options_quote_quality.csv", index=False)
    write_empty_execution_outputs()
    raw = sorted((ROOT / "data/raw/options/NIFTY").glob("*.parquet"))
    clean_paths = sorted((ROOT / "data/processed/options_clean").glob("expiry=*/part-0.parquet"))
    audit_path = FEATURES / "options_cleaning_audit_by_expiry.csv"
    if audit_path.exists():
        audit = pd.read_csv(audit_path)
        option_bar_start = pd.to_datetime(audit.min_timestamp, errors="coerce").min()
        option_bar_end = pd.to_datetime(audit.max_timestamp, errors="coerce").max()
        expiry_start = pd.to_datetime(audit.source_file.str.replace(".parquet", "", regex=False), errors="coerce").min()
        expiry_end = pd.to_datetime(audit.source_file.str.replace(".parquet", "", regex=False), errors="coerce").max()
    else:
        option_bar_start = option_bar_end = expiry_start = expiry_end = None
    reports = REPORTS
    reports.mkdir(parents=True, exist_ok=True)
    coverage_report = f"""# Historical Options Quote Coverage — Phase 13

## Local coverage audit

- Genuine canonical historical quote files found: **{len(files)}**.
- Accepted quote rows: **{stats['accepted_rows']:,}**; quarantined rows: **{stats['quarantined_rows']:,}**.
- Existing raw options expiry bars: **{len(raw)}**; cleaned expiry partitions: **{len(clean_paths)}**.
- Existing indicative option bars span **{option_bar_start} to {option_bar_end}** across expiry files **{expiry_start} to {expiry_end}**. These are OHLC bar-coverage dates, not quote coverage.
- Existing source fields are indicative OHLCV and open interest; they are not historical bid/ask depth. `options_chain_snapshots.csv` has bid/ask columns, but their values are null. No data was converted into quotes.
- No date/contract quote coverage is available locally, so executable strategy coverage is zero.

## Canonical schema and adapter boundary

The file adapter accepts CSV/TSV only through an explicit `column_map`; it never guesses provider fields or connects to an undocumented API. Required identity fields are exchange, underlying, timestamp, expiry, strike, option type, contract identifier, and source identifier. Bid/ask, quantities, last, volume, OI, source timestamp, ingestion timestamp and license tag are preserved; missing optional fields remain null. The archive path is `data/processed/historical_options_quotes/`. Provider raw files and license records must be preserved with any acquired dataset.

## Vendor assessment

- **NSE Data & Analytics:** official materials describe paid historical F&O trade and order/trade datasets; NSE states Historical Order & Trade data is available from January 2008 for F&O, but an order/trade event archive is not automatically a ready-made top-of-book quote file. Historical order/trade files are offered through an online platform (EOD order/trade through SFTP); paid subscription and a signed undertaking/agreement are required. Need exact product period, fields, reconstruction rules and permitted use confirmed. No API endpoint or credential is assumed.
- **NSE quote products:** NSE describes Level 1 best bid/ask and 1-/5-minute snapshot products for F&O, but the cited public page concerns its market data products, not proof that historical snapshots for the required years are available under this account.
- **TrueData:** its documentation says NSE Level 1 includes best bid/ask and historical data may be supplied with bid/ask; tick, 1-minute, 5-minute and 15-minute delayed tick streaming formats are listed. Signup is required; API documentation and trial credentials are supplied by its API team after registration. Exact NIFTY options historical date coverage, historical download format, pricing, and commercial/redistribution terms are not established in the public documentation and require written confirmation.

No credentials, vendor contract, sample data or license terms were present locally. A provider-specific adapter is therefore not enabled; the generic explicit-map adapter is ready once a real file and its data dictionary/license are supplied.

## Source links

- NSE historical data and order/trade subscription: https://betanseapi.nseindia.com/static/market-data/eod-historical-data-subscription
- NSE data coverage/usage FAQ: https://nsearchives.nseindia.com/web/sites/default/files/inline-files/FPI%20FAQs_Brochure.pdf
- NSE real-time quote levels and snapshot products: https://betanseapi.nseindia.com/static/market-data/real-time-data-subscription
- TrueData API scope, Level 1 bid/ask and historical data notes: https://feedback.truedata.in/knowledge-base/article/getting-started-with-truedata-market-data-api

This report records a sourcing investigation, not a procurement or legal opinion. Validate current licensing and commercial-use rights directly with the provider before loading data.
"""
    (reports / "historical_quote_coverage.md").write_text(coverage_report)
    snapshot_path = FEATURES / "options_chain_snapshots.csv"
    existing_snapshot_rows = 0
    existing_bid_nonnull = existing_ask_nonnull = 0
    if snapshot_path.exists():
        snap = pd.read_csv(snapshot_path, usecols=lambda c: c in {"bid", "ask"})
        existing_snapshot_rows = len(snap)
        existing_bid_nonnull = int(snap.bid.notna().sum()) if "bid" in snap else 0
        existing_ask_nonnull = int(snap.ask.notna().sum()) if "ask" in snap else 0
    coverage_report = coverage_report.replace(
        "`options_chain_snapshots.csv` has bid/ask columns, but their values are null.",
        f"`options_chain_snapshots.csv` has {existing_snapshot_rows:,} rows; non-null bid={existing_bid_nonnull:,}, ask={existing_ask_nonnull:,}.")
    (reports / "historical_quote_coverage.md").write_text(coverage_report)
    execution_report = """# Executable Options Backtest — Phase 13

## Status: not run

No genuine historical bid/ask quote dataset or historical contract lot/margin specification was found locally. The Phase 8–12 option inputs use indicative candle marks, and Phase 9 snapshots have null bid/ask fields. Therefore no entry/exit fills, transaction-cost comparison, strategy returns, portfolio returns, or execution metrics are calculated. Empty output files identify the result as unavailable; zero trades does not mean zero P&L.

The existing execution primitives remain quote-gated: long entries buy at ask and exits sell at bid; shorts sell at bid and cover at ask. Quote time is selected as-of at or before the requested fill time, with a maximum-age check. The Phase 13 multi-leg helper additionally requires quote-size capacity and explicit historical lot size for every leg. Brokerage, exchange and regulatory charges per order and explicit slippage per unit are configurable; current historical charge schedules are absent, so defaults are zero and would be hypothetical unless replaced with dated schedules. Expiry cash settlement is supported only with a caller-supplied authoritative settlement value, contract rule and provenance; the option close is not substituted.

Indicative-close outputs from earlier phases remain separate and were not overwritten. Once licensed historical quotes, contract specifications, cost schedules, and settlement conventions are supplied, compare the five strategy families on common dates and report indicative marks, bid/ask fills, and after-cost results separately.

## Reproduction

```bash
.venv/bin/python -m src.data.historical_options_quotes
PYTHONPATH=. .venv/bin/pytest
```
"""
    (reports / "executable_options_backtest.md").write_text(execution_report)
    stats["existing_snapshot_rows"] = existing_snapshot_rows
    stats["existing_snapshot_bid_nonnull"] = existing_bid_nonnull
    stats["existing_snapshot_ask_nonnull"] = existing_ask_nonnull
    return stats


if __name__ == "__main__":
    print(json.dumps(inspect_local_quote_coverage(), default=str, indent=2))
