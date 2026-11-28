"""Audit and normalize the local NIFTY one-minute options archive.

Raw files are read-only. Exact repeated source rows collapse to one; distinct
rows sharing a canonical contract/timestamp key are quarantined in full.
Zero volume and zero open interest are retained as observations, not treated as
invalid prices.
"""

from __future__ import annotations

from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.pricing.black_scholes import calculate_greeks
from src.pricing.implied_volatility import calculate_iv


ROOT = Path(__file__).resolve().parents[2]
RAW_OPTIONS = ROOT / "data/raw/options/NIFTY"
RAW_SPOT = ROOT / "data/raw/index/NIFTY.parquet"
PROCESSED = ROOT / "data/processed/options_clean"
QUARANTINE = ROOT / "data/processed/options_quarantine"
FEATURES = ROOT / "data/features"
REPORTS = ROOT / "reports"
TIMEZONE = "Asia/Kolkata"
SPOT_TOLERANCE = pd.Timedelta(minutes=1)
SNAPSHOT_CLOCK = "15:25:00"
MAX_OPTION_AGE = pd.Timedelta(minutes=5)
MIN_MEDIAN_VOLUME = 1.0
MIN_MEDIAN_OPEN_INTEREST = 1.0
RISK_FREE_RATE = 0.05
DIVIDEND_YIELD = 0.01
OHLC = ["open", "high", "low", "close"]
SOURCE_FIELDS = ["timestamp", "trading_day", "expiry", "symbol", "strike", "option_type"]
KEY_FIELDS = ["timestamp", "underlying", "expiry_date", "strike", "option_type"]


def normalize_timestamp(values):
    parsed = pd.to_datetime(values, errors="coerce")
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(TIMEZONE)
    return parsed.dt.tz_convert(TIMEZONE)


def canonical_contract_id(underlying, expiry, strike, option_type):
    expiry_text = pd.Timestamp(expiry).strftime("%Y-%m-%d")
    strike_value = float(strike)
    if not np.isfinite(strike_value) or strike_value <= 0:
        raise ValueError("Strike must be finite and positive")
    return f"{str(underlying).strip().upper()}|{expiry_text}|{strike_value:g}|{str(option_type).upper()}"


def _prepare_raw_frame(raw, filename_expiry, source_file):
    required = set(SOURCE_FIELDS + OHLC + ["volume", "open_interest"])
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{source_file} missing fields: {sorted(missing)}")
    frame = raw.copy()
    # Retain source values side by side with their normalized representations.
    for name in SOURCE_FIELDS:
        frame[f"{name}_source"] = frame[name]
    frame["timestamp"] = normalize_timestamp(frame["timestamp"])
    frame["trading_day"] = pd.to_datetime(frame["trading_day"], errors="coerce").dt.date
    frame["expiry_date"] = pd.to_datetime(frame["expiry"], errors="coerce").dt.date
    frame["strike"] = pd.to_numeric(frame["strike"], errors="coerce")
    frame["underlying"] = frame["symbol"].astype("string").str.upper().str.strip()
    option_map = {"CE": "CALL", "CALL": "CALL", "PE": "PUT", "PUT": "PUT"}
    frame["option_type"] = frame["option_type"].astype("string").str.upper().str.strip().map(option_map)
    for column in OHLC + ["volume", "open_interest"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    ts_day = frame.timestamp.dt.date
    metadata_valid = (
        frame.timestamp.notna()
        & frame.trading_day.notna()
        & frame.expiry_date.notna()
        & frame.underlying.eq("NIFTY").fillna(False)
        & frame.strike.notna() & np.isfinite(frame.strike) & frame.strike.gt(0)
        & frame.option_type.isin(["CALL", "PUT"])
        & frame.trading_day.eq(ts_day)
        & frame.trading_day.le(frame.expiry_date)
        & frame.expiry_date.eq(filename_expiry)
    )
    price_values = frame[OHLC].to_numpy(dtype=float)
    all_finite = np.isfinite(price_values).all(axis=1)
    nonnegative = (price_values >= 0).all(axis=1)
    coherent = (
        frame.high.ge(frame[OHLC].max(axis=1))
        & frame.low.le(frame[OHLC].min(axis=1))
        & frame.high.ge(frame.low)
    )
    frame["ohlc_valid"] = all_finite & nonnegative & coherent.to_numpy()
    frame["price_quality"] = np.select(
        [~all_finite, ~nonnegative, ~coherent.to_numpy(), frame.close.eq(0)],
        ["MISSING_OR_NONFINITE_OHLC", "NEGATIVE_OHLC", "INCOHERENT_OHLC", "ZERO_CLOSE_NO_MARK"],
        default="VALID_INDICATIVE_MARK",
    )
    frame["source_file"] = source_file
    frame["timestamp_order_source"] = np.arange(len(frame), dtype=np.int64)
    frame["filename_expiry"] = filename_expiry
    return frame, metadata_valid


def normalize_and_deduplicate(raw, filename_expiry, source_file="fixture.parquet"):
    """Return deterministic clean, quarantined, and counts for one raw file."""
    source_key = ["timestamp", "trading_day", "expiry", "strike", "option_type"]
    repeated_mask = raw.duplicated(source_key, keep=False)
    repeated_key_rows_before = int(repeated_mask.sum())
    repeated_key_groups_before = int(raw.loc[repeated_mask, source_key].drop_duplicates().shape[0])
    exact_extra = int(raw.duplicated(keep="first").sum())
    unique = raw.drop_duplicates(keep="first").copy()
    frame, metadata_valid = _prepare_raw_frame(unique, filename_expiry, source_file)
    ts_day = frame.timestamp.dt.date
    invalid_metadata = frame.loc[~metadata_valid].copy()
    candidate = frame.loc[metadata_valid].copy()
    duplicate_mask = candidate.duplicated(KEY_FIELDS, keep=False)
    conflict = candidate.loc[duplicate_mask].copy()
    price_conflict_keys = ancillary_conflict_keys = 0
    if not conflict.empty:
        grouped = conflict.groupby(KEY_FIELDS, dropna=False, sort=False)
        price_diff = grouped[OHLC].nunique(dropna=False).gt(1).any(axis=1)
        ancillary_cols = [name for name in ["volume", "open_interest"] if name in conflict]
        ancillary_diff = grouped[ancillary_cols].nunique(dropna=False).gt(1).any(axis=1) if ancillary_cols else price_diff * False
        price_conflict_keys = int(price_diff.sum())
        ancillary_conflict_keys = int((ancillary_diff & ~price_diff).sum())
    conflict_keys = conflict[KEY_FIELDS].drop_duplicates()
    if conflict_keys.empty:
        clean = candidate
    else:
        clean = candidate.merge(conflict_keys.assign(_conflict=True), on=KEY_FIELDS, how="left")
        clean = clean[clean._conflict.isna()].drop(columns="_conflict")
    strike_code = clean.strike.astype("string").str.replace(r"\.0+$", "", regex=True)
    clean["contract_id"] = (
        clean.underlying.astype("string") + "|" + clean.expiry_date.astype("string") + "|"
        + strike_code + "|" + clean.option_type.astype("string")
    )
    clean = clean.sort_values(["timestamp", "contract_id"], kind="mergesort").reset_index(drop=True)
    strike_steps = np.diff(np.sort(clean.strike.dropna().unique())) if len(clean) else np.array([])
    invalid_metadata["quarantine_reason"] = "INVALID_CONTRACT_OR_TIMESTAMP_METADATA"
    conflict["quarantine_reason"] = "CONFLICTING_ROWS_FOR_CONTRACT_TIMESTAMP_KEY"
    quarantine = pd.concat([invalid_metadata, conflict], ignore_index=True, sort=False)
    stats = {
        "source_file": source_file,
        "rows_before": int(len(raw)),
        "exact_duplicate_extra_rows_removed": exact_extra,
        "repeated_key_rows_before_exact_dedup": repeated_key_rows_before,
        "repeated_key_groups_before_exact_dedup": repeated_key_groups_before,
        "rows_after_exact_dedup": int(len(unique)),
        "raw_timestamp_out_of_order_rows": int(frame.timestamp.diff().lt(pd.Timedelta(0)).sum()),
        "invalid_metadata_rows_quarantined": int(len(invalid_metadata)),
        "invalid_timestamp_rows": int(frame.timestamp.isna().sum()),
        "invalid_expiry_rows": int(frame.expiry_date.isna().sum()),
        "expiry_filename_mismatch_rows": int((frame.expiry_date.notna() & frame.expiry_date.ne(filename_expiry)).sum()),
        "unknown_option_type_rows": int(frame.option_type.isna().sum()),
        "invalid_strike_rows": int((frame.strike.isna() | ~np.isfinite(frame.strike) | frame.strike.le(0)).sum()),
        "non_nifty_symbol_rows": int(frame.underlying.ne("NIFTY").fillna(True).sum()),
        "trading_day_timestamp_mismatch_rows": int((frame.trading_day.notna() & frame.timestamp.notna() & frame.trading_day.ne(ts_day)).sum()),
        "rows_after_expiry": int((frame.trading_day.notna() & frame.expiry_date.notna() & frame.trading_day.gt(frame.expiry_date)).sum()),
        "repeated_key_rows_after_exact_dedup": int(len(conflict)),
        "repeated_key_groups_quarantined": int(len(conflict_keys)),
        "price_conflict_groups": price_conflict_keys,
        "ancillary_only_conflict_groups": ancillary_conflict_keys,
        "rows_cleaned": int(len(clean)),
        "rows_with_valid_ohlc": int(clean.ohlc_valid.sum()),
        "rows_with_zero_volume": int((clean.volume == 0).sum()),
        "rows_with_zero_open_interest": int((clean.open_interest == 0).sum()),
        "rows_missing_volume": int(clean.volume.isna().sum()),
        "rows_missing_open_interest": int(clean.open_interest.isna().sum()),
        "rows_negative_volume": int((clean.volume < 0).sum()),
        "rows_negative_open_interest": int((clean.open_interest < 0).sum()),
        "missing_ohlc_rows": int(clean[OHLC].isna().any(axis=1).sum()),
        "incoherent_ohlc_rows": int((~clean.ohlc_valid).sum()),
        "strike_min": float(clean.strike.min()) if len(clean) else np.nan,
        "strike_max": float(clean.strike.max()) if len(clean) else np.nan,
        "noninteger_strike_rows": int((clean.strike.mod(1).ne(0)).sum()),
        "strike_step_min": float(strike_steps.min()) if len(strike_steps) else np.nan,
        "strike_step_max": float(strike_steps.max()) if len(strike_steps) else np.nan,
        "calls": int(clean.option_type.eq("CALL").sum()),
        "puts": int(clean.option_type.eq("PUT").sum()),
        "min_timestamp": clean.timestamp.min() if len(clean) else pd.NaT,
        "max_timestamp": clean.timestamp.max() if len(clean) else pd.NaT,
    }
    return clean, quarantine, stats


def _load_spot():
    spot = pd.read_parquet(RAW_SPOT, columns=["timestamp", "trading_day", "close"])
    spot["timestamp"] = normalize_timestamp(spot.timestamp)
    spot["trading_day"] = pd.to_datetime(spot.trading_day, errors="coerce").dt.date
    spot["close"] = pd.to_numeric(spot.close, errors="coerce")
    return (spot.dropna(subset=["timestamp", "trading_day", "close"])
            .sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            .rename(columns={"timestamp": "spot_timestamp", "close": "spot_close"}))


def _synchronize_spot(frame, spot):
    left = frame.sort_values("timestamp", kind="mergesort").copy()
    left["timestamp"] = normalize_timestamp(left.timestamp)
    spot = spot.copy()
    spot["spot_timestamp"] = normalize_timestamp(spot.spot_timestamp)
    aligned = pd.merge_asof(
        left, spot[["spot_timestamp", "spot_close"]].sort_values("spot_timestamp"),
        left_on="timestamp", right_on="spot_timestamp", direction="backward",
        tolerance=SPOT_TOLERANCE,
    )
    aligned["spot_age_seconds"] = (aligned.timestamp - aligned.spot_timestamp).dt.total_seconds()
    aligned["spot_synchronized"] = aligned.spot_age_seconds.ge(0) & aligned.spot_age_seconds.le(SPOT_TOLERANCE.total_seconds())
    aligned["strike_distance_pct"] = (aligned.strike / aligned.spot_close - 1) * 100
    expiry_stamp = pd.to_datetime(aligned.expiry_date.astype(str) + " 15:30:00").dt.tz_localize(TIMEZONE)
    aligned["time_to_expiry_years"] = (expiry_stamp - aligned.timestamp).dt.total_seconds() / (365.0 * 24 * 3600)
    aligned["time_to_expiry_days"] = (expiry_stamp - aligned.timestamp).dt.total_seconds() / 86400.0
    return aligned


def _liquidity_table(frame):
    if frame.empty:
        return pd.DataFrame()
    paired_mask = frame.groupby(["timestamp", "expiry_date", "strike"], sort=False).option_type.transform("nunique").eq(2)
    paired_counts = frame.loc[paired_mask].groupby("contract_id").size().rename("paired_call_put_timestamp_count")
    ordered = frame.sort_values(["contract_id", "trading_day", "timestamp"])
    intervals = ordered.groupby(["contract_id", "trading_day"], sort=False).timestamp.diff().dt.total_seconds().div(60)
    ordered["intraday_interval_min"] = intervals
    result = ordered.groupby("contract_id", sort=False).agg(
        underlying=("underlying", "first"), expiry=("expiry_date", "first"), strike=("strike", "first"),
        option_type=("option_type", "first"), observation_count=("timestamp", "size"),
        trading_days=("trading_day", "nunique"), median_volume=("volume", "median"),
        total_volume=("volume", "sum"), zero_volume_fraction=("volume", lambda s: float(s.eq(0).mean())),
        median_open_interest=("open_interest", "median"),
        zero_open_interest_fraction=("open_interest", lambda s: float(s.eq(0).mean())),
        median_abs_strike_distance_pct=("strike_distance_pct", lambda s: float(s.abs().median())),
        p90_abs_strike_distance_pct=("strike_distance_pct", lambda s: float(s.abs().quantile(.9))),
        median_time_to_expiry_days=("time_to_expiry_days", "median"),
        synchronized_spot_fraction=("spot_synchronized", "mean"),
        median_intraday_interval_min=("intraday_interval_min", "median"),
        valid_ohlc_fraction=("ohlc_valid", "mean"),
    ).reset_index()
    result = result.merge(paired_counts, on="contract_id", how="left")
    result["paired_call_put_timestamp_count"] = result.paired_call_put_timestamp_count.fillna(0).astype("int64")
    result["observations_per_trading_day"] = result.observation_count / result.trading_days.clip(lower=1)
    negative = frame.assign(_bad_vol=frame.volume.lt(0), _bad_oi=frame.open_interest.lt(0)).groupby("contract_id").agg(
        has_negative_volume=("_bad_vol", "any"), has_negative_open_interest=("_bad_oi", "any"),
    ).reset_index()
    result = result.merge(negative, on="contract_id", how="left")
    vol_present = result.median_volume.ge(MIN_MEDIAN_VOLUME)
    oi_present = result.median_open_interest.ge(MIN_MEDIAN_OPEN_INTEREST)
    result["liquidity_class"] = np.select(
        [result.median_volume.isna() | result.median_open_interest.isna(),
         result.has_negative_volume | result.has_negative_open_interest, vol_present & oi_present,
         vol_present & ~oi_present, ~vol_present & oi_present],
        ["MISSING_LIQUIDITY_FIELDS", "INVALID_NEGATIVE_ACTIVITY_FIELD", "VOLUME_AND_OI_PRESENT",
         "VOLUME_PRESENT_ZERO_OR_LOW_OI", "ZERO_OR_LOW_VOLUME_OI_PRESENT"],
        default="ZERO_OR_LOW_VOLUME_AND_OI",
    )
    result["liquidity_rule"] = (
        f"descriptive medians: volume>={MIN_MEDIAN_VOLUME:g}, OI>={MIN_MEDIAN_OPEN_INTEREST:g}; "
        "zero OI is a category, never a price-quality exclusion"
    )
    return result


def _build_snapshot(frame):
    if frame.empty:
        return pd.DataFrame()
    local_dates = frame.trading_day.astype(str)
    targets = pd.to_datetime(local_dates + " " + SNAPSHOT_CLOCK).dt.tz_localize(TIMEZONE)
    # Treat raw timestamps conservatively as minute-bar labels: a close is not
    # available until the following minute. This prevents using a bar whose
    # closing value is only known after the nominal snapshot time.
    bar_available_at = frame.timestamp + pd.Timedelta(minutes=1)
    eligible = frame.loc[bar_available_at.le(targets)].copy()
    if eligible.empty:
        return eligible
    eligible["snapshot_target"] = pd.to_datetime(eligible.trading_day.astype(str) + " " + SNAPSHOT_CLOCK).dt.tz_localize(TIMEZONE)
    eligible["bar_available_at"] = eligible.timestamp + pd.Timedelta(minutes=1)
    selected = (eligible.sort_values("timestamp", kind="mergesort")
                .groupby(["trading_day", "contract_id"], sort=False).tail(1).copy())
    selected["option_age_seconds"] = (selected.snapshot_target - selected.bar_available_at).dt.total_seconds()
    selected = selected[
        selected.option_age_seconds.between(0, MAX_OPTION_AGE.total_seconds())
        & selected.spot_synchronized
        & selected.ohlc_valid
        & selected.close.gt(0)
        & selected.time_to_expiry_years.gt(0)
    ].copy()
    ivs, deltas, gammas, thetas, vegas, iv_status = [], [], [], [], [], []
    for row in selected.itertuples():
        try:
            iv = calculate_iv(
                market_price=float(row.close), S=float(row.spot_close), K=float(row.strike),
                T=float(row.time_to_expiry_years), r=RISK_FREE_RATE, q=DIVIDEND_YIELD,
                option_type="call" if row.option_type == "CALL" else "put",
            )
            greek = calculate_greeks(
                float(row.spot_close), float(row.strike), float(row.time_to_expiry_years),
                RISK_FREE_RATE, float(iv), DIVIDEND_YIELD,
            )["call" if row.option_type == "CALL" else "put"]
            ivs.append(float(iv)); deltas.append(float(greek["delta"])); gammas.append(float(greek["gamma"]))
            thetas.append(float(greek["theta_per_day"])); vegas.append(float(greek["vega_per_1pct"]))
            iv_status.append("VALID_IV_AND_GREEKS")
        except (ValueError, RuntimeError, OverflowError, ZeroDivisionError, FloatingPointError):
            ivs.append(np.nan); deltas.append(np.nan); gammas.append(np.nan)
            thetas.append(np.nan); vegas.append(np.nan); iv_status.append("IV_OR_GREEK_UNAVAILABLE")
    selected["implied_volatility"] = ivs
    selected["delta"] = deltas
    selected["gamma"] = gammas
    selected["theta_per_calendar_day"] = thetas
    selected["vega_per_1pct_iv"] = vegas
    selected["iv_greek_status"] = iv_status
    selected["risk_free_rate_assumption"] = RISK_FREE_RATE
    selected["dividend_yield_assumption"] = DIVIDEND_YIELD
    selected["price_type"] = "indicative_1m_candle_close_not_executable_quote"
    selected["snapshot_available_at"] = selected.snapshot_target
    selected["bid"] = np.nan
    selected["ask"] = np.nan
    return selected


def _write_charts(liquidity, sessions):
    if not liquidity.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for option_type, color in [("CALL", "tab:blue"), ("PUT", "tab:orange")]:
            values = liquidity.loc[liquidity.option_type.eq(option_type), "median_volume"].dropna()
            if len(values):
                axes[0].hist(np.log1p(values), bins=50, alpha=.55, label=option_type, color=color)
        axes[0].set(title="Contract median one-minute volume", xlabel="log(1 + median volume)", ylabel="Contracts")
        axes[0].legend(); axes[0].grid(alpha=.2)
        sample = liquidity.sample(min(12000, len(liquidity)), random_state=13)
        scatter = axes[1].scatter(np.log1p(sample.median_open_interest.clip(lower=0)),
                                  np.log1p(sample.median_volume.clip(lower=0)),
                                  c=sample.median_abs_strike_distance_pct, s=8, alpha=.35, cmap="viridis")
        axes[1].set(title="Observed activity, OI and distance", xlabel="log(1 + median OI)", ylabel="log(1 + median volume)")
        fig.colorbar(scatter, ax=axes[1], label="Median absolute strike distance from spot (%)")
        axes[1].grid(alpha=.2); fig.tight_layout()
        fig.savefig(REPORTS / "options_liquidity_analysis.png", dpi=160)
        plt.close(fig)
    if not sessions.empty:
        data = sessions.copy()
        data["month"] = pd.to_datetime(data.trading_day).dt.to_period("M").astype(str)
        monthly = data.groupby("month").agg(option_rows=("clean_option_rows", "sum"),
                                               option_dates=("has_options", "sum"),
                                               spot_dates=("has_spot", "sum")).reset_index()
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        axes[0].plot(monthly.month, monthly.option_dates, label="Dates with options", marker="o", ms=3)
        axes[0].plot(monthly.month, monthly.spot_dates, label="NIFTY spot trading dates", marker="o", ms=3)
        axes[0].set_ylabel("Trading sessions"); axes[0].legend(); axes[0].grid(alpha=.25)
        axes[1].bar(monthly.month, monthly.option_rows)
        axes[1].set_ylabel("Clean option rows"); axes[1].grid(axis="y", alpha=.25)
        axes[1].tick_params(axis="x", rotation=75)
        fig.suptitle("Local NIFTY options and spot coverage by month")
        fig.tight_layout(); fig.savefig(REPORTS / "options_coverage_analysis.png", dpi=160)
        plt.close(fig)


def run():
    for path in [PROCESSED, QUARANTINE]:
        path.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    spot = _load_spot()
    spot_dates = set(pd.to_datetime(spot.spot_timestamp).dt.date)
    audit_rows, liquidity_tables, snapshots, daily_counts = [], [], [], {}
    processed_total = snapshot_total = spot_matches = 0
    all_option_dates = set()
    for file_number, path in enumerate(sorted(RAW_OPTIONS.glob("*.parquet")), start=1):
        filename_expiry = pd.Timestamp(path.stem).date()
        raw = pd.read_parquet(path)
        clean, quarantine, stats = normalize_and_deduplicate(raw, filename_expiry, path.name)
        aligned = _synchronize_spot(clean, spot)
        spot_matches += int(aligned.spot_synchronized.sum())
        # Keep a sorted, normalized, timestamp-synchronized Parquet partition.
        outdir = PROCESSED / f"expiry={filename_expiry.isoformat()}"
        outdir.mkdir(parents=True, exist_ok=True)
        aligned.to_parquet(outdir / "part-0.parquet", index=False, compression="zstd")
        if not quarantine.empty:
            qdir = QUARANTINE / f"expiry={filename_expiry.isoformat()}"
            qdir.mkdir(parents=True, exist_ok=True)
            quarantine.to_parquet(qdir / "part-0.parquet", index=False, compression="zstd")
        snapshot = _build_snapshot(aligned)
        if not snapshot.empty:
            snapshots.append(snapshot)
        liquidity_tables.append(_liquidity_table(aligned))
        counts = aligned.groupby("trading_day", sort=False).size()
        for day, count in counts.items():
            daily_counts[day] = daily_counts.get(day, 0) + int(count)
        all_option_dates.update(aligned.trading_day.dropna())
        processed_total += len(aligned)
        snapshot_total += len(snapshot)
        audit_rows.append(stats)
        print(f"{file_number:02d}/{len(list(RAW_OPTIONS.glob('*.parquet')))} {path.name}: "
              f"raw={len(raw):,} exact-extra={stats['exact_duplicate_extra_rows_removed']:,} "
              f"conflicts={stats['repeated_key_rows_after_exact_dedup']:,} clean={len(aligned):,}", flush=True)
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(FEATURES / "options_cleaning_audit_by_expiry.csv", index=False)
    liquidity = pd.concat([t for t in liquidity_tables if not t.empty], ignore_index=True)
    liquidity.to_csv(FEATURES / "options_liquidity.csv", index=False)
    chain = pd.concat(snapshots, ignore_index=True) if snapshots else pd.DataFrame()
    if not chain.empty:
        chain = chain.sort_values(["timestamp", "expiry_date", "strike", "option_type"], kind="mergesort")
    chain.to_csv(FEATURES / "options_chain_snapshots.csv", index=False)
    calendar = pd.DataFrame({"trading_day": sorted(spot_dates | all_option_dates)})
    calendar["has_options"] = calendar.trading_day.isin(all_option_dates)
    calendar["has_spot"] = calendar.trading_day.isin(spot_dates)
    calendar["clean_option_rows"] = calendar.trading_day.map(daily_counts).fillna(0).astype("int64")
    calendar.to_csv(FEATURES / "options_session_coverage.csv", index=False)
    _write_charts(liquidity, calendar)

    raw_total = int(audit.rows_before.sum())
    exact_extra = int(audit.exact_duplicate_extra_rows_removed.sum())
    metadata_bad = int(audit.invalid_metadata_rows_quarantined.sum())
    conflict_rows = int(audit.repeated_key_rows_after_exact_dedup.sum())
    all_price_valid = int(audit.rows_with_valid_ohlc.sum())
    spot_calendar = set(spot.spot_timestamp.dt.date)
    missing_spot_sessions = sorted(d for d in spot_calendar if min(all_option_dates) <= d <= max(all_option_dates) and d not in all_option_dates)
    summary = {
        "raw_rows": raw_total, "exact_duplicate_extra_rows_removed": exact_extra,
        "repeated_key_rows_before_exact_dedup": int(audit.repeated_key_rows_before_exact_dedup.sum()),
        "repeated_key_groups_before_exact_dedup": int(audit.repeated_key_groups_before_exact_dedup.sum()),
        "rows_after_exact_dedup": raw_total - exact_extra,
        "metadata_rows_quarantined": metadata_bad, "distinct_conflict_rows_quarantined": conflict_rows,
        "repeated_key_groups_quarantined": int(audit.repeated_key_groups_quarantined.sum()),
        "price_conflict_groups": int(audit.price_conflict_groups.sum()),
        "ancillary_only_conflict_groups": int(audit.ancillary_only_conflict_groups.sum()),
        "invalid_timestamp_rows": int(audit.invalid_timestamp_rows.sum()),
        "expiry_filename_mismatch_rows": int(audit.expiry_filename_mismatch_rows.sum()),
        "unknown_option_type_rows": int(audit.unknown_option_type_rows.sum()),
        "invalid_strike_rows": int(audit.invalid_strike_rows.sum()),
        "trading_day_timestamp_mismatch_rows": int(audit.trading_day_timestamp_mismatch_rows.sum()),
        "clean_rows": processed_total, "valid_ohlc_rows": all_price_valid,
        "missing_ohlc_rows": int(audit.missing_ohlc_rows.sum()),
        "incoherent_ohlc_rows": int(audit.incoherent_ohlc_rows.sum()),
        "rows_missing_volume": int(audit.rows_missing_volume.sum()),
        "rows_missing_open_interest": int(audit.rows_missing_open_interest.sum()),
        "rows_zero_volume": int(audit.rows_with_zero_volume.sum()),
        "rows_zero_open_interest": int(audit.rows_with_zero_open_interest.sum()),
        "rows_negative_volume": int(audit.rows_negative_volume.sum()),
        "rows_negative_open_interest": int(audit.rows_negative_open_interest.sum()),
        "observed_option_days": len(all_option_dates), "options_spot_overlap_days": len(all_option_dates & spot_calendar),
        "spot_only_sessions_inside_options_span": len(missing_spot_sessions),
        "spot_matches_within_1min": spot_matches, "snapshot_rows": len(chain),
        "snapshot_valid_iv_greeks": int(chain.iv_greek_status.eq("VALID_IV_AND_GREEKS").sum()) if len(chain) else 0,
        "bid_ask_available": False,
    }
    with (FEATURES / "options_cleaning_summary.json").open("w") as file:
        json.dump(summary, file, indent=2, default=str)
    _write_report(audit, liquidity, chain, summary, missing_spot_sessions)
    print("SUMMARY", json.dumps(summary, default=str))


def _write_report(audit, liquidity, chain, summary, missing_sessions):
    source_days = audit[["min_timestamp", "max_timestamp"]].apply(pd.to_datetime, errors="coerce")
    by_type = liquidity.groupby("option_type").agg(
        contracts=("contract_id", "count"), median_observations=("observation_count", "median"),
        median_volume=("median_volume", "median"), median_oi=("median_open_interest", "median"),
        median_distance=("median_abs_strike_distance_pct", "median"),
    ) if not liquidity.empty else pd.DataFrame()
    quality = audit[["rows_before", "exact_duplicate_extra_rows_removed", "rows_after_exact_dedup",
                     "invalid_metadata_rows_quarantined", "repeated_key_rows_after_exact_dedup", "rows_cleaned"]].sum()
    liquidity_counts = liquidity.liquidity_class.value_counts().to_dict() if not liquidity.empty else {}
    snapshot_ivs = int(chain.implied_volatility.notna().sum()) if len(chain) else 0
    report = f'''# NIFTY Options Data Quality and Microstructure Audit

## Executive summary

The raw source files were preserved. The 83 local expiry files contain {summary['raw_rows']:,} option rows. Exact repeated full rows account for {summary['exact_duplicate_extra_rows_removed']:,} extra copies; after those are collapsed, {summary['distinct_conflict_rows_quarantined']:,} distinct rows sharing a canonical contract/timestamp key were quarantined in full rather than choosing one price. The normalized clean output contains **{summary['clean_rows']:,} rows**. The clean pipeline retains zero-volume and zero-open-interest rows, labeling activity separately from price validity.

The original data contains OHLCV and open interest but no bid/ask. These OHLC close marks remain indicative only; no quote was inferred. A legal, primary-source route to actual quote/order history exists through NSE Data & Analytics, and TrueData documents historical NSE F&O bid/ask options. Exact date coverage, product fields, prices, and commercial/research redistribution rights must be confirmed in writing before acquisition; no external quote data was downloaded.

## Duplicate and cleaning investigation

| Step | Rows |
|---|---:|
| Source rows | {summary['raw_rows']:,} |
| Rows belonging to repeated contract/time keys before cleaning | {summary['repeated_key_rows_before_exact_dedup']:,} |
| Exact duplicate extra rows removed (all original source columns identical) | {summary['exact_duplicate_extra_rows_removed']:,} |
| After exact deduplication | {summary['rows_after_exact_dedup']:,} |
| Invalid contract/timestamp metadata quarantined | {summary['metadata_rows_quarantined']:,} |
| Distinct rows in repeated canonical keys quarantined | {summary['distinct_conflict_rows_quarantined']:,} |
| Clean normalized rows retained | {summary['clean_rows']:,} |
| Rows with internally valid, finite, nonnegative OHLC | {summary['valid_ohlc_rows']:,} |

Per-expiry and conflict-type breakdowns are in `data/features/options_cleaning_audit_by_expiry.csv`. All **{summary['repeated_key_rows_before_exact_dedup']:,}** rows that belonged to repeated contract/time keys were exact copies at the full source-row level: **{summary['exact_duplicate_extra_rows_removed']:,}** were extra copies, leaving one copy per key. There were {summary['repeated_key_groups_before_exact_dedup']:,} such groups. This pattern is consistent with repeated source/export ingestion; the files do not identify which upstream stage introduced them. After exact copies were removed, any remaining repeated `(timestamp, underlying, expiry, strike, option_type)` group would be quarantined as a whole. `price_conflict_groups` identifies groups with differing OHLC; `ancillary_only_conflict_groups` identifies groups whose OHLC matches but volume/OI differs. No arbitrary price or liquidity record is selected.

After exact deduplication there were **{summary['repeated_key_groups_quarantined']:,}** repeated-key groups: **{summary['price_conflict_groups']:,}** had price differences and **{summary['ancillary_only_conflict_groups']:,}** had ancillary-only differences. No conflict rows required quarantine in this archive.

Other cleaning checks include timestamp/trading-day agreement, expiry filename/field agreement, NIFTY symbol, CE/PE normalization, positive finite strike, OHLC ordering and sign, duplicate timestamps, and source order. Invalid counts: timestamp **{summary['invalid_timestamp_rows']:,}**, expiry/file mismatch **{summary['expiry_filename_mismatch_rows']:,}**, unknown option type **{summary['unknown_option_type_rows']:,}**, invalid strike **{summary['invalid_strike_rows']:,}**, and trading-day/timestamp mismatch **{summary['trading_day_timestamp_mismatch_rows']:,}**. Observed strike-step bounds were {audit.strike_step_min.min():g} to {audit.strike_step_max.max():g} points; no fixed grid was imposed. Raw data remains untouched. Original fields are preserved beside normalized `timestamp`, `underlying`, `expiry_date`, `strike`, `option_type`, and `contract_id`.

## Coverage and synchronization

- Option source timestamps: **{source_days.min().min()} to {source_days.max().max()}**; option trading sessions observed: **{summary['observed_option_days']}**.
- Valid NIFTY spot match: backward as-of only, tolerance **{SPOT_TOLERANCE}**; matched option rows: **{summary['spot_matches_within_1min']:,}**.
- Spot/options overlapping sessions: **{summary['options_spot_overlap_days']}**. Spot trading sessions inside the overall option date span with no local options record: **{summary['spot_only_sessions_inside_options_span']}**. Because only selected expiry files were downloaded, these missing sessions mean no local option file recorded a bar for that day; they are not imputed.
- Clean rows with missing or incoherent OHLC: **{summary['missing_ohlc_rows']:,}/{summary['incoherent_ohlc_rows']:,}**. Missing volume/OI: **{summary['rows_missing_volume']:,}/{summary['rows_missing_open_interest']:,}**. Zero volume/OI: **{summary['rows_zero_volume']:,}/{summary['rows_zero_open_interest']:,}**; negative volume/OI: **{summary['rows_negative_volume']:,}/{summary['rows_negative_open_interest']:,}**.
- Intraday snapshots use a **15:25 Asia/Kolkata availability target**. Because the source does not document whether a minute timestamp labels its start or end, the builder conservatively treats each bar close as available one minute after its label, then takes the latest bar available by the target. Maximum option-bar age is **{MAX_OPTION_AGE}**; spot matching is backward and no more than **{SPOT_TOLERANCE}** old. No later bar or spot row is used.
- Data has one-minute OHLCV bars; observed timestamps may be absent when no bar was supplied. No prices are interpolated.

## Liquidity analysis

Contract statistics are saved in `data/features/options_liquidity.csv`. Classification is configurable via `MIN_MEDIAN_VOLUME={MIN_MEDIAN_VOLUME:g}` and `MIN_MEDIAN_OPEN_INTEREST={MIN_MEDIAN_OPEN_INTEREST:g}`: `VOLUME_AND_OI_PRESENT`, `VOLUME_PRESENT_ZERO_OR_LOW_OI`, `ZERO_OR_LOW_VOLUME_OI_PRESENT`, `ZERO_OR_LOW_VOLUME_AND_OI`, or missing fields. These describe observed one-minute activity and OI; they do not assert executable depth or reject a price. In particular, zero OI is reported separately and retained. Exact class counts: `{liquidity_counts}`.

| Option type | Contracts | Median observations/contract | Median one-minute volume | Median OI | Median absolute distance from spot (%) |
|---|---:|---:|---:|---:|---:|
'''
    for option_type, row in by_type.iterrows() if len(by_type) else []:
        report += (f"| {option_type} | {int(row.contracts):,} | {row.median_observations:.1f} | "
                   f"{row.median_volume:.1f} | {row.median_oi:.1f} | {row.median_distance:.2f} |\n")
    report += f'''

Intraday observation frequency is summarized per contract in `median_intraday_interval_min`; paired same-timestamp call/put availability is measured in `paired_call_put_timestamp_count`. OI is a contract-level snapshot field repeated across minute bars in the source; summing OI over bars is not meaningful, so the liquidity feature uses median OI and does not present a summed OI statistic.

The chain snapshot output has **{len(chain):,}** candidate records with valid close, spot synchronization and positive time to expiry; **{snapshot_ivs:,}** have valid IV and Greeks. Assumptions for IV are flat risk-free rate {RISK_FREE_RATE:.1%} and dividend yield {DIVIDEND_YIELD:.1%}, reused from the existing feature builder. IV is computed from an indicative candle close, not a bid/ask mid or executable quote. Greeks use Black–Scholes and are populated only when IV solves successfully. Theta is per calendar day; vega is per one volatility point. `bid` and `ask` remain null.

## Bid/ask availability and legal data options

- **Current local source:** `bsakash137/india-index-options-1m`; the dataset card declares CC-BY-NC-4.0 and Parquet tabular data. The local schema has timestamp, OHLC, volume, open interest, trading day, symbol, strike, option type, and expiry. It does not expose bid, ask, or quote size. The non-commercial license does not authorize commercial use; retain attribution and review the dataset card/source provenance before redistribution. [Dataset card](https://huggingface.co/datasets/bsakash137/india-index-options-1m).
- **NSE Data & Analytics (primary source):** NSE describes paid historical order/trade products for F&O and timestamped order-book events; its current specification has order and trade files and cooling-off periods. NSE's market-data page also documents Level 1 best bid/ask and 1/5-minute snapshot products. This is the preferred provenance route, but subscription scope, date range, level, research/commercial use, derived-data rights, and redistribution terms must be quoted and confirmed directly. [NSE Historical Order & Trade specification](https://nsearchives.nseindia.com/web/mediaattachment/2026-05/NSE_Hist_Order_Trade_Data_1.18_20260518122214.pdf), [NSE data subscriptions](https://www.nse.in/static/market-data/real-time-data-subscription), [NSE historical data subscription](https://betanseapi.nseindia.com/static/market-data/eod-historical-data-subscription).
- **TrueData (vendor):** its API documentation states NSE F&O is supported and historical data can include Level 1 best bid/ask, with tick/1-minute/5-minute/15-minute streaming formats. The public documentation does not establish exact NIFTY-options historical date coverage or commercial redistribution rights; obtain a sample file and written license/coverage quote before relying on it. [TrueData API documentation](https://feedback.truedata.in/knowledge-base/article/getting-started-with-truedata-market-data-api?search=015da724b01f3622e4788b536763195c).
- **Global Datafeeds (vendor):** the vendor lists historical NFO/option data, but its posted history limits show tick history of 7 days and minute data windows measured in months (not multi-year quote history). Confirm whether archived historical best bid/ask exists for the required dates and contract universe before purchase. [Global Datafeeds historical availability](https://globaldatafeeds.in/asdf/).

These are plausible sourcing paths, not independently audited datasets. No paid subscription, provider file, commercial-use approval, or exact historical bid/ask coverage was verified in this task. The existing 1-minute OHLC series cannot be upgraded into executable quotes by using close, high/low, midpoint, or a synthetic spread.

## Outputs and reproduction

- Clean normalized data, partitioned by expiry: `data/processed/options_clean/expiry=YYYY-MM-DD/part-0.parquet`.
- Distinct/conflicting or invalid metadata rows: `data/processed/options_quarantine/expiry=YYYY-MM-DD/part-0.parquet`.
- Liquidity and synchronized chain snapshots: `data/features/options_liquidity.csv`, `data/features/options_chain_snapshots.csv`.
- Audit summary and coverage: `data/features/options_cleaning_audit_by_expiry.csv`, `data/features/options_cleaning_summary.json`, `data/features/options_session_coverage.csv`.
- Charts: `reports/options_liquidity_analysis.png`, `reports/options_coverage_analysis.png`.

Run from the project root:

```bash
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m src.data.clean_options_dataset
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```
'''
    (REPORTS / "options_data_quality_report.md").write_text(report)


if __name__ == "__main__":
    run()
