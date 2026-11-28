"""Build indicative historical ATM IV snapshots from available NIFTY bars.

Option closes are one-minute candle marks, not bid/ask quotes or guaranteed
executable prices. The output is for research and is gated by timestamp,
volume, open-interest, spot-match, moneyness, and implied-volatility checks.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.pricing.implied_volatility import calculate_iv


OPTIONS_DIR = Path("data/raw/options/NIFTY")
SPOT_PATH = Path("data/raw/index/NIFTY.parquet")
OUTPUT_PATH = Path("data/features/historical_iv.csv")
SNAPSHOT_TIME = "15:30:00"
TIMEZONE = "Asia/Kolkata"
MAX_OPTION_AGE = pd.Timedelta(0)
MAX_SPOT_AGE = pd.Timedelta(0)
MAX_PAIRED_QUOTE_GAP = pd.Timedelta(0)
MAX_ATM_MONEYNESS_PCT = 1.0
MIN_VOLUME = 1
MIN_OPEN_INTEREST = 1
MAX_IV = 2.0

# Flat assumptions inherited from this project's existing IV feature builders.
# The source files do not contain a dated risk-free curve or dividend forecast.
RISK_FREE_RATE = 0.05
DIVIDEND_YIELD = 0.01


def _to_ist(series):
    values = pd.to_datetime(series, errors="coerce")
    if values.dt.tz is None:
        return values.dt.tz_localize(TIMEZONE)
    return values.dt.tz_convert(TIMEZONE)


def _asof_spot(option_quotes, spot_day):
    left = option_quotes.sort_values("timestamp").copy()
    right = spot_day[["timestamp", "close"]].sort_values("timestamp").copy()
    right = right.rename(columns={"timestamp": "spot_timestamp", "close": "spot_close"})
    return pd.merge_asof(
        left,
        right,
        left_on="timestamp",
        right_on="spot_timestamp",
        direction="backward",
        tolerance=MAX_SPOT_AGE,
    )


def _prepare_option_file(path):
    frame = pd.read_parquet(path)
    needed = {
        "timestamp", "trading_day", "expiry", "strike", "option_type",
        "close", "volume", "open_interest",
    }
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["timestamp"] = _to_ist(frame["timestamp"])
    frame["trading_day"] = pd.to_datetime(frame["trading_day"], errors="coerce").dt.date
    frame["expiry"] = pd.to_datetime(frame["expiry"], errors="coerce").dt.date
    frame["option_type"] = (
        frame["option_type"].astype(str).str.upper().str.strip().map({"CE": "call", "PE": "put"})
    )
    frame["strike"] = pd.to_numeric(frame["strike"], errors="coerce")
    for column in ["close", "volume", "open_interest"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    # Some downloaded expiry files repeat identical minute-bar rows. Collapse
    # them to one contract/time observation; do not average duplicate records.
    key = ["timestamp", "trading_day", "expiry", "strike", "option_type"]
    duplicated = frame.duplicated(subset=key, keep=False)
    if duplicated.any():
        non_key = [column for column in frame.columns if column not in key]
        conflicts = (
            frame.loc[duplicated]
            .groupby(key, dropna=False)[non_key]
            .nunique(dropna=False)
            .gt(1)
            .any(axis=1)
        )
        if conflicts.any():
            raise ValueError(f"{path} contains conflicting duplicate contract/time rows")
        frame = frame.drop_duplicates(subset=key, keep="first")
    return frame.dropna(subset=key + ["close", "volume", "open_interest"])


def build_historical_iv():
    if not OPTIONS_DIR.exists():
        raise FileNotFoundError(f"Missing raw option data directory: {OPTIONS_DIR}")
    if not SPOT_PATH.exists():
        raise FileNotFoundError(f"Missing NIFTY spot data: {SPOT_PATH}")

    spot = pd.read_parquet(SPOT_PATH)
    if not {"timestamp", "trading_day", "close"}.issubset(spot.columns):
        raise ValueError("NIFTY spot data must contain timestamp, trading_day, and close")
    spot["timestamp"] = _to_ist(spot["timestamp"])
    spot["trading_day"] = pd.to_datetime(spot["trading_day"], errors="coerce").dt.date
    spot["close"] = pd.to_numeric(spot["close"], errors="coerce")
    spot = (
        spot.dropna(subset=["timestamp", "trading_day", "close"])
        .sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
    )
    spot_by_day = {day: group for day, group in spot.groupby("trading_day", sort=False)}
    trading_days = sorted(spot["trading_day"].unique())

    rows = []
    stats = {"files": 0, "raw_rows": 0, "candidate_pairs": 0, "valid_pairs": 0}
    for path in sorted(OPTIONS_DIR.glob("*.parquet")):
        options = _prepare_option_file(path)
        stats["files"] += 1
        stats["raw_rows"] += len(options)

        for day, day_quotes in options.groupby("trading_day", sort=True):
            spot_day = spot_by_day.get(day)
            if spot_day is None or day is None:
                continue
            target = pd.Timestamp(f"{day} {SNAPSHOT_TIME}", tz=TIMEZONE)
            eligible = day_quotes[day_quotes["timestamp"] <= target].copy()
            if eligible.empty:
                continue
            eligible = (
                eligible.sort_values("timestamp")
                .groupby(["expiry", "strike", "option_type"], sort=False, as_index=False)
                .tail(1)
                .copy()
            )
            eligible["option_age_seconds"] = (target - eligible["timestamp"]).dt.total_seconds()
            eligible = eligible[
                (eligible["option_age_seconds"] >= 0)
                & (eligible["option_age_seconds"] <= MAX_OPTION_AGE.total_seconds())
                & (eligible["close"] > 0)
                & (eligible["volume"] >= MIN_VOLUME)
                & (eligible["open_interest"] >= MIN_OPEN_INTEREST)
                & eligible["option_type"].isin(["call", "put"])
            ].copy()
            if eligible.empty:
                continue

            eligible = _asof_spot(eligible, spot_day)
            eligible["spot_age_seconds"] = (
                eligible["timestamp"] - eligible["spot_timestamp"]
            ).dt.total_seconds()
            eligible = eligible.dropna(subset=["spot_timestamp", "spot_close"])
            eligible = eligible[
                (eligible["spot_age_seconds"] >= 0)
                & (eligible["spot_age_seconds"] <= MAX_SPOT_AGE.total_seconds())
                & (eligible["spot_close"] > 0)
            ]
            if eligible.empty:
                continue

            for expiry, expiry_quotes in eligible.groupby("expiry", sort=True):
                by_strike = {float(k): g for k, g in expiry_quotes.groupby("strike", sort=True)}
                paired = []
                for strike, contract_rows in by_strike.items():
                    call_rows = contract_rows[contract_rows["option_type"] == "call"]
                    put_rows = contract_rows[contract_rows["option_type"] == "put"]
                    if call_rows.empty or put_rows.empty:
                        continue
                    call = call_rows.iloc[-1]
                    put = put_rows.iloc[-1]
                    if abs(call["timestamp"] - put["timestamp"]) > MAX_PAIRED_QUOTE_GAP:
                        continue
                    spot_pair = float((call["spot_close"] + put["spot_close"]) / 2)
                    moneyness_pct = abs(strike / spot_pair - 1) * 100
                    if moneyness_pct <= MAX_ATM_MONEYNESS_PCT:
                        paired.append((moneyness_pct, strike, call, put, spot_pair))
                if not paired:
                    continue
                stats["candidate_pairs"] += len(paired)
                _, strike, call, put, pair_spot = min(paired, key=lambda item: (item[0], item[1]))
                expiry_timestamp = pd.Timestamp(f"{expiry} 15:30:00", tz=TIMEZONE)
                expiry_trading_sessions = sum(day < session <= expiry for session in trading_days)
                # Forecasts are evaluated at the daily close. Requiring option
                # and spot marks at that same timestamp avoids using a close
                # forecast with an earlier intraday IV mark.
                forecast_origin_date = day
                forecast_horizon_days = (
                    sum(forecast_origin_date < session <= expiry for session in trading_days)
                    if forecast_origin_date is not None else np.nan
                )

                pair_rows = []
                for option in [call, put]:
                    t_years = (expiry_timestamp - option["timestamp"]).total_seconds() / (365 * 24 * 60 * 60)
                    if t_years <= 0:
                        pair_rows = []
                        break
                    try:
                        iv = calculate_iv(
                            market_price=float(option["close"]),
                            S=float(option["spot_close"]),
                            K=float(strike),
                            T=float(t_years),
                            r=RISK_FREE_RATE,
                            q=DIVIDEND_YIELD,
                            option_type=option["option_type"],
                        )
                    except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                        pair_rows = []
                        break
                    if not np.isfinite(iv) or not 0 < iv <= MAX_IV:
                        pair_rows = []
                        break
                    pair_rows.append({
                        "snapshot_date": day,
                        "snapshot_target": target,
                        "timestamp": option["timestamp"],
                        "spot_timestamp": option["spot_timestamp"],
                        "symbol": str(option.get("symbol", "NIFTY")),
                        "expiry": expiry,
                        "expiry_timestamp": expiry_timestamp,
                        "days_to_expiry_trading": int(expiry_trading_sessions),
                        "forecast_origin_date": forecast_origin_date,
                        "forecast_horizon_days": forecast_horizon_days,
                        "strike": float(strike),
                        "option_type": option["option_type"],
                        "option_close": float(option["close"]),
                        "volume": int(option["volume"]),
                        "open_interest": float(option["open_interest"]),
                        "spot_close": float(option["spot_close"]),
                        "moneyness_pct": float((strike / option["spot_close"] - 1) * 100),
                        "option_age_seconds": float(option["option_age_seconds"]),
                        "spot_age_seconds": float(option["spot_age_seconds"]),
                        "pair_spot_close": pair_spot,
                        "time_to_expiry_years": float(t_years),
                        "implied_volatility": float(iv),
                        "implied_volatility_pct": float(iv * 100),
                        "risk_free_rate_assumption": RISK_FREE_RATE,
                        "dividend_yield_assumption": DIVIDEND_YIELD,
                        "price_source": "1-minute candle close; indicative, not executable quote",
                    })
                if len(pair_rows) == 2:
                    rows.extend(pair_rows)
                    stats["valid_pairs"] += 1

    output_columns = [
        "snapshot_date", "snapshot_target", "timestamp", "spot_timestamp", "symbol",
        "expiry", "expiry_timestamp", "days_to_expiry_trading", "forecast_origin_date",
        "forecast_horizon_days", "strike", "option_type",
        "option_close", "volume", "open_interest", "spot_close", "moneyness_pct",
        "option_age_seconds", "spot_age_seconds", "pair_spot_close", "time_to_expiry_years",
        "implied_volatility", "implied_volatility_pct", "risk_free_rate_assumption",
        "dividend_yield_assumption", "price_source",
    ]
    result = pd.DataFrame(rows, columns=output_columns)
    if not result.empty:
        key = ["snapshot_date", "expiry", "strike", "option_type"]
        if result.duplicated(key).any():
            raise ValueError("Duplicate historical IV contract observations detected")
        if not result["option_type"].isin(["call", "put"]).all():
            raise ValueError("Unexpected option type in historical IV output")
        if not result["implied_volatility"].between(0, MAX_IV, inclusive="neither").all():
            raise ValueError("Invalid IV escaped historical IV validation")
        if (result["option_age_seconds"] > MAX_OPTION_AGE.total_seconds()).any():
            raise ValueError("Stale option quote escaped historical IV validation")
        if (result["spot_age_seconds"] > MAX_SPOT_AGE.total_seconds()).any():
            raise ValueError("Stale spot observation escaped historical IV validation")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)
    stats["valid_iv_observations"] = len(result)
    print("Historical IV build summary:", stats)
    print("Historical IV date range:",
          result["snapshot_date"].min() if not result.empty else "none", "to",
          result["snapshot_date"].max() if not result.empty else "none")
    print("Saved:", OUTPUT_PATH)
    return result


if __name__ == "__main__":
    build_historical_iv()
