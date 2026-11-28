
import pandas as pd
import numpy as np
from pathlib import Path

from src.pricing.implied_volatility import calculate_iv


OPTIONS_PATH = "data/raw/options/NIFTY/2021-05-27.parquet"
SPOT_PATH = "data/raw/index/NIFTY.parquet"

OUTPUT_PATH = "data/features/nifty_iv_snapshot.csv"

TRADING_DATE = "2021-05-24"
SNAPSHOT_TIME = "14:30:00"
MAX_QUOTE_AGE = pd.Timedelta("5min")

RISK_FREE_RATE = 0.05
DIVIDEND_YIELD = 0.01


def build_snapshot():

    options = pd.read_parquet(OPTIONS_PATH)
    spot = pd.read_parquet(SPOT_PATH)

    options["timestamp"] = pd.to_datetime(options["timestamp"])
    spot["timestamp"] = pd.to_datetime(spot["timestamp"])

    options["trading_day"] = options["trading_day"].astype(str)
    spot["trading_day"] = spot["trading_day"].astype(str)

    options["expiry"] = pd.to_datetime(options["expiry"])

    # Select trading date
    options = options[
        options["trading_day"] == TRADING_DATE
    ].copy()

    spot = spot[
        spot["trading_day"] == TRADING_DATE
    ].copy()

    # Define common snapshot time
    target = pd.Timestamp(
        f"{TRADING_DATE} {SNAPSHOT_TIME}",
        tz="Asia/Kolkata"
    )

    # Select spot at or immediately before snapshot time
    spot_before = spot[
        spot["timestamp"] <= target
    ].sort_values("timestamp")

    if spot_before.empty:
        raise ValueError("No NIFTY spot observation before snapshot.")

    spot_row = spot_before.iloc[-1]

    if target - spot_row["timestamp"] > pd.Timedelta("1min"):
        raise ValueError("Spot observation is too old for this snapshot.")

    spot_price = float(spot_row["close"])

    # Select option observations before snapshot
    options = options[
        options["timestamp"] <= target
    ].copy()

    options = options.sort_values("timestamp")

    # Select latest observation for each contract
    contract_columns = [
        "trading_day",
        "expiry",
        "strike",
        "option_type"
    ]

    snapshot = (
        options.groupby(contract_columns, as_index=False)
        .tail(1)
        .copy()
    )

    # Reject stale option observations
    snapshot["quote_age"] = (
        target - snapshot["timestamp"]
    )

    snapshot = snapshot[
        snapshot["quote_age"] <= MAX_QUOTE_AGE
    ].copy()

    # Use the same spot for all contracts
    snapshot["spot_close"] = spot_price

    snapshot["option_type"] = (
        snapshot["option_type"].str.upper().map({
            "CE": "call",
            "PE": "put"
        })
    )

    # Time to expiry
    expiry_timestamp = (
        snapshot["expiry"]
        .dt.tz_localize("Asia/Kolkata")
        + pd.Timedelta(hours=15, minutes=30)
    )

    snapshot["time_to_expiry"] = (
        expiry_timestamp - target
    ).dt.total_seconds() / (365 * 24 * 60 * 60)

    snapshot = snapshot.dropna(
        subset=[
            "close",
            "strike",
            "option_type",
            "time_to_expiry"
        ]
    )

    snapshot = snapshot[
        (snapshot["close"] > 0)
        & (snapshot["strike"] > 0)
        & (snapshot["time_to_expiry"] > 0)
    ].copy()

    iv_values = []
    valid_rows = []

    for idx, row in snapshot.iterrows():

        try:

            iv = calculate_iv(
                market_price=float(row["close"]),
                S=spot_price,
                K=float(row["strike"]),
                T=float(row["time_to_expiry"]),
                r=RISK_FREE_RATE,
                q=DIVIDEND_YIELD,
                option_type=row["option_type"]
            )

            if np.isfinite(iv) and 0 < iv <= 2:

                iv_values.append(iv)
                valid_rows.append(idx)

        except (ValueError, RuntimeError, OverflowError):
            continue

    result = snapshot.loc[valid_rows].copy()

    result["implied_volatility"] = iv_values
    result["implied_volatility_pct"] = (
        result["implied_volatility"] * 100
    )

    result = result.rename(
        columns={"close": "option_close"}
    )

    Path("data/features").mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(OUTPUT_PATH, index=False)

    print("\nNIFTY IV SNAPSHOT")
    print("-----------------------")
    print("Trading date:", TRADING_DATE)
    print("Snapshot time:", target)
    print("NIFTY spot:", spot_price)
    print("Contracts before IV:", len(snapshot))
    print("Valid IV contracts:", len(result))

    print("\nIV SUMMARY")
    print(result["implied_volatility_pct"].describe())

    print("\nPREVIEW")
    print(
        result[
            [
                "strike",
                "option_type",
                "option_close",
                "spot_close",
                "quote_age",
                "implied_volatility_pct"
            ]
        ].head(15)
    )

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    build_snapshot()
