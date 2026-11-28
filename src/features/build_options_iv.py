
from pathlib import Path

import numpy as np
import pandas as pd

from src.pricing.implied_volatility import calculate_iv


INPUT_PATH = "data/processed/nifty_options_spot_matched.parquet"
OUTPUT_PATH = "data/features/nifty_options_iv.csv"

# Provisional assumptions for this first experiment.
# We will replace these with date-specific market inputs later.
RISK_FREE_RATE = 0.05
DIVIDEND_YIELD = 0.01


def build_options_iv():

    df = pd.read_parquet(INPUT_PATH)

    # Convert timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Expiry is the contract's expiry date.
    # Use 15:30 IST as the assumed expiry settlement time.
    expiry_date = pd.to_datetime(df["expiry"])

    expiry_timestamp = (
        expiry_date.dt.tz_localize("Asia/Kolkata")
        + pd.Timedelta(hours=15, minutes=30)
    )

    # Calculate time to expiry in years
    df["time_to_expiry"] = (
        expiry_timestamp - df["timestamp"]
    ).dt.total_seconds() / (365 * 24 * 60 * 60)

    # Normalize CE / PE labels
    df["option_type"] = (
        df["option_type"].astype(str).str.upper().str.strip()
    )

    df["option_type"] = df["option_type"].map({
        "CE": "call",
        "PE": "put"
    })

    # Keep valid contracts
    df = df.dropna(
        subset=[
            "spot_close",
            "option_close",
            "strike",
            "time_to_expiry",
            "option_type"
        ]
    ).copy()

    df = df[
        (df["spot_close"] > 0)
        & (df["option_close"] > 0)
        & (df["strike"] > 0)
        & (df["time_to_expiry"] > 0)
    ].copy()

    print("\nIV CALCULATION")
    print("------------------------")
    print("Input observations:", len(df))

    iv_values = []
    valid_indices = []
    failed_count = 0

    for idx, row in df.iterrows():

        try:

            iv = calculate_iv(
                market_price=float(row["option_close"]),
                S=float(row["spot_close"]),
                K=float(row["strike"]),
                T=float(row["time_to_expiry"]),
                r=RISK_FREE_RATE,
                q=DIVIDEND_YIELD,
                option_type=row["option_type"]
            )

            if np.isfinite(iv) and 0 < iv <= 5:

                iv_values.append(iv)
                valid_indices.append(idx)

            else:
                failed_count += 1

        except (ValueError, RuntimeError, OverflowError):
            failed_count += 1

    # Keep only successfully calculated IV observations
    result = df.loc[valid_indices].copy()

    result["implied_volatility"] = iv_values
    result["implied_volatility_pct"] = (
        result["implied_volatility"] * 100
    )

    # Save the output
    Path("data/features").mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("Valid IV observations:", len(result))
    print("Failed observations:", failed_count)

    print("\nIV SUMMARY")
    print("------------------------")

    print(
        result["implied_volatility_pct"].describe()
    )

    print("\nOPTION TYPE COUNTS")
    print(result["option_type"].value_counts())

    print("\nSAVED:", OUTPUT_PATH)

    print("\nPREVIEW")
    print(
        result[
            [
                "timestamp",
                "strike",
                "option_type",
                "option_close",
                "spot_close",
                "implied_volatility_pct"
            ]
        ].head(10)
    )


if __name__ == "__main__":
    build_options_iv()
