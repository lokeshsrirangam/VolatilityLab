
from pathlib import Path
import pandas as pd


OPTIONS_PATH = "data/raw/options/NIFTY/2021-05-27.parquet"
SPOT_PATH = "data/raw/index/NIFTY.parquet"

OUTPUT_PATH = "data/processed/nifty_options_spot_matched.parquet"


def prepare_data():

    # Load data
    options = pd.read_parquet(OPTIONS_PATH)
    spot = pd.read_parquet(SPOT_PATH)

    # Parse timestamps
    options["timestamp"] = pd.to_datetime(options["timestamp"])
    spot["timestamp"] = pd.to_datetime(spot["timestamp"])

    # Normalize trading-day keys
    options["trading_day"] = pd.to_datetime(
        options["trading_day"]
    ).dt.strftime("%Y-%m-%d")

    spot["trading_day"] = pd.to_datetime(
        spot["trading_day"]
    ).dt.strftime("%Y-%m-%d")

    # Convert numeric columns
    options["close"] = pd.to_numeric(
        options["close"], errors="coerce"
    )

    options["strike"] = pd.to_numeric(
        options["strike"], errors="coerce"
    )

    spot["close"] = pd.to_numeric(
        spot["close"], errors="coerce"
    )

    # Keep valid observations
    options = options.dropna(
        subset=[
            "timestamp", "trading_day", "expiry",
            "close", "strike", "option_type"
        ]
    )

    spot = spot.dropna(
        subset=["timestamp", "trading_day", "close"]
    )

    options = options[
        (options["close"] > 0)
        & (options["strike"] > 0)
    ].copy()

    spot = spot[spot["close"] > 0].copy()

    # Keep NIFTY spot only
    spot = spot[
        spot["symbol"].astype(str).str.upper() == "NIFTY"
    ].copy()

    # Remove duplicate observations
    options = options.drop_duplicates(
        subset=[
            "timestamp", "trading_day",
            "symbol", "strike", "option_type", "expiry"
        ]
    )

    spot = spot.drop_duplicates(
        subset=["timestamp", "trading_day"],
        keep="last"
    )

    # Rename prices so they are unambiguous
    options = options.rename(
        columns={"close": "option_close"}
    )

    spot = spot.rename(
        columns={"close": "spot_close"}
    )

    # Keep only required spot columns
    spot = spot[
        ["timestamp", "trading_day", "spot_close"]
    ]

    # merge_asof requires sorting by timestamp
    options = options.sort_values(
        ["timestamp", "trading_day"]
    )

    spot = spot.sort_values(
        ["timestamp", "trading_day"]
    )

    # Match each option with the latest spot observation
    # at or before its timestamp, within one minute.
    matched = pd.merge_asof(
        options,
        spot,
        on="timestamp",
        by="trading_day",
        direction="backward",
        tolerance=pd.Timedelta("1min")
    )

    # Report matching quality
    total = len(matched)
    valid = matched["spot_close"].notna().sum()

    print("\nDATA MATCHING REPORT")
    print("--------------------")
    print("Option records:", total)
    print("Matched spot records:", valid)
    print("Unmatched records:", total - valid)

    if total:
        print("Matching percentage:", round(valid / total * 100, 2))

    # Remove rows without a matching spot price
    matched = matched.dropna(
        subset=["spot_close"]
    ).copy()

    # Save
    Path("data/processed").mkdir(
        parents=True, exist_ok=True
    )

    matched.to_parquet(
        OUTPUT_PATH,
        index=False
    )

    print("\nSaved:", OUTPUT_PATH)
    print("Final shape:", matched.shape)

    print("\nPreview:")
    print(
        matched[
            [
                "timestamp",
                "trading_day",
                "expiry",
                "strike",
                "option_type",
                "option_close",
                "spot_close"
            ]
        ].head()
    )


if __name__ == "__main__":
    prepare_data()
