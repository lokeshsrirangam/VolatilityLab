
import numpy as np
import pandas as pd
from pathlib import Path


def calculate_features(df):
    """
    Calculate daily returns and realized volatility.
    """

    df = df.copy()

    # 1. Simple daily return
    df["daily_return"] = df["Close"].pct_change(fill_method=None)

    # 2. Logarithmic daily return
    df["log_return"] = np.log(
        df["Close"] / df["Close"].shift(1)
    )

    # 3. 20-day rolling volatility
    df["volatility_20d"] = (
        df["log_return"].rolling(20).std()
        * np.sqrt(252)
        * 100
    )

    # 4. 60-day rolling volatility
    df["volatility_60d"] = (
        df["log_return"].rolling(60).std()
        * np.sqrt(252)
        * 100
    )

    # 5. Absolute daily return
    df["absolute_return"] = df["log_return"].abs()

    return df


def main():

    input_path = Path("data/raw/spot/nifty_50_daily.csv")

    df = pd.read_csv(
        input_path,
        index_col=0,
        parse_dates=True
    )

    result = calculate_features(df)

    # Save calculated features
    output_path = Path("data/features")
    output_path.mkdir(parents=True, exist_ok=True)

    result.to_csv(output_path / "nifty_features.csv")

    print("\nFeature engineering completed!")

    print("\nLatest results:")
    print(
        result[
            [
                "Close",
                "daily_return",
                "log_return",
                "volatility_20d",
                "volatility_60d"
            ]
        ].tail(10)
    )

    print("\nSaved to data/features/nifty_features.csv")


if __name__ == "__main__":
    main()
