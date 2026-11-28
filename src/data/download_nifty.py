
import yfinance as yf
import pandas as pd
from pathlib import Path


def download_nifty_data():
    """
    Download NIFTY 50 daily historical data.
    """

    ticker = "^NSEI"

    print("Downloading NIFTY 50 historical data...")

    nifty = yf.Ticker(ticker)

    df = nifty.history(
        period="10y",
        interval="1d",
        auto_adjust=False
    )

    if df.empty:
        raise ValueError("No NIFTY data received. Check data access.")

    # Keep only the required market columns
    required_columns = ["Open", "High", "Low", "Close", "Volume"]
    df = df[required_columns].copy()

    # Remove rows without a closing price
    df = df.dropna(subset=["Close"])

    # Remove timezone information for consistent storage
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    # Save the raw data
    output_path = Path("data/raw/spot")
    output_path.mkdir(parents=True, exist_ok=True)

    file_path = output_path / "nifty_50_daily.csv"

    df.to_csv(file_path)

    print("\nDownload completed!")
    print("Total rows:", len(df))
    print("First date:", df.index.min())
    print("Last date:", df.index.max())
    print("Saved to:", file_path)

    print("\nLatest observations:")
    print(df.tail())

    return df


if __name__ == "__main__":
    download_nifty_data()
