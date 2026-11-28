
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from huggingface_hub import hf_hub_download
from src.pricing.implied_volatility import calculate_iv

# ---------------- CONFIG ----------------

REPO_ID = "bsakash137/india-index-options-1m"

EXPIRIES = [
    "2021-05-27",
    "2021-06-03",
    "2021-06-10",
    "2021-06-17",
    "2021-06-24",
]

TARGET = pd.Timestamp("2021-05-24 14:30:00", tz="Asia/Kolkata")

RISK_FREE_RATE = 0.05
DIVIDEND_YIELD = 0.01

MAX_OPTION_AGE = pd.Timedelta(minutes=5)
MAX_SPOT_AGE = pd.Timedelta(minutes=1)

OUTPUT = Path("data/features")
OUTPUT.mkdir(parents=True, exist_ok=True)


def indian_time(series):
    series = pd.to_datetime(series, errors="coerce")

    if series.dt.tz is None:
        return series.dt.tz_localize("Asia/Kolkata")

    return series.dt.tz_convert("Asia/Kolkata")


# ---------------- LOAD SPOT ----------------

print("Loading NIFTY spot data...")

spot_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="index/NIFTY.parquet",
    repo_type="dataset",
    local_dir="data/raw"
)

spot = pd.read_parquet(spot_path)
spot["timestamp"] = indian_time(spot["timestamp"])

spot = spot[spot["timestamp"] <= TARGET].copy()

spot = spot.sort_values("timestamp")

spot_row = spot.iloc[-1]

if TARGET - spot_row["timestamp"] > MAX_SPOT_AGE:
    raise ValueError("Spot price is too old for this snapshot.")

S = float(spot_row["close"])

print("NIFTY spot:", S)


# ---------------- PROCESS EXPIRIES ----------------

results = []

for expiry in EXPIRIES:

    print(f"\nProcessing {expiry}...")

    file_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"options/NIFTY/{expiry}.parquet",
        repo_type="dataset",
        local_dir="data/raw"
    )

    df = pd.read_parquet(file_path)

    df["timestamp"] = indian_time(df["timestamp"])

    df = df[
        (df["timestamp"] <= TARGET) &
        (df["timestamp"] >= TARGET - MAX_OPTION_AGE)
    ].copy()

    if df.empty:
        print("No recent option observations. Skipping.")
        continue

    df["option_type"] = (
        df["option_type"].astype(str).str.upper()
    )

    # Latest available observation per contract
    df = (
        df.sort_values("timestamp")
        .groupby(["strike", "option_type"], as_index=False)
        .tail(1)
    )

    # Find strikes where both calls and puts exist
    pivot = df.pivot_table(
        index="strike",
        columns="option_type",
        values="close",
        aggfunc="last"
    )

    if not {"CE", "PE"}.issubset(pivot.columns):
        print("Call/put data unavailable. Skipping.")
        continue

    common = pivot.dropna(subset=["CE", "PE"])

    if common.empty:
        print("No common call/put strikes. Skipping.")
        continue

    # Choose closest common strike to spot
    K = float(common.index[
        np.argmin(np.abs(common.index.astype(float) - S))
    ])

    call_price = float(common.loc[K, "CE"])
    put_price = float(common.loc[K, "PE"])

    expiry_time = pd.Timestamp(
        expiry + " 15:30:00",
        tz="Asia/Kolkata"
    )

    T = (expiry_time - TARGET).total_seconds() / (
        365 * 24 * 60 * 60
    )

    if T <= 0:
        print("Invalid time to expiry. Skipping.")
        continue

    try:
        call_iv = calculate_iv(
            market_price=call_price,
            S=S,
            K=K,
            T=T,
            r=RISK_FREE_RATE,
            q=DIVIDEND_YIELD,
            option_type="call"
        )

        put_iv = calculate_iv(
            market_price=put_price,
            S=S,
            K=K,
            T=T,
            r=RISK_FREE_RATE,
            q=DIVIDEND_YIELD,
            option_type="put"
        )

    except (ValueError, RuntimeError, OverflowError) as error:
        print("IV calculation failed:", error)
        continue

    valid_ivs = [
        iv for iv in [call_iv, put_iv]
        if iv is not None and np.isfinite(iv) and 0 < iv <= 2
    ]

    if not valid_ivs:
        print("No valid IV. Skipping.")
        continue

    atm_iv = float(np.mean(valid_ivs))

    days = T * 365

    results.append({
        "snapshot_date": TARGET.date().isoformat(),
        "expiry": expiry,
        "days_to_expiry": days,
        "spot": S,
        "atm_strike": K,
        "call_price": call_price,
        "put_price": put_price,
        "call_iv": call_iv,
        "put_iv": put_iv,
        "atm_iv": atm_iv
    })

    print(
        f"Strike: {K} | "
        f"Days: {days:.2f} | "
        f"ATM IV: {atm_iv * 100:.2f}%"
    )


# ---------------- SAVE RESULTS ----------------

term = pd.DataFrame(results)

if term.empty:
    raise ValueError(
        "No expiries produced valid IV. "
        "Check snapshot data availability and timestamps."
    )

term = term.sort_values("days_to_expiry")

term.to_csv(
    OUTPUT / "nifty_iv_term_structure.csv",
    index=False
)

print("\n========== IV TERM STRUCTURE ==========")
print(term.to_string(index=False))


# ---------------- PLOT ----------------

plt.figure(figsize=(10, 6))

plt.plot(
    term["days_to_expiry"],
    term["atm_iv"] * 100,
    marker="o",
    linewidth=2
)

plt.xlabel("Days to Expiry")
plt.ylabel("ATM Implied Volatility (%)")
plt.title("NIFTY ATM Implied Volatility Term Structure")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    OUTPUT / "nifty_iv_term_structure.png",
    dpi=150
)

plt.show()

print("\nSaved:")
print("data/features/nifty_iv_term_structure.csv")
print("data/features/nifty_iv_term_structure.png")
