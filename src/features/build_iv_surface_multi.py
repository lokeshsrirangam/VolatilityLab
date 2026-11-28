
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from huggingface_hub import hf_hub_download
from src.pricing.implied_volatility import calculate_iv

# Configuration
REPO_ID = "bsakash137/india-index-options-1m"

EXPIRIES = ["2021-05-27", "2021-06-03"]

TARGET = pd.Timestamp("2021-05-24 14:30:00", tz="Asia/Kolkata")

R = 0.05
Q = 0.01

MAX_AGE = pd.Timedelta(minutes=5)

OUTPUT = Path("data/features")
OUTPUT.mkdir(parents=True, exist_ok=True)


def to_ist(series):
    series = pd.to_datetime(series, errors="coerce")

    if series.dt.tz is None:
        return series.dt.tz_localize("Asia/Kolkata")

    return series.dt.tz_convert("Asia/Kolkata")


# Load spot
spot_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="index/NIFTY.parquet",
    repo_type="dataset",
    local_dir="data/raw"
)

spot = pd.read_parquet(spot_path)
spot["timestamp"] = to_ist(spot["timestamp"])

spot = spot[spot["timestamp"] <= TARGET].sort_values("timestamp")

spot_row = spot.iloc[-1]

if TARGET - spot_row["timestamp"] > pd.Timedelta(minutes=1):
    raise ValueError("Spot observation is too old.")

S = float(spot_row["close"])

print("NIFTY spot:", S)

all_results = []

# Process every expiry
for expiry in EXPIRIES:

    print(f"\nProcessing {expiry}")

    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=f"options/NIFTY/{expiry}.parquet",
        repo_type="dataset",
        local_dir="data/raw"
    )

    options = pd.read_parquet(path)
    options["timestamp"] = to_ist(options["timestamp"])

    # Keep observations within five minutes before snapshot
    options = options[
        (options["timestamp"] <= TARGET) &
        (options["timestamp"] >= TARGET - MAX_AGE)
    ].copy()

    if options.empty:
        print("No observations at snapshot time. Skipping.")
        continue

    options["option_type"] = (
        options["option_type"].astype(str).str.upper()
    )

    # Latest observation for each strike and option type
    options = (
        options.sort_values("timestamp")
        .groupby(["strike", "option_type"], as_index=False)
        .tail(1)
    )

    expiry_time = pd.Timestamp(
        expiry + " 15:30:00",
        tz="Asia/Kolkata"
    )

    T = (expiry_time - TARGET).total_seconds() / (
        365 * 24 * 60 * 60
    )

    if T <= 0:
        continue

    for _, row in options.iterrows():

        option_type = row["option_type"]

        if option_type not in ["CE", "PE"]:
            continue

        K = float(row["strike"])
        market_price = float(row["close"])

        if not np.isfinite(market_price) or market_price <= 0:
            continue

        try:
            iv = calculate_iv(
                market_price=market_price,
                S=S,
                K=K,
                T=T,
                r=R,
                q=Q,
                option_type="call" if option_type == "CE" else "put"
            )

            if iv is None or not np.isfinite(iv) or not (0 < iv <= 2):
                continue

            all_results.append({
                "expiry": expiry,
                "days_to_expiry": T * 365,
                "strike": K,
                "spot": S,
                "moneyness": K / S,
                "option_type": option_type,
                "market_price": market_price,
                "implied_volatility": iv
            })

        except (ValueError, RuntimeError, OverflowError):
            continue


# Save contract-level IV data
result = pd.DataFrame(all_results)

if result.empty:
    raise ValueError("No valid IV observations were calculated.")

result.to_csv(
    OUTPUT / "nifty_iv_surface_data.csv",
    index=False
)

print("\nSurface data summary")
print(result.groupby("expiry").agg(
    contracts=("implied_volatility", "count"),
    strikes=("strike", "nunique"),
    mean_iv=("implied_volatility", "mean")
))


# Average call and put IV at each strike and expiry
surface_data = (
    result.groupby(
        ["expiry", "days_to_expiry", "moneyness"],
        as_index=False
    )
    .agg(implied_volatility=("implied_volatility", "mean"))
)

# 3D plot using actual observations
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection="3d")

x = surface_data["moneyness"].to_numpy()
y = surface_data["days_to_expiry"].to_numpy()
z = surface_data["implied_volatility"].to_numpy() * 100

scatter = ax.scatter(
    x, y, z,
    c=z,
    cmap="viridis",
    s=35
)

# Triangulated surface, when there are enough points
if len(surface_data) >= 3 and len(np.unique(y)) >= 2:
    ax.plot_trisurf(
        x, y, z,
        cmap="viridis",
        alpha=0.45,
        linewidth=0.2
    )

ax.set_xlabel("Moneyness (Strike / Spot)")
ax.set_ylabel("Days to Expiry")
ax.set_zlabel("Implied Volatility (%)")
ax.set_title("NIFTY Multi-Expiry Implied Volatility Surface")

fig.colorbar(scatter, ax=ax, shrink=0.6, label="IV (%)")

plt.tight_layout()
plt.savefig(OUTPUT / "nifty_iv_surface_multi.png", dpi=150)
plt.show()

print("\nSaved:")
print("data/features/nifty_iv_surface_data.csv")
print("data/features/nifty_iv_surface_multi.png")
