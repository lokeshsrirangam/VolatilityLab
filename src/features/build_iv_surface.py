
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D

# Load option data
df = pd.read_csv("data/features/nifty_iv_snapshot.csv")

# Convert dates
df["expiry"] = pd.to_datetime(df["expiry"])

# Required columns
# Your snapshot's spot price
if "spot" not in df.columns:
    if "spot_price" in df.columns:
        df["spot"] = df["spot_price"]
    elif "spot_close" in df.columns:
        df["spot"] = df["spot_close"]
    else:
        # Existing snapshot used NIFTY spot of 15205.35
        df["spot"] = 15205.35

required = [
    "strike",
    "expiry",
    "implied_volatility",
    "spot"
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

# Clean data
df = df.dropna(subset=required).copy()
df = df[df["implied_volatility"] > 0]

# Calculate time to expiry
snapshot_date = pd.Timestamp("2021-05-24")

df["days_to_expiry"] = (
    df["expiry"] - snapshot_date
).dt.days

df = df[df["days_to_expiry"] > 0]

# Calculate moneyness
df["moneyness"] = df["strike"] / df["spot"]

# Keep reasonable IV values for visualization
df = df[df["implied_volatility"] <= 2.0]

# Average call and put IV at same strike/expiry
surface_data = (
    df.groupby(
        ["moneyness", "days_to_expiry"],
        as_index=False
    )["implied_volatility"]
    .mean()
)

# Pivot for surface
pivot = surface_data.pivot(
    index="days_to_expiry",
    columns="moneyness",
    values="implied_volatility"
)

X, Y = np.meshgrid(
    pivot.columns.values,
    pivot.index.values
)

Z = pivot.values

# Plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X,
    Y,
    Z * 100,
    cmap="viridis",
    edgecolor="none"
)

ax.set_xlabel("Moneyness (Strike / Spot)")
ax.set_ylabel("Days to Expiry")
ax.set_zlabel("Implied Volatility (%)")

ax.set_title("NIFTY Implied Volatility Surface")

fig.colorbar(
    surface,
    ax=ax,
    shrink=0.6,
    label="IV (%)"
)

plt.tight_layout()
plt.savefig(
    "data/features/nifty_iv_surface.png",
    dpi=150
)
plt.show()

print("Saved: data/features/nifty_iv_surface.png")
