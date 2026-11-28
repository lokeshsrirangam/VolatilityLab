
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/features/nifty_iv_snapshot.csv")

spot = df["spot_close"].iloc[0]

# Filter extreme IV observations for visualization
df = df[
    (df["implied_volatility"] > 0)
    & (df["implied_volatility"] < 1.0)
].copy()

df["moneyness"] = df["strike"] / spot

calls = df[df["option_type"] == "call"].sort_values("strike")
puts = df[df["option_type"] == "put"].sort_values("strike")

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Chart 1: IV against strike
axes[0].plot(
    calls["strike"],
    calls["implied_volatility_pct"],
    marker="o",
    label="Calls"
)

axes[0].plot(
    puts["strike"],
    puts["implied_volatility_pct"],
    marker="o",
    label="Puts"
)

axes[0].axvline(
    spot,
    linestyle="--",
    label="ATM Spot"
)

axes[0].set_title("NIFTY Implied Volatility Smile")
axes[0].set_xlabel("Strike Price")
axes[0].set_ylabel("Implied Volatility (%)")
axes[0].legend()
axes[0].grid(True)

# Chart 2: IV against moneyness
axes[1].scatter(
    calls["moneyness"],
    calls["implied_volatility_pct"],
    label="Calls"
)

axes[1].scatter(
    puts["moneyness"],
    puts["implied_volatility_pct"],
    label="Puts"
)

axes[1].axvline(
    1.0,
    linestyle="--",
    label="ATM"
)

axes[1].set_title("IV vs Moneyness")
axes[1].set_xlabel("Strike / Spot")
axes[1].set_ylabel("Implied Volatility (%)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()
