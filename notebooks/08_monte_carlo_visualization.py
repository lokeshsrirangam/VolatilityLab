
import matplotlib.pyplot as plt

from src.models.monte_carlo import simulate_gbm_paths

paths = simulate_gbm_paths(
    S0=26000,
    T=30 / 365,
    r=0.06,
    q=0.01,
    sigma=0.15,
    steps=252,
    n_paths=1000
)

plt.figure(figsize=(12, 6))

for i in range(50):
    plt.plot(paths[i], alpha=0.5)

plt.title("Monte Carlo NIFTY Price Simulations")
plt.xlabel("Trading Steps")
plt.ylabel("Simulated NIFTY Price")
plt.grid(True)

plt.show()

