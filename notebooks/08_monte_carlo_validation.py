
from src.models.monte_carlo import price_option_mc
from src.pricing.black_scholes import black_scholes_price

S0 = 26000
K = 26000
T = 30 / 365
r = 0.06
q = 0.01
sigma = 0.15

# Black-Scholes benchmark
bs_call = black_scholes_price(
    S0, K, T, r, sigma, "call", q
)

# Monte Carlo estimate
mc_result = price_option_mc(
    S0, K, T, r, q, sigma,
    option_type="call",
    n_paths=500_000,
    seed=42
)

print("Black-Scholes:", bs_call)
print("Monte Carlo:", mc_result["option_price"])
print("Standard Error:", mc_result["standard_error"])
print("95% CI:", mc_result["confidence_interval_95"])

print(
    "Absolute Difference:",
    abs(bs_call - mc_result["option_price"])
)

