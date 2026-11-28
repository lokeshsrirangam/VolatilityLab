
from src.models.rough_volatility import rough_bergomi_price
from src.pricing.black_scholes import black_scholes_price

S0 = 26000
K = 26000
T = 30 / 365
r = 0.06
q = 0.01

xi0 = 0.15**2

# Black-Scholes benchmark
bs_price = black_scholes_price(
    S0, K, T, r, xi0**0.5, "call", q
)

# Rough Bergomi with eta = 0
result = rough_bergomi_price(
    S0=S0,
    K=K,
    T=T,
    r=r,
    q=q,
    xi0=xi0,
    eta=0.0,
    H=0.10,
    rho=-0.70,
    option_type="call",
    steps=100,
    n_paths=100000,
    seed=42
)

print("Black-Scholes price:", bs_price)
print("Rough Bergomi eta=0:", result["option_price"])
print("95% confidence interval:", result["confidence_interval_95"])
