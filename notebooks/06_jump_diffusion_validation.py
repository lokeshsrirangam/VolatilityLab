
from src.models.merton_jump_diffusion import merton_jump_diffusion
from src.pricing.black_scholes import black_scholes_price

S0 = 26000
K = 26000
T = 30 / 365
r = 0.06
q = 0.01
sigma = 0.15

# Black-Scholes benchmark
bs_price = black_scholes_price(
    S0, K, T, r, sigma, "call", q
)

# Merton with no jumps
merton_result = merton_jump_diffusion(
    S0=S0,
    K=K,
    T=T,
    r=r,
    q=q,
    sigma=sigma,
    jump_intensity=0,
    jump_mean=-0.10,
    jump_volatility=0.20,
    option_type="call",
    n_paths=200_000,
    seed=42
)

print("Black-Scholes price:", bs_price)
print("Merton no-jump price:", merton_result["option_price"])
print("Merton 95% CI:", merton_result["confidence_interval_95"])
