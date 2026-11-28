
from src.pricing.binomial_tree import binomial_option_price
from src.pricing.black_scholes import black_scholes_price

S = 26000
K = 26000
T = 30 / 365
r = 0.06
sigma = 0.15
q = 0.01

bs_call = black_scholes_price(
    S, K, T, r, sigma, "call", q
)

print("Black-Scholes Call:", bs_call)
print("\nBinomial convergence:")

for steps in [10, 25, 50, 100, 250, 500, 1000]:

    tree_price = binomial_option_price(
        S, K, T, r, sigma,
        option_type="call",
        exercise_type="european",
        steps=steps,
        q=q
    )

    error = abs(tree_price - bs_call)

    print(
        f"Steps: {steps:4d} | "
        f"Tree: {tree_price:.6f} | "
        f"BS: {bs_call:.6f} | "
        f"Error: {error:.6f}"
    )
