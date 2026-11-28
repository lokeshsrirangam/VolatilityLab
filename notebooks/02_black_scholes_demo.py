
from src.pricing.black_scholes import (
    black_scholes_price,
    calculate_greeks,
    implied_volatility
)

# NIFTY example inputs
S = 26000
K = 26000
days_to_expiry = 30

T = days_to_expiry / 365

r = 0.06
q = 0.01
sigma = 0.15

# Calculate prices
call_price = black_scholes_price(
    S, K, T, r, sigma, "call", q
)

put_price = black_scholes_price(
    S, K, T, r, sigma, "put", q
)

# Calculate Greeks
greeks = calculate_greeks(S, K, T, r, sigma, q)

# Display results
print("NIFTY OPTIONS PRICING")
print("---------------------")

print("Spot:", S)
print("Strike:", K)
print("Days to expiry:", days_to_expiry)

print("\nCALL PRICE:", round(call_price, 2))
print("PUT PRICE:", round(put_price, 2))

print("\nCALL GREEKS")
for name, value in greeks["call"].items():
    print(name, ":", round(value, 6))

print("\nPUT GREEKS")
for name, value in greeks["put"].items():
    print(name, ":", round(value, 6))

# Demonstrate implied volatility calculation
# Here we use the model call price as a test market price.
iv = implied_volatility(
    call_price, S, K, T, r, "call", q
)

print("\nIMPLIED VOLATILITY:", round(iv * 100, 2), "%")

parity_left = call_price - put_price

parity_right = (
    S * __import__("math").exp(-q * T)
    - K * __import__("math").exp(-r * T)
)

print("\nPUT-CALL PARITY")
print("Call - Put:", round(parity_left, 6))
print("Theoretical:", round(parity_right, 6))
print("Difference:", round(abs(parity_left - parity_right), 10))

for vol in [0.10, 0.15, 0.20, 0.25, 0.30]:

    price = black_scholes_price(
        S, K, T, r, vol, "call", q
    )

    print(
        f"Volatility: {vol*100:.0f}% | "
        f"Call Price: {price:.2f}"
    )