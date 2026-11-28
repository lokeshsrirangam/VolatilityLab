
from scipy.optimize import brentq
from src.pricing.black_scholes import black_scholes_price


def calculate_iv(
    market_price,
    S,
    K,
    T,
    r,
    q=0.0,
    option_type="call"
):
    """
    Calculate implied volatility from market option price.
    """

    if market_price <= 0:
        raise ValueError("Market price must be positive.")

    if S <= 0 or K <= 0 or T <= 0:
        raise ValueError("S, K and T must be positive.")

    if option_type not in ("call", "put"):
        raise ValueError("Use call or put.")

    # No-arbitrage lower bounds
    if option_type == "call":
        lower_bound = max(
            S * __import__("numpy").exp(-q * T)
            - K * __import__("numpy").exp(-r * T),
            0
        )
        upper_bound = S * __import__("numpy").exp(-q * T)

    else:
        lower_bound = max(
            K * __import__("numpy").exp(-r * T)
            - S * __import__("numpy").exp(-q * T),
            0
        )
        upper_bound = K * __import__("numpy").exp(-r * T)

    if market_price < lower_bound or market_price >= upper_bound:
        raise ValueError(
            "Market price violates Black-Scholes no-arbitrage bounds."
        )

    def objective(sigma):

        model_price = black_scholes_price(
            S, K, T, r, sigma, option_type, q
        )

        return model_price - market_price

    implied_volatility = brentq(
        objective,
        1e-6,
        5.0
    )

    return implied_volatility


if __name__ == "__main__":

    iv = calculate_iv(
        market_price=500,
        S=26000,
        K=26000,
        T=30 / 365,
        r=0.06,
        q=0.01,
        option_type="call"
    )

    print("Implied Volatility:", iv)
    print("Implied Volatility (%):", iv * 100)
