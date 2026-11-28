
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def calculate_d1_d2(S, K, T, r, sigma, q=0.0):
    """
    Calculate d1 and d2 for Black-Scholes.

    S     = Spot price
    K     = Strike price
    T     = Time to expiry in years
    r     = Annual risk-free rate
    sigma = Annualized volatility
    q     = Annual dividend yield
    """

    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("S, K, T and sigma must be positive.")

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    return d1, d2


def black_scholes_price(
    S, K, T, r, sigma, option_type="call", q=0.0
):
    """
    Calculate European call or put theoretical price.
    """

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)

    if option_type.lower() == "call":

        price = (
            S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2)
        )

    elif option_type.lower() == "put":

        price = (
            K * np.exp(-r * T) * norm.cdf(-d2)
            - S * np.exp(-q * T) * norm.cdf(-d1)
        )

    else:
        raise ValueError("option_type must be call or put")

    return float(price)


def calculate_greeks(S, K, T, r, sigma, q=0.0):
    """
    Calculate Greeks for European call and put options.

    Vega and Rho are reported per 1 percentage-point change.
    Theta is reported per calendar day.
    """

    d1, d2 = calculate_d1_d2(S, K, T, r, sigma, q)

    pdf_d1 = norm.pdf(d1)
    discount_r = np.exp(-r * T)
    discount_q = np.exp(-q * T)

    # Common Gamma
    gamma = (
        discount_q * pdf_d1
        / (S * sigma * np.sqrt(T))
    )

    # Vega per 1 percentage-point IV change
    vega = (
        S * discount_q * pdf_d1 * np.sqrt(T)
    ) / 100

    # Call Greeks
    call_delta = discount_q * norm.cdf(d1)

    call_theta = (
        -S * discount_q * pdf_d1 * sigma
        / (2 * np.sqrt(T))
        - r * K * discount_r * norm.cdf(d2)
        + q * S * discount_q * norm.cdf(d1)
    ) / 365

    call_rho = (
        K * T * discount_r * norm.cdf(d2)
    ) / 100

    # Put Greeks
    put_delta = discount_q * (norm.cdf(d1) - 1)

    put_theta = (
        -S * discount_q * pdf_d1 * sigma
        / (2 * np.sqrt(T))
        + r * K * discount_r * norm.cdf(-d2)
        - q * S * discount_q * norm.cdf(-d1)
    ) / 365

    put_rho = (
        -K * T * discount_r * norm.cdf(-d2)
    ) / 100

    return {
        "call": {
            "delta": call_delta,
            "gamma": gamma,
            "theta_per_day": call_theta,
            "vega_per_1pct": vega,
            "rho_per_1pct": call_rho
        },
        "put": {
            "delta": put_delta,
            "gamma": gamma,
            "theta_per_day": put_theta,
            "vega_per_1pct": vega,
            "rho_per_1pct": put_rho
        }
    }


def implied_volatility(
    market_price, S, K, T, r,
    option_type="call", q=0.0
):
    """
    Find volatility that makes theoretical price
    equal to the observed market option price.
    """

    def objective(sigma):
        return (
            black_scholes_price(
                S, K, T, r, sigma, option_type, q
            ) - market_price
        )

    try:
        return brentq(objective, 0.0001, 5.0)
    except ValueError as exc:
        raise ValueError(
            "Could not find IV. Check market price and inputs."
        ) from exc
