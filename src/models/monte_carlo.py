
import numpy as np


def simulate_gbm_terminal(
    S0,
    T,
    r,
    q,
    sigma,
    n_paths=100_000,
    seed=42
):
    """
    Simulate terminal stock prices under risk-neutral GBM.
    """

    if S0 <= 0 or T <= 0:
        raise ValueError("S0 and T must be positive.")

    if sigma < 0 or n_paths < 2:
        raise ValueError("Invalid volatility or path count.")

    rng = np.random.default_rng(seed)

    z = rng.standard_normal(n_paths)

    terminal_prices = S0 * np.exp(
        (r - q - 0.5 * sigma**2) * T
        + sigma * np.sqrt(T) * z
    )

    return terminal_prices


def simulate_gbm_paths(
    S0,
    T,
    r,
    q,
    sigma,
    steps=252,
    n_paths=10_000,
    seed=42
):
    """
    Simulate complete GBM price paths.
    Shape: (n_paths, steps + 1)
    """

    if S0 <= 0 or T <= 0:
        raise ValueError("S0 and T must be positive.")

    if sigma < 0 or steps < 1 or n_paths < 1:
        raise ValueError("Invalid simulation parameters.")

    rng = np.random.default_rng(seed)

    dt = T / steps

    z = rng.standard_normal((n_paths, steps))

    log_returns = (
        (r - q - 0.5 * sigma**2) * dt
        + sigma * np.sqrt(dt) * z
    )

    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = S0

    paths[:, 1:] = S0 * np.exp(
        np.cumsum(log_returns, axis=1)
    )

    return paths


def price_option_mc(
    S0,
    K,
    T,
    r,
    q,
    sigma,
    option_type="call",
    n_paths=100_000,
    seed=42,
    premium=None
):
    """
    European option valuation using Monte Carlo.

    Pricing uses risk-neutral GBM.

    premium:
        Optional market premium today, used to estimate
        model-implied long-option P&L at expiry.
    """

    if K <= 0:
        raise ValueError("Strike must be positive.")

    if option_type not in ("call", "put"):
        raise ValueError("Use call or put.")

    terminal_prices = simulate_gbm_terminal(
        S0, T, r, q, sigma,
        n_paths=n_paths,
        seed=seed
    )

    if option_type == "call":
        payoff = np.maximum(terminal_prices - K, 0)
    else:
        payoff = np.maximum(K - terminal_prices, 0)

    discounted_payoff = np.exp(-r * T) * payoff

    price = np.mean(discounted_payoff)

    standard_error = (
        np.std(discounted_payoff, ddof=1)
        / np.sqrt(n_paths)
    )

    # Risk-neutral probability of finishing in the money
    probability_itm = np.mean(payoff > 0)

    results = {
        "option_price": float(price),
        "standard_error": float(standard_error),
        "confidence_interval_95": (
            float(price - 1.96 * standard_error),
            float(price + 1.96 * standard_error)
        ),
        "probability_itm": float(probability_itm),
        "average_terminal_price": float(
            np.mean(terminal_prices)
        )
    }

    if premium is not None:

        # Compare expiry payoff with the future value
        # of the premium paid today.
        expiry_premium = premium * np.exp(r * T)

        pnl = payoff - expiry_premium

        fifth_percentile = np.quantile(pnl, 0.05)

        results.update({
            "probability_profit": float(np.mean(pnl > 0)),
            "expected_expiry_pnl": float(np.mean(pnl)),
            "loss_var_95": float(-fifth_percentile),
            "loss_expected_shortfall_95": float(
                -np.mean(pnl[pnl <= fifth_percentile])
            )
        })

    return results


if __name__ == "__main__":

    S0 = 26000
    K = 26000
    T = 30 / 365

    r = 0.06
    q = 0.01
    sigma = 0.15

    call = price_option_mc(
        S0, K, T, r, q, sigma,
        option_type="call"
    )

    put = price_option_mc(
        S0, K, T, r, q, sigma,
        option_type="put"
    )

    print("\nMONTE CARLO OPTION PRICING")
    print("--------------------------")

    print("\nCALL")
    for key, value in call.items():
        print(key, ":", value)

    print("\nPUT")
    for key, value in put.items():
        print(key, ":", value)

    # Example full-path simulation
    paths = simulate_gbm_paths(
        S0, T, r, q, sigma,
        steps=252,
        n_paths=5000
    )

    print("\nPath matrix shape:", paths.shape)
