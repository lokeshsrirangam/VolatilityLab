
import numpy as np


def heston_monte_carlo(
    S0,
    K,
    T,
    r,
    q,
    v0,
    kappa,
    theta,
    xi,
    rho,
    option_type="call",
    steps=252,
    n_paths=100_000,
    seed=42
):
    """
    Heston stochastic volatility model.

    Prices a European option using Monte Carlo simulation
    and full-truncation Euler discretization.

    v0    : Initial variance (not volatility)
    kappa : Mean reversion speed
    theta : Long-run variance
    xi    : Volatility of variance
    rho   : Correlation between price and variance shocks
    """

    if S0 <= 0 or K <= 0 or T <= 0:
        raise ValueError("S0, K and T must be positive.")

    if v0 < 0 or theta < 0 or kappa < 0 or xi < 0:
        raise ValueError("Variance parameters must be non-negative.")

    if not -1 <= rho <= 1:
        raise ValueError("rho must be between -1 and 1.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be call or put.")

    if steps < 1 or n_paths < 2:
        raise ValueError("Use at least one step and two paths.")

    rng = np.random.default_rng(seed)

    dt = T / steps
    sqrt_dt = np.sqrt(dt)

    # Initial stock price and variance for every path
    stock = np.full(n_paths, S0, dtype=float)
    variance = np.full(n_paths, v0, dtype=float)

    # Simulate stock and variance paths
    for _ in range(steps):

        # Full truncation: use non-negative variance
        v_positive = np.maximum(variance, 0.0)

        # Two independent standard normal shocks
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)

        # Correlated shocks
        z_variance = z1
        z_stock = (
            rho * z1
            + np.sqrt(1 - rho**2) * z2
        )

        # Stock price evolution
        stock *= np.exp(
            (r - q - 0.5 * v_positive) * dt
            + np.sqrt(v_positive) * sqrt_dt * z_stock
        )

        # Variance evolution
        variance = (
            variance
            + kappa * (theta - v_positive) * dt
            + xi * np.sqrt(v_positive) * sqrt_dt * z_variance
        )

    # Calculate option payoff at expiry
    if option_type == "call":
        payoff = np.maximum(stock - K, 0.0)
    else:
        payoff = np.maximum(K - stock, 0.0)

    # Discount payoff to today's value
    discounted_payoff = np.exp(-r * T) * payoff

    price = np.mean(discounted_payoff)

    # Monte Carlo standard error and 95% confidence interval
    standard_error = (
        np.std(discounted_payoff, ddof=1)
        / np.sqrt(n_paths)
    )

    lower_bound = price - 1.96 * standard_error
    upper_bound = price + 1.96 * standard_error

    return {
        "option_price": float(price),
        "standard_error": float(standard_error),
        "confidence_interval_95": (
            float(lower_bound),
            float(upper_bound)
        )
    }


if __name__ == "__main__":

    # Illustrative NIFTY-like inputs
    S0 = 26000
    K = 26000
    T = 30 / 365

    r = 0.06
    q = 0.01

    # Initial variance = 15% squared
    v0 = 0.15 ** 2

    # Heston parameters
    kappa = 2.0
    theta = 0.15 ** 2
    xi = 0.30
    rho = -0.70

    call = heston_monte_carlo(
        S0, K, T, r, q,
        v0, kappa, theta, xi, rho,
        option_type="call"
    )

    put = heston_monte_carlo(
        S0, K, T, r, q,
        v0, kappa, theta, xi, rho,
        option_type="put"
    )

    print("\nHESTON MODEL RESULTS")
    print("--------------------")

    print("Call price:", call["option_price"])
    print("Call 95% CI:", call["confidence_interval_95"])

    print("\nPut price:", put["option_price"])
    print("Put 95% CI:", put["confidence_interval_95"])
