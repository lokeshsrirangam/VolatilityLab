
import numpy as np


def rough_bergomi_price(
    S0,
    K,
    T,
    r,
    q,
    xi0=0.15**2,
    eta=1.5,
    H=0.10,
    rho=-0.70,
    option_type="call",
    steps=100,
    n_paths=20000,
    seed=42
):
    """
    Simplified rough Bergomi Monte Carlo model.

    xi0       : Initial forward variance (constant curve here)
    eta       : Volatility of volatility
    H         : Hurst exponent, between 0 and 0.5
    rho       : Correlation between price and volatility drivers
    """

    if S0 <= 0 or K <= 0 or T <= 0:
        raise ValueError("S0, K and T must be positive.")

    if xi0 <= 0 or eta < 0:
        raise ValueError("xi0 must be positive and eta non-negative.")

    if not 0 < H < 0.5:
        raise ValueError("H must be between 0 and 0.5.")

    if not -1 <= rho <= 1:
        raise ValueError("rho must be between -1 and 1.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be call or put.")

    if steps < 2 or n_paths < 2:
        raise ValueError("Use at least 2 steps and 2 paths.")

    rng = np.random.default_rng(seed)

    dt = T / steps
    sqrt_dt = np.sqrt(dt)

    # Brownian increments driving volatility
    z_vol = rng.standard_normal((steps, n_paths))

    # Independent Brownian increments
    z_independent = rng.standard_normal((steps, n_paths))

    # Correlated stock Brownian increments
    z_stock = (
        rho * z_vol
        + np.sqrt(1 - rho**2) * z_independent
    )

    # Simulate the rough volatility driver
    rough_driver = np.zeros((steps + 1, n_paths))

    power = H + 0.5

    for i in range(1, steps + 1):

        # Discrete Volterra kernel coefficients
        lag = np.arange(i - 1, -1, -1)

        coefficients = (
            np.sqrt(2 * H)
            * dt**H
            / power
            * (
                (lag + 1)**power
                - lag**power
            )
        )

        # Normalize to the theoretical variance t^(2H)
        theoretical_variance = (i * dt)**(2 * H)

        discrete_variance = np.sum(coefficients**2)

        coefficients *= np.sqrt(
            theoretical_variance / discrete_variance
        )

        rough_driver[i] = coefficients @ z_vol[:i]

    # Initial forward variance curve is flat at xi0
    time_grid = np.arange(1, steps + 1) * dt

    variance = xi0 * np.exp(
        eta * rough_driver[1:]
        - 0.5 * eta**2 * time_grid[:, None]**(2 * H)
    )

    # Simulate underlying price
    stock = np.full(n_paths, S0, dtype=float)

    for i in range(steps):

        current_variance = variance[i]

        stock *= np.exp(
            (r - q - 0.5 * current_variance) * dt
            + np.sqrt(current_variance)
            * sqrt_dt
            * z_stock[i]
        )

    # Calculate option payoff
    if option_type == "call":
        payoff = np.maximum(stock - K, 0)
    else:
        payoff = np.maximum(K - stock, 0)

    discounted_payoff = np.exp(-r * T) * payoff

    price = np.mean(discounted_payoff)

    standard_error = (
        np.std(discounted_payoff, ddof=1)
        / np.sqrt(n_paths)
    )

    return {
        "option_price": float(price),
        "standard_error": float(standard_error),
        "confidence_interval_95": (
            float(price - 1.96 * standard_error),
            float(price + 1.96 * standard_error)
        ),
        "average_terminal_stock": float(np.mean(stock)),
        "average_simulated_variance": float(np.mean(variance))
    }


if __name__ == "__main__":

    S0 = 26000
    K = 26000
    T = 30 / 365

    r = 0.06
    q = 0.01

    # Rough Bergomi parameters
    xi0 = 0.15**2
    eta = 1.5
    H = 0.10
    rho = -0.70

    call = rough_bergomi_price(
        S0, K, T, r, q,
        xi0=xi0,
        eta=eta,
        H=H,
        rho=rho,
        option_type="call"
    )

    put = rough_bergomi_price(
        S0, K, T, r, q,
        xi0=xi0,
        eta=eta,
        H=H,
        rho=rho,
        option_type="put"
    )

    print("\nROUGH BERGOMI RESULTS")
    print("---------------------")

    print("Call price:", call["option_price"])
    print("Call 95% CI:", call["confidence_interval_95"])

    print("\nPut price:", put["option_price"])
    print("Put 95% CI:", put["confidence_interval_95"])

    print(
        "\nAverage terminal stock:",
        call["average_terminal_stock"]
    )
