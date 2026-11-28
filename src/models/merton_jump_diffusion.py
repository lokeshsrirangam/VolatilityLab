
import numpy as np


def simulate_merton_terminal(S0, T, r, q, sigma, jump_intensity, jump_mean,
                             jump_volatility, n_paths=100_000, steps=252, seed=42):
    """Return terminal underlying samples under this module's Merton jump model."""
    if S0 <= 0 or T <= 0 or n_paths < 2 or steps < 1:
        raise ValueError("S0, T, paths and steps must be positive")
    if sigma < 0 or jump_intensity < 0 or jump_volatility < 0:
        raise ValueError("Volatility and jump parameters must be non-negative")
    rng = np.random.default_rng(seed)
    dt = T / steps
    k = np.exp(jump_mean + 0.5 * jump_volatility**2) - 1
    drift = r - q - jump_intensity * k - 0.5 * sigma**2
    stock = np.full(n_paths, S0, dtype=float)
    for _ in range(steps):
        z_diffusion = rng.standard_normal(n_paths)
        diffusion = drift * dt + sigma * np.sqrt(dt) * z_diffusion
        jumps = rng.poisson(jump_intensity * dt, size=n_paths)
        z_jump = rng.standard_normal(n_paths)
        stock *= np.exp(diffusion + jumps * jump_mean + np.sqrt(jumps) * jump_volatility * z_jump)
    return stock


def merton_jump_diffusion(
    S0,
    K,
    T,
    r,
    q,
    sigma,
    jump_intensity,
    jump_mean,
    jump_volatility,
    option_type="call",
    steps=252,
    n_paths=100_000,
    seed=42
):
    """
    Merton Jump Diffusion model.

    S0              : Initial underlying price
    K               : Strike price
    T               : Time to expiry in years
    r               : Risk-free rate
    q               : Dividend yield
    sigma           : Diffusion volatility
    jump_intensity  : Expected jumps per year (lambda)
    jump_mean       : Mean of log jump size
    jump_volatility : Std dev of log jump size
    """

    if S0 <= 0 or K <= 0 or T <= 0:
        raise ValueError("S0, K and T must be positive.")

    if sigma < 0 or jump_intensity < 0:
        raise ValueError("Volatility and jump intensity must be non-negative.")

    if jump_volatility < 0:
        raise ValueError("Jump volatility must be non-negative.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be call or put.")

    if steps < 1 or n_paths < 2:
        raise ValueError("Invalid number of steps or paths.")

    stock = simulate_merton_terminal(
        S0, T, r, q, sigma, jump_intensity, jump_mean, jump_volatility,
        n_paths=n_paths, steps=steps, seed=seed,
    )
    k = np.exp(jump_mean + 0.5 * jump_volatility**2) - 1

    # Option payoff at maturity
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
        "expected_jumps": float(jump_intensity * T),
        "expected_jump_return": float(k)
    }


if __name__ == "__main__":

    # Illustrative NIFTY-like inputs
    S0 = 26000
    K = 26000
    T = 30 / 365

    r = 0.06
    q = 0.01

    # Continuous diffusion volatility
    sigma = 0.12

    # Jump parameters
    jump_intensity = 5.0
    jump_mean = -0.10
    jump_volatility = 0.20

    call = merton_jump_diffusion(
        S0, K, T, r, q, sigma,
        jump_intensity,
        jump_mean,
        jump_volatility,
        option_type="call"
    )

    put = merton_jump_diffusion(
        S0, K, T, r, q, sigma,
        jump_intensity,
        jump_mean,
        jump_volatility,
        option_type="put"
    )

    print("\nMERTON JUMP DIFFUSION RESULTS")
    print("--------------------------------")

    print("Call price:", call["option_price"])
    print("Call 95% CI:", call["confidence_interval_95"])

    print("\nPut price:", put["option_price"])
    print("Put 95% CI:", put["confidence_interval_95"])

    print("\nExpected jumps before expiry:", call["expected_jumps"])
    print("Expected percentage jump:", call["expected_jump_return"])
