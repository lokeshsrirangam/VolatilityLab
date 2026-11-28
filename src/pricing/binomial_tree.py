
import numpy as np


def binomial_option_price(
    S,
    K,
    T,
    r,
    sigma,
    option_type="call",
    exercise_type="european",
    steps=500,
    q=0.0
):
    """
    Price European or American options using
    the Cox-Ross-Rubinstein binomial tree.

    S             : Current underlying price
    K             : Strike price
    T             : Time to expiry in years
    r             : Annual risk-free interest rate
    sigma         : Annualized volatility
    option_type   : call or put
    exercise_type : european or american
    steps         : Number of tree steps
    q             : Continuous dividend yield
    """

    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive.")

    if T <= 0:
        raise ValueError("T must be positive.")

    if sigma <= 0:
        raise ValueError("Volatility must be positive.")

    if steps < 1:
        raise ValueError("Steps must be at least 1.")

    if option_type not in ("call", "put"):
        raise ValueError("option_type must be call or put.")

    if exercise_type not in ("european", "american"):
        raise ValueError(
            "exercise_type must be european or american."
        )

    dt = T / steps

    # CRR up and down factors
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u

    # Risk-neutral probability
    p = (np.exp((r - q) * dt) - d) / (u - d)

    if not 0 <= p <= 1:
        raise ValueError(
            "Invalid risk-neutral probability. "
            "Check inputs or increase the number of steps."
        )

    discount = np.exp(-r * dt)

    # Stock prices at maturity
    j = np.arange(steps + 1)

    stock_prices = S * (u ** j) * (d ** (steps - j))

    # Payoff at maturity
    if option_type == "call":
        option_values = np.maximum(stock_prices - K, 0)
    else:
        option_values = np.maximum(K - stock_prices, 0)

    # Backward induction
    for i in range(steps - 1, -1, -1):

        option_values = discount * (
            p * option_values[1:i + 2]
            + (1 - p) * option_values[0:i + 1]
        )

        if exercise_type == "american":

            node_prices = (
                S
                * (u ** np.arange(i + 1))
                * (d ** (i - np.arange(i + 1)))
            )

            if option_type == "call":
                intrinsic = np.maximum(node_prices - K, 0)
            else:
                intrinsic = np.maximum(K - node_prices, 0)

            option_values = np.maximum(
                option_values,
                intrinsic
            )

    return float(option_values[0])


if __name__ == "__main__":

    S = 26000
    K = 26000
    T = 30 / 365
    r = 0.06
    sigma = 0.15

    european_call = binomial_option_price(
        S, K, T, r, sigma,
        option_type="call",
        exercise_type="european"
    )

    european_put = binomial_option_price(
        S, K, T, r, sigma,
        option_type="put",
        exercise_type="european"
    )

    american_put = binomial_option_price(
        S, K, T, r, sigma,
        option_type="put",
        exercise_type="american"
    )

    print("European Call:", european_call)
    print("European Put:", european_put)
    print("American Put:", american_put)
