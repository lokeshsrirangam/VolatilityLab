
import numpy as np
import pandas as pd

from arch import arch_model
from pathlib import Path


def load_returns():
    """
    Load NIFTY features and prepare daily log returns.

    Returns are multiplied by 100 so the model
    works with percentage-point units.
    """

    file_path = Path("data/features/nifty_features.csv")

    df = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    returns = (
        df["log_return"]
        .dropna()
        .astype(float)
        * 100
    )

    return returns


def fit_garch(train_returns):
    """
    Fit a GARCH(1,1) model on training data only.
    """

    model = arch_model(
        train_returns,
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist="normal"
    )

    result = model.fit(
        disp="off",
        show_warning=False
    )

    return result


def generate_one_step_forecasts(
    fitted_model,
    train_returns,
    test_returns
):
    """
    Generate genuine one-step-ahead forecasts.

    Model parameters are estimated using training data.
    Each forecast uses information available before
    that test day's return is observed.

    Parameters remain fixed during the test period.
    """

    params = fitted_model.params

    omega = params["omega"]
    alpha = params["alpha[1]"]
    beta = params["beta[1]"]

    # Last estimated training conditional variance
    previous_variance = (
        fitted_model.conditional_volatility.iloc[-1] ** 2
    )

    # Last observed training return
    previous_return = train_returns.iloc[-1]

    forecasts = []

    for current_date, actual_return in test_returns.items():

        # Forecast today's variance using yesterday's information
        current_variance = (
            omega
            + alpha * previous_return**2
            + beta * previous_variance
        )

        forecasts.append({
            "date": current_date,
            "forecast_horizon_days": 1,
            "actual_return_pct": actual_return,
            "forecast_variance": current_variance,
            "forecast_volatility_annualized": (
                np.sqrt(current_variance * 252)
            )
        })

        # Update only after today's return is observed
        previous_return = actual_return
        previous_variance = current_variance

    return pd.DataFrame(forecasts).set_index("date")


def generate_horizon_forecasts(
    fitted_model,
    train_returns,
    test_returns,
    horizons=(1, 5, 10, 20),
):
    """Forecast average variance over future horizons at each test origin.

    Parameters are fixed at the chronological training cutoff. At each later
    origin, the recursion is updated with only returns observed by that date.
    Multi-step GARCH variance forecasts use E[r²] = forecast variance.
    """
    horizons = tuple(sorted({int(h) for h in horizons}))
    if not horizons or min(horizons) < 1:
        raise ValueError("horizons must contain positive trading-day counts")

    params = fitted_model.params
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    previous_variance = float(fitted_model.conditional_volatility.iloc[-1] ** 2)
    previous_return = float(train_returns.iloc[-1])
    max_horizon = max(horizons)
    origins = [train_returns.index[-1], *test_returns.index]
    rows = []

    for origin in origins:
        if origin in test_returns.index:
            previous_return = float(test_returns.loc[origin])
        path = []
        variance = omega + alpha * previous_return**2 + beta * previous_variance
        for step in range(1, max_horizon + 1):
            path.append(variance)
            variance = omega + (alpha + beta) * variance

        for horizon in horizons:
            if horizon > len(path):
                continue
            average_variance = float(np.mean(path[:horizon]))
            rows.append({
                "forecast_date": origin,
                "horizon_days": horizon,
                "forecast_variance": average_variance,
                "forecast_volatility": np.sqrt(average_variance * 252),
            })

        # At the next origin the just-forecast variance is known and the
        # current origin's return has been observed.
        previous_variance = path[0]

    return pd.DataFrame(rows)


def main():

    returns = load_returns()

    # Chronological 80/20 split
    split_index = int(len(returns) * 0.80)

    train_returns = returns.iloc[:split_index]
    test_returns = returns.iloc[split_index:]

    print("Training observations:", len(train_returns))
    print("Testing observations:", len(test_returns))

    # Fit GARCH on training data
    result = fit_garch(train_returns)

    print("\nGARCH MODEL SUMMARY")
    print(result.summary())

    # Generate out-of-sample forecasts
    forecasts = generate_one_step_forecasts(
        result,
        train_returns,
        test_returns
    )

    # Save model forecasts
    output_path = Path("data/features")
    output_path.mkdir(parents=True, exist_ok=True)

    forecasts.to_csv(
        output_path / "garch_forecasts.csv"
    )

    print("\nLATEST GARCH FORECASTS")
    print(forecasts.tail(10))

    print("\nGARCH parameters:")
    print(result.params)

    print("\nVolatility persistence (alpha + beta):")

    alpha = result.params["alpha[1]"]
    beta = result.params["beta[1]"]

    print(round(alpha + beta, 4))

    print("\nSaved to data/features/garch_forecasts.csv")


if __name__ == "__main__":
    main()
