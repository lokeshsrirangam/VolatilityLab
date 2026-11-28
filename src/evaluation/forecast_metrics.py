
import numpy as np
import pandas as pd

from pathlib import Path


def calculate_metrics(actual_variance, forecast_variance):
    """Legacy variance-based metrics retained for existing report callers."""

    actual = np.asarray(actual_variance, dtype=float)
    forecast = np.asarray(forecast_variance, dtype=float)

    # Avoid invalid logarithms or division by zero
    forecast = np.maximum(forecast, 1e-10)
    actual = np.maximum(actual, 1e-10)

    # Root Mean Squared Error
    rmse = np.sqrt(np.mean((actual - forecast) ** 2))

    # Mean Absolute Error
    mae = np.mean(np.abs(actual - forecast))

    # QLIKE loss
    qlike = np.mean(
        np.log(forecast) + actual / forecast
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "QLIKE": qlike
    }


def calculate_volatility_metrics(actual_volatility, forecast_volatility):
    """Compute volatility MAE/RMSE and variance-based QLIKE.

    Volatility inputs are annualized percentage values. QLIKE is evaluated on
    their squared values, so it compares forecast and realized variances.
    """
    actual = np.asarray(actual_volatility, dtype=float)
    forecast = np.asarray(forecast_volatility, dtype=float)
    if actual.shape != forecast.shape:
        raise ValueError("Actual and forecast volatility arrays must have equal shape")
    valid = np.isfinite(actual) & np.isfinite(forecast) & (actual > 0) & (forecast > 0)
    if not valid.any():
        raise ValueError("No finite, positive volatility pairs are available")
    actual = actual[valid]
    forecast = forecast[valid]
    actual_variance = np.square(actual)
    forecast_variance = np.square(forecast)
    errors = forecast - actual
    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(np.square(errors)))),
        "QLIKE": float(np.mean(np.log(forecast_variance) + actual_variance / forecast_variance)),
        "n_observations": int(len(actual)),
    }


def main():

    returns = pd.read_csv(
        "data/features/nifty_features.csv",
        index_col=0,
        parse_dates=True
    )["log_return"].dropna() * 100

    split_index = int(len(returns) * 0.80)

    test_returns = returns.iloc[split_index:]

    forecasts = pd.read_csv(
        "data/features/garch_forecasts.csv",
        index_col=0,
        parse_dates=True
    )

    # Actual variance proxy: squared daily return
    actual_variance = test_returns**2

    # GARCH forecast variance
    garch_variance = forecasts["forecast_variance"]

    # Historical 20-day variance baseline
    historical_variance = (
        returns.rolling(20)
        .var()
        .shift(1)
        .loc[test_returns.index]
    )

    # Align dates
    comparison = pd.concat(
        [
            actual_variance.rename("actual"),
            garch_variance.rename("garch"),
            historical_variance.rename("historical")
        ],
        axis=1
    ).dropna()

    garch_results = calculate_metrics(
        comparison["actual"],
        comparison["garch"]
    )

    historical_results = calculate_metrics(
        comparison["actual"],
        comparison["historical"]
    )

    results = pd.DataFrame(
        {
            "GARCH": garch_results,
            "Historical_20D": historical_results
        }
    )

    print("\nFORECAST MODEL COMPARISON")
    print(results)

    Path("reports").mkdir(exist_ok=True)

    results.to_csv(
        "reports/volatility_forecast_comparison.csv"
    )

    print("\nSaved comparison report.")


if __name__ == "__main__":
    main()
