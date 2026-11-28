import numpy as np
import pandas as pd
from pathlib import Path
from arch import arch_model

from src.models.garch_model import load_returns


def fit_egarch(train_returns, full_returns=None):
    """Fit the existing EGARCH(1,1) specification on training data only."""
    if full_returns is None:
        full_returns = train_returns
    model = arch_model(
        full_returns,
        mean="Zero",
        vol="EGARCH",
        p=1,
        o=1,
        q=1,
        dist="t",
    )
    last_obs = (
        full_returns.index[len(train_returns)]
        if len(full_returns) > len(train_returns)
        else None
    )
    return model.fit(last_obs=last_obs, disp="off", show_warning=False)


def generate_horizon_forecasts(
    fitted_model,
    forecast_origins,
    horizons=(1, 5, 10, 20),
    simulations=2000,
    seed=20261126,
):
    """Simulate multi-step EGARCH forecasts from each walk-forward origin.

    The Student-t innovations are standardized to unit variance and use a
    fixed seed so the Monte Carlo forecast is reproducible.
    """
    horizons = tuple(sorted({int(h) for h in horizons}))
    if not horizons or min(horizons) < 1:
        raise ValueError("horizons must contain positive trading-day counts")
    nu = float(fitted_model.params["nu"])
    if nu <= 2:
        raise ValueError("EGARCH Student-t degrees of freedom must exceed 2")
    random = np.random.default_rng(seed)
    scale = np.sqrt((nu - 2) / nu)

    def standardized_t(size):
        return random.standard_t(nu, size=size) * scale

    origins = pd.DatetimeIndex(forecast_origins)
    forecast = fitted_model.forecast(
        horizon=max(horizons),
        start=origins[0],
        align="origin",
        method="simulation",
        simulations=simulations,
        rng=standardized_t,
        reindex=True,
    ).variance.reindex(origins)
    if forecast.isna().any().any():
        missing = int(forecast.isna().any(axis=1).sum())
        raise ValueError(f"EGARCH did not produce forecasts for {missing} origins")

    rows = []
    variance_values = forecast.to_numpy(dtype=float)
    for row_index, origin in enumerate(origins):
        for horizon in horizons:
            average_variance = float(np.mean(variance_values[row_index, :horizon]))
            rows.append({
                "forecast_date": origin,
                "horizon_days": horizon,
                "forecast_variance": average_variance,
                "forecast_volatility": np.sqrt(average_variance * 252),
            })
    return pd.DataFrame(rows)


def main():

    returns = load_returns()

    split = int(len(returns) * 0.80)

    train = returns.iloc[:split]
    test = returns.iloc[split:]

    result = fit_egarch(train, returns)

    print("\nEGARCH MODEL SUMMARY")
    print(result.summary())

    # Target-aligned one-step forecasts use only information available before
    # each held-out return, while keeping model parameters fixed.
    forecasts = result.forecast(
        horizon=1,
        # Start at the last training observation; target alignment places that
        # one-step-ahead variance on the first held-out date.
        start=train.index[-1],
        align="target",
        reindex=True,
    ).variance["h.1"].reindex(test.index)
    annualized_volatility = np.sqrt(forecasts.clip(lower=0) * 252)

    print("\nFirst held-out forecast:")
    print("Daily variance:", forecasts.iloc[0])

    print(
        "Annualized volatility:",
        round(float(annualized_volatility.iloc[0]), 2),
        "%"
    )

    if not test.empty:
        output = pd.DataFrame({
            "date": test.index,
            "forecast_horizon_days": 1,
            "actual_return_pct": test.to_numpy(),
            "forecast_variance": forecasts.to_numpy(),
            "forecast_volatility_annualized": annualized_volatility.to_numpy(),
        }).dropna(subset=["forecast_variance"])
        output_path = Path("data/features")
        output_path.mkdir(parents=True, exist_ok=True)
        output.to_csv(output_path / "egarch_forecasts.csv", index=False)
        print("Saved held-out forecasts to data/features/egarch_forecasts.csv")


if __name__ == "__main__":
    main()
