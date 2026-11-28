"""Leakage-safe walk-forward forecasts for historical volatility, GARCH, EGARCH."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.models.garch_model import (
    fit_garch,
    generate_horizon_forecasts as generate_garch_horizons,
    load_returns,
)
from src.models.egarch_model import (
    fit_egarch,
    generate_horizon_forecasts as generate_egarch_horizons,
)


FEATURES = Path("data/features")
HORIZONS = (1, 5, 10, 20)
MODEL_FILES = {
    "GARCH(1,1)": FEATURES / "garch_forecasts.csv",
    "EGARCH(1,1)": FEATURES / "egarch_forecasts.csv",
}
HISTORICAL_WINDOW = 20


def _load_saved_one_step(path, expected_targets):
    if not path.exists():
        raise FileNotFoundError(f"Required existing model forecasts are missing: {path}")
    frame = pd.read_csv(path)
    required = {"date", "forecast_volatility_annualized", "forecast_variance"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    if frame["date"].isna().any() or frame["date"].duplicated().any():
        raise ValueError(f"{path} contains invalid or duplicate forecast dates")
    if not pd.DatetimeIndex(frame["date"]).equals(pd.DatetimeIndex(expected_targets)):
        raise ValueError(
            f"{path} dates do not match the chronological 80/20 test dates. "
            "Regenerate the model forecasts before evaluation."
        )
    if "forecast_horizon_days" in frame and not (frame["forecast_horizon_days"] == 1).all():
        raise ValueError(f"{path} is expected to contain one-session forecasts")
    return frame.set_index("date")


def _assert_one_step_matches(generated, saved, target_to_origin, model_name):
    rows = generated[generated["horizon_days"] == 1].set_index("forecast_date")
    for target_date, origin_date in target_to_origin.items():
        if origin_date not in rows.index:
            raise ValueError(f"{model_name} has no forecast for origin {origin_date.date()}")
        actual = float(saved.loc[target_date, "forecast_volatility_annualized"])
        calculated = float(rows.loc[origin_date, "forecast_volatility"])
        if not np.isclose(actual, calculated, rtol=2e-4, atol=1e-6):
            raise ValueError(
                f"Saved {model_name} one-session forecast on {target_date.date()} "
                f"does not match the fitted model ({actual:.8f} vs {calculated:.8f})."
            )
        rows.loc[origin_date, "forecast_volatility"] = actual
        rows.loc[origin_date, "forecast_variance"] = float(
            saved.loc[target_date, "forecast_variance"]
        )
    generated.loc[generated["horizon_days"] == 1, "forecast_volatility"] = (
        generated.loc[generated["horizon_days"] == 1, "forecast_date"]
        .map(rows["forecast_volatility"])
        .to_numpy()
    )
    generated.loc[generated["horizon_days"] == 1, "forecast_variance"] = (
        generated.loc[generated["horizon_days"] == 1, "forecast_date"]
        .map(rows["forecast_variance"])
        .to_numpy()
    )
    return generated


def _historical_volatility(returns, origin, window=HISTORICAL_WINDOW):
    history = returns.loc[:origin].tail(window)
    if len(history) < window:
        return np.nan
    return float(history.std(ddof=1) * np.sqrt(252))


def build_walk_forward_forecasts(
    returns=None,
    train_fraction=0.80,
    horizons=HORIZONS,
    egarch_simulations=2000,
    egarch_seed=20261126,
):
    """Fit once on the initial training period and update forecasts by origin."""
    returns = load_returns() if returns is None else returns.copy()
    returns = returns.dropna().astype(float).sort_index()
    if returns.index.has_duplicates:
        raise ValueError("Return data contains duplicate dates")
    if not returns.index.is_monotonic_increasing:
        raise ValueError("Return dates must be in chronological order")

    split = int(len(returns) * train_fraction)
    train = returns.iloc[:split]
    test = returns.iloc[split:]
    if len(train) < HISTORICAL_WINDOW or test.empty:
        raise ValueError("Not enough history for the requested chronological split")

    # Existing model parameters are estimated only on the first 80% of returns.
    garch_fit = fit_garch(train)
    egarch_fit = fit_egarch(train, returns)

    garch = generate_garch_horizons(garch_fit, train, test, horizons)
    origins = pd.DatetimeIndex([train.index[-1], *test.index])
    egarch = generate_egarch_horizons(
        egarch_fit,
        origins,
        horizons,
        simulations=egarch_simulations,
        seed=egarch_seed,
    )

    # Existing one-session model outputs are authoritative and are checked
    # against the fitted model forecasts before being reused in the comparison.
    target_to_origin = {
        target: (train.index[-1] if i == 0 else test.index[i - 1])
        for i, target in enumerate(test.index)
    }
    saved = {
        model: _load_saved_one_step(path, test.index)
        for model, path in MODEL_FILES.items()
    }
    garch = _assert_one_step_matches(garch, saved["GARCH(1,1)"], target_to_origin, "GARCH")
    egarch = _assert_one_step_matches(egarch, saved["EGARCH(1,1)"], target_to_origin, "EGARCH")

    forecast_rows = []
    model_forecasts = {
        "Rolling Historical Volatility (20d)": None,
        "GARCH(1,1)": garch,
        "EGARCH(1,1)": egarch,
    }
    origin_dates = pd.DatetimeIndex([train.index[-1], *test.index])
    position = {date: i for i, date in enumerate(returns.index)}

    for model_name, model_frame in model_forecasts.items():
        if model_frame is None:
            for origin in origin_dates:
                forecast_vol = _historical_volatility(returns, origin)
                for horizon in horizons:
                    forecast_rows.append({
                        "model": model_name,
                        "forecast_date": origin,
                        "horizon_days": int(horizon),
                        "forecast_volatility": forecast_vol,
                        "forecast_variance": forecast_vol**2 if np.isfinite(forecast_vol) else np.nan,
                    })
        else:
            model_frame = model_frame.copy()
            model_frame["model"] = model_name
            forecast_rows.extend(model_frame.to_dict("records"))

    forecasts = pd.DataFrame(forecast_rows)
    actual_rows = []
    # Score every horizon on a non-overlapping set of target windows. This
    # avoids reusing the same realized return in adjacent multi-day scores.
    for horizon in horizons:
        for origin in origin_dates[::int(horizon)]:
            start = position[origin] + 1
            future = returns.iloc[start:start + int(horizon)]
            if len(future) != int(horizon):
                continue
            realized = float(np.sqrt(252 * np.mean(np.square(future.to_numpy()))))
            actual_rows.append({
                "forecast_date": origin,
                "horizon_days": int(horizon),
                "realized_start_date": future.index[0],
                "realized_end_date": future.index[-1],
                "realized_volatility": realized,
            })
    actuals = pd.DataFrame(actual_rows)
    result = forecasts.merge(
        actuals,
        on=["forecast_date", "horizon_days"],
        how="inner",
        validate="many_to_one",
    )

    if result.duplicated(["model", "forecast_date", "horizon_days"]).any():
        raise ValueError("Duplicate model/date/horizon evaluation rows")
    if not (result["forecast_date"] < result["realized_start_date"]).all():
        raise ValueError("Look-ahead detected: a forecast date is not before its target window")
    if not np.isfinite(result[["forecast_volatility", "realized_volatility"]]).all().all():
        raise ValueError("Non-finite forecast or realized volatility in evaluation data")
    if (result[["forecast_volatility", "realized_volatility"]] <= 0).any().any():
        raise ValueError("Forecast and realized volatilities must be positive")

    return result.sort_values(
        ["horizon_days", "forecast_date", "model"]
    ).reset_index(drop=True)
