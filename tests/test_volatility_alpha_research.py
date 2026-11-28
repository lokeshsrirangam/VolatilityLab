import numpy as np
import pandas as pd

from src.evaluation.volatility_alpha_research import (
    build_market_signals,
    build_future_targets,
    difference_from_previous_available_forecast,
)


def test_future_targets_start_after_origin_and_use_exact_horizon():
    dates = pd.bdate_range("2024-01-01", periods=4)
    returns = pd.Series([0.005, 0.01, -0.02, 0.03], index=dates)
    targets = build_future_targets(returns, horizons=(1, 2))
    row = targets[(targets.forecast_date == dates[0]) & (targets.horizon_days == 2)].iloc[0]
    assert row.target_start_date == dates[1]
    assert row.target_end_date == dates[2]
    assert np.isclose(row.future_return_pct, -1.0)
    assert np.isclose(row.future_absolute_return_pct, 3.0)
    assert row.forecast_date < row.target_start_date


def test_sparse_forecast_change_uses_previous_available_forecast():
    values = pd.Series([np.nan, 12.0, np.nan, np.nan, 15.0, np.nan, 14.0])
    change = difference_from_previous_available_forecast(values)
    assert change.iloc[1] != change.iloc[1]  # first available observation has no prior forecast
    assert change.iloc[4] == 3.0
    assert change.iloc[6] == -1.0


def test_future_forecasts_do_not_change_past_only_percentile():
    from src.evaluation.volatility_alpha_research import _past_percentile

    values = np.arange(1, 301, dtype=float)
    baseline = _past_percentile(values, window=100, min_history=20)
    changed = values.copy()
    changed[200:] = 1_000_000
    perturbed = _past_percentile(changed, window=100, min_history=20)
    assert baseline.iloc[199] == perturbed.iloc[199]


def test_future_target_builder_rejects_duplicate_dates():
    dates = pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"])
    returns = pd.Series([0.01, -0.01, 0.02], index=dates)
    try:
        build_future_targets(returns, horizons=(1,))
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("Duplicate dates should be rejected")


def test_market_signal_builder_rejects_invalid_timestamps():
    features = pd.DataFrame({
        "Date": ["bad-date"],
        "Close": [100.0],
        "High": [101.0],
        "Low": [99.0],
        "Volume": [1],
        "log_return": [0.01],
        "volatility_20d": [10.0],
    })
    regimes = pd.DataFrame({"Date": pd.to_datetime(["2024-01-02"]), "regime": ["LOW_VOLATILITY"]})
    try:
        build_market_signals(features, regimes)
    except ValueError as exc:
        assert "valid and unique" in str(exc)
    else:
        raise AssertionError("Invalid feature timestamps should be rejected")
