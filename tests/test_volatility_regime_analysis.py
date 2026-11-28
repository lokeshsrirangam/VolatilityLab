import numpy as np
import pandas as pd

from src.evaluation.volatility_regime_analysis import align_forecasts_to_regimes
from src.features.build_volatility_regimes import (
    REGIMES,
    build_regime_history,
    classify_regime,
)


def test_regime_threshold_boundaries_are_explicit():
    assert classify_regime(9.99, 10, 15, 20) == REGIMES[0]
    assert classify_regime(10, 10, 15, 20) == REGIMES[1]
    assert classify_regime(15, 10, 15, 20) == REGIMES[2]
    assert classify_regime(20, 10, 15, 20) == REGIMES[3]
    assert classify_regime(np.nan, 10, 15, 20) is None


def test_daily_regime_thresholds_exclude_current_and_future_values():
    dates = pd.bdate_range("2020-01-01", periods=12)
    feature_frame = pd.DataFrame({
        "Date": dates,
        "Close": np.linspace(100, 111, len(dates)),
        "daily_return": np.zeros(len(dates)),
        "Volume": np.ones(len(dates)),
        "volatility_20d": np.arange(1, len(dates) + 1, dtype=float),
    })
    original = build_regime_history(feature_frame, window=5, min_history=3)
    changed = feature_frame.copy()
    changed.loc[6:, "volatility_20d"] = 10000
    rebuilt = build_regime_history(changed, window=5, min_history=3)
    # Threshold on row 6 uses only rows 1..5, and so is unaffected by row 6 onward.
    cols = ["threshold_q25", "threshold_q50", "threshold_q90"]
    assert np.allclose(original.loc[6, cols].to_numpy(dtype=float), rebuilt.loc[6, cols].to_numpy(dtype=float))
    assert original.loc[6, "threshold_q90"] < original.loc[6, "realized_volatility"]


def test_forecast_alignment_uses_origin_horizon_cutoffs_and_future_target():
    origin = pd.Timestamp("2024-01-02")
    forecasts = pd.DataFrame([{
        "model": "XGBoost",
        "forecast_date": origin,
        "horizon_days": 5,
        "forecast_volatility": 14.0,
        "realized_start_date": origin + pd.Timedelta(days=1),
        "realized_end_date": origin + pd.Timedelta(days=7),
        "realized_volatility": 21.0,
    }])
    thresholds = pd.DataFrame([{
        "Date": origin,
        "horizon_days": 5,
        "threshold_q25": 10.0,
        "threshold_q50": 15.0,
        "threshold_q90": 20.0,
    }])
    aligned = align_forecasts_to_regimes(forecasts, thresholds)
    assert len(aligned) == 1
    assert aligned.loc[0, "thresholds_asof_date"] == origin
    assert aligned.loc[0, "predicted_regime"] == REGIMES[1]
    assert aligned.loc[0, "actual_regime"] == REGIMES[3]
    assert aligned.loc[0, "forecast_date"] < aligned.loc[0, "realized_start_date"]
