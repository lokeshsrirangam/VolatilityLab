"""Leakage-safe feature, target, and estimator helpers for volatility models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HORIZONS = (1, 5, 10, 20)
FEATURE_COLUMNS = [
    "log_return_t",
    "log_return_lag_1",
    "log_return_lag_2",
    "log_return_lag_5",
    "log_return_lag_10",
    "log_return_lag_20",
    "absolute_log_return_t",
    "volatility_20d",
    "volatility_60d",
    "intraday_range_pct",
    "log_volume",
]


def load_ml_inputs(path="data/features/nifty_features.csv"):
    """Return close-known features and future RMS volatility targets."""
    frame = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    required = {
        "Date", "Open", "High", "Low", "Close", "Volume", "log_return",
        "volatility_20d", "volatility_60d",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    if frame["Date"].duplicated().any() or not frame["Date"].is_monotonic_increasing:
        raise ValueError("Feature dates must be unique and chronological")

    log_return = pd.to_numeric(frame["log_return"], errors="coerce")
    features = pd.DataFrame(index=pd.DatetimeIndex(frame["Date"], name="forecast_date"))
    features["log_return_t"] = log_return.to_numpy()
    for lag in (1, 2, 5, 10, 20):
        features[f"log_return_lag_{lag}"] = log_return.shift(lag).to_numpy()
    features["absolute_log_return_t"] = log_return.abs().to_numpy()
    features["volatility_20d"] = pd.to_numeric(frame["volatility_20d"], errors="coerce").to_numpy()
    features["volatility_60d"] = pd.to_numeric(frame["volatility_60d"], errors="coerce").to_numpy()
    close = pd.to_numeric(frame["Close"], errors="coerce")
    features["intraday_range_pct"] = (
        (pd.to_numeric(frame["High"], errors="coerce") - pd.to_numeric(frame["Low"], errors="coerce"))
        .div(close).mul(100).to_numpy()
    )
    volume = pd.to_numeric(frame["Volume"], errors="coerce")
    features["log_volume"] = np.log1p(volume.clip(lower=0)).to_numpy()

    returns = log_return.to_numpy(dtype=float)
    targets = {}
    dates = pd.DatetimeIndex(frame["Date"])
    for horizon in HORIZONS:
        target = np.full(len(frame), np.nan, dtype=float)
        target_end = np.full(len(frame), np.datetime64("NaT"), dtype="datetime64[ns]")
        # At origin i, the target uses only the next H trading-session returns.
        for i in range(0, len(frame) - horizon):
            future = returns[i + 1:i + 1 + horizon]
            if np.isfinite(future).all():
                target[i] = np.sqrt(252.0 * np.mean(np.square(future))) * 100.0
                target_end[i] = dates[i + horizon].to_datetime64()
        targets[horizon] = pd.DataFrame(
            {"target_realized_volatility": target, "target_end_date": pd.to_datetime(target_end)},
            index=features.index,
        )

    return features[FEATURE_COLUMNS], targets


def make_estimator(name, random_state=20261126):
    """Build a fresh estimator for a horizon/refit date."""
    if name == "Linear Regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Ridge Regression":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=5,
            max_features=0.8,
            n_jobs=-1,
            random_state=random_state,
        )
    if name == "XGBoost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise RuntimeError("XGBoost is listed as a project dependency but is unavailable") from exc
        return XGBRegressor(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.035,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            objective="reg:squarederror",
            n_jobs=2,
            random_state=random_state,
            verbosity=0,
        )
    raise ValueError(f"Unknown model: {name}")


def feature_importance(estimator, model_name):
    """Return normalized tree importance when the estimator exposes it."""
    if model_name == "Random Forest":
        values = estimator.feature_importances_
    elif model_name == "XGBoost":
        values = estimator.feature_importances_
    else:
        return None
    values = np.asarray(values, dtype=float)
    total = values.sum()
    if total > 0:
        values = values / total
    return values
