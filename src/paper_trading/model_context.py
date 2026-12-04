"""Fresh, leakage-aware signals from the existing NIFTY volatility models."""
from __future__ import annotations

from pathlib import Path
import os
import tempfile
from threading import RLock

import numpy as np
import pandas as pd
from scipy.special import gammaln

from src.models.garch_model import fit_garch
from src.models.egarch_model import fit_egarch
from src.models.ml.volatility_models import FEATURE_COLUMNS, load_ml_inputs, make_estimator
from src.features.build_features import calculate_features
from backend.app.services.dataset_files import get_dataset_file


class FreshModelContextProvider:
    """Build a current-session feature row and forecasts from existing models.

    Model parameters are estimated using historical observations strictly
    before the current market date. The live spot contributes only the current
    partial-session return. XGBoost is the existing H=1 estimator, refit once
    per session on fully matured historical labels and reused for that session.
    """

    def __init__(self, features_dir, *, min_training_rows=100):
        self.features_dir = Path(features_dir)
        self.feature_file = self.features_dir / "nifty_features.csv"
        self.raw_spot_file = self.features_dir.parent / "raw" / "spot" / "nifty_50_daily.csv"
        self.min_training_rows = int(min_training_rows)
        self._lock = RLock()
        self._cache = {}

    def context_asof(self, timestamp):
        # Compatibility with the previous saved-context provider contract.
        return None

    def context_asof_snapshot(self, snapshot):
        with self._lock:
            return self._build(snapshot)

    def refresh_completed_session_features(self):
        """Rebuild the existing feature file atomically when raw spot is newer."""
        raw_source = self.raw_spot_file if self.raw_spot_file.exists() else get_dataset_file("data/raw/spot/nifty_50_daily.csv")
        feature_source = self.feature_file if self.feature_file.exists() else get_dataset_file("data/features/nifty_features.csv")
        if not raw_source:
            return False
        if feature_source and raw_source.stat().st_mtime_ns <= feature_source.stat().st_mtime_ns:
            return False
        raw = pd.read_csv(raw_source, index_col=0, parse_dates=True)
        index = pd.DatetimeIndex(raw.index)
        if index.isna().any() or index.duplicated().any() or not index.is_monotonic_increasing:
            raise ValueError("Raw NIFTY spot session dates must be valid, unique, and chronological")
        if not {"Open", "High", "Low", "Close", "Volume"}.issubset(raw.columns):
            raise ValueError("Raw NIFTY daily file must contain OHLCV fields")
        rebuilt = calculate_features(raw)
        self.features_dir.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".nifty_features.", suffix=".csv", dir=self.features_dir)
        os.close(fd)
        try:
            rebuilt.to_csv(temporary, index_label="Date")
            # Validate the temporary output before atomic replacement.
            checked = pd.read_csv(temporary, usecols=["Date", "Close"], parse_dates=["Date"])
            if checked.empty or checked.Date.isna().any() or checked.Close.isna().any():
                raise ValueError("Rebuilt NIFTY feature file failed output validation")
            os.replace(temporary, self.feature_file)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return True

    def _build(self, snapshot):
        self.refresh_completed_session_features()
        feature_source = self.feature_file if self.feature_file.exists() else get_dataset_file("data/features/nifty_features.csv")
        if not feature_source:
            raise FileNotFoundError(f"Existing NIFTY features not found: {self.feature_file}")
        frame = pd.read_csv(feature_source, parse_dates=["Date"])
        needed = {"Date", "Close", "log_return", "High", "Low", "Volume"}
        if missing := needed - set(frame.columns):
            raise ValueError(f"Existing NIFTY feature file is missing {sorted(missing)}")
        frame["Date"] = pd.to_datetime(frame.Date, errors="coerce").dt.tz_localize(None).dt.normalize()
        frame["Close"] = pd.to_numeric(frame.Close, errors="coerce")
        frame["log_return"] = pd.to_numeric(frame.log_return, errors="coerce")
        frame = frame.dropna(subset=["Date", "Close", "log_return"]).sort_values("Date")
        if frame.Date.duplicated().any():
            raise ValueError("Existing NIFTY feature dates contain duplicates")

        market_time = pd.Timestamp(snapshot.timestamp)
        market_date = market_time.tz_convert("Asia/Kolkata").tz_localize(None).normalize()
        hist = frame[frame.Date < market_date].copy()
        if len(hist) < 300:
            raise ValueError("At least 300 prior NIFTY sessions are required for fresh model forecasts")
        trading_day_gap = int(np.busday_count(hist.Date.max().date(), market_date.date()))
        if trading_day_gap > 1:
            raise ValueError("NIFTY features do not contain the immediately prior session; refusing to treat a multi-session spot move as a one-day return")
        prior_close = float(hist.Close.iloc[-1])
        current_spot = float(snapshot.spot)
        if not np.isfinite(current_spot) or current_spot <= 0:
            raise ValueError("Current NIFTY spot is invalid")

        historical_returns = hist.log_return.astype(float)
        current_return = float(np.log(current_spot / prior_close))
        return_series = historical_returns.copy()
        return_series.index = pd.DatetimeIndex(hist.Date)
        return_pct = return_series.to_numpy(dtype=float) * 100.0
        daily = np.r_[return_pct, current_return * 100.0]
        if not np.isfinite(daily).all():
            raise ValueError("NIFTY return history contains invalid values")

        cache_key = str(market_date.date())
        if cache_key not in self._cache:
            # Existing model specifications; fit with prior observations only.
            garch_fit = fit_garch(pd.Series(return_pct, index=return_series.index))
            egarch_fit = fit_egarch(pd.Series(return_pct, index=return_series.index))
            features, targets = load_ml_inputs(self.feature_file)
            train = targets[1].join(features, how="inner")
            train = train[(train.index < market_date) &
                          (train.target_end_date < market_date) &
                          train.target_realized_volatility.notna() &
                          train[FEATURE_COLUMNS].notna().all(axis=1)]
            if len(train) < self.min_training_rows:
                raise ValueError(f"Only {len(train)} fully matured XGBoost training rows; need {self.min_training_rows}")
            estimator = make_estimator("XGBoost")
            estimator.fit(train[FEATURE_COLUMNS], train.target_realized_volatility)
            known_feature_history = features[features.index < market_date]
            if known_feature_history.empty:
                raise ValueError("No completed feature rows exist before the current market date")
            self._cache = {cache_key: (garch_fit, egarch_fit, estimator, known_feature_history,
                                       train.target_end_date.max(), len(train))}
        garch_fit, egarch_fit, xgb, feature_history, training_cutoff, training_rows = self._cache[cache_key]

        gp = garch_fit.params
        garch_previous_var = float(garch_fit.conditional_volatility.iloc[-1] ** 2)
        garch_daily_var = (float(gp["omega"]) + float(gp["alpha[1]"]) * (current_return * 100) ** 2
                           + float(gp["beta[1]"]) * garch_previous_var)

        ep = egarch_fit.params
        prev_var = float(egarch_fit.conditional_volatility.iloc[-1] ** 2)
        nu = float(ep.get("nu", 8.0))
        standardized_scale = np.sqrt((nu - 2.0) / nu) if nu > 2 else 1.0
        expected_abs = (standardized_scale * 2 * np.sqrt(nu) * np.exp(
            gammaln((nu + 1) / 2) - gammaln(nu / 2)) /
            ((nu - 1) * np.sqrt(np.pi))) if nu > 2 else np.sqrt(2 / np.pi)
        z = (current_return * 100) / np.sqrt(prev_var)
        egarch_log_var = (float(ep["omega"]) + float(ep["alpha[1]"]) * (abs(z) - expected_abs)
                          + float(ep["gamma[1]"]) * z + float(ep["beta[1]"]) * np.log(prev_var))
        egarch_daily_var = float(np.exp(np.clip(egarch_log_var, -30, 30)))

        returns_with_current = np.r_[historical_returns.to_numpy(dtype=float), current_return]
        current_features = self._current_features(feature_history, returns_with_current,
                                                   hist.iloc[-1], current_return)
        xgb_forecast = max(float(xgb.predict(current_features[FEATURE_COLUMNS])[0]), 1e-6)

        garch_vol = float(np.sqrt(max(garch_daily_var, 0) * 252))
        egarch_vol = float(np.sqrt(max(egarch_daily_var, 0) * 252))
        current_rv20 = float(np.std(returns_with_current[-20:], ddof=1) * np.sqrt(252) * 100)
        hist_vol = pd.to_numeric(hist.get("volatility_20d", pd.Series(dtype=float)), errors="coerce").dropna()
        tail = hist_vol.tail(252)
        if len(tail) < 30:
            raise ValueError("Insufficient past-only volatility observations for regime thresholds")
        q25, q50, q90 = tail.quantile([.25, .50, .90]).to_numpy(dtype=float)
        if current_rv20 <= q25:
            regime = "LOW_VOLATILITY"
        elif current_rv20 <= q50:
            regime = "NORMAL_VOLATILITY"
        elif current_rv20 <= q90:
            regime = "HIGH_VOLATILITY"
        else:
            regime = "EXTREME_VOLATILITY"

        direction_scale = float(np.std(returns_with_current[-20:], ddof=1) * np.sqrt(5))
        direction_z = float(np.sum(returns_with_current[-5:]) / direction_scale) if direction_scale > 0 else 0.0
        return {
            "as_of": market_time.isoformat(),
            "garch_forecast_volatility_pct": garch_vol,
            "egarch_forecast_volatility_pct": egarch_vol,
            "xgboost_forecast_volatility_pct": xgb_forecast,
            "market_feature_combo_z": direction_z,
            "regime": regime,
            "feature_as_of": market_time.isoformat(),
            "forecast_horizon_days": 1,
            "xgboost_horizon_days": 1,
            "xgboost_training_rows": int(training_rows),
            "xgboost_last_matured_target_date": str(pd.Timestamp(training_cutoff).date()),
            "historical_feature_date": str(hist.Date.max().date()),
            "training_cutoff_date": str(hist.Date.max().date()),
            "model_version": "GARCH(1,1)/EGARCH(1,1)/XGBoost-project-config-v1",
            "data_provenance": str(feature_source),
            "feature_formula_version": "build_features.calculate_features-v1",
            "current_partial_return_pct": float(current_return * 100),
            "realized_volatility_20d_pct": current_rv20,
            "regime_thresholds_pct": {"q25": float(q25), "q50": float(q50), "q90": float(q90)},
            "models_status": "FRESH",
        }

    @staticmethod
    def _current_features(history_features, returns, latest_row, current_return):
        row = {}
        # These slow-moving fields come only from the last completed source row.
        known = history_features.iloc[-1]
        row["log_return_t"] = current_return
        for lag in (1, 2, 5, 10, 20):
            row[f"log_return_lag_{lag}"] = float(returns[-lag - 1])
        row["absolute_log_return_t"] = abs(current_return)
        row["volatility_20d"] = float(np.std(returns[-20:], ddof=1) * np.sqrt(252) * 100)
        row["volatility_60d"] = float(np.std(returns[-60:], ddof=1) * np.sqrt(252) * 100)
        row["intraday_range_pct"] = float(known["intraday_range_pct"])
        row["log_volume"] = float(known["log_volume"])
        result = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        if result.isna().any().any() or not np.isfinite(result.to_numpy(dtype=float)).all():
            raise ValueError("Fresh NIFTY model feature row has missing or invalid values")
        return result
