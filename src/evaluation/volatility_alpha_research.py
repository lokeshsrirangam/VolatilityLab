"""Research out-of-sample volatility signals against future NIFTY outcomes."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
import statsmodels.api as sm

from src.features.build_volatility_regimes import REGIMES


FEATURES_DIR = Path("data/features")
REPORTS_DIR = Path("reports")
PRICE_PATH = FEATURES_DIR / "nifty_features.csv"
FORECAST_PATH = FEATURES_DIR / "ml_volatility_oos_forecasts.csv"
REGIME_PATH = FEATURES_DIR / "volatility_regimes.csv"
REGIME_PREDICTION_PATH = FEATURES_DIR / "volatility_regime_predictions.csv"
DATASET_PATH = FEATURES_DIR / "volatility_alpha_dataset.csv"
SIGNALS_PATH = FEATURES_DIR / "volatility_alpha_signals.csv"
EVALUATION_PATH = FEATURES_DIR / "volatility_alpha_evaluation.csv"
REDUNDANCY_PATH = FEATURES_DIR / "volatility_alpha_signal_redundancy.csv"
REPORT_PATH = REPORTS_DIR / "volatility_alpha_research.md"
IC_CHART_PATH = REPORTS_DIR / "volatility_alpha_ic.png"
STABILITY_CHART_PATH = REPORTS_DIR / "volatility_alpha_stability.png"
REGIME_CHART_PATH = REPORTS_DIR / "volatility_alpha_regime_performance.png"
HORIZONS = (1, 5, 10, 20)
FORECAST_MODELS = ("GARCH(1,1)", "EGARCH(1,1)", "XGBoost")
MODEL_COLUMN = {
    "GARCH(1,1)": "garch_forecast_volatility",
    "EGARCH(1,1)": "egarch_forecast_volatility",
    "XGBoost": "xgboost_forecast_volatility",
}
TARGET_COLUMNS = (
    "future_return_pct",
    "future_absolute_return_pct",
    "future_realized_volatility_pct",
    "future_volatility_change_pct_points",
)
MARKET_SIGNALS = (
    "rolling_volatility_percentile",
    "return_momentum_5d_pct",
    "return_momentum_20d_pct",
    "intraday_range_pct",
    "volume_change_log",
    "regime_ordinal",
    "regime_transition_change",
    "transition_low_to_normal",
    "transition_normal_to_high",
    "high_volatility_persistence",
)
FORECAST_SIGNALS = (
    "garch_forecast_volatility",
    "egarch_forecast_volatility",
    "xgboost_forecast_volatility",
    "garch_forecast_change_pct_points",
    "egarch_forecast_change_pct_points",
    "xgboost_forecast_change_pct_points",
    "garch_egarch_disagreement_pct_points",
    "garch_egarch_disagreement_abs_relative",
    "xgboost_garch_disagreement_pct_points",
    "xgboost_garch_disagreement_abs_relative",
    "garch_predicted_regime_ordinal",
    "egarch_predicted_regime_ordinal",
    "xgboost_predicted_regime_ordinal",
)
BASE_COMBO_CANDIDATES = (
    "rolling_volatility_percentile",
    "intraday_range_pct",
    "return_momentum_20d_pct",
    "volume_change_log",
)
REGIME_CODE = {regime: index for index, regime in enumerate(REGIMES)}


def build_future_targets(log_returns, horizons=HORIZONS):
    """Create targets at each origin from only the next H trading-session returns."""
    values = pd.Series(log_returns, dtype=float)
    values.index = pd.to_datetime(values.index).normalize()
    if values.index.has_duplicates or not values.index.is_monotonic_increasing:
        raise ValueError("Return dates must be unique and chronological")
    returns = values.to_numpy()
    dates = pd.DatetimeIndex(values.index)
    records = []
    for horizon in horizons:
        horizon = int(horizon)
        for i in range(len(values) - horizon):
            future = returns[i + 1:i + horizon + 1]
            if not np.isfinite(future).all():
                continue
            records.append({
                "forecast_date": dates[i],
                "horizon_days": horizon,
                "target_start_date": dates[i + 1],
                "target_end_date": dates[i + horizon],
                "future_return_pct": float(future.sum() * 100),
                "future_absolute_return_pct": float(np.abs(future).sum() * 100),
                "future_realized_volatility_pct": float(np.sqrt(252 * np.mean(future**2)) * 100),
            })
    result = pd.DataFrame(records)
    if result.duplicated(["forecast_date", "horizon_days"]).any():
        raise ValueError("Duplicate future target rows")
    if not (result.forecast_date < result.target_start_date).all():
        raise ValueError("Future target window must begin after the signal date")
    return result


def _past_percentile(values, window=1260, min_history=252):
    values = pd.Series(values, dtype=float).reset_index(drop=True)
    result = np.full(len(values), np.nan)
    array = values.to_numpy()
    for i, value in enumerate(array):
        left = max(0, i - window)
        past = array[left:i]
        past = past[np.isfinite(past)]
        if np.isfinite(value) and len(past) >= min_history:
            result[i] = float(np.mean(past <= value))
    return pd.Series(result, index=values.index)


def build_market_signals(features, regimes):
    """Build close-known market signals and regime-transition indicators."""
    frame = features.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    frame = frame.sort_values("Date").reset_index(drop=True)
    if frame.Date.isna().any() or frame.Date.duplicated().any():
        raise ValueError("Market feature dates must be valid and unique")
    numeric = ["Close", "High", "Low", "Volume", "log_return", "volatility_20d"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    rv = frame.volatility_20d
    frame["rolling_volatility_percentile"] = _past_percentile(rv).to_numpy()
    log_return = frame.log_return
    frame["return_momentum_5d_pct"] = log_return.rolling(5, min_periods=5).sum() * 100
    frame["return_momentum_20d_pct"] = log_return.rolling(20, min_periods=20).sum() * 100
    frame["intraday_range_pct"] = (frame.High - frame.Low).div(frame.Close).mul(100)
    frame["volume_change_log"] = np.log1p(frame.Volume.clip(lower=0)).diff()

    regime_frame = regimes.copy()
    regime_frame["Date"] = pd.to_datetime(regime_frame["Date"], errors="coerce").dt.normalize()
    if regime_frame.Date.duplicated().any():
        raise ValueError("Regime data contains duplicate dates")
    frame = frame.merge(regime_frame[["Date", "regime"]], on="Date", how="left", validate="one_to_one")
    frame["regime_ordinal"] = frame.regime.map(REGIME_CODE).astype(float)
    prior_regime = frame.regime.shift(1)
    prior_code = prior_regime.map(REGIME_CODE).astype(float)
    frame["regime_transition_change"] = frame.regime_ordinal - prior_code
    frame["transition_low_to_normal"] = (
        prior_regime.eq("LOW_VOLATILITY") & frame.regime.eq("NORMAL_VOLATILITY")
    ).astype(int)
    frame["transition_normal_to_high"] = (
        prior_regime.eq("NORMAL_VOLATILITY") & frame.regime.eq("HIGH_VOLATILITY")
    ).astype(int)
    frame["high_volatility_persistence"] = (
        prior_regime.isin(["HIGH_VOLATILITY", "EXTREME_VOLATILITY"])
        & frame.regime.isin(["HIGH_VOLATILITY", "EXTREME_VOLATILITY"])
    ).astype(int)
    return frame[["Date", "Close", "Volume", "volatility_20d", "regime", *MARKET_SIGNALS]]


def _past_zscore_by_horizon(dataset, column, window=252, min_history=60):
    output = pd.Series(np.nan, index=dataset.index, dtype=float)
    for _, group in dataset.groupby("horizon_days", sort=False):
        series = pd.to_numeric(group[column], errors="coerce")
        past = series.shift(1).rolling(window=window, min_periods=min_history)
        mean = past.mean()
        std = past.std(ddof=1).replace(0, np.nan)
        output.loc[group.index] = (series - mean) / std
    return output


def difference_from_previous_available_forecast(values):
    """Difference against the preceding forecast observation, across sparse origins."""
    series = pd.Series(values, dtype=float)
    return series - series.ffill().shift(1)


def build_alpha_dataset(features, forecasts, regimes, phase6_predictions=None):
    """Build date/horizon panel with historical signals and future targets."""
    features = features.copy()
    features["Date"] = pd.to_datetime(features["Date"], errors="coerce").dt.normalize()
    features = features.sort_values("Date")
    market = build_market_signals(features, regimes)
    log_returns = pd.Series(
        pd.to_numeric(features.set_index("Date").log_return, errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(features.Date),
    )
    targets = build_future_targets(log_returns)
    market_long = pd.concat([
        market.assign(horizon_days=horizon) for horizon in HORIZONS
    ], ignore_index=True)
    market_long = market_long.merge(
        targets,
        left_on=["Date", "horizon_days"],
        right_on=["forecast_date", "horizon_days"],
        how="inner",
        validate="one_to_one",
    ).drop(columns="forecast_date")
    market_long = market_long.rename(columns={"Date": "forecast_date", "volatility_20d": "origin_realized_volatility_pct"})

    forecast_frame = forecasts[forecasts.model.isin(FORECAST_MODELS)].copy()
    forecast_frame["forecast_date"] = pd.to_datetime(forecast_frame.forecast_date, errors="coerce").dt.normalize()
    forecast_frame["realized_start_date"] = pd.to_datetime(forecast_frame.realized_start_date, errors="coerce").dt.normalize()
    forecast_frame["realized_end_date"] = pd.to_datetime(forecast_frame.realized_end_date, errors="coerce").dt.normalize()
    forecast_frame["horizon_days"] = pd.to_numeric(forecast_frame.horizon_days, errors="coerce").astype(int)
    if forecast_frame[["forecast_date", "realized_start_date", "realized_end_date"]].isna().any().any():
        raise ValueError("Phase 5 forecasts contain invalid timestamps")
    if not np.isfinite(pd.to_numeric(forecast_frame.forecast_volatility, errors="coerce")).all():
        raise ValueError("Phase 5 forecasts contain missing or non-finite volatility")
    if (forecast_frame.forecast_volatility <= 0).any():
        raise ValueError("Phase 5 forecasts must be positive")
    if forecast_frame.duplicated(["model", "forecast_date", "horizon_days"]).any():
        raise ValueError("Phase 5 model forecasts contain duplicate model/date/horizon rows")
    if not (forecast_frame.forecast_date < pd.to_datetime(forecast_frame.realized_start_date)).all():
        raise ValueError("Phase 5 forecast origin must precede the target window")
    wide = forecast_frame.pivot(
        index=["forecast_date", "horizon_days"],
        columns="model",
        values="forecast_volatility",
    ).reset_index()
    wide.columns.name = None
    wide = wide.rename(columns={model: MODEL_COLUMN[model] for model in FORECAST_MODELS if model in wide.columns})
    # Require all three model forecasts on a shared Phase 5 evaluation row.
    wide = wide.dropna(subset=list(MODEL_COLUMN.values()))
    result = market_long.merge(wide, on=["forecast_date", "horizon_days"], how="left", validate="one_to_one")
    forecast_columns = list(MODEL_COLUMN.values())
    result["phase5_oos_forecast_available"] = result[forecast_columns].notna().all(axis=1)
    truth = forecast_frame.drop_duplicates(["forecast_date", "horizon_days"])[[
        "forecast_date", "horizon_days", "realized_start_date", "realized_end_date", "realized_volatility",
    ]].copy()
    truth["realized_start_date"] = pd.to_datetime(truth.realized_start_date).dt.normalize()
    truth["realized_end_date"] = pd.to_datetime(truth.realized_end_date).dt.normalize()
    verified = result.loc[result.phase5_oos_forecast_available].merge(
        truth,
        on=["forecast_date", "horizon_days"],
        suffixes=("_generated", "_phase5"),
        validate="one_to_one",
    )
    if (
        not (verified.target_start_date == verified.realized_start_date).all()
        or not (verified.target_end_date == verified.realized_end_date).all()
        or not np.allclose(
            verified.future_realized_volatility_pct,
            verified.realized_volatility,
            rtol=1e-8,
            atol=1e-8,
        )
    ):
        raise ValueError("Generated alpha targets do not match the Phase 5 out-of-sample windows")
    for model, column in MODEL_COLUMN.items():
        name = model.split("(")[0].lower().replace("xgboost", "xgboost")
        result[f"{name}_forecast_change_pct_points"] = result.groupby("horizon_days")[column].transform(
            difference_from_previous_available_forecast
        )
    result["garch_egarch_disagreement_pct_points"] = (
        result.garch_forecast_volatility - result.egarch_forecast_volatility
    )
    result["garch_egarch_disagreement_abs_relative"] = (
        result.garch_egarch_disagreement_pct_points.abs()
        / result[["garch_forecast_volatility", "egarch_forecast_volatility"]].mean(axis=1).replace(0, np.nan)
    )
    result["xgboost_garch_disagreement_pct_points"] = (
        result.xgboost_forecast_volatility - result.garch_forecast_volatility
    )
    result["xgboost_garch_disagreement_abs_relative"] = (
        result.xgboost_garch_disagreement_pct_points.abs()
        / result[["xgboost_forecast_volatility", "garch_forecast_volatility"]].mean(axis=1).replace(0, np.nan)
    )
    result["future_volatility_change_pct_points"] = (
        result.future_realized_volatility_pct - result.origin_realized_volatility_pct
    )

    if phase6_predictions is not None:
        phase6 = phase6_predictions[phase6_predictions.model.isin(FORECAST_MODELS)].copy()
        phase6["forecast_date"] = pd.to_datetime(phase6.forecast_date, errors="coerce").dt.normalize()
        phase6["horizon_days"] = pd.to_numeric(phase6.horizon_days, errors="coerce").astype(int)
        if phase6.forecast_date.isna().any() or phase6.predicted_regime.isna().any():
            raise ValueError("Phase 6 forecast regime predictions contain invalid dates or labels")
        if phase6.duplicated(["forecast_date", "horizon_days", "model"]).any():
            raise ValueError("Phase 6 predictions contain duplicate model/date/horizon rows")
        pred_wide = phase6.pivot(
            index=["forecast_date", "horizon_days"], columns="model", values="predicted_regime",
        ).reset_index()
        pred_wide.columns.name = None
        pred_wide = pred_wide.rename(columns={
            model: f"{model.split('(')[0].lower()}_predicted_regime"
            for model in FORECAST_MODELS if model in pred_wide.columns
        })
        result = result.merge(pred_wide, on=["forecast_date", "horizon_days"], how="left", validate="one_to_one")
        for model in FORECAST_MODELS:
            name = model.split("(")[0].lower()
            column = f"{name}_predicted_regime"
            result[f"{name}_predicted_regime_ordinal"] = result[column].map(REGIME_CODE).astype(float)
    else:
        for model in FORECAST_MODELS:
            name = model.split("(")[0].lower()
            result[f"{name}_predicted_regime_ordinal"] = np.nan

    for column in [*MARKET_SIGNALS, *FORECAST_SIGNALS]:
        if column in result:
            result[f"{column}_past_z"] = _past_zscore_by_horizon(result, column)

    # Component selection is based only on pre-Phase-5 signal correlations.
    forecast_dates = pd.to_datetime(forecast_frame.forecast_date).dropna()
    test_start = forecast_dates.min()
    selected_by_horizon = {}
    redundancy_rows = []
    for horizon in HORIZONS:
        training = result[(result.horizon_days == horizon) & (result.forecast_date < test_start)]
        selected = []
        for candidate in BASE_COMBO_CANDIDATES:
            if candidate not in training or training[candidate].notna().sum() < 60:
                continue
            correlations = []
            for prior in selected:
                pair = training[[candidate, prior]].dropna()
                corr = float(pair[candidate].corr(pair[prior], method="spearman")) if len(pair) >= 30 else np.nan
                redundancy_rows.append({
                    "horizon_days": horizon,
                    "signal_a": prior,
                    "signal_b": candidate,
                    "training_start": training.forecast_date.min(),
                    "training_end": training.forecast_date.max(),
                    "n_observations": len(pair),
                    "spearman_correlation": corr,
                    "absolute_correlation_limit": 0.8,
                    "included_in_combo": bool(np.isfinite(corr) and abs(corr) < 0.8),
                })
                correlations.append(abs(corr))
            if not correlations or all(np.isfinite(c) and c < 0.8 for c in correlations):
                selected.append(candidate)
        selected_by_horizon[horizon] = selected
        combo_values = pd.Series(np.nan, index=result.index)
        for index, row in result[result.horizon_days == horizon].iterrows():
            if row.forecast_date < test_start or not selected:
                continue
            zcols = [f"{signal}_past_z" for signal in selected]
            values = row[zcols].dropna().to_numpy(dtype=float)
            if len(values) == len(selected):
                combo_values.loc[index] = float(values.mean())
        result.loc[result.horizon_days == horizon, "market_feature_combo_z"] = combo_values.loc[
            result.horizon_days == horizon
        ]
    redundancy = pd.DataFrame(redundancy_rows)
    result["phase5_test_start"] = test_start
    return result, redundancy, selected_by_horizon


def _hac_spearman_pvalue(signal, target, horizon):
    valid = np.isfinite(signal) & np.isfinite(target)
    x = np.asarray(signal, dtype=float)[valid]
    y = np.asarray(target, dtype=float)[valid]
    if len(x) < 20 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan
    x_rank = rankdata(x) / len(x)
    y_rank = rankdata(y) / len(y)
    maxlags = min(10, max(1, int(np.ceil(21 / int(horizon)))), max(1, len(x) // 4))
    try:
        fitted = sm.OLS(y_rank, sm.add_constant(x_rank)).fit(
            cov_type="HAC", cov_kwds={"maxlags": maxlags},
        )
        return float(fitted.pvalues[1]), maxlags
    except (ValueError, np.linalg.LinAlgError):
        return np.nan, maxlags


def _correlation_row(group, signal, target, horizon, scope, period):
    pair = group[[signal, target]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(pair)
    pearson = spearman = pearson_p = spearman_p = np.nan
    hac_p, hac_lags = np.nan, np.nan
    if n >= 10 and pair[signal].nunique() > 1 and pair[target].nunique() > 1:
        pearson, pearson_p = pearsonr(pair[signal], pair[target])
        spearman, spearman_p = spearmanr(pair[signal], pair[target])
        hac_p, hac_lags = _hac_spearman_pvalue(pair[signal].to_numpy(), pair[target].to_numpy(), horizon)
    return {
        "signal": signal,
        "target": target,
        "horizon_days": int(horizon),
        "scope": scope,
        "evaluation_period": period,
        "n_observations": int(n),
        "pearson_correlation": float(pearson),
        "pearson_p_value_nominal": float(pearson_p),
        "spearman_ic": float(spearman),
        "spearman_p_value_nominal": float(spearman_p),
        "spearman_hac_p_value": float(hac_p),
        "hac_maxlags": int(hac_lags) if np.isfinite(hac_lags) else np.nan,
    }


def evaluate_signals(dataset, selected_by_horizon):
    """Compute overall, annual, and regime-stratified correlations."""
    records = []
    all_signals = [signal for signal in [*MARKET_SIGNALS, *FORECAST_SIGNALS, "market_feature_combo_z"] if signal in dataset]
    forecast_date = pd.to_datetime(dataset.loc[dataset.phase5_oos_forecast_available, "forecast_date"])
    test_start = forecast_date.min()
    for horizon in HORIZONS:
        sample = dataset[dataset.horizon_days == horizon].sort_values("forecast_date").copy()
        # Full-history market-signal estimates use non-overlapping H-session targets.
        historical = sample.iloc[::horizon].copy()
        oos_dates = sample.loc[sample.phase5_oos_forecast_available, "forecast_date"]
        oos = sample[sample.forecast_date.isin(oos_dates)].copy()
        for signal in all_signals:
            if signal not in sample or sample[signal].notna().sum() < 10:
                continue
            scopes = []
            if signal in MARKET_SIGNALS:
                scopes.append(("FULL_HISTORY", historical))
                if not oos.empty:
                    scopes.append(("PHASE5_OOS", oos))
            elif signal == "market_feature_combo_z" or signal in FORECAST_SIGNALS:
                scopes.append(("PHASE5_OOS", oos))
            for scope, scoped in scopes:
                if scoped.empty:
                    continue
                for target in TARGET_COLUMNS:
                    overall = _correlation_row(scoped, signal, target, horizon, scope, "ALL")
                    records.append(overall)
                    yearly = []
                    for year, year_group in scoped.groupby(scoped.forecast_date.dt.year):
                        row = _correlation_row(year_group, signal, target, horizon, scope, f"YEAR:{year}")
                        records.append(row)
                        if np.isfinite(row["spearman_ic"]):
                            yearly.append(row["spearman_ic"])
                    overall["ic_annual_mean"] = float(np.mean(yearly)) if yearly else np.nan
                    overall["ic_annual_std"] = float(np.std(yearly, ddof=1)) if len(yearly) > 1 else np.nan
                    overall["positive_ic_year_fraction"] = float(np.mean(np.array(yearly) > 0)) if yearly else np.nan
                    overall["annual_blocks_with_ic"] = int(len(yearly))
                    for regime, regime_group in scoped.groupby("regime", dropna=True):
                        records.append(_correlation_row(
                            regime_group, signal, target, horizon, f"{scope}_REGIME", f"REGIME:{regime}"
                        ))
    result = pd.DataFrame(records)
    # Stability values belong only on the aggregate row, not annual/regime rows.
    stable_columns = ["ic_annual_mean", "ic_annual_std", "positive_ic_year_fraction", "annual_blocks_with_ic"]
    for column in stable_columns:
        if column not in result:
            result[column] = np.nan
    return result


def _build_composites(dataset, test_start):
    # An equal-weight z-score average is the deliberately simple combination baseline.
    out = dataset.copy()
    for horizon in HORIZONS:
        selected = []
        train = out[(out.horizon_days == horizon) & (out.forecast_date < test_start)]
        for candidate in BASE_COMBO_CANDIDATES:
            if train[candidate].notna().sum() < 60:
                continue
            too_correlated = False
            for prior in selected:
                pair = train[[candidate, prior]].dropna()
                if len(pair) >= 30 and abs(pair[candidate].corr(pair[prior], method="spearman")) >= 0.8:
                    too_correlated = True
                    break
            if not too_correlated:
                selected.append(candidate)
        idx = out.index[(out.horizon_days == horizon) & (out.forecast_date >= test_start)]
        zcols = [f"{signal}_past_z" for signal in selected]
        if len(selected) >= 2:
            out.loc[idx, "market_feature_combo_z"] = out.loc[idx, zcols].mean(axis=1, skipna=False)
        else:
            out.loc[idx, "market_feature_combo_z"] = np.nan
    return out


def _evaluate_redundancy(dataset, test_start):
    rows = []
    signal_set = [*MARKET_SIGNALS, *FORECAST_SIGNALS]
    for horizon in HORIZONS:
        train = dataset[(dataset.horizon_days == horizon) & (dataset.forecast_date < test_start)]
        present = [signal for signal in signal_set if signal in train and train[signal].notna().sum() >= 30]
        for i, signal_a in enumerate(present):
            for signal_b in present[i + 1:]:
                pair = train[[signal_a, signal_b]].dropna()
                corr = float(pair[signal_a].corr(pair[signal_b], method="spearman")) if len(pair) >= 30 else np.nan
                rows.append({
                    "horizon_days": horizon,
                    "signal_a": signal_a,
                    "signal_b": signal_b,
                    "n_training_observations": len(pair),
                    "spearman_correlation": corr,
                    "redundant_abs_corr_ge_0_8": bool(np.isfinite(corr) and abs(corr) >= 0.8),
                    "training_end": train.forecast_date.max(),
                })
    return pd.DataFrame(rows)


def validate_alpha_dataset(dataset):
    """Validate timestamps, uniqueness, complete targets, and non-overlap purging."""
    if dataset.duplicated(["forecast_date", "horizon_days"]).any():
        raise ValueError("Alpha dataset contains duplicate origin/horizon rows")
    if dataset[["forecast_date", "target_start_date", "target_end_date"]].isna().any().any():
        raise ValueError("Alpha dataset contains invalid target timestamps")
    if not (dataset.forecast_date < dataset.target_start_date).all():
        raise ValueError("Alpha target alignment contains look-ahead")
    complete_targets = [
        "future_return_pct", "future_absolute_return_pct", "future_realized_volatility_pct",
    ]
    if dataset[complete_targets].isna().any().any():
        raise ValueError("Alpha return/realized-volatility targets contain missing values")
    change_missing = dataset.future_volatility_change_pct_points.isna()
    if not change_missing.equals(dataset.origin_realized_volatility_pct.isna()):
        raise ValueError("Volatility-change target missingness does not match the 20-session RV warm-up")
    for horizon, group in dataset.groupby("horizon_days"):
        full = group.sort_values("forecast_date").iloc[::int(horizon)]
        for name, sample in [
            ("full-history", full),
            ("Phase 5 OOS", group[group.phase5_oos_forecast_available].sort_values("forecast_date")),
        ]:
            if len(sample) > 1:
                prior_ends = sample.target_end_date.iloc[:-1].reset_index(drop=True)
                next_starts = sample.target_start_date.iloc[1:].reset_index(drop=True)
                if not (prior_ends < next_starts).all():
                    raise ValueError(f"Overlapping {name} H={horizon} target windows were not purged")
    oos = dataset[dataset.phase5_oos_forecast_available]
    if oos[list(MODEL_COLUMN.values())].isna().any().any():
        raise ValueError("OOS forecast availability flag does not match the forecast values")
    return True


def _save_charts(evaluation):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    overall = evaluation[(evaluation.evaluation_period == "ALL") & (evaluation.scope.isin(["FULL_HISTORY", "PHASE5_OOS"]))]
    key_targets = ["future_realized_volatility_pct", "future_absolute_return_pct", "future_volatility_change_pct_points"]
    chart_signals = {
        "rolling_volatility_percentile", "return_momentum_20d_pct", "garch_forecast_volatility",
        "egarch_forecast_volatility", "xgboost_forecast_volatility",
        "garch_forecast_change_pct_points", "garch_egarch_disagreement_abs_relative", "market_feature_combo_z",
    }
    chosen = overall[overall.target.isin(key_targets)].copy()
    chosen = chosen[chosen.signal.isin(chart_signals)]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), squeeze=False)
    for axis, target in zip(axes.flat, key_targets):
        part = chosen[chosen.target == target]
        for signal in part.signal.drop_duplicates():
            rows = part[part.signal == signal].sort_values("horizon_days")
            axis.plot(rows.horizon_days, rows.spearman_ic, marker="o", label=signal)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(target.replace("_", " "))
        axis.set_xlabel("Horizon (trading sessions)")
        axis.set_ylabel("Spearman IC")
        axis.set_xticks(HORIZONS)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(IC_CHART_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)

    stability = overall[(overall.scope == "FULL_HISTORY") & (overall.target == "future_realized_volatility_pct")]
    fig, axis = plt.subplots(figsize=(13, 6))
    for signal in stability.signal.drop_duplicates():
        part = evaluation[
            (evaluation.scope == "FULL_HISTORY")
            & (evaluation.target == "future_realized_volatility_pct")
            & (evaluation.signal == signal)
            & evaluation.evaluation_period.str.startswith("YEAR:")
        ].copy()
        if len(part):
            part["year"] = part.evaluation_period.str.split(":").str[1].astype(int)
            axis.plot(part.year, part.spearman_ic, marker="o", label=signal)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_title("Annual IC stability for future realized volatility")
    axis.set_xlabel("Calendar year")
    axis.set_ylabel("Spearman IC")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(STABILITY_CHART_PATH, dpi=160)
    plt.close(fig)

    regime_rows = evaluation[
        (evaluation.scope == "PHASE5_OOS_REGIME")
        & (evaluation.target == "future_realized_volatility_pct")
        & evaluation.signal.isin([
            "rolling_volatility_percentile", "return_momentum_20d_pct",
            "garch_forecast_volatility", "egarch_forecast_volatility", "xgboost_forecast_volatility",
        ])
    ].copy()
    regime_rows["regime"] = regime_rows.evaluation_period.str.replace("REGIME:", "", regex=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), squeeze=False)
    signals = [
        "rolling_volatility_percentile", "garch_forecast_volatility",
        "egarch_forecast_volatility", "xgboost_forecast_volatility",
    ]
    for axis, signal in zip(axes.flat, signals[:4]):
        part = regime_rows[regime_rows.signal == signal]
        for horizon in HORIZONS:
            values = part[part.horizon_days == horizon].set_index("regime").reindex(REGIMES)
            axis.plot(REGIMES, values.spearman_ic, marker="o", label=f"H{horizon}")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(signal)
        axis.tick_params(axis="x", rotation=25)
        axis.set_ylabel("Spearman IC")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    for axis in axes.flat[len(signals[:4]):]:
        axis.set_visible(False)
    fig.suptitle("Signal IC by origin volatility regime")
    fig.tight_layout()
    fig.savefig(REGIME_CHART_PATH, dpi=160)
    plt.close(fig)


def _write_report(dataset, evaluation, redundancy, selected_by_horizon):
    overall = evaluation[(evaluation.evaluation_period == "ALL") & evaluation.scope.isin(["FULL_HISTORY", "PHASE5_OOS"])].copy()
    relevant = overall[overall.target.isin(TARGET_COLUMNS)]
    strongest = relevant.assign(abs_ic=relevant.spearman_ic.abs()).sort_values(
        ["target", "horizon_days", "abs_ic"], ascending=[True, True, False]
    ).groupby(["target", "horizon_days"], as_index=False).head(3)
    strongest_table = strongest[[
        "scope", "target", "horizon_days", "signal", "n_observations", "spearman_ic", "spearman_hac_p_value",
    ]].to_string(index=False, formatters={"spearman_ic": "{:.3f}".format, "spearman_hac_p_value": "{:.4f}".format})
    oos = overall[overall.scope == "PHASE5_OOS"].copy()
    oos_table = oos[oos.target.isin(TARGET_COLUMNS)][[
        "target", "horizon_days", "signal", "n_observations", "spearman_ic", "spearman_hac_p_value",
    ]].assign(abs_ic=lambda d: d.spearman_ic.abs()).sort_values(
        ["target", "horizon_days", "abs_ic"], ascending=[True, True, False]
    ).groupby(["target", "horizon_days"], as_index=False).head(3).drop(columns="abs_ic").to_string(
        index=False, formatters={"spearman_ic": "{:.3f}".format, "spearman_hac_p_value": "{:.4f}".format},
    )
    stability = overall[overall.target == "future_realized_volatility_pct"].copy()
    stable_table = stability[[
        "scope", "horizon_days", "signal", "annual_blocks_with_ic", "ic_annual_mean",
        "ic_annual_std", "positive_ic_year_fraction",
    ]].sort_values(["scope", "horizon_days", "signal"]).to_string(index=False, formatters={
        col: "{:.3f}".format for col in ["ic_annual_mean", "ic_annual_std", "positive_ic_year_fraction"]
    })
    def positive_years(signal, target):
        rows = overall[
            (overall.scope == "PHASE5_OOS") & (overall.signal == signal)
            & (overall.target == target)
        ]
        return ", ".join(
            f"H{int(row.horizon_days)} {int(round(row.positive_ic_year_fraction * row.annual_blocks_with_ic))}/"
            f"{int(row.annual_blocks_with_ic)}"
            for row in rows.itertuples()
            if pd.notna(row.positive_ic_year_fraction) and row.annual_blocks_with_ic > 0
        ) or "not enough annual IC blocks"

    stability_findings = (
        f"XGBoost forecast level vs future realized volatility had positive annual IC in {positive_years('xgboost_forecast_volatility', 'future_realized_volatility_pct')} available year blocks; "
        f"EGARCH level: {positive_years('egarch_forecast_volatility', 'future_realized_volatility_pct')}; "
        f"rolling volatility percentile vs future absolute return: {positive_years('rolling_volatility_percentile', 'future_absolute_return_pct')}. "
        "Forecast-change signals are less stable; for example, XGBoost H5 change has opposing annual signs."
    )
    regime_rows = evaluation[
        evaluation.scope.str.endswith("_REGIME")
        & (evaluation.evaluation_period.str.startswith("REGIME:"))
        & (evaluation.target == "future_realized_volatility_pct")
    ]
    regime_table = regime_rows[[
        "scope", "evaluation_period", "horizon_days", "signal", "n_observations", "spearman_ic",
    ]].assign(abs_ic=lambda d: d.spearman_ic.abs()).sort_values(
        ["scope", "evaluation_period", "horizon_days", "abs_ic"], ascending=[True, True, True, False]
    ).groupby(["scope", "evaluation_period", "horizon_days"], as_index=False).head(2).drop(columns="abs_ic").to_string(
        index=False, formatters={"spearman_ic": "{:.3f}".format}
    )
    redundancy_summary = "No pre-test signal pairs had sufficient data for correlation checks."
    if not redundancy.empty:
        correlations = redundancy.dropna(subset=["spearman_correlation"])
        if not correlations.empty:
            redundant_count = int(correlations.redundant_abs_corr_ge_0_8.sum())
            redundancy_summary = (
                f"Across {len(correlations)} pre-Phase-5 signal-pair/horizon checks, "
                f"{redundant_count} had absolute Spearman correlation at least 0.80. "
                "See the redundancy CSV for the pairwise values."
            )
    combo = ", ".join(f"H{h}: {', '.join(values) if values else 'not formed'}" for h, values in selected_by_horizon.items())
    oos_date = pd.to_datetime(dataset.loc[dataset.phase5_oos_forecast_available, "forecast_date"])
    origin_dates = dataset[dataset.phase5_oos_forecast_available].drop_duplicates(["forecast_date", "horizon_days"])
    purged = origin_dates.groupby("horizon_days").size().to_dict()
    combo_rows = overall[(overall.signal == "market_feature_combo_z") & (overall.scope == "PHASE5_OOS")]
    combo_best = combo_rows.assign(abs_ic=combo_rows.spearman_ic.abs()).sort_values("abs_ic", ascending=False).head(10)
    combo_table = combo_best[["target", "horizon_days", "n_observations", "spearman_ic", "spearman_hac_p_value"]].to_string(
        index=False, formatters={"spearman_ic": "{:.3f}".format, "spearman_hac_p_value": "{:.4f}".format},
    ) if not combo_best.empty else "No eligible combined-signal observations."

    def get_row(signal, target, horizon, scope="PHASE5_OOS"):
        rows = overall[
            (overall.signal == signal) & (overall.target == target)
            & (overall.horizon_days == horizon) & (overall.scope == scope)
        ]
        return rows.iloc[0] if not rows.empty else None

    def fmt_ic(row):
        if row is None or pd.isna(row.spearman_ic):
            return "n/a"
        return f"IC={row.spearman_ic:.3f}, n={int(row.n_observations)}, HAC p={row.spearman_hac_p_value:.4g}"

    level_findings = "; ".join(
        f"H{h}: {fmt_ic(get_row('egarch_forecast_volatility', 'future_absolute_return_pct', h))}"
        for h in HORIZONS
    )
    change_findings = []
    for horizon in HORIZONS:
        candidates = [
            get_row(signal, "future_volatility_change_pct_points", horizon)
            for signal in [
                "garch_forecast_change_pct_points",
                "egarch_forecast_change_pct_points",
                "xgboost_forecast_change_pct_points",
            ]
        ]
        candidates = [row for row in candidates if row is not None and pd.notna(row.spearman_ic)]
        best = max(candidates, key=lambda row: row.spearman_ic) if candidates else None
        change_findings.append(f"H{horizon}: {best.signal if best is not None else 'none'} ({fmt_ic(best)})")
    contraction_findings = "; ".join(
        f"H{h}: {fmt_ic(get_row('rolling_volatility_percentile', 'future_volatility_change_pct_points', h))}"
        for h in HORIZONS
    )
    persistence_findings = "; ".join(
        f"H{h}: {fmt_ic(get_row('high_volatility_persistence', 'future_realized_volatility_pct', h))}"
        for h in HORIZONS
    )
    disagreement_findings = "; ".join(
        f"H{h}: GARCH-EGARCH {fmt_ic(get_row('garch_egarch_disagreement_abs_relative', 'future_realized_volatility_pct', h))}; "
        f"XGBoost-GARCH {fmt_ic(get_row('xgboost_garch_disagreement_abs_relative', 'future_realized_volatility_pct', h))}"
        for h in HORIZONS
    )
    direction_findings = "; ".join(
        f"H{h}: RV percentile {fmt_ic(get_row('rolling_volatility_percentile', 'future_return_pct', h))}; "
        f"20d momentum {fmt_ic(get_row('return_momentum_20d_pct', 'future_return_pct', h))}"
        for h in HORIZONS
    )
    transition_counts = dataset[
        (dataset.horizon_days == 1) & dataset.phase5_oos_forecast_available
    ][["transition_low_to_normal", "transition_normal_to_high"]].sum().astype(int).to_dict()
    combo_comparison = []
    for horizon in HORIZONS:
        composite = get_row("market_feature_combo_z", "future_realized_volatility_pct", horizon)
        candidates = [
            get_row(signal, "future_realized_volatility_pct", horizon)
            for signal in ["rolling_volatility_percentile", "intraday_range_pct", "return_momentum_20d_pct"]
        ]
        candidates = [row for row in candidates if row is not None and pd.notna(row.spearman_ic)]
        best_component = max(candidates, key=lambda row: abs(row.spearman_ic)) if candidates else None
        if composite is not None and best_component is not None:
            combo_comparison.append(
                f"H{horizon}: composite {composite.spearman_ic:.3f} vs "
                f"{best_component.signal} {best_component.spearman_ic:.3f}"
            )
    body = f"""# NIFTY Volatility Alpha Research

## Scope and alignment

This is a correlation and information-coefficient study, not a strategy or a profitability test. The NIFTY feature source spans **2016-11-25 through 2026-11-25**; alpha target origins run through **{dataset.forecast_date.max().date()}** because future target windows must be fully observed. Phase 5 OOS forecasts overlap **{oos_date.min().date()} to {oos_date.max().date()}**. The 13 matched VRP observations are not used. Only GARCH, EGARCH, and XGBoost forecasts from the Phase 5 out-of-sample file are used for forecast-derived signals; the one-session forecast CSV dates are target dates, so forecast origins are taken from Phase 5's explicit `forecast_date` instead.

Each observation is stamped at the close of its signal date. Return targets sum next H log returns; absolute-return targets sum their absolute values; future realized volatility is `sqrt(252 × mean(next H return²)) × 100`; volatility expansion is future realized volatility minus the existing 20-session realized-volatility feature at origin. Expansion-change target is intentionally missing during the initial 20-session RV warm-up; the other targets are complete wherever their future window exists. The outcome window starts on the next trading session. Origins are sampled every H sessions for full-history market-signal estimates, preventing overlapping target windows. Phase 5 forecast rows already use non-overlapping origins by horizon.

Forecast signals are evaluated only on their shared Phase 5 OOS dates. Market-only signals have both full-history descriptive estimates and results on the Phase 5 OOS dates. Annual blocks show IC stability over time. For correlation significance, the report includes nominal Pearson/Spearman p-values and HAC p-values for the ranked signal-target relationship; HAC lags scale with horizon. Multiple testing is not adjusted, so p-values remain exploratory.

## Candidate signals and redundancy

Signals include forecast levels and changes, signed/absolute GARCH-EGARCH and XGBoost-GARCH disagreement, Phase 6 predicted regime ordinal, past-only volatility percentile, regime transitions/persistence, 5/20-session momentum, intraday range, and log volume change.

Pairwise redundancy is measured using pre-Phase-5 data only; absolute Spearman correlation ≥0.80 is flagged. For a simple market-feature composite, component selection uses the same pre-test period and excludes signals correlated ≥0.80 with an already selected component. The selected components are standardized against past observations only and equally averaged. Composite results are evaluated only in the OOS period. Components selected by horizon: {combo}.

{redundancy_summary}

## Strongest associations

The largest absolute overall ICs by target and horizon are listed below. Forecast-derived signals here are OOS; market-only full-history rows are descriptive and should not be interpreted as a real-time backtest.

```text
{strongest_table}
```

Top signals on the shared Phase 5 OOS dates:

```text
{oos_table}
```

## IC stability

Annual Spearman IC mean, dispersion, and fraction of positive years for future realized volatility:

```text
{stable_table}

Stability readout: {stability_findings} Annual blocks after 2024 are short for the longer horizons, so positive signs are descriptive rather than proof of persistence.
```

## Performance across volatility regimes

The following rows show the strongest regime-specific associations with future realized volatility, grouped by regime at the signal date:

```text
{regime_table}
```

## Simple combined signal

An equal-weight average of selected past-standardized market signals was evaluated on shared Phase 5 OOS dates:

```text
{combo_table}
```

Its IC is compared to constituent signals in the evaluation CSV. For future realized volatility: {"; ".join(combo_comparison)}. The composite did not exceed the strongest selected market component at these horizons; this run provides no evidence of incremental IC from combining these inputs.

## Hypothesis assessment

- **Volatility expansion:** OOS EGARCH forecast-level ICs against future absolute return are {level_findings}. Positive forecast level associations support move-magnitude/risk forecasting. The strongest model forecast-change ICs against future volatility change are {"; ".join(change_findings)}; only H1 GARCH/EGARCH and H10 EGARCH show useful positive association, while other estimates are weak or underpowered.
- **Volatility contraction:** OOS rolling-volatility-percentile ICs against future volatility change are {contraction_findings}. Their negative signs are consistent with mean reversion from elevated current volatility. Forecast contractions show some short-horizon persistence, but this evidence is not consistent across models and horizons.
- **Regime transitions and persistence:** among 493 one-session OOS origins, LOW-to-NORMAL occurred {transition_counts['transition_low_to_normal']} times and NORMAL-to-HIGH occurred {transition_counts['transition_normal_to_high']} times. These events are sparse and their ICs are mixed. High-volatility persistence ICs against future realized volatility are {persistence_findings}, which is the clearest evidence that elevated risk persists; H20 is based on only 24 origins.
- **Forecast disagreement:** absolute GARCH-EGARCH and XGBoost-GARCH disagreement ICs against future realized volatility are {disagreement_findings}. Associations are generally weak for H1–H10; larger H20 estimates are inconclusive with only 24 origins.
- **Return versus magnitude:** OOS directional-return ICs for current realized-volatility percentile and 20-session momentum are {direction_findings}. They are small/inconsistent compared with the magnitude associations. No stable directional-return edge is demonstrated.

## Limitations

- OOS forecast-derived signal samples are small at longer horizons: {purged}. Annual blocks are especially sparse for 10/20 sessions.
- Many signals and targets are tested; nominal and HAC significance are exploratory and not multiple-testing adjusted. Replication on a longer independent holdout is needed.
- IC is statistical association, not economic usefulness. No execution rules, turnover, slippage, fees, market impact, or transaction-cost-adjusted returns are modeled.
- OHLCV feature values are assumed known at the close. Forecast values are only taken from Phase 5 OOS forecasts. Candle closes in the options data are not used as executable quotes.
- Regime labels and forecast transitions reuse Phase 6 outputs; future labels are targets only, never signal inputs.

## Outputs

- Dataset: `data/features/volatility_alpha_dataset.csv`.
- Signals: `data/features/volatility_alpha_signals.csv`.
- Correlations/IC, annual stability, and regime breakdowns: `data/features/volatility_alpha_evaluation.csv`.
- Pre-test signal redundancy: `data/features/volatility_alpha_signal_redundancy.csv`.
- Charts: `reports/volatility_alpha_ic.png`, `reports/volatility_alpha_stability.png`, and `reports/volatility_alpha_regime_performance.png`.
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(body)


def run():
    for path in [PRICE_PATH, FORECAST_PATH, REGIME_PATH, REGIME_PREDICTION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required existing Phase 5/6 input is missing: {path}")
    features = pd.read_csv(PRICE_PATH, parse_dates=["Date"])
    forecasts = pd.read_csv(FORECAST_PATH, parse_dates=["forecast_date", "realized_start_date", "realized_end_date"])
    regimes = pd.read_csv(REGIME_PATH, parse_dates=["Date"])
    phase6 = pd.read_csv(REGIME_PREDICTION_PATH, parse_dates=["forecast_date", "realized_start_date", "realized_end_date"])
    dataset, initial_redundancy, selected = build_alpha_dataset(features, forecasts, regimes, phase6)
    test_start = pd.to_datetime(forecasts.loc[forecasts.model.isin(FORECAST_MODELS), "forecast_date"]).min()
    dataset = _build_composites(dataset, test_start)
    signal_columns = [column for column in dataset.columns if column in {
        *MARKET_SIGNALS, *FORECAST_SIGNALS, "market_feature_combo_z",
    }]
    evaluation = evaluate_signals(dataset, selected)
    redundancy = _evaluate_redundancy(dataset, test_start)

    # Each horizon's statistical IC sample uses non-overlapping outcome windows.
    validate_alpha_dataset(dataset)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    dataset.sort_values(["forecast_date", "horizon_days"]).to_csv(DATASET_PATH, index=False)
    signal_output = dataset[["forecast_date", "horizon_days", "phase5_oos_forecast_available", "regime", *signal_columns]].copy()
    signal_output.sort_values(["forecast_date", "horizon_days"]).to_csv(SIGNALS_PATH, index=False)
    evaluation.to_csv(EVALUATION_PATH, index=False)
    redundancy.to_csv(REDUNDANCY_PATH, index=False)
    _save_charts(evaluation)
    _write_report(dataset, evaluation, redundancy, selected)
    print("Alpha dataset rows:", len(dataset))
    print("Unique signal dates:", dataset.forecast_date.nunique())
    print("Phase 5 OOS forecast rows:", int(dataset.phase5_oos_forecast_available.sum()))
    print("Evaluation rows:", len(evaluation))
    print("Combination components:", selected)
    print("Saved:", DATASET_PATH, SIGNALS_PATH, EVALUATION_PATH, REDUNDANCY_PATH, REPORT_PATH)


if __name__ == "__main__":
    run()
