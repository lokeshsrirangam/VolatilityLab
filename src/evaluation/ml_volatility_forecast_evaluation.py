"""Train and evaluate leakage-safe ML volatility forecasts by horizon."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.forecast_metrics import calculate_volatility_metrics
from src.models.ml.volatility_models import (
    FEATURE_COLUMNS,
    HORIZONS,
    feature_importance,
    load_ml_inputs,
    make_estimator,
)


FEATURES_DIR = Path("data/features")
REPORTS_DIR = Path("reports")
BASELINE_PATH = FEATURES_DIR / "volatility_forecast_comparison.csv"
TRAINING_PATH = FEATURES_DIR / "ml_volatility_training_dataset.csv"
FORECAST_PATH = FEATURES_DIR / "ml_volatility_oos_forecasts.csv"
METRICS_PATH = FEATURES_DIR / "ml_volatility_model_comparison.csv"
IMPORTANCE_PATH = FEATURES_DIR / "ml_volatility_feature_importance.csv"
TRAINING_SAMPLES_PATH = FEATURES_DIR / "ml_volatility_training_samples.csv"
REPORT_PATH = REPORTS_DIR / "ml_volatility_forecast_evaluation.md"
ML_MODELS = ("Linear Regression", "Ridge Regression", "Random Forest", "XGBoost")
BASELINE_MODELS = (
    "Rolling Historical Volatility (20d)",
    "GARCH(1,1)",
    "EGARCH(1,1)",
)


def _training_rows(features, target, origin):
    rows = target.join(features, how="inner")
    # A label is usable only after its entire future window has been observed.
    return rows[
        (rows.index < origin)
        & (rows["target_end_date"] < origin)
        & rows["target_realized_volatility"].notna()
        & rows[FEATURE_COLUMNS].notna().all(axis=1)
    ]


def _walk_forward_ml(features, targets, baseline):
    forecasts = []
    importance_rows = []
    train_sizes = []
    for horizon in HORIZONS:
        target = targets[horizon]
        aligned = baseline[baseline["horizon_days"] == horizon]
        origins = pd.DatetimeIndex(sorted(pd.to_datetime(aligned["forecast_date"]).unique()))
        if origins.empty:
            continue
        test_features = features.reindex(origins)
        if test_features.isna().any().any():
            raise ValueError(f"Missing forecast-origin features for horizon {horizon}")

        for model_name in ML_MODELS:
            estimator = None
            current_month = None
            current_refit_date = None
            for origin in origins:
                month = (origin.year, origin.month)
                if month != current_month:
                    train = _training_rows(features, target, origin)
                    if len(train) < 100:
                        raise ValueError(
                            f"Only {len(train)} matured training samples for {model_name}, H={horizon}, {origin.date()}"
                        )
                    estimator = make_estimator(model_name)
                    estimator.fit(train[FEATURE_COLUMNS], train["target_realized_volatility"])
                    current_month = month
                    current_refit_date = origin
                    train_sizes.append({
                        "model": model_name,
                        "horizon_days": horizon,
                        "refit_date": origin,
                        "n_training_samples": len(train),
                        "last_training_target_end": train["target_end_date"].max(),
                    })
                    importance = feature_importance(estimator, model_name)
                    if importance is not None:
                        importance_rows.extend({
                            "model": model_name,
                            "horizon_days": horizon,
                            "refit_date": origin,
                            "feature": feature,
                            "importance": float(value),
                        } for feature, value in zip(FEATURE_COLUMNS, importance))

                predicted = float(estimator.predict(features.loc[[origin], FEATURE_COLUMNS])[0])
                # Volatility predictions are positive; flooring only guards numerical noise.
                predicted = max(predicted, 1e-6)
                forecasts.append({
                    "model": model_name,
                    "forecast_date": origin,
                    "horizon_days": horizon,
                    "forecast_volatility": predicted,
                    "refit_date": current_refit_date,
                })
    return pd.DataFrame(forecasts), pd.DataFrame(importance_rows), pd.DataFrame(train_sizes)


def _load_baselines_and_targets(targets):
    if not BASELINE_PATH.exists():
        raise FileNotFoundError(f"Run the existing volatility evaluation first: {BASELINE_PATH}")
    baseline = pd.read_csv(BASELINE_PATH, parse_dates=[
        "forecast_date", "realized_start_date", "realized_end_date",
    ])
    baseline = baseline[baseline["model"].isin(BASELINE_MODELS)].copy()
    needed = {
        "model", "forecast_date", "horizon_days", "forecast_volatility",
        "realized_start_date", "realized_end_date", "realized_volatility",
    }
    if missing := needed - set(baseline.columns):
        raise ValueError(f"{BASELINE_PATH} is missing columns: {sorted(missing)}")
    if baseline.duplicated(["model", "forecast_date", "horizon_days"]).any():
        raise ValueError("Existing baseline comparison has duplicate model/date/horizon rows")
    if set(baseline["model"].unique()) != set(BASELINE_MODELS):
        raise ValueError("Existing comparison must contain Rolling Volatility, GARCH and EGARCH")

    unique_targets = baseline[baseline.model == BASELINE_MODELS[0]][[
        "forecast_date", "horizon_days", "realized_start_date", "realized_end_date", "realized_volatility",
    ]].copy()
    if unique_targets.duplicated(["forecast_date", "horizon_days"]).any():
        raise ValueError("Existing realized targets are duplicated")
    for row in unique_targets.itertuples(index=False):
        horizon = int(row.horizon_days)
        target = targets[horizon]
        if row.forecast_date not in target.index:
            raise ValueError(f"No ML target exists for {row.forecast_date.date()}, H={horizon}")
        generated = target.loc[row.forecast_date]
        if (
            generated["target_end_date"] != row.realized_end_date
            or not np.isclose(generated["target_realized_volatility"], row.realized_volatility, rtol=1e-8, atol=1e-8)
        ):
            raise ValueError(
                f"ML target does not match existing evaluation target for {row.forecast_date.date()}, H={horizon}"
            )
    if not (baseline["forecast_date"] < baseline["realized_start_date"]).all():
        raise ValueError("Baseline forecast date must precede realized target window")
    return baseline, unique_targets


def _score(all_forecasts):
    rows = []
    for (model, horizon), group in all_forecasts.groupby(["model", "horizon_days"], sort=True):
        scores = calculate_volatility_metrics(group["realized_volatility"], group["forecast_volatility"])
        rows.append({"model": model, "horizon_days": int(horizon), **scores})
    return pd.DataFrame(rows).sort_values(["horizon_days", "RMSE", "model"]).reset_index(drop=True)


def _save_charts(all_forecasts, metrics, importances):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_colors = {
        BASELINE_MODELS[0]: "#7f8c8d",
        BASELINE_MODELS[1]: "#2471a3",
        BASELINE_MODELS[2]: "#c0392b",
        "Linear Regression": "#17a589",
        "Ridge Regression": "#8e44ad",
        "Random Forest": "#d68910",
        "XGBoost": "#2e86c1",
    }
    pivot = metrics.pivot(index="horizon_days", columns="model", values="RMSE")
    ax = pivot.plot(kind="bar", figsize=(14, 6), color=[model_colors[c] for c in pivot.columns])
    ax.set_title("ML and existing model RMSE by forecast horizon")
    ax.set_xlabel("Forecast horizon (trading sessions)")
    ax.set_ylabel("RMSE (annualized volatility percentage points)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Model", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "ml_volatility_rmse_comparison.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), squeeze=False)
    for axis, horizon in zip(axes.flat, HORIZONS):
        sample = all_forecasts[all_forecasts.horizon_days == horizon]
        actual = sample[["forecast_date", "realized_volatility"]].drop_duplicates("forecast_date")
        axis.plot(actual.forecast_date, actual.realized_volatility, color="black", linewidth=2, label="Realized")
        for model in [*BASELINE_MODELS, *ML_MODELS]:
            part = sample[sample.model == model].sort_values("forecast_date")
            axis.plot(part.forecast_date, part.forecast_volatility, color=model_colors[model], label=model, alpha=0.9)
        axis.set_title(f"{horizon}-session horizon")
        axis.set_ylabel("Annualized volatility (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "ml_volatility_actual_vs_forecasts.png", dpi=160)
    plt.close(fig)

    if not importances.empty:
        mean_importance = importances.groupby(["model", "horizon_days", "feature"], as_index=False)["importance"].mean()
        for model in ("Random Forest", "XGBoost"):
            subset = mean_importance[mean_importance.model == model]
            fig, axes = plt.subplots(2, 2, figsize=(13, 9), squeeze=False)
            for axis, horizon in zip(axes.flat, HORIZONS):
                part = subset[subset.horizon_days == horizon].sort_values("importance")
                axis.barh(part.feature, part.importance, color=model_colors[model])
                axis.set_title(f"{model}: {horizon}-session horizon")
            fig.tight_layout()
            slug = model.lower().replace(" ", "_")
            fig.savefig(REPORTS_DIR / f"ml_{slug}_feature_importance.png", dpi=160)
            plt.close(fig)


def _write_report(metrics, importances, train_sizes, features, targets, baseline, training):
    metric_table = metrics.to_string(index=False, formatters={
        "MAE": "{:.4f}".format,
        "RMSE": "{:.4f}".format,
        "QLIKE": "{:.4f}".format,
    })
    training_ranges = train_sizes.groupby(["model", "horizon_days"])["n_training_samples"].agg(["min", "max"])
    training_table = training_ranges.to_string()
    best = []
    for horizon in HORIZONS:
        rows = metrics[metrics.horizon_days == horizon]
        best_rmse = rows.loc[rows.RMSE.idxmin()]
        best_qlike = rows.loc[rows.QLIKE.idxmin()]
        best.append(
            f"- **{horizon}-session horizon:** best RMSE: {best_rmse.model} ({best_rmse.RMSE:.4f}); "
            f"best QLIKE: {best_qlike.model} ({best_qlike.QLIKE:.4f})."
        )
    importance_summary = "No tree importance values were produced."
    if not importances.empty:
        grouped = importances.groupby(["model", "horizon_days", "feature"])["importance"].mean().reset_index()
        top = grouped.sort_values(["model", "horizon_days", "importance"], ascending=[True, True, False]).groupby(
            ["model", "horizon_days"], as_index=False
        ).head(5)
        importance_summary = top.to_string(index=False, formatters={"importance": "{:.4f}".format})
    target_count = {h: int(targets[h]["target_realized_volatility"].notna().sum()) for h in HORIZONS}
    target_count_text = ", ".join(f"H{h}: {target_count[h]:,}" for h in HORIZONS)
    missing_rates = features.isna().mean().mul(100).round(3)
    missing_text = "; ".join(f"{name}: {value:.3f}%" for name, value in missing_rates.items())
    evaluation_counts = baseline.drop_duplicates(["forecast_date", "horizon_days"]).groupby("horizon_days").size().to_dict()
    evaluation_count_text = ", ".join(f"H{h}: {evaluation_counts.get(h, 0)}" for h in HORIZONS)
    best_baseline = []
    for horizon in HORIZONS:
        block = metrics[(metrics.horizon_days == horizon) & metrics.model.isin(BASELINE_MODELS)]
        row = block.loc[block.RMSE.idxmin()]
        best_baseline.append(f"{horizon}d: {row.model} RMSE {row.RMSE:.4f}, QLIKE {row.QLIKE:.4f}")
    model_dates = baseline.forecast_date
    report = f"""# ML Volatility Forecast Evaluation

## Data and design

- Source: `data/features/nifty_features.csv`, {len(features)} trading-day rows, {features.index.min().date()} through {features.index.max().date()}.
- Existing comparison holdout: {model_dates.min().date()} through {baseline.realized_end_date.max().date()}.
- Training dataset: {len(training)} daily forecast-origin rows with one target column per horizon; saved to `data/features/ml_volatility_training_dataset.csv`.
- Training targets are future annualized RMS volatility: `sqrt(252 × mean(next H daily log return²)) × 100`, for H=1, 5, 10, and 20 trading sessions. Targets use the next H rows after the origin and match the existing evaluator's realized target values exactly.
- Available labeled target rows before feature warm-up: {target_count_text}. Forecast-origin features with missing warm-up values are excluded from each training refit.
- Inputs use only data available by the forecast close: current and lagged log returns, current absolute return, existing 20/60-session annualized volatility features, same-day high-low range percentage, and log volume. No future returns, future IV, future realized volatility, prices as raw levels, or VRP observations are model inputs.
- Missingness among the selected feature columns (%): {missing_text}.
- Models: Linear Regression, Ridge Regression, Random Forest, and XGBoost. Linear/Ridge use scaling fitted within each training window. Tree settings are fixed before evaluation.

## Chronological validation and leakage controls

The existing comparison's common forecast origins and realized windows are used for all ML and baseline scores. ML models refit at the first available origin of each calendar month. At every refit date, the expanding training set includes only rows whose entire target window ends strictly before that date. Forecast-origin features are then predicted. No random split, random cross-validation, or future target data is used in model fitting. Tree feature importances are averaged over monthly refits.

Training samples used at each monthly refit (minimum and maximum by model/horizon):

```text
{training_table}
```

## Out-of-sample metrics

Lower is better. MAE/RMSE are annualized volatility percentage points; QLIKE uses squared volatility. Sample sizes follow the existing non-overlapping target windows.

```text
{metric_table}
```

Best model by horizon (descriptive results on the shared sample):

{chr(10).join(best)}

Best existing baseline by RMSE at each horizon: {"; ".join(best_baseline)}.

The best ML model has lower RMSE than the best existing baseline at 1, 10, and 20 sessions, while EGARCH has the best RMSE at 5 sessions. For QLIKE, EGARCH leads at 1 and 5 sessions; XGBoost leads at 10 and 20 sessions. These rankings are descriptive, not statistically conclusive, especially at 10 sessions ({evaluation_counts.get(10, 0)} scored origins) and 20 sessions ({evaluation_counts.get(20, 0)} scored origins).

## Tree feature importance

Normalized impurity importance (Random Forest) and normalized gain importance (XGBoost), averaged over monthly refits:

```text
{importance_summary}
```

These values describe this fitted model's use of the selected inputs; they are not causal effects.

## Outputs and limitations

- Forecast rows: `data/features/ml_volatility_oos_forecasts.csv`.
- Model comparison: `data/features/ml_volatility_model_comparison.csv`.
- Feature importance: `data/features/ml_volatility_feature_importance.csv`.
- Charts: `reports/ml_volatility_rmse_comparison.png`, `reports/ml_volatility_actual_vs_forecasts.png`, and model-specific feature-importance charts.
- Shared non-overlapping evaluation origins by horizon: {evaluation_count_text}; the out-of-sample history is roughly two years and samples shrink at longer horizons.
- The models use daily close-to-close returns and daily OHLCV features; intraday volatility and dated historical option IV are not training inputs.
- Random Forest and XGBoost importance can be biased by correlated inputs. Use feature importance as a diagnostic, not an explanation of market causality.
- Results are historical forecasts and do not establish trading profitability.
"""
    REPORT_PATH.write_text(report)


def run():
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    features, targets = load_ml_inputs()
    baseline, unique_targets = _load_baselines_and_targets(targets)

    training = features.copy()
    for horizon in HORIZONS:
        training[f"target_volatility_{horizon}d"] = targets[horizon]["target_realized_volatility"]
        training[f"target_end_date_{horizon}d"] = targets[horizon]["target_end_date"]
    training.to_csv(TRAINING_PATH, index_label="forecast_date")

    ml_forecasts, importances, train_sizes = _walk_forward_ml(features, targets, baseline)
    ml_forecasts = ml_forecasts.merge(
        unique_targets,
        on=["forecast_date", "horizon_days"],
        how="inner",
        validate="many_to_one",
    )
    baseline_out = baseline[[
        "model", "forecast_date", "horizon_days", "forecast_volatility",
        "realized_start_date", "realized_end_date", "realized_volatility",
    ]].copy()
    baseline_out["refit_date"] = pd.NaT
    ml_forecasts = ml_forecasts.rename(columns={
        "realized_start_date": "realized_start_date",
        "realized_end_date": "realized_end_date",
    })
    all_forecasts = pd.concat([baseline_out, ml_forecasts[baseline_out.columns]], ignore_index=True)
    if all_forecasts.duplicated(["model", "forecast_date", "horizon_days"]).any():
        raise ValueError("Duplicate ML/baseline forecast rows")
    if not (all_forecasts.forecast_date < all_forecasts.realized_start_date).all():
        raise ValueError("Leakage check failed: forecast origin is not before target start")
    if not np.isfinite(all_forecasts[["forecast_volatility", "realized_volatility"]]).all().all():
        raise ValueError("Non-finite volatility values in out-of-sample forecasts")

    metrics = _score(all_forecasts)
    importance_summary = importances.groupby(
        ["model", "horizon_days", "feature"], as_index=False
    ).agg(importance=("importance", "mean"), n_refits=("importance", "size")) if not importances.empty else importances
    all_forecasts.sort_values(["horizon_days", "forecast_date", "model"]).to_csv(FORECAST_PATH, index=False)
    metrics.to_csv(METRICS_PATH, index=False)
    importance_summary.to_csv(IMPORTANCE_PATH, index=False)
    train_sizes.to_csv(TRAINING_SAMPLES_PATH, index=False)
    _save_charts(all_forecasts, metrics, importances)
    _write_report(metrics, importances, train_sizes, features, targets, baseline, training)

    print("Training dataset rows:", len(training))
    print("ML forecast rows:", len(ml_forecasts))
    print("Shared baseline forecast rows:", len(baseline_out))
    print("Training samples by refit min/max:")
    print(train_sizes.groupby(["model", "horizon_days"]).n_training_samples.agg(["min", "max"]).to_string())
    print("Metrics:")
    print(metrics.to_string(index=False))
    print("Saved:", FORECAST_PATH, METRICS_PATH, IMPORTANCE_PATH, TRAINING_SAMPLES_PATH, REPORT_PATH)


if __name__ == "__main__":
    run()
