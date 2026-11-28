"""Analyze NIFTY volatility regimes and regime anticipation by existing forecasts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.evaluation.forecast_metrics import calculate_volatility_metrics
from src.features.build_volatility_regimes import (
    FEATURES_PATH,
    HORIZON_THRESHOLDS_PATH,
    REGIMES,
    REGIMES_PATH,
    REGIME_STATS_PATH,
    TRANSITIONS_PATH,
    build_and_save,
    build_horizon_thresholds,
    classify_regime,
    summarize_regimes,
)


FEATURES_DIR = Path("data/features")
REPORTS_DIR = Path("reports")
FORECAST_PATH = FEATURES_DIR / "ml_volatility_oos_forecasts.csv"
PREDICTION_PATH = FEATURES_DIR / "volatility_regime_predictions.csv"
CLASSIFICATION_PATH = FEATURES_DIR / "volatility_regime_model_comparison.csv"
CONFUSION_PATH = FEATURES_DIR / "volatility_regime_confusion_matrices.csv"
PER_REGIME_PATH = FEATURES_DIR / "volatility_regime_forecast_performance.csv"
REPORT_PATH = REPORTS_DIR / "volatility_regime_analysis.md"
MODELS = ("GARCH(1,1)", "EGARCH(1,1)", "XGBoost")
HORIZONS = (1, 5, 10, 20)
MIN_EVALUATION_SAMPLES = 30
MIN_CLASS_SUPPORT = 5
REGIME_CODE = {regime: i for i, regime in enumerate(REGIMES)}
COLORS = {
    "LOW_VOLATILITY": "#5dade2",
    "NORMAL_VOLATILITY": "#58d68d",
    "HIGH_VOLATILITY": "#f5b041",
    "EXTREME_VOLATILITY": "#ec7063",
}


def align_forecasts_to_regimes(forecasts, horizon_thresholds):
    """Label forecasts and future realized targets using origin-frozen cutoffs."""
    required_forecasts = {
        "model", "forecast_date", "horizon_days", "forecast_volatility",
        "realized_start_date", "realized_end_date", "realized_volatility",
    }
    required_thresholds = {"Date", "horizon_days", "threshold_q25", "threshold_q50", "threshold_q90"}
    if missing := required_forecasts - set(forecasts.columns):
        raise ValueError(f"Forecast data missing columns: {sorted(missing)}")
    if missing := required_thresholds - set(horizon_thresholds.columns):
        raise ValueError(f"Horizon thresholds missing columns: {sorted(missing)}")
    left = forecasts[forecasts.model.isin(MODELS)].copy()
    left["forecast_date"] = pd.to_datetime(left["forecast_date"], errors="coerce").dt.normalize()
    left["realized_start_date"] = pd.to_datetime(left["realized_start_date"], errors="coerce").dt.normalize()
    left["realized_end_date"] = pd.to_datetime(left["realized_end_date"], errors="coerce").dt.normalize()
    right = horizon_thresholds.copy()
    right["Date"] = pd.to_datetime(right["Date"], errors="coerce").dt.normalize()
    if right.duplicated(["Date", "horizon_days"]).any():
        raise ValueError("Duplicate horizon-specific thresholds for a date")
    left["horizon_days"] = pd.to_numeric(left.horizon_days, errors="coerce")
    right["horizon_days"] = pd.to_numeric(right.horizon_days, errors="coerce")
    if left.duplicated(["model", "forecast_date", "horizon_days"]).any():
        raise ValueError("Duplicate forecast model/date/horizon observations")
    if not (left.forecast_date < left.realized_start_date).all():
        raise ValueError("Forecast origin must precede the future realized window")
    aligned = left.merge(
        right[["Date", "horizon_days", "threshold_q25", "threshold_q50", "threshold_q90"]],
        left_on=["forecast_date", "horizon_days"],
        right_on=["Date", "horizon_days"],
        how="left",
        validate="many_to_one",
    ).drop(columns="Date")
    aligned = aligned.dropna(subset=["threshold_q25", "threshold_q50", "threshold_q90"]).copy()
    if aligned.empty:
        return aligned.assign(predicted_regime=pd.Series(dtype=str), actual_regime=pd.Series(dtype=str))
    if not (
        (aligned.threshold_q25 <= aligned.threshold_q50)
        & (aligned.threshold_q50 <= aligned.threshold_q90)
    ).all():
        raise ValueError("Origin thresholds are not monotonically ordered")
    aligned["predicted_regime"] = [
        classify_regime(value, q25, q50, q90)
        for value, q25, q50, q90 in zip(
            aligned.forecast_volatility,
            aligned.threshold_q25,
            aligned.threshold_q50,
            aligned.threshold_q90,
        )
    ]
    aligned["actual_regime"] = [
        classify_regime(value, q25, q50, q90)
        for value, q25, q50, q90 in zip(
            aligned.realized_volatility,
            aligned.threshold_q25,
            aligned.threshold_q50,
            aligned.threshold_q90,
        )
    ]
    aligned["thresholds_asof_date"] = aligned.forecast_date
    if aligned.duplicated(["model", "forecast_date", "horizon_days"]).any():
        raise ValueError("Aligned regime predictions contain duplicate model/date/horizon rows")
    return aligned


def evaluate_classification(predictions):
    """Return overall/per-class metrics and long-form confusion counts."""
    metric_rows = []
    matrix_rows = []
    for (model, horizon), group in predictions.groupby(["model", "horizon_days"], sort=True):
        actual = group.actual_regime
        predicted = group.predicted_regime
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=list(REGIMES), zero_division=0,
        )
        matrix = confusion_matrix(actual, predicted, labels=list(REGIMES))
        support_counts = dict(zip(REGIMES, support.astype(int)))
        sufficient = (
            len(group) >= MIN_EVALUATION_SAMPLES
            and all(support_counts[regime] >= MIN_CLASS_SUPPORT for regime in REGIMES)
        )
        row = {
            "model": model,
            "horizon_days": int(horizon),
            "n_observations": int(len(group)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "macro_precision": float(np.mean(precision)),
            "macro_recall": float(np.mean(recall)),
            "macro_f1": float(np.mean(f1)),
            "weighted_precision": float(precision_recall_fscore_support(
                actual, predicted, average="weighted", zero_division=0,
            )[0]),
            "weighted_recall": float(precision_recall_fscore_support(
                actual, predicted, average="weighted", zero_division=0,
            )[1]),
            "weighted_f1": float(precision_recall_fscore_support(
                actual, predicted, average="weighted", zero_division=0,
            )[2]),
            "sufficient_sample": bool(sufficient),
            "sample_note": "sufficient by preset rule" if sufficient else "small total or regime-class support",
        }
        for regime, p, r, score, n in zip(REGIMES, precision, recall, f1, support):
            row[f"{regime.lower()}_support"] = int(n)
            row[f"{regime.lower()}_precision"] = float(p)
            row[f"{regime.lower()}_recall"] = float(r)
            row[f"{regime.lower()}_f1"] = float(score)
        metric_rows.append(row)
        for i, actual_regime in enumerate(REGIMES):
            for j, predicted_regime in enumerate(REGIMES):
                matrix_rows.append({
                    "model": model,
                    "horizon_days": int(horizon),
                    "actual_regime": actual_regime,
                    "predicted_regime": predicted_regime,
                    "count": int(matrix[i, j]),
                })
    return pd.DataFrame(metric_rows), pd.DataFrame(matrix_rows)


def evaluate_forecast_errors_by_regime(predictions):
    rows = []
    for (model, horizon, regime), group in predictions.groupby(
        ["model", "horizon_days", "actual_regime"], sort=True
    ):
        metric = calculate_volatility_metrics(group.realized_volatility, group.forecast_volatility)
        rows.append({
            "model": model,
            "horizon_days": int(horizon),
            "actual_regime": regime,
            **metric,
        })
    return pd.DataFrame(rows)


def _save_charts(history, transitions, episodes, predictions, classification, performance):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    labeled = history.dropna(subset=["regime"]).copy()
    # Consolidate consecutive dates into spans before shading the price chart.
    spans = []
    if not labeled.empty:
        labels = labeled.regime
        group_ids = labels.ne(labels.shift()).cumsum()
        for _, chunk in labeled.groupby(group_ids, sort=False):
            spans.append((chunk.Date.iloc[0], chunk.Date.iloc[-1], chunk.regime.iloc[0]))
    fig, axis = plt.subplots(figsize=(15, 6))
    for start, end, regime in spans:
        axis.axvspan(start, end + pd.Timedelta(days=1), color=COLORS[regime], alpha=0.18, linewidth=0)
    axis.plot(history.Date, history.Close, color="#1f2d3d", linewidth=1.1)
    axis.set_title("NIFTY close with past-only volatility regime shading")
    axis.set_ylabel("NIFTY close")
    axis.grid(alpha=0.2)
    axis.xaxis.set_major_locator(mdates.YearLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for regime, color in COLORS.items():
        axis.plot([], [], color=color, linewidth=8, alpha=0.55, label=regime)
    axis.legend(ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "volatility_regime_timeline.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(15, 6))
    axis.plot(history.Date, history.realized_volatility, color="#263238", linewidth=1.0, label="20-session realized volatility")
    for column, label, color in [
        ("threshold_q25", "Past-only 25th percentile", "#2471a3"),
        ("threshold_q50", "Past-only 50th percentile", "#239b56"),
        ("threshold_q90", "Past-only 90th percentile", "#c0392b"),
    ]:
        axis.plot(history.Date, history[column], color=color, linewidth=1, linestyle="--", label=label)
    axis.set_title("Realized volatility and trailing threshold levels")
    axis.set_ylabel("Annualized volatility (%)")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "volatility_regime_thresholds.png", dpi=160)
    plt.close(fig)

    matrix = transitions.pivot(index="from_regime", columns="to_regime", values="transition_probability").reindex(
        index=REGIMES, columns=REGIMES,
    )
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(REGIMES)), [s.replace("_", "\n") for s in REGIMES])
    axis.set_yticks(range(len(REGIMES)), [s.replace("_", "\n") for s in REGIMES])
    axis.set_xlabel("Next regime")
    axis.set_ylabel("Current regime")
    axis.set_title("Regime transition probability")
    for i in range(len(REGIMES)):
        for j in range(len(REGIMES)):
            value = matrix.iloc[i, j]
            axis.text(j, i, "—" if pd.isna(value) else f"{value:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=axis, label="Probability")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "volatility_regime_transition_matrix.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 6))
    for regime in REGIMES:
        durations = episodes.loc[episodes.regime == regime, "duration_days"]
        if len(durations):
            axis.hist(durations, bins=25, alpha=0.48, label=regime, color=COLORS[regime])
    axis.set_title("Historical regime episode durations")
    axis.set_xlabel("Trading sessions in episode")
    axis.set_ylabel("Episode count")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "volatility_regime_duration_distribution.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), squeeze=False)
    for axis, horizon in zip(axes.flat, HORIZONS):
        sample = predictions[
            (predictions.horizon_days == horizon)
            & predictions.model.isin(MODELS)
        ]
        actual = sample[["forecast_date", "actual_regime"]].drop_duplicates("forecast_date").sort_values("forecast_date")
        axis.step(actual.forecast_date, actual.actual_regime.map(REGIME_CODE), where="mid", color="black", linewidth=2, label="Actual")
        for model in MODELS:
            part = sample[sample.model == model].sort_values("forecast_date")
            axis.scatter(part.forecast_date, part.predicted_regime.map(REGIME_CODE), s=13, alpha=0.7, label=model)
        axis.set_title(f"{horizon}-session future regime")
        axis.set_yticks(range(len(REGIMES)), [x.replace("_", " ") for x in REGIMES])
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "volatility_regime_actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), squeeze=False)
    model_colors = {"GARCH(1,1)": "#2471a3", "EGARCH(1,1)": "#c0392b", "XGBoost": "#8e44ad"}
    for axis, horizon in zip(axes.flat, HORIZONS):
        sample = performance[performance.horizon_days == horizon]
        pivot = sample.pivot(index="actual_regime", columns="model", values="RMSE").reindex(
            index=REGIMES, columns=MODELS,
        )
        pivot.plot(kind="bar", ax=axis, color=[model_colors[m] for m in MODELS])
        axis.set_title(f"{horizon}-session forecast error by actual regime")
        axis.set_ylabel("RMSE (volatility percentage points)")
        axis.set_xlabel("")
        axis.set_xticklabels([x.get_text().replace("_", "\n") for x in axis.get_xticklabels()], rotation=0, fontsize=7)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "volatility_regime_forecast_performance.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 6))
    pivot = classification.pivot(index="horizon_days", columns="model", values="macro_f1").reindex(
        index=HORIZONS, columns=MODELS,
    )
    pivot.plot(kind="bar", ax=axis, color=[model_colors[m] for m in MODELS])
    axis.set_title("Macro F1 for future-regime forecasts")
    axis.set_xlabel("Forecast horizon (sessions)")
    axis.set_ylabel("Macro F1")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(title="Model")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "volatility_regime_model_comparison.png", dpi=160)
    plt.close(fig)


def _write_report(history, stats, transitions, episodes, predictions, classification, performance):
    regime_table = stats[[
        "regime", "trading_days", "pct_observations", "average_daily_return_pct",
        "daily_return_std_pct", "average_realized_volatility_pct", "average_volume",
        "transition_out_count", "transition_out_rate_per_day", "self_transition_probability",
        "episode_count", "average_duration_days", "max_duration_days",
        "average_episode_max_drawdown_pct", "worst_episode_max_drawdown_pct",
    ]].to_string(index=False, formatters={
        col: "{:.3f}".format for col in [
            "pct_observations", "average_daily_return_pct", "daily_return_std_pct",
            "average_realized_volatility_pct", "average_volume", "transition_out_rate_per_day",
            "self_transition_probability", "average_duration_days",
            "average_episode_max_drawdown_pct", "worst_episode_max_drawdown_pct",
        ]
    })
    transition = transitions.pivot(index="from_regime", columns="to_regime", values="transition_probability").reindex(
        index=REGIMES, columns=REGIMES,
    )
    transition_table = transition.to_string(float_format=lambda value: f"{value:.3f}")
    metric_columns = [
        "model", "horizon_days", "n_observations", "accuracy", "macro_precision", "macro_recall",
        "macro_f1", "sufficient_sample", "sample_note",
    ]
    metric_table = classification[metric_columns].to_string(index=False, formatters={
        col: "{:.3f}".format for col in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    })
    best_rows = []
    for horizon in HORIZONS:
        hdata = classification[classification.horizon_days == horizon]
        for regime in REGIMES:
            if not hdata["sufficient_sample"].all():
                best_rows.append(
                    f"- H{horizon}, {regime}: no ranking; the horizon fails the preset sample-support rule."
                )
                continue
            support_col = f"{regime.lower()}_support"
            f1_col = f"{regime.lower()}_f1"
            candidates = hdata[hdata[support_col] >= MIN_CLASS_SUPPORT]
            if candidates.empty:
                best_rows.append(f"- H{horizon}, {regime}: insufficient actual examples (fewer than {MIN_CLASS_SUPPORT}).")
                continue
            winner = candidates.loc[candidates[f1_col].idxmax()]
            if winner[f1_col] <= 0:
                best_rows.append(
                    f"- H{horizon}, {regime}: no model correctly identified this class (best F1=0.000)."
                )
                continue
            best_rows.append(
                f"- H{horizon}, {regime}: {winner.model}, F1={winner[f1_col]:.3f}, "
                f"recall={winner[f'{regime.lower()}_recall']:.3f}, n={int(winner[support_col])} actual cases."
            )
    performance_table = performance.to_string(index=False, formatters={
        col: "{:.3f}".format for col in ["MAE", "RMSE", "QLIKE"]
    })
    labeled = history.dropna(subset=["regime"])
    body = f"""# NIFTY Volatility Regime Analysis

## Method

The daily regime series uses the existing `volatility_20d` feature: the annualized standard deviation of the trailing 20 daily log returns, in percentage points. On each date, it is compared with the **25th, 50th, and 90th percentiles of the prior at most 1,260 trading-session values**, shifted so the current observation cannot enter its own thresholds. At least {252} valid prior values are required. Values below q25 are LOW, q25–q50 NORMAL, q50–q90 HIGH, and at/above q90 EXTREME. Initial dates without sufficient history remain unclassified.

For forecast anticipation, each horizon uses separate thresholds derived from the preceding historical H-session RMS volatility distribution. The thresholds are frozen as of the forecast origin and applied to both forecast volatility and the future realized H-session volatility. Thus, the actual future regime label is not defined using future thresholds. Forecast origins are matched by exact date and horizon; the origin must precede the first realized target date.

## Historical regime behavior

Classified daily sample: **{len(labeled)} sessions**, {labeled.Date.min().date()} through {labeled.Date.max().date()}. A duration is a consecutive run of same-regime trading sessions. Drawdown is the worst peak-to-trough percentage change in NIFTY close within each episode. Transition probability is the next-session regime frequency conditional on the current regime.

{regime_table}

Transition probability matrix (rows are current regime; columns are next regime):

```text
{transition_table}
```

Total observed switches: **{int(stats.total_regime_transitions.iloc[0])}**; average regime episode duration: **{episodes.duration_days.mean():.2f} sessions**. The diagonal of the transition matrix and average duration quantify persistence; off-diagonal probabilities show how quickly regimes change.

## Forecast anticipation

Models evaluated: GARCH, EGARCH, and Phase 5 XGBoost. All use the same Phase 5 non-overlapping evaluation origins. Classification uses four-class macro precision, recall, and F1; confusion counts are saved separately. “Sufficient” is a descriptive flag requiring at least {MIN_EVALUATION_SAMPLES} total cases and at least {MIN_CLASS_SUPPORT} cases from each actual class. Rows are still reported when this threshold is not met, but they should not be used for model ranking.

{metric_table}

Best model by horizon and actual future regime (highest class-specific F1 among models with at least {MIN_CLASS_SUPPORT} actual cases):

{chr(10).join(best_rows)}

Forecast error metrics by the actual future regime:

```text
{performance_table}
```

## Outputs

- Regimes and thresholds: `data/features/volatility_regimes.csv`.
- Regime statistics: `data/features/volatility_regime_statistics.csv`.
- Transition counts/probabilities: `data/features/volatility_regime_transitions.csv`.
- Horizon-specific as-of thresholds: `data/features/volatility_regime_thresholds_by_horizon.csv`.
- Aligned forecast predictions: `data/features/volatility_regime_predictions.csv`.
- Classification metrics: `data/features/volatility_regime_model_comparison.csv`.
- Confusion matrix counts: `data/features/volatility_regime_confusion_matrices.csv`.
- Forecast errors by actual regime: `data/features/volatility_regime_forecast_performance.csv`.
- Charts: `reports/volatility_regime_timeline.png`, `reports/volatility_regime_thresholds.png`, `reports/volatility_regime_transition_matrix.png`, `reports/volatility_regime_duration_distribution.png`, `reports/volatility_regime_actual_vs_predicted.png`, `reports/volatility_regime_model_comparison.png`, and `reports/volatility_regime_forecast_performance.png`.

## Limitations and validation

- Historical regimes are descriptive buckets based on a trailing volatility distribution, not structural market states. The 5-year window and percentile boundaries are research choices.
- Future-regime classification is horizon-specific and based on only {predictions.groupby('horizon_days').forecast_date.nunique().to_dict()} non-overlapping origins. Longer horizons, especially 20 sessions, have small samples and may lack sufficient observations in one or more regimes.
- Extreme regimes are rare; per-regime precision/recall/F1 may be unstable or zero when a class is absent. Use the support and sufficient-sample fields alongside scores.
- Regime thresholds use only historical realized volatility at or before the forecast origin. No future returns, future IV, or target-window volatility enters the forecast features or origin thresholds.
- GARCH, EGARCH, and XGBoost forecasts and realized targets are reused from Phase 5; the VRP observations are not used.
"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(body)


def run():
    if not FORECAST_PATH.exists():
        raise FileNotFoundError(f"Run Phase 5 ML evaluation first: {FORECAST_PATH}")
    history, stats, transitions, episodes = build_and_save()
    feature_frame = pd.read_csv(FEATURES_PATH)
    thresholds = build_horizon_thresholds(feature_frame)
    thresholds.to_csv(HORIZON_THRESHOLDS_PATH, index=False)
    forecasts = pd.read_csv(FORECAST_PATH, parse_dates=[
        "forecast_date", "realized_start_date", "realized_end_date", "refit_date",
    ])
    predictions = align_forecasts_to_regimes(forecasts, thresholds)
    if predictions.empty:
        raise ValueError("No forecast rows could be aligned to past-only regime thresholds")
    classification, confusion = evaluate_classification(predictions)
    performance = evaluate_forecast_errors_by_regime(predictions)

    PREDICTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTION_PATH, index=False)
    classification.to_csv(CLASSIFICATION_PATH, index=False)
    confusion.to_csv(CONFUSION_PATH, index=False)
    performance.to_csv(PER_REGIME_PATH, index=False)
    _save_charts(history, transitions, episodes, predictions, classification, performance)
    _write_report(history, stats, transitions, episodes, predictions, classification, performance)
    print("Forecast regime predictions:", len(predictions))
    print("Classification metrics:")
    print(classification[ ["model", "horizon_days", "n_observations", "accuracy", "macro_f1", "sufficient_sample"]].to_string(index=False))
    print("Saved report:", REPORT_PATH)


if __name__ == "__main__":
    run()
