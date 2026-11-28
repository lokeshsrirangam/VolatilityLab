"""Run and report the NIFTY walk-forward volatility forecast comparison."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.forecast_metrics import calculate_volatility_metrics
from src.evaluation.walk_forward_validation import build_walk_forward_forecasts


FEATURES = Path("data/features")
REPORTS = Path("reports")
OUTPUT_CSV = FEATURES / "volatility_forecast_comparison.csv"
OUTPUT_REPORT = REPORTS / "volatility_forecast_evaluation.md"
HORIZONS = (1, 5, 10, 20)


def evaluate(predictions):
    metric_rows = []
    for (model, horizon), group in predictions.groupby(["model", "horizon_days"], sort=True):
        metrics = calculate_volatility_metrics(
            group["realized_volatility"],
            group["forecast_volatility"],
        )
        metric_rows.append({"model": model, "horizon_days": int(horizon), **metrics})
    metrics = pd.DataFrame(metric_rows)
    scored = predictions.merge(
        metrics,
        on=["model", "horizon_days"],
        how="left",
        validate="many_to_one",
    )
    return scored, metrics


def _save_charts(scored, metrics):
    REPORTS.mkdir(parents=True, exist_ok=True)
    model_order = [
        "Rolling Historical Volatility (20d)",
        "GARCH(1,1)",
        "EGARCH(1,1)",
    ]
    colors = {
        "Rolling Historical Volatility (20d)": "#7f8c8d",
        "GARCH(1,1)": "#2471a3",
        "EGARCH(1,1)": "#c0392b",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=False)
    for axis, horizon in zip(axes.flat, HORIZONS):
        subset = scored[scored["horizon_days"] == horizon]
        actual = subset[["forecast_date", "realized_volatility"]].drop_duplicates()
        axis.plot(
            actual["forecast_date"], actual["realized_volatility"],
            color="black", linewidth=2, label="Realized",
        )
        for model in model_order:
            model_rows = subset[subset["model"] == model]
            axis.plot(
                model_rows["forecast_date"], model_rows["forecast_volatility"],
                color=colors[model], linewidth=1.2, alpha=0.9, label=model,
            )
        axis.set_title(f"{horizon}-trading-day horizon")
        axis.set_ylabel("Annualized volatility (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("NIFTY realized versus forecast volatility", fontsize=15)
    fig.tight_layout()
    fig.savefig(REPORTS / "volatility_actual_vs_forecast.png", dpi=160)
    plt.close(fig)

    pivot = metrics.pivot(index="horizon_days", columns="model", values="RMSE")
    pivot = pivot.reindex(index=HORIZONS, columns=model_order)
    ax = pivot.plot(kind="bar", figsize=(11, 6), color=[colors[m] for m in model_order])
    ax.set_title("Volatility forecast RMSE by horizon")
    ax.set_xlabel("Forecast horizon (trading days)")
    ax.set_ylabel("RMSE (annualized volatility percentage points)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Model", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORTS / "volatility_rmse_comparison.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for model in model_order:
        subset = metrics[metrics["model"] == model].sort_values("horizon_days")
        axes[0].plot(subset["horizon_days"], subset["RMSE"], marker="o", label=model, color=colors[model])
        axes[1].plot(subset["horizon_days"], subset["QLIKE"], marker="o", label=model, color=colors[model])
    axes[0].set_title("RMSE by horizon")
    axes[0].set_ylabel("RMSE (volatility percentage points)")
    axes[1].set_title("QLIKE by horizon")
    axes[1].set_ylabel("QLIKE (variance scale)")
    for axis in axes:
        axis.set_xlabel("Forecast horizon (trading days)")
        axis.set_xticks(HORIZONS)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("Model performance across forecast horizons", fontsize=14)
    fig.tight_layout()
    fig.savefig(REPORTS / "volatility_performance_by_horizon.png", dpi=160)
    plt.close(fig)


def _write_report(scored, metrics):
    first_date = scored["forecast_date"].min().date()
    last_date = scored["realized_end_date"].max().date()
    metric_table = metrics.sort_values(["horizon_days", "RMSE", "model"]).to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "QLIKE": "{:.4f}".format,
        },
    )
    winners = []
    for horizon in HORIZONS:
        block = metrics[metrics["horizon_days"] == horizon]
        if block.empty:
            winners.append(f"- **{horizon} days:** insufficient aligned observations.")
            continue
        best_rmse = block.loc[block["RMSE"].idxmin()]
        best_qlike = block.loc[block["QLIKE"].idxmin()]
        winners.append(
            f"- **{horizon} days:** lowest RMSE — {best_rmse['model']} "
            f"({best_rmse['RMSE']:.4f}); lowest QLIKE — {best_qlike['model']} "
            f"({best_qlike['QLIKE']:.4f})."
        )

    text = f"""# NIFTY Volatility Forecast Evaluation

## Summary

Chronological walk-forward forecasts were evaluated from **{first_date}** through target returns ending **{last_date}**. The initial 80% of the return history estimates model parameters; parameters remain fixed over the evaluation period while each model's state updates only after the corresponding return is observed.

Forecasts are annualized volatility in percentage points. GARCH multi-step forecasts recursively apply the expected GARCH variance. EGARCH multi-step forecasts use 2,000 Student-t simulation paths per forecast origin with a fixed seed. The historical benchmark is the existing 20-session rolling sample standard deviation. Realized future volatility is the annualized root mean square of the next H daily log returns, in percentage-point units.

To prevent overlapping target returns from being reused in a horizon's score, each H-day metric uses forecast origins spaced H trading sessions apart. Forecast origins are dates at which all returns through that close are available; realized windows start on the next trading session.

## Metrics

Lower is better for all metrics. MAE and RMSE are measured in annualized volatility percentage points. QLIKE is computed on squared volatility (variance).

```text
{metric_table}
```

## Best model by horizon

""" + "\n".join(winners) + """

## Charts

- [Actual versus forecast volatility](volatility_actual_vs_forecast.png)
- [RMSE comparison](volatility_rmse_comparison.png)
- [Performance by horizon](volatility_performance_by_horizon.png)

## Validation and limitations

- Forecast dates precede every realized target window; duplicate model/date/horizon rows are rejected.
- Existing GARCH and EGARCH one-session CSV forecasts are checked against the fitted implementations and reused for the one-session comparison.
- The current evaluation split is chronological and does not refit parameters during the holdout. This measures fixed-parameter walk-forward performance, not periodic parameter re-estimation.
- Multi-session EGARCH estimates are simulation-based and have Monte Carlo error despite the fixed seed.
- Horizon scores use non-overlapping realized windows; sample sizes therefore decrease for longer horizons.
- Returns are daily NIFTY close-to-close log returns from `data/features/nifty_features.csv`; no intraday volatility proxy is available in this evaluation.
"""
    OUTPUT_REPORT.write_text(text)


def main():
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    predictions = build_walk_forward_forecasts()
    scored, metrics = evaluate(predictions)
    output_columns = [
        "model", "forecast_date", "horizon_days", "forecast_volatility",
        "realized_start_date", "realized_end_date", "realized_volatility",
        "MAE", "RMSE", "QLIKE", "n_observations", "forecast_variance",
    ]
    scored[output_columns].to_csv(OUTPUT_CSV, index=False)
    _save_charts(scored, metrics)
    _write_report(scored, metrics)
    print("Saved:", OUTPUT_CSV)
    print("Saved:", OUTPUT_REPORT)
    print("\nMETRICS")
    print(metrics.sort_values(["horizon_days", "RMSE"]).to_string(index=False))
    print("\nEvaluation rows:", len(scored))
    print("Unique forecast origins:", scored["forecast_date"].nunique())


if __name__ == "__main__":
    main()
