"""Align ATM implied variance with existing model forecasts and label VRP."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FEATURES = Path("data/features")
REPORTS = Path("reports")
IV_PATH = FEATURES / "historical_iv.csv"
FORECAST_PATH = FEATURES / "volatility_forecast_comparison.csv"
VRP_PATH = FEATURES / "volatility_risk_premium.csv"
SIGNALS_PATH = FEATURES / "volatility_signals_aligned.csv"
REPORT_PATH = REPORTS / "volatility_risk_premium_report.md"
DEFAULT_VOL_SPREAD_THRESHOLD_PCT_POINTS = 2.0
MODEL_NAMES = {"GARCH(1,1)", "EGARCH(1,1)"}

VRP_COLUMNS = [
    "snapshot_date", "forecast_date", "expiry", "forecast_horizon_days", "model",
    "strike", "call_iv_pct", "put_iv_pct", "implied_volatility_pct",
    "time_to_expiry_years", "forecast_volatility_trading_annualized_pct",
    "forecast_volatility_pct", "implied_total_variance", "forecast_total_variance",
    "implied_variance_annualized", "forecast_variance_annualized", "variance_risk_premium",
    "volatility_spread_pct_points", "risk_free_rate_assumption",
    "dividend_yield_assumption",
]
SIGNAL_COLUMNS = VRP_COLUMNS + ["threshold_pct_points", "signal"]


def _paired_atm_iv(history):
    required = {
        "snapshot_date", "forecast_origin_date", "expiry", "forecast_horizon_days",
        "strike", "option_type", "implied_volatility", "implied_volatility_pct",
        "time_to_expiry_years",
        "risk_free_rate_assumption", "dividend_yield_assumption",
    }
    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"{IV_PATH} is missing columns: {sorted(missing)}")
    if history.empty:
        return pd.DataFrame(columns=[
            "snapshot_date", "forecast_origin_date", "expiry", "forecast_horizon_days",
            "strike", "time_to_expiry_years", "call_iv_pct", "put_iv_pct", "implied_volatility_pct",
            "implied_volatility", "risk_free_rate_assumption", "dividend_yield_assumption",
        ])

    history = history.copy()
    for column in ["snapshot_date", "forecast_origin_date", "expiry"]:
        history[column] = pd.to_datetime(history[column], errors="coerce").dt.normalize()
    history["forecast_horizon_days"] = pd.to_numeric(history["forecast_horizon_days"], errors="coerce")
    history["implied_volatility"] = pd.to_numeric(history["implied_volatility"], errors="coerce")
    history["implied_volatility_pct"] = pd.to_numeric(history["implied_volatility_pct"], errors="coerce")
    if history.duplicated(["snapshot_date", "expiry", "strike", "option_type"]).any():
        raise ValueError("Historical IV contains duplicate contract observations")
    if not history["option_type"].isin(["call", "put"]).all():
        raise ValueError("Historical IV includes an unknown option type")
    if (history["forecast_origin_date"] > history["snapshot_date"]).any():
        raise ValueError("Forecast origin occurs after the IV observation")
    if not np.isfinite(history["implied_volatility"]).all() or (history["implied_volatility"] <= 0).any():
        raise ValueError("Historical IV contains invalid implied volatility")

    pair_keys = [
        "snapshot_date", "forecast_origin_date", "expiry", "forecast_horizon_days", "strike",
        "time_to_expiry_years",
        "risk_free_rate_assumption", "dividend_yield_assumption",
    ]
    values = history.pivot(
        index=pair_keys,
        columns="option_type",
        values="implied_volatility_pct",
    ).reset_index()
    values.columns.name = None
    if not {"call", "put"}.issubset(values.columns):
        return pd.DataFrame(columns=[
            "snapshot_date", "forecast_origin_date", "expiry", "forecast_horizon_days",
            "strike", "time_to_expiry_years", "call_iv_pct", "put_iv_pct", "implied_volatility_pct",
            "implied_volatility", "risk_free_rate_assumption", "dividend_yield_assumption",
        ])
    values = values.dropna(subset=["call", "put", "forecast_horizon_days"]).copy()
    values = values.rename(columns={"call": "call_iv_pct", "put": "put_iv_pct"})
    values["implied_volatility_pct"] = values[["call_iv_pct", "put_iv_pct"]].mean(axis=1)
    values["implied_volatility"] = values["implied_volatility_pct"] / 100
    return values


def build_volatility_risk_premium(iv_path=IV_PATH, forecast_path=FORECAST_PATH):
    if not Path(iv_path).exists():
        raise FileNotFoundError(f"Missing validated historical IV input: {iv_path}")
    if not Path(forecast_path).exists():
        raise FileNotFoundError(
            f"Missing multi-horizon forecast comparison: {forecast_path}. "
            "Run the existing volatility forecast evaluation first."
        )
    history = pd.read_csv(iv_path)
    forecasts = pd.read_csv(forecast_path)
    paired_iv = _paired_atm_iv(history)
    required_forecasts = {"model", "forecast_date", "horizon_days", "forecast_volatility", "forecast_variance"}
    missing = required_forecasts - set(forecasts.columns)
    if missing:
        raise ValueError(f"{forecast_path} is missing columns: {sorted(missing)}")

    forecasts = forecasts[forecasts["model"].isin(MODEL_NAMES)].copy()
    forecasts["forecast_date"] = pd.to_datetime(forecasts["forecast_date"], errors="coerce").dt.normalize()
    forecasts["horizon_days"] = pd.to_numeric(forecasts["horizon_days"], errors="coerce")
    forecasts["forecast_volatility"] = pd.to_numeric(forecasts["forecast_volatility"], errors="coerce")
    forecasts["forecast_variance"] = pd.to_numeric(forecasts["forecast_variance"], errors="coerce")
    if forecasts.duplicated(["model", "forecast_date", "horizon_days"]).any():
        raise ValueError("Forecast evaluation input contains duplicate model/date/horizon rows")
    if not forecasts.empty and (
        forecasts["forecast_date"].isna().any()
        or forecasts["forecast_volatility"].isna().any()
        or forecasts["forecast_variance"].isna().any()
        or (forecasts["forecast_volatility"] <= 0).any()
        or (forecasts["forecast_variance"] <= 0).any()
    ):
        raise ValueError("Forecast evaluation input contains invalid forecast values")
    if not forecasts.empty:
        expected = np.sqrt(252 * forecasts["forecast_variance"])
        if not np.allclose(expected, forecasts["forecast_volatility"], rtol=2e-4, atol=1e-6):
            raise ValueError(
                "Forecast variance and volatility do not follow the expected "
                "252-session annualization and percentage-point units"
            )

    if paired_iv.empty or forecasts.empty:
        return pd.DataFrame(columns=VRP_COLUMNS)

    # Snapshot close and model origin are the same date/time. Exact integer
    # trading-session maturity is required; no nearest-tenor interpolation.
    matched = paired_iv.merge(
        forecasts,
        left_on=["forecast_origin_date", "forecast_horizon_days"],
        right_on=["forecast_date", "horizon_days"],
        how="inner",
        validate="many_to_many",
    )
    if matched.empty:
        return pd.DataFrame(columns=VRP_COLUMNS)

    matched["forecast_volatility_pct"] = matched["forecast_volatility"]
    matched["forecast_volatility_trading_annualized_pct"] = matched["forecast_volatility_pct"]
    matched["implied_variance_annualized"] = np.square(matched["implied_volatility"])
    horizon = matched["forecast_horizon_days"].astype(float)
    t_years = pd.to_numeric(matched["time_to_expiry_years"], errors="coerce")
    if t_years.isna().any() or (t_years <= 0).any():
        raise ValueError("Matched IV observations have invalid time to expiry")
    # forecast_variance is average daily variance in percentage-point squared
    # units. Convert it to total decimal variance over H sessions, then divide
    # by the same calendar-year T used by Black-Scholes IV.
    matched["forecast_total_variance"] = (
        matched["forecast_variance"] * horizon / 10000
    )
    matched["implied_total_variance"] = (
        matched["implied_variance_annualized"] * t_years
    )
    matched["forecast_variance_annualized"] = matched["forecast_total_variance"] / t_years
    matched["forecast_volatility_pct"] = np.sqrt(matched["forecast_variance_annualized"]) * 100
    matched["variance_risk_premium"] = (
        matched["implied_variance_annualized"] - matched["forecast_variance_annualized"]
    )
    matched["volatility_spread_pct_points"] = (
        matched["implied_volatility_pct"] - matched["forecast_volatility_pct"]
    )
    result = matched.drop(columns=["horizon_days"])[VRP_COLUMNS]
    if result.duplicated(["snapshot_date", "expiry", "forecast_horizon_days", "model"]).any():
        raise ValueError("VRP output contains duplicate expiry/model/horizon matches")
    return result.sort_values(
        ["snapshot_date", "expiry", "forecast_horizon_days", "model"]
    ).reset_index(drop=True)


def build_aligned_signals(vrp, threshold_pct_points=DEFAULT_VOL_SPREAD_THRESHOLD_PCT_POINTS):
    if threshold_pct_points <= 0:
        raise ValueError("threshold_pct_points must be positive")
    if vrp.empty:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    if vrp["forecast_date"].isna().any() or vrp["snapshot_date"].isna().any():
        raise ValueError("Cannot signal on missing dates")
    result = vrp.copy()
    spread = result["volatility_spread_pct_points"]
    result["threshold_pct_points"] = float(threshold_pct_points)
    result["signal"] = np.select(
        [spread >= threshold_pct_points, spread <= -threshold_pct_points],
        ["IV_RICH", "IV_CHEAP"],
        default="NEUTRAL",
    )
    return result[SIGNAL_COLUMNS]


def _empty_axis(axis, message):
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True, transform=axis.transAxes)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _save_charts(historical, vrp, signals):
    REPORTS.mkdir(parents=True, exist_ok=True)
    coverage_note = "No same-date, same-maturity IV/model forecasts are available."
    if vrp.empty:
        for filename, title in [
            ("historical_iv_vs_forecast_volatility.png", "Historical IV versus forecast volatility"),
            ("volatility_risk_premium_over_time.png", "Variance risk premium over time"),
            ("volatility_risk_premium_distribution.png", "Variance risk premium distribution"),
            ("aligned_volatility_signals_by_date.png", "Aligned volatility signals by date"),
        ]:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.set_title(title)
            _empty_axis(ax, coverage_note)
            fig.tight_layout()
            fig.savefig(REPORTS / filename, dpi=160)
            plt.close(fig)
        return

    horizons = sorted(vrp["forecast_horizon_days"].unique())
    models = sorted(vrp["model"].unique())
    colors = {"GARCH(1,1)": "#2471a3", "EGARCH(1,1)": "#c0392b"}

    rows = int(np.ceil(len(horizons) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(14, 4.5 * rows), squeeze=False)
    for axis, horizon in zip(axes.flat, horizons):
        subset = vrp[vrp["forecast_horizon_days"] == horizon]
        atm = subset.groupby("snapshot_date", as_index=False)["implied_volatility_pct"].mean()
        axis.plot(atm["snapshot_date"], atm["implied_volatility_pct"], color="black", label="ATM IV")
        for model in models:
            model_rows = subset[subset.model == model]
            model_means = model_rows.groupby("snapshot_date", as_index=False)["forecast_volatility_pct"].mean()
            axis.plot(model_means.snapshot_date, model_means.forecast_volatility_pct,
                      color=colors.get(model), label=model)
        axis.set_title(f"{horizon}-session maturity")
        axis.set_ylabel("Annualized volatility (%)")
        axis.grid(alpha=0.25)
        axis.legend()
    for axis in axes.flat[len(horizons):]:
        axis.set_visible(False)
    fig.suptitle("ATM implied volatility and model forecasts", y=1.01)
    fig.tight_layout()
    fig.savefig(REPORTS / "historical_iv_vs_forecast_volatility.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(rows, 2, figsize=(14, 4.5 * rows), squeeze=False)
    for axis, horizon in zip(axes.flat, horizons):
        subset = vrp[vrp.forecast_horizon_days == horizon]
        for model in models:
            part = subset[subset.model == model]
            axis.plot(part.snapshot_date, part.variance_risk_premium,
                      marker="o", color=colors.get(model), label=model)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_title(f"{horizon}-session maturity")
        axis.set_ylabel("Annualized variance spread")
        axis.grid(alpha=0.25)
        axis.legend()
    for axis in axes.flat[len(horizons):]:
        axis.set_visible(False)
    fig.suptitle("Variance risk premium proxy over time", y=1.01)
    fig.tight_layout()
    fig.savefig(REPORTS / "volatility_risk_premium_over_time.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(rows, 2, figsize=(14, 4.5 * rows), squeeze=False)
    for axis, horizon in zip(axes.flat, horizons):
        subset = vrp[vrp.forecast_horizon_days == horizon]
        for model in models:
            vals = subset.loc[subset.model == model, "variance_risk_premium"]
            if len(vals):
                axis.hist(vals, bins="auto", alpha=0.5, label=model, color=colors.get(model))
        axis.axvline(0, color="black", linewidth=0.8)
        axis.set_title(f"{horizon}-session maturity")
        axis.set_xlabel("Annualized variance spread")
        axis.set_ylabel("Count")
        axis.legend()
    for axis in axes.flat[len(horizons):]:
        axis.set_visible(False)
    fig.suptitle("Variance risk premium proxy distribution", y=1.01)
    fig.tight_layout()
    fig.savefig(REPORTS / "volatility_risk_premium_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    code = {"IV_CHEAP": -1, "NEUTRAL": 0, "IV_RICH": 1}
    for signal, color in [("IV_CHEAP", "#2471a3"), ("NEUTRAL", "#7f8c8d"), ("IV_RICH", "#c0392b")]:
        part = signals[signals.signal == signal]
        ax.scatter(part.snapshot_date, part.signal.map(code), label=signal, color=color, alpha=0.8)
    ax.set_yticks([-1, 0, 1], ["IV_CHEAP", "NEUTRAL", "IV_RICH"])
    ax.set_title("Aligned volatility signals by date")
    ax.grid(axis="x", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "aligned_volatility_signals_by_date.png", dpi=160)
    plt.close(fig)


def _coverage_report(historical, forecasts, vrp, signals, threshold):
    counts = signals["signal"].value_counts() if not signals.empty else pd.Series(dtype=int)
    signal_counts = {name: int(counts.get(name, 0)) for name in ["IV_RICH", "IV_CHEAP", "NEUTRAL"]}
    if not historical.empty:
        iv_start = pd.to_datetime(historical["snapshot_date"]).min().date()
        iv_end = pd.to_datetime(historical["snapshot_date"]).max().date()
    else:
        iv_start = iv_end = "none"
    if not forecasts.empty:
        forecast_start = pd.to_datetime(forecasts["forecast_date"]).min().date()
        forecast_end = pd.to_datetime(forecasts["forecast_date"]).max().date()
    else:
        forecast_start = forecast_end = "none"
    raw_option_days = set()
    for path in sorted(Path("data/raw/options/NIFTY").glob("*.parquet")):
        days = pd.read_parquet(path, columns=["trading_day"])["trading_day"]
        raw_option_days.update(pd.to_datetime(days, errors="coerce").dropna().dt.date)
    raw_spot_days = set()
    spot_path = Path("data/raw/index/NIFTY.parquet")
    if spot_path.exists():
        days = pd.read_parquet(spot_path, columns=["trading_day"])["trading_day"]
        raw_spot_days.update(pd.to_datetime(days, errors="coerce").dropna().dt.date)
    common_market_days = sorted(raw_option_days & raw_spot_days)
    model_dates = set()
    if not forecasts.empty:
        model_dates = set(
            pd.to_datetime(
                forecasts.loc[forecasts.model.isin(MODEL_NAMES), "forecast_date"],
                errors="coerce",
            ).dropna().dt.date
        )
    option_forecast_overlap = sorted(raw_option_days & model_dates)
    iv_forecast_overlap = sorted(set(pd.to_datetime(historical["snapshot_date"]).dt.date) & model_dates) if not historical.empty else []
    vrp_stats = (
        vrp["variance_risk_premium"].describe().to_string()
        if not vrp.empty else "No aligned observations; VRP statistics are unavailable."
    )
    pair_count = 0
    tenor_counts_text = "none"
    if not historical.empty:
        pairs = historical.drop_duplicates(["snapshot_date", "expiry", "strike"])
        pair_count = len(pairs)
        tenor_counts = pairs["forecast_horizon_days"].dropna().astype(int).value_counts().sort_index()
        tenor_counts_text = ", ".join(
            f"{int(h)} {'session' if int(h) == 1 else 'sessions'}: {int(n)} pairs"
            for h, n in tenor_counts.items()
        ) or "none"
    raw_file_names = sorted(path.stem for path in Path("data/raw/options/NIFTY").glob("*.parquet"))
    expiry_file_span = (
        f"{raw_file_names[0]} to {raw_file_names[-1]}" if raw_file_names else "none"
    )
    option_forecast_range = (
        f"{min(option_forecast_overlap)} to {max(option_forecast_overlap)}"
        if option_forecast_overlap else "none"
    )
    body = f"""# Historical IV Alignment and VRP Report

## Coverage

- Valid ATM call/put IV observations: **{len(historical)} legs** across {historical['snapshot_date'].nunique() if not historical.empty else 0} dates.
- Complete ATM call/put pairs: **{pair_count}**; option maturities by model horizon: {tenor_counts_text}.
- Historical IV date range: **{iv_start} to {iv_end}**.
- Raw options span **{min(raw_option_days) if raw_option_days else 'none'} to {max(raw_option_days) if raw_option_days else 'none'}**; raw options and spot share **{len(common_market_days)} trading dates** ({common_market_days[0] if common_market_days else 'none'} to {common_market_days[-1] if common_market_days else 'none'}). The project holds {len(raw_file_names)} expiry files (filename range {expiry_file_span}).
- Existing GARCH/EGARCH evaluation forecast-origin range: **{forecast_start} to {forecast_end}**.
- Raw options and forecast origins overlap on **{len(option_forecast_overlap)} dates** ({option_forecast_range}).
- Exact valid IV snapshot/forecast-origin dates: **{len(iv_forecast_overlap)}**.
- Same-date, exact-maturity model/IV matches: **{len(vrp)}**.
- Signals: **{len(signals)}** total; IV_RICH={signal_counts['IV_RICH']}, IV_CHEAP={signal_counts['IV_CHEAP']}, NEUTRAL={signal_counts['NEUTRAL']}.

## Method

Historical options are sampled at the close timestamp only when the option bar and underlying spot bar share that exact timestamp. Option and spot marks are matched backward in time with zero staleness allowance. Only positive-volume, positive-open-interest contracts are considered. Calls and puts are paired at the same strike; the closest common strike within {1.0:.1f}% of spot is retained for each date and expiry. Expiry is timestamped at 15:30 Asia/Kolkata, and IV uses actual quote-to-expiry seconds divided by 365 days per year.

The existing Black–Scholes IV implementation is reused. Flat risk-free rate={0.05:.2%} and dividend yield={0.01:.2%} are inherited from existing project feature builders because no dated curves are present. Prices are one-minute candle closes and are indicative marks, not executable quotes. IV is restricted to (0, 200%].

The forecast origin is the same close timestamp as the option/spot mark. Model maturity must exactly equal the number of NIFTY trading sessions from the forecast origin through expiry, and model forecast dates must match exactly. No nearest-horizon interpolation is performed. Model daily variance forecasts (percentage-point squared) are summed across the matched horizon and annualized over the exact calendar time-to-expiry. This puts forecast variance on the same 365-day annual basis as Black–Scholes IV. VRP is `annualized IV variance − annualized forecast variance`; total variance over the option life is also retained. The volatility difference is retained in percentage points. The configurable signal threshold is ±{threshold:.2f} volatility percentage points.

## VRP

{vrp_stats}

The public source contains NIFTY expiry files dated through 2026-08-04, but the project spot series ends on 2026-07-02 and the downloaded files have sparse usable close-time ATM pairs. Only exact-date, exact-trading-session-maturity pairs enter VRP. Empty dates are omitted; missing data are never labeled NEUTRAL.

## Data limitations and interpretation

- The source's expiry filenames do not imply that every forecast date or maturity has usable paired options. The project downloaded only files needed for exact forecast maturities in the spot overlap; see `reports/options_data_coverage.md` for source coverage, downloaded expiries, and limitations.
- The public dataset is licensed **CC-BY-NC-4.0**. Attribute the data to `bsakash137/india-index-options-1m` (a fork of `thetrademarkk/india-index-options-1m`) and retain the non-commercial license terms.
- `nifty_options_iv.csv` has a narrower prebuilt span and uses provisional assumptions; this engine rebuilds historical ATM IV from raw option and spot bars without overwriting that file.
- Candle closes are not bid/ask quotes and do not establish executable prices.
- The flat rate and dividend assumptions can materially affect IV; no historical rates/dividend curve is included.
- VRP is a model-based variance spread proxy, not expected or guaranteed trading profit.
"""
    REPORTS.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold-pct-points",
        type=float,
        default=DEFAULT_VOL_SPREAD_THRESHOLD_PCT_POINTS,
        help="IV minus forecast-volatility threshold for rich/cheap labels (default: 2.0)",
    )
    args = parser.parse_args()

    if not IV_PATH.exists():
        raise FileNotFoundError(f"Run .venv/bin/python -m src.features.build_historical_iv first ({IV_PATH})")
    historical = pd.read_csv(IV_PATH)
    vrp = build_volatility_risk_premium()
    signals = build_aligned_signals(vrp, args.threshold_pct_points)
    VRP_PATH.parent.mkdir(parents=True, exist_ok=True)
    vrp.to_csv(VRP_PATH, index=False)
    signals.to_csv(SIGNALS_PATH, index=False)
    forecasts = pd.read_csv(FORECAST_PATH) if FORECAST_PATH.exists() else pd.DataFrame()
    _save_charts(historical, vrp, signals)
    _coverage_report(historical, forecasts, vrp, signals, args.threshold_pct_points)

    if not vrp.empty:
        if vrp.duplicated(["snapshot_date", "expiry", "forecast_horizon_days", "model"]).any():
            raise ValueError("Duplicate VRP output rows")
        if not (pd.to_datetime(vrp["forecast_date"]) == pd.to_datetime(vrp["snapshot_date"])).all():
            raise ValueError("Forecast date and IV snapshot date do not match")
        if not np.isfinite(vrp[["implied_variance_annualized", "forecast_variance_annualized", "variance_risk_premium"]]).all().all():
            raise ValueError("Non-finite variance values in VRP output")
    print("Historical IV observations:", len(historical))
    print("Matched model/expiry observations:", len(vrp))
    print("Signals:", signals["signal"].value_counts().to_dict() if not signals.empty else {"IV_RICH": 0, "IV_CHEAP": 0, "NEUTRAL": 0})
    print("Saved:", VRP_PATH)
    print("Saved:", SIGNALS_PATH)
    print("Saved:", REPORT_PATH)


if __name__ == "__main__":
    main()
