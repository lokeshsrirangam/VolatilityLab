"""Build past-only NIFTY volatility regimes and historical regime summaries."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FEATURES_PATH = Path("data/features/nifty_features.csv")
REGIMES_PATH = Path("data/features/volatility_regimes.csv")
TRANSITIONS_PATH = Path("data/features/volatility_regime_transitions.csv")
REGIME_STATS_PATH = Path("data/features/volatility_regime_statistics.csv")
HORIZON_THRESHOLDS_PATH = Path("data/features/volatility_regime_thresholds_by_horizon.csv")
REGIMES = ("LOW_VOLATILITY", "NORMAL_VOLATILITY", "HIGH_VOLATILITY", "EXTREME_VOLATILITY")
THRESHOLD_WINDOW = 1260  # roughly five years of NIFTY sessions
MIN_THRESHOLD_HISTORY = 252


def classify_regime(value, q25, q50, q90):
    """Classify a volatility value against three already-computed cutoffs."""
    values = np.asarray([value, q25, q50, q90], dtype=float)
    if not np.isfinite(values).all():
        return None
    if not q25 <= q50 <= q90:
        raise ValueError("Regime thresholds must be ordered q25 <= q50 <= q90")
    if value < q25:
        return REGIMES[0]
    if value < q50:
        return REGIMES[1]
    if value < q90:
        return REGIMES[2]
    return REGIMES[3]


def build_regime_history(features, window=THRESHOLD_WINDOW, min_history=MIN_THRESHOLD_HISTORY):
    """Assign daily regimes using quantiles from only the prior rolling window."""
    required = {"Date", "Close", "daily_return", "Volume", "volatility_20d"}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"NIFTY features are missing columns: {sorted(missing)}")
    frame = features.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    frame = frame.sort_values("Date").reset_index(drop=True)
    if frame["Date"].isna().any() or frame["Date"].duplicated().any():
        raise ValueError("NIFTY feature dates must be valid and unique")
    realized_vol = pd.to_numeric(frame["volatility_20d"], errors="coerce")
    past = realized_vol.shift(1).rolling(window=window, min_periods=min_history)
    frame["threshold_q25"] = past.quantile(0.25).to_numpy()
    frame["threshold_q50"] = past.quantile(0.50).to_numpy()
    frame["threshold_q90"] = past.quantile(0.90).to_numpy()
    frame["regime"] = [
        classify_regime(value, q25, q50, q90)
        for value, q25, q50, q90 in zip(
            realized_vol,
            frame["threshold_q25"],
            frame["threshold_q50"],
            frame["threshold_q90"],
        )
    ]
    frame["daily_return_pct"] = pd.to_numeric(frame["daily_return"], errors="coerce") * 100
    frame["realized_volatility"] = realized_vol
    frame["Volume"] = pd.to_numeric(frame["Volume"], errors="coerce")
    frame["Close"] = pd.to_numeric(frame["Close"], errors="coerce")
    return frame[[
        "Date", "Close", "daily_return_pct", "Volume", "realized_volatility",
        "threshold_q25", "threshold_q50", "threshold_q90", "regime",
    ]]


def _episodes(frame):
    labeled = frame.dropna(subset=["regime"]).copy().reset_index(drop=True)
    if labeled.empty:
        return pd.DataFrame(columns=["regime", "start_date", "end_date", "duration_days", "max_drawdown_pct"])
    labeled["episode_id"] = labeled["regime"].ne(labeled["regime"].shift()).cumsum()
    episodes = []
    for _, group in labeled.groupby("episode_id", sort=False):
        close = group["Close"].to_numpy(dtype=float)
        valid = close[np.isfinite(close) & (close > 0)]
        if len(valid):
            drawdowns = valid / np.maximum.accumulate(valid) - 1
            max_drawdown_pct = float(drawdowns.min() * 100)
        else:
            max_drawdown_pct = np.nan
        episodes.append({
            "regime": group["regime"].iloc[0],
            "start_date": group["Date"].iloc[0],
            "end_date": group["Date"].iloc[-1],
            "duration_days": int(len(group)),
            "max_drawdown_pct": max_drawdown_pct,
        })
    return pd.DataFrame(episodes)


def build_horizon_thresholds(features, horizons=(1, 5, 10, 20), window=THRESHOLD_WINDOW,
                             min_history=MIN_THRESHOLD_HISTORY):
    """Build as-of-origin cutoffs from past realized volatility at each horizon."""
    frame = features.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.normalize()
    frame = frame.sort_values("Date").reset_index(drop=True)
    returns = pd.to_numeric(frame["log_return"], errors="coerce").to_numpy(dtype=float)
    dates = pd.DatetimeIndex(frame["Date"])
    outputs = []
    for horizon in horizons:
        past_horizon_rv = np.full(len(frame), np.nan)
        horizon = int(horizon)
        for i in range(horizon - 1, len(frame)):
            values = returns[i - horizon + 1:i + 1]
            if np.isfinite(values).all():
                past_horizon_rv[i] = np.sqrt(252.0 * np.mean(values**2)) * 100
        rv = pd.Series(past_horizon_rv)
        rolling = rv.shift(1).rolling(window=window, min_periods=min_history)
        outputs.append(pd.DataFrame({
            "Date": dates,
            "horizon_days": horizon,
            "historical_horizon_volatility": rv,
            "threshold_q25": rolling.quantile(0.25).to_numpy(),
            "threshold_q50": rolling.quantile(0.50).to_numpy(),
            "threshold_q90": rolling.quantile(0.90).to_numpy(),
        }))
    return pd.concat(outputs, ignore_index=True)


def summarize_regimes(regime_history):
    """Return regime-level behavior and transition-probability records."""
    labeled = regime_history.dropna(subset=["regime"]).copy().sort_values("Date")
    if labeled["Date"].duplicated().any():
        raise ValueError("Regime history contains duplicate dates")
    episodes = _episodes(labeled)
    total = len(labeled)
    regime_stats = []
    for regime in REGIMES:
        subset = labeled[labeled.regime == regime]
        ep = episodes[episodes.regime == regime]
        regime_stats.append({
            "regime": regime,
            "trading_days": int(len(subset)),
            "pct_observations": float(len(subset) / total * 100) if total else np.nan,
            "average_daily_return_pct": float(subset.daily_return_pct.mean()),
            "daily_return_std_pct": float(subset.daily_return_pct.std(ddof=1)),
            "average_realized_volatility_pct": float(subset.realized_volatility.mean()),
            "average_volume": float(subset.Volume.mean()),
            "episode_count": int(len(ep)),
            "average_duration_days": float(ep.duration_days.mean()) if len(ep) else np.nan,
            "median_duration_days": float(ep.duration_days.median()) if len(ep) else np.nan,
            "max_duration_days": int(ep.duration_days.max()) if len(ep) else 0,
            "average_episode_max_drawdown_pct": float(ep.max_drawdown_pct.mean()) if len(ep) else np.nan,
            "worst_episode_max_drawdown_pct": float(ep.max_drawdown_pct.min()) if len(ep) else np.nan,
        })
    stats = pd.DataFrame(regime_stats)

    previous = labeled["regime"].shift(1)
    counts = pd.crosstab(previous, labeled["regime"]).reindex(index=REGIMES, columns=REGIMES, fill_value=0)
    probabilities = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    transition_rows = []
    for from_regime in REGIMES:
        for to_regime in REGIMES:
            transition_rows.append({
                "from_regime": from_regime,
                "to_regime": to_regime,
                "transition_count": int(counts.loc[from_regime, to_regime]),
                "transition_probability": float(probabilities.loc[from_regime, to_regime])
                if pd.notna(probabilities.loc[from_regime, to_regime]) else np.nan,
            })
    transitions = pd.DataFrame(transition_rows)

    transition_total = int((previous.notna() & (previous != labeled["regime"])).sum())
    per_regime_exits = {
        regime: int(((previous == regime) & (previous != labeled["regime"])).sum())
        for regime in REGIMES
    }
    stats["transition_out_count"] = stats["regime"].map(per_regime_exits).fillna(0).astype(int)
    stats["transition_out_rate_per_day"] = np.divide(
        stats["transition_out_count"],
        stats["trading_days"],
        out=np.zeros(len(stats), dtype=float),
        where=stats["trading_days"].to_numpy() > 0,
    )
    stats["self_transition_probability"] = stats["regime"].map(
        transitions[transitions.from_regime == transitions.to_regime]
        .set_index("from_regime")["transition_probability"]
    )
    stats["total_regime_transitions"] = transition_total
    return stats, transitions, episodes


def build_and_save():
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing NIFTY feature file: {FEATURES_PATH}")
    history = build_regime_history(pd.read_csv(FEATURES_PATH))
    stats, transitions, episodes = summarize_regimes(history)
    horizon_thresholds = build_horizon_thresholds(pd.read_csv(FEATURES_PATH))
    REGIMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    history.to_csv(REGIMES_PATH, index=False)
    transitions.to_csv(TRANSITIONS_PATH, index=False)
    stats.to_csv(REGIME_STATS_PATH, index=False)
    horizon_thresholds.to_csv(HORIZON_THRESHOLDS_PATH, index=False)
    print("Saved:", REGIMES_PATH, TRANSITIONS_PATH, REGIME_STATS_PATH, HORIZON_THRESHOLDS_PATH)
    print("Labeled history rows:", int(history.regime.notna().sum()))
    print("Regime summary:")
    print(stats.to_string(index=False))
    print("Episodes:", len(episodes))
    return history, stats, transitions, episodes


if __name__ == "__main__":
    build_and_save()
