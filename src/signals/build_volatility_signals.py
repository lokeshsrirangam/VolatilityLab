"""Compare existing volatility forecasts with same-date, same-tenor ATM IV."""

from pathlib import Path

import numpy as np
import pandas as pd


FEATURES = Path("data/features")
GARCH_FILE = FEATURES / "garch_forecasts.csv"
EGARCH_FILE = FEATURES / "egarch_forecasts.csv"
TERM_FILE = FEATURES / "nifty_iv_term_structure.csv"
SNAPSHOT_FILE = FEATURES / "nifty_iv_snapshot.csv"
OUTPUT_FILE = FEATURES / "volatility_signals.csv"
SIGNAL_COLUMNS = [
    "date", "expiry", "model", "forecast_horizon_days", "days_to_expiry",
    "forecast_volatility_annualized", "implied_volatility_annualized",
    "volatility_spread_pct_points", "signal",
]


def _read_forecasts(path: Path, model: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "date" not in frame.columns:
        raise ValueError(f"{path} must contain a 'date' column.")
    required = {"forecast_volatility_annualized"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if "forecast_horizon_days" not in frame.columns:
        # garch_model.generate_one_step_forecasts produces one-session forecasts.
        if model != "GARCH":
            raise ValueError(f"{path} must declare forecast_horizon_days.")
        frame["forecast_horizon_days"] = 1
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    frame["model"] = model
    return frame.dropna(subset=["date", "forecast_volatility_annualized"])


def _term_snapshot_dates(term: pd.DataFrame) -> pd.DataFrame:
    if "snapshot_date" in term.columns:
        term["date"] = pd.to_datetime(term["snapshot_date"], errors="coerce").dt.normalize()
        return term
    # Older term-structure files omit the observation date. Infer it only when the
    # companion snapshot contains exactly one trading day; otherwise refuse ambiguity.
    snapshot = pd.read_csv(SNAPSHOT_FILE)
    days = pd.to_datetime(snapshot["trading_day"], errors="coerce").dropna().dt.normalize().unique()
    if len(days) != 1:
        raise ValueError(
            "IV term structure has no snapshot_date and the snapshot file does not "
            "identify exactly one observation date. Rebuild the IV term structure."
        )
    term["date"] = pd.Timestamp(days[0])
    return term


def build_signals(horizon_tolerance_days: float = 0.5, rich_cheap_threshold: float = 2.0) -> pd.DataFrame:
    forecasts = pd.concat(
        [_read_forecasts(GARCH_FILE, "GARCH"), _read_forecasts(EGARCH_FILE, "EGARCH")],
        ignore_index=True,
    )
    if forecasts.empty:
        raise FileNotFoundError("No GARCH or EGARCH forecast files were found.")
    if not TERM_FILE.exists():
        raise FileNotFoundError(f"Missing implied-volatility term structure: {TERM_FILE}")

    term = pd.read_csv(TERM_FILE)
    required = {"expiry", "days_to_expiry", "atm_iv"}
    missing = required - set(term.columns)
    if missing:
        raise ValueError(f"{TERM_FILE} is missing columns: {sorted(missing)}")
    term = _term_snapshot_dates(term)
    term["expiry"] = pd.to_datetime(term["expiry"], errors="coerce").dt.normalize()
    term["days_to_expiry"] = pd.to_numeric(term["days_to_expiry"], errors="coerce")
    term["atm_iv"] = pd.to_numeric(term["atm_iv"], errors="coerce")
    # Term-structure tenors use calendar days. Forecasts use trading sessions;
    # convert using the same 252-session / 365-day annualization convention.
    term["equivalent_trading_days"] = term["days_to_expiry"] * 252 / 365
    term = term.dropna(subset=["date", "expiry", "days_to_expiry", "atm_iv"])

    joined = forecasts.merge(term, on="date", how="inner", suffixes=("_forecast", "_iv"))
    if joined.empty:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    joined = joined[
        (joined["forecast_horizon_days"] - joined["equivalent_trading_days"]).abs()
        <= horizon_tolerance_days
    ].copy()
    if joined.empty:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)

    joined["volatility_spread_pct_points"] = (
        joined["atm_iv"] * 100 - joined["forecast_volatility_annualized"]
    )
    joined["signal"] = np.select(
        [
            joined["volatility_spread_pct_points"] >= rich_cheap_threshold,
            joined["volatility_spread_pct_points"] <= -rich_cheap_threshold,
        ],
        ["IV_RICH", "IV_CHEAP"],
        default="NEUTRAL",
    )
    result = joined.rename(columns={"date": "date"})[SIGNAL_COLUMNS]
    return result.sort_values(["date", "expiry", "model"]).reset_index(drop=True)


def main() -> None:
    signals = build_signals()
    FEATURES.mkdir(parents=True, exist_ok=True)
    signals.to_csv(OUTPUT_FILE, index=False)
    if signals.empty:
        print(
            "No volatility signals emitted: the available GARCH/EGARCH forecasts "
            "do not share both an observation date and a comparable tenor with IV."
        )
    else:
        print(signals.to_string(index=False))
    print(f"Saved {len(signals)} aligned signals to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
