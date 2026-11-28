"""Phase 8 data audit, payoff illustrations, and execution-gated outputs."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.strategies.options_payoffs import (
    long_call, long_put, long_straddle, iron_condor, payoff_at_expiry,
    payoff_profile, select_strikes,
)

ROOT = Path(__file__).resolve().parents[2]
OPTIONS = ROOT / "data/raw/options/NIFTY"
SPOT = ROOT / "data/raw/index/NIFTY.parquet"
FEATURES = ROOT / "data/features"
REPORTS = ROOT / "reports"
CONTEXT = FEATURES / "volatility_signals_aligned.csv"
STRATEGIES = ["long_call", "long_put", "long_straddle", "iron_condor"]


def audit_options_data():
    spot = pd.read_parquet(SPOT, columns=["timestamp", "trading_day", "close"])
    spot["trading_day"] = pd.to_datetime(spot.trading_day, errors="coerce").dt.date
    spot_dates = set(spot.trading_day.dropna())
    # Convert to integer epoch values once. A Python set of timezone-aware
    # Timestamp objects makes pandas perform slow timezone coercion per file.
    spot_timestamps = set(spot.timestamp.dropna().astype("int64").to_numpy())
    rows, all_dates = [], set()
    columns = ["timestamp", "trading_day", "expiry", "strike", "option_type", "close", "volume", "open_interest"]
    option_paths = sorted(OPTIONS.glob("*.parquet"))
    for file_number, path in enumerate(option_paths, start=1):
        df = pd.read_parquet(path, columns=columns)
        dates = set(pd.to_datetime(df.trading_day, errors="coerce").dt.date.dropna())
        all_dates.update(dates)
        key = ["timestamp", "trading_day", "expiry", "strike", "option_type"]
        duplicate_rows = int(df.duplicated(key, keep=False).sum())
        type_counts = df.option_type.astype(str).str.upper().value_counts()
        pair_count = (df.drop_duplicates(key).groupby(["timestamp", "trading_day", "expiry", "strike"])
                      .option_type.nunique().eq(2).sum())
        rows.append({
            "file": path.name, "expiry_file": path.stem, "rows": len(df),
            "first_trading_day": min(dates) if dates else None,
            "last_trading_day": max(dates) if dates else None,
            "trading_dates": len(dates), "unique_strikes": int(df.strike.nunique()),
            "call_rows": int(type_counts.get("CE", 0) + type_counts.get("CALL", 0)),
            "put_rows": int(type_counts.get("PE", 0) + type_counts.get("PUT", 0)),
            "paired_timestamp_strike_rows": int(pair_count),
            "duplicate_contract_time_rows": duplicate_rows,
            "missing_close": int(df.close.isna().sum()), "nonpositive_close": int((df.close <= 0).sum()),
            "missing_volume": int(df.volume.isna().sum()), "zero_volume": int((df.volume <= 0).sum()),
            "missing_open_interest": int(df.open_interest.isna().sum()),
            "zero_open_interest": int((df.open_interest <= 0).sum()),
            "exact_spot_timestamp_rows": int(df.timestamp.astype("int64").isin(spot_timestamps).sum()),
            "spot_overlap_dates": len(dates & spot_dates),
            "bid_ask_available": bool({"bid", "ask"}.issubset(df.columns)),
        })
        if file_number % 10 == 0 or file_number == len(option_paths):
            print(f"Audited {file_number}/{len(option_paths)} expiry files", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(FEATURES / "options_strategy_data_quality.csv", index=False)
    summary = {
        "expiry_files": len(result), "option_rows": int(result.rows.sum()),
        "option_first_day": result.first_trading_day.min(), "option_last_day": result.last_trading_day.max(),
        "option_unique_dates": len(all_dates), "spot_first_day": min(spot_dates), "spot_last_day": max(spot_dates),
        "spot_unique_dates": len(spot_dates), "option_spot_overlap_days": len(all_dates & spot_dates),
        "duplicate_rows": int(result.duplicate_contract_time_rows.sum()),
        "rows_missing_close": int(result.missing_close.sum()), "rows_nonpositive_close": int(result.nonpositive_close.sum()),
        "rows_missing_volume": int(result.missing_volume.sum()), "rows_missing_open_interest": int(result.missing_open_interest.sum()),
        "rows_zero_volume": int(result.zero_volume.sum()), "rows_zero_open_interest": int(result.zero_open_interest.sum()),
        "paired_timestamp_strike_rows": int(result.paired_timestamp_strike_rows.sum()),
        "bid_ask_files": int(result.bid_ask_available.sum()),
        "paired_iv_forecast_rows": len(pd.read_csv(CONTEXT)) if CONTEXT.exists() else 0,
    }
    return result, summary


def _sample_real_marks():
    """Find a real same-time, paired call/put quote mark set for payoff plots."""
    spot = pd.read_parquet(SPOT, columns=["timestamp", "close"])
    spot_lookup = spot.drop_duplicates("timestamp", keep="last").set_index("timestamp").close
    needed = ["timestamp", "trading_day", "strike", "option_type", "close", "volume", "open_interest"]
    for path in sorted(OPTIONS.glob("*.parquet")):
        df = pd.read_parquet(path, columns=needed)
        for day, rows in df.groupby("trading_day", sort=True):
            if pd.Timestamp(day) >= pd.Timestamp(path.stem):
                continue
            snapshot = pd.Timestamp(f"{day} 15:25:00", tz="Asia/Kolkata")
            rows = rows[rows.timestamp <= snapshot].sort_values("timestamp").groupby(["strike", "option_type"]).tail(1)
            rows = rows[(snapshot - rows.timestamp <= pd.Timedelta(minutes=5)) & (rows.close > 0)
                        & (rows.volume > 0) & (rows.open_interest > 0)]
            if snapshot not in spot_lookup.index:
                continue
            chain = rows[["strike", "option_type"]].rename(columns={"option_type": "option_type"}).copy()
            chain["option_type"] = chain.option_type.astype(str).str.upper().map({"CE": "call", "PE": "put"})
            try:
                strikes = select_strikes(chain, float(spot_lookup.loc[snapshot]))
            except (ValueError, TypeError):
                continue
            key = {(float(r.strike), str(r.option_type).upper()): float(r.close) for r in rows.itertuples()}
            prices = {
                "atm_call": key.get((strikes["atm"], "CE")), "atm_put": key.get((strikes["atm"], "PE")),
                "long_put": key.get((strikes["long_put"], "PE")), "short_put": key.get((strikes["short_put"], "PE")),
                "short_call": key.get((strikes["short_call"], "CE")), "long_call": key.get((strikes["long_call"], "CE")),
            }
            if all(value is not None and value > 0 for value in prices.values()):
                return {"expiry": path.stem, "date": str(day), "timestamp": snapshot,
                        "spot": float(spot_lookup.loc[snapshot]), "strikes": strikes, "prices": prices}
    raise RuntimeError("No same-time valid paired marks found for payoff illustration")


def _write_charts(sample):
    s, p, k = sample["spot"], sample["prices"], sample["strikes"]
    legs = {
        "Long call": long_call(k["atm"], p["atm_call"]),
        "Long put": long_put(k["atm"], p["atm_put"]),
        "Long straddle": long_straddle(k["atm"], p["atm_call"], p["atm_put"]),
        "Iron condor": iron_condor(k["long_put"], k["short_put"], k["short_call"], k["long_call"],
                                    p["long_put"], p["short_put"], p["short_call"], p["long_call"]),
    }
    spot_grid = np.linspace(s * 0.85, s * 1.15, 301)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    rows = []
    for axis, (name, strategy_legs) in zip(axes.flat, legs.items()):
        values = [payoff_at_expiry(strategy_legs, value) for value in spot_grid]
        axis.plot(spot_grid, values)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.axvline(s, color="gray", linestyle="--", linewidth=0.8, label="Entry spot")
        axis.set(title=name, xlabel="Expiry NIFTY level", ylabel="Expiry P&L per underlying unit (₹)")
        axis.grid(alpha=0.25)
        rows.append({"strategy": name, **sample, **payoff_profile(name.lower().replace(" ", "_"), strategy_legs)})
    fig.suptitle(f"Theoretical expiry P&L from observed close marks | {sample['date']} → {sample['expiry']}\nIndicative marks only; not executable prices")
    fig.tight_layout()
    fig.savefig(REPORTS / "options_strategy_payoff_diagrams.png", dpi=160)
    plt.close(fig)
    # There is no executable trade history. These figures explain why no
    # equity/drawdown curves are reported; they do not imply zero P&L.
    for filename, title in [("options_strategy_equity_curves.png", "Equity curves not calculated"),
                             ("options_strategy_drawdowns.png", "Drawdowns not calculated")]:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.axis("off")
        ax.text(0.5, 0.57, title, ha="center", va="center", fontsize=18)
        ax.text(0.5, 0.37, "No historical bid/ask quotes; indicative candle closes cannot support an executable backtest.",
                ha="center", va="center", wrap=True, fontsize=11)
        fig.savefig(REPORTS / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
    pd.DataFrame(rows).drop(columns=["timestamp", "strikes", "prices"]).to_csv(
        FEATURES / "options_strategy_theoretical_examples.csv", index=False)


def _write_research_outputs(summary):
    pd.DataFrame(columns=["strategy", "trade_id", "entry_timestamp", "exit_timestamp", "status", "reason"]).to_csv(
        FEATURES / "options_strategy_trades.csv", index=False)
    pd.DataFrame(columns=["date", "strategy", "gross_pnl", "transaction_cost", "net_pnl", "equity", "margin", "exposure"]).to_csv(
        FEATURES / "options_strategy_daily_pnl.csv", index=False)
    pd.DataFrame([{"strategy": name, "status": "NOT_RUN_NO_EXECUTABLE_BID_ASK", "trade_count": 0,
                   "total_return": np.nan, "cagr": np.nan, "sharpe": np.nan, "sortino": np.nan,
                   "max_drawdown": np.nan, "win_rate": np.nan, "profit_factor": np.nan,
                   "average_profit": np.nan, "average_loss": np.nan, "exposure": np.nan,
                   "turnover": np.nan, "reason": "Raw option source has candle close marks and no bid/ask fields"}
                  for name in STRATEGIES]).to_csv(FEATURES / "options_strategy_metrics.csv", index=False)
    context = pd.read_csv(CONTEXT) if CONTEXT.exists() else pd.DataFrame()
    if len(context):
        keys = ["forecast_date", "forecast_horizon_days"]
        alpha_path = FEATURES / "volatility_alpha_signals.csv"
        if alpha_path.exists():
            alpha = pd.read_csv(alpha_path)
            alpha = alpha.rename(columns={"horizon_days": "forecast_horizon_days", "regime": "origin_regime"})
            keep = keys + [
                "origin_regime", "rolling_volatility_percentile", "return_momentum_5d_pct",
                "return_momentum_20d_pct", "intraday_range_pct", "volume_change_log",
                "transition_low_to_normal", "transition_normal_to_high", "high_volatility_persistence",
                "garch_forecast_change_pct_points", "egarch_forecast_change_pct_points",
                "xgboost_forecast_change_pct_points", "garch_egarch_disagreement_pct_points",
                "xgboost_garch_disagreement_pct_points", "market_feature_combo_z",
            ]
            context = context.merge(alpha[keep],
                                    on=keys, how="left", validate="many_to_one")
        forecasts_path = FEATURES / "ml_volatility_oos_forecasts.csv"
        if forecasts_path.exists():
            forecasts = pd.read_csv(forecasts_path)
            forecasts = forecasts[forecasts.model.isin(["GARCH(1,1)", "EGARCH(1,1)", "XGBoost"])]
            forecasts = forecasts.pivot_table(index=["forecast_date", "horizon_days"], columns="model",
                                               values="forecast_volatility", aggfunc="first").reset_index()
            forecasts = forecasts.rename(columns={"horizon_days": "forecast_horizon_days",
                                                   "GARCH(1,1)": "garch_forecast_oos_pct",
                                                   "EGARCH(1,1)": "egarch_forecast_oos_pct",
                                                   "XGBoost": "xgboost_forecast_oos_pct"})
            context = context.merge(forecasts, on=keys, how="left", validate="many_to_one")
        regime_path = FEATURES / "volatility_regime_predictions.csv"
        if regime_path.exists():
            regimes = pd.read_csv(regime_path)
            regimes = regimes[regimes.model.isin(["GARCH(1,1)", "EGARCH(1,1)", "XGBoost"])]
            regimes = regimes.pivot_table(index=["forecast_date", "horizon_days"], columns="model",
                                           values="predicted_regime", aggfunc="first").reset_index()
            regimes = regimes.rename(columns={"horizon_days": "forecast_horizon_days",
                                               "GARCH(1,1)": "garch_predicted_regime",
                                               "EGARCH(1,1)": "egarch_predicted_regime",
                                               "XGBoost": "xgboost_predicted_regime"})
            context = context.merge(regimes, on=keys, how="left", validate="many_to_one")
        context["strategy_candidate"] = "UNASSESSED_RESEARCH_CONTEXT"
        context["executable_backtest_eligible"] = False
        context["eligibility_reason"] = "No observed bid/ask prices; IV spread is not treated as a profitable trade"
    context.to_csv(FEATURES / "options_strategy_signals.csv", index=False)


def _write_report(audit, summary, sample):
    expiry_files = audit.expiry_file.astype(str).tolist()
    type_counts = {"calls": int(audit.call_rows.sum()), "puts": int(audit.put_rows.sum())}
    paired_context = pd.read_csv(CONTEXT) if CONTEXT.exists() else pd.DataFrame()
    horizons = (paired_context.forecast_horizon_days.value_counts().sort_index().to_dict()
                if len(paired_context) and "forecast_horizon_days" in paired_context else {})
    report = f'''# Phase 8 — Options Strategy Research and Backtesting

## Result and execution gate

Four payoff definitions are implemented: long call, long put, long straddle, and defined-risk iron condor. Their payoff diagrams use genuine observed one-minute candle closes from {sample['date']} for {sample['expiry']} expiry, with the observed NIFTY spot {sample['spot']:.2f}. They are indicative theoretical expiry scenarios, before fees, and are not executable historical performance.

An executable options backtest was **not run**. The source contains {summary['option_rows']:,} option bars but **zero files with bid/ask fields**. A candle close is not an observed fill. The execution helper requires timestamped non-crossed bid/ask quotes and raises an error when they are missing; it never fabricates a spread. Consequently trade, daily-P&L, and performance outputs are empty/marked not run, rather than zero-return results.

## Data quality

- Expiry files: **{summary['expiry_files']}**, filenames {audit.expiry_file.min()} through {audit.expiry_file.max()}.
- Option bars: **{summary['option_rows']:,}**, observed trading dates {summary['option_first_day']} through {summary['option_last_day']} ({summary['option_unique_dates']} dates).
- NIFTY intraday spot: **{summary['spot_unique_dates']} dates**, {summary['spot_first_day']} through {summary['spot_last_day']}.
- Option/spot overlapping dates: **{summary['option_spot_overlap_days']}**. Same-timestamp spot matches in raw option bars: **{int(audit.exact_spot_timestamp_rows.sum()):,}**.
- Call bars: **{type_counts['calls']:,}**; put bars: **{type_counts['puts']:,}**; paired same-time strike observations: **{summary['paired_timestamp_strike_rows']:,}**.
- Per-expiry distinct strikes: **{int(audit.unique_strikes.min())}–{int(audit.unique_strikes.max())}**. Contract/time duplicate rows (all members of repeated keys): **{summary['duplicate_rows']:,}**; missing/nonpositive closes: **{summary['rows_missing_close']:,}/{summary['rows_nonpositive_close']:,}**; missing volume/open interest: **{summary['rows_missing_volume']:,}/{summary['rows_missing_open_interest']:,}**; zero-volume / zero-open-interest rows: **{summary['rows_zero_volume']:,}/{summary['rows_zero_open_interest']:,}**.
- Paired IV/forecast context rows in the existing aligned file: **{summary['paired_iv_forecast_rows']}**; horizon counts: `{horizons}`. This is sparse context only and does not train a model or trigger trades. The 13 VRP observations are not used as a training dataset.
- Every observed expiry file has only OHLCV/close and open interest; there are no bid/ask quotes. Entry/exit close marks, spread, queue position, and fill probability are unavailable. Volume and OI describe activity/open positions but do not reveal executable depth.

The row-by-file audit is in `data/features/options_strategy_data_quality.csv`. Original source attribution: `bsakash137/india-index-options-1m`, fork relationship `thetrademarkk/india-index-options-1m`, CC-BY-NC-4.0 (non-commercial use only).

## Strategy definitions and entry research rules

| Strategy | Payoff / risk | Candidate research condition (not an order rule) |
|---|---|---|
| Long call | Pay debit; uncapped upside; breakeven strike + debit | Positive past return momentum; forecast/IV context may describe risk but does not select a profitable entry by itself. |
| Long put | Pay debit; maximum loss is premium; payoff capped by strike | Negative past return momentum; no directional edge is assumed. |
| Long straddle | Buy call and put at one strike; loss is total debit; two breakevens | Consider only as a volatility-magnitude hypothesis if forecast volatility exceeds IV; test forecast quality and costs separately. |
| Iron condor | Defined-risk short put spread plus short call spread; max gain is credit, max loss is wider wing less credit | Consider only as a range/IV-rich hypothesis in a suitable regime; high IV alone is not enough. |

Expiry selection must use an observed future expiry, never an already-expired contract; strike selection uses paired strikes from the available chain. Position sizing is integer contracts constrained by a stated risk budget and maximum loss. Contract lot size must be supplied from the applicable historical exchange specification; it is not hard-coded because lot sizes can change over time. No parameter optimization was performed.

## Pricing, forecasts, and Greeks

Black–Scholes, CRR binomial pricing, implied volatility, and analytical Black–Scholes Greeks already existed and were reused. This phase adds signed leg aggregation and tests the Greeks against finite differences. Delta estimates spot sensitivity; gamma measures how delta changes; theta is daily time decay; vega is per one volatility percentage point; rho is per one interest-rate percentage point. Long calls/puts have positive vega; the straddle generally has positive gamma and negative theta; an iron condor commonly has negative gamma/vega and positive theta until a large move or volatility rise overwhelms carry. Rate sensitivity is usually smaller for short-dated index options but is included.

GARCH, EGARCH, XGBoost, regimes, and alpha outputs are carried as research context only. Existing IV/forecast rows are horizon-aligned only where supplied by the Phase 4 pipeline, and are sparse. A variance spread is not treated as expected profit. The existing flat risk-free/dividend assumptions remain 5%/1% in IV features; this phase does not refit them.

## Performance and limitations

No strategy has a historical executable return, Sharpe, drawdown, win rate, turnover, margin path, or buy-and-hold comparison because the required fills do not exist. `options_strategy_metrics.csv` explicitly marks all four strategies `NOT_RUN_NO_EXECUTABLE_BID_ASK`; blank metrics are unknown, not zero. An execution cost configuration and bid/ask round-trip primitive are included for future quote data, but results cannot be meaningfully computed now. This is not a backtest and no profitability claim is made.

The dataset is suitable for: (1) payoff diagrams using actual observed marks, (2) option-chain/coverage research, (3) historical IV/forecast relationship checks on the sparse aligned sample, and (4) Greek and payoff validation. It is not suitable for claiming executable entry/exit prices or realistic performance from close marks alone. Transaction costs, exchange fees, taxes, spread, slippage, market impact, margin rules, and lot-size history would all need reliable historical inputs before a realistic backtest. Current daily OHLCV features can support close-time research, but a signal observed at a close cannot be filled at that same close without a timing assumption.

## Outputs and reproduction

The payoff layer is `src/strategies/options_payoffs.py`; executable quote gating and metric helpers are `src/backtesting/options_execution.py`; the audit/report runner is `src/backtesting/options_strategy_research.py`.

Run from the project root:

```bash
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m src.backtesting.options_strategy_research
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```
'''
    (REPORTS / "options_strategy_research.md").write_text(report)


def run():
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    audit, summary = audit_options_data()
    sample = _sample_real_marks()
    _write_charts(sample)
    _write_research_outputs(summary)
    _write_report(audit, summary, sample)
    print(f"Option files: {summary['expiry_files']}; option bars: {summary['option_rows']:,}; "
          f"spot overlap: {summary['option_spot_overlap_days']} dates; bid/ask files: {summary['bid_ask_files']}")
    print(f"Payoff illustration marks: {sample['date']} {sample['expiry']} at {sample['timestamp']}")
    print("Executable backtest: not run (no observed bid/ask data)")


if __name__ == "__main__":
    run()
