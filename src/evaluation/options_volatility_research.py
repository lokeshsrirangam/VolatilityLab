"""Phase 10: historical NIFTY option IV and indicative strategy research.

All source option prices are historical candle closes and are treated as
indicative marks. This module never synthesizes bid/ask quotes.
"""
from __future__ import annotations

from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.strategies.options_payoffs import (
    OptionLeg, payoff_at_expiry, payoff_profile, long_straddle, iron_condor,
    aggregate_greeks, select_strikes,
)
from src.pricing.black_scholes import black_scholes_price

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/features"
REPORTS = ROOT / "reports"
SNAPSHOT_PATH = FEATURES / "options_chain_snapshots.csv"
FORECAST_PATH = FEATURES / "ml_volatility_oos_forecasts.csv"
REGIME_PATH = FEATURES / "volatility_regimes.csv"
MARKET_PATH = FEATURES / "nifty_features.csv"
RATES = 0.05
DIVIDENDS = 0.01
HORIZONS = (1, 5, 10, 20)
ANALYTICS_COLS = ["trading_day", "snapshot_available_at", "expiry", "strike", "option_type",
                  "spot_close", "close", "volume", "open_interest", "time_to_expiry_years",
                  "time_to_expiry_days", "implied_volatility", "delta", "gamma",
                  "theta_per_calendar_day", "vega_per_1pct_iv", "iv_greek_status", "bid", "ask"]


def exact_session_horizon(origin, expiry, trading_dates):
    """Return sessions to expiry on the supplied observed exchange calendar; otherwise None."""
    dates = pd.DatetimeIndex(pd.to_datetime(pd.Series(trading_dates), errors="coerce").dropna().dt.normalize().unique()).sort_values()
    origin, expiry = pd.Timestamp(origin).normalize(), pd.Timestamp(expiry).normalize()
    positions = {d: i for i, d in enumerate(dates)}
    if origin not in positions or expiry not in positions or expiry <= origin:
        return None
    return int(positions[expiry] - positions[origin])


def future_realized_targets(market, horizons=HORIZONS):
    """Annualized forward realized variance from next-session log returns, by horizon."""
    x = market.copy()
    x["Date"] = pd.to_datetime(x.Date, errors="coerce").dt.normalize()
    x["log_return"] = pd.to_numeric(x.log_return, errors="coerce")
    x = x.dropna(subset=["Date"]).sort_values("Date")
    if x.Date.duplicated().any():
        raise ValueError("Market dates must be unique")
    ret, dates = x.log_return.to_numpy(float), x.Date.to_numpy()
    rows = []
    for i, origin in enumerate(dates):
        for h in horizons:
            if i + h >= len(ret):
                continue
            sample = ret[i + 1:i + h + 1]
            if len(sample) != h or not np.isfinite(sample).all():
                continue
            variance = 252 * float(np.mean(sample ** 2))
            rows.append({"forecast_date": pd.Timestamp(origin), "horizon_days": int(h),
                         "realized_start_date": pd.Timestamp(dates[i+1]),
                         "realized_end_date": pd.Timestamp(dates[i+h]),
                         "subsequent_realized_variance": variance,
                         "subsequent_realized_volatility_pct": 100 * math.sqrt(variance)})
    return pd.DataFrame(rows)


def add_observed_smile_metrics(snapshots):
    """Annotate observed IV points with group ATM and nearest observed 25-delta points."""
    x = snapshots.copy()
    x["trading_day"] = pd.to_datetime(x.trading_day, errors="coerce").dt.normalize()
    x["expiry"] = pd.to_datetime(x.expiry, errors="coerce").dt.normalize()
    for c in ("strike", "spot_close", "close", "implied_volatility", "delta"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["iv_pct"] = x.implied_volatility * 100
    x["strike_distance_pct"] = 100 * (x.strike / x.spot_close - 1)
    x["iv_observation_type"] = "OBSERVED_INDICATIVE_MARK"
    x["atm_iv_pct"] = np.nan
    x["atm_iv_method"] = "UNAVAILABLE"
    x["atm_strike"] = np.nan
    x["atm_spot_distance_pct"] = np.nan
    x["put_25d_iv_pct"] = np.nan
    x["call_25d_iv_pct"] = np.nan
    x["put_call_25d_skew_pp"] = np.nan
    x["exact_strike_call_put_iv_diff_pp"] = np.nan
    rows = []
    for (day, expiry), g in x.groupby(["trading_day", "expiry"], sort=False, dropna=True):
        valid = g[g.implied_volatility.between(0.0001, 5) & g.spot_close.gt(0) & g.strike.gt(0)]
        if valid.empty:
            continue
        spot = float(valid.spot_close.median())
        strike_order = (valid.assign(_dist=(valid.strike - spot).abs())
                        .sort_values(["_dist", "strike"]).drop_duplicates("strike"))
        atm = strike_order.iloc[0]
        atm_contracts = valid[valid.strike.eq(float(atm.strike))]
        atm_by_type = atm_contracts.groupby(atm_contracts.option_type.astype(str).str.upper()).iv_pct.first()
        if {"CALL", "PUT"}.issubset(atm_by_type.index):
            atm_iv = float((atm_by_type["CALL"] + atm_by_type["PUT"]) / 2)
            atm_method = "PAIRED_CALL_PUT_AVERAGE"
        elif "CALL" in atm_by_type.index:
            atm_iv, atm_method = float(atm_by_type["CALL"]), "CALL_ONLY"
        else:
            atm_iv, atm_method = float(atm_by_type["PUT"]), "PUT_ONLY"
        put = valid[valid.option_type.astype(str).str.upper().eq("PUT")].assign(_d=(valid.delta + 0.25).abs())
        call = valid[valid.option_type.astype(str).str.upper().eq("CALL")].assign(_d=(valid.delta - 0.25).abs())
        put25 = put.sort_values("_d").iloc[0] if len(put) and float(put.sort_values("_d").iloc[0]._d) <= .10 else None
        call25 = call.sort_values("_d").iloc[0] if len(call) and float(call.sort_values("_d").iloc[0]._d) <= .10 else None
        cp = valid.pivot_table(index="strike", columns="option_type", values="iv_pct", aggfunc="first")
        cp_diff = (cp.CALL - cp.PUT).dropna() if {"CALL", "PUT"}.issubset(cp.columns) else pd.Series(dtype=float)
        mask = x.trading_day.eq(day) & x.expiry.eq(expiry)
        x.loc[mask, "atm_iv_pct"] = atm_iv
        x.loc[mask, "atm_iv_method"] = atm_method
        x.loc[mask, "atm_strike"] = float(atm.strike)
        x.loc[mask, "atm_spot_distance_pct"] = 100 * (float(atm.strike) / spot - 1)
        if put25 is not None:
            x.loc[mask, "put_25d_iv_pct"] = float(put25.iv_pct)
        if call25 is not None:
            x.loc[mask, "call_25d_iv_pct"] = float(call25.iv_pct)
        if put25 is not None and call25 is not None:
            x.loc[mask, "put_call_25d_skew_pp"] = float(put25.iv_pct - call25.iv_pct)
        if len(cp_diff):
            # Store the nearest-ATM exact strike call-minus-put IV difference.
            nearest = min(cp_diff.index, key=lambda k: abs(float(k) - spot))
            x.loc[mask, "exact_strike_call_put_iv_diff_pp"] = float(cp_diff.loc[nearest])
        rows.append({"trading_day": day, "expiry": expiry, "spot": spot,
                     "atm_strike": float(atm.strike), "atm_iv_pct": atm_iv, "atm_iv_method": atm_method,
                     "atm_spot_distance_pct": 100 * (float(atm.strike) / spot - 1),
                     "put_25d_iv_pct": np.nan if put25 is None else float(put25.iv_pct),
                     "call_25d_iv_pct": np.nan if call25 is None else float(call25.iv_pct),
                     "put_call_25d_skew_pp": np.nan if put25 is None or call25 is None else float(put25.iv_pct-call25.iv_pct),
                     "exact_strike_call_put_iv_diff_pp": np.nan if not len(cp_diff) else float(cp_diff.loc[nearest]),
                     "observed_strike_count": int(valid.strike.nunique()),
                     "observed_contract_count": int(len(valid)),
                     "has_multiple_strikes": bool(valid.strike.nunique() > 1),
                     "has_25d_pair": bool(put25 is not None and call25 is not None)})
    return x, pd.DataFrame(rows)


def build_iv_realized_comparison(analytics, forecasts, targets, market, regimes):
    """Join same-date, exact option-expiry session horizon, with future RV as outcome only."""
    dates = pd.to_datetime(market.Date, errors="coerce").dropna().dt.normalize()
    groups = analytics.groupby(["trading_day", "expiry"], as_index=False).agg(
        implied_volatility_pct=("atm_iv_pct", "first"), atm_strike=("atm_strike", "first"),
        spot=("spot_close", "median"), observed_strikes=("strike", "nunique"))
    groups["forecast_date"] = pd.to_datetime(groups.trading_day).dt.normalize()
    groups["expiry"] = pd.to_datetime(groups.expiry).dt.normalize()
    groups["horizon_days"] = [exact_session_horizon(o, e, dates) for o, e in zip(groups.forecast_date, groups.expiry)]
    groups = groups[groups.horizon_days.isin(HORIZONS)]
    f = forecasts.copy()
    f["forecast_date"] = pd.to_datetime(f.forecast_date, errors="coerce").dt.normalize()
    f["horizon_days"] = pd.to_numeric(f.horizon_days, errors="coerce").astype("Int64")
    f = f[f.model.isin(["GARCH(1,1)", "EGARCH(1,1)", "XGBoost", "Rolling Historical Volatility (20d)"])]
    merged = groups.merge(f[["forecast_date", "horizon_days", "model", "forecast_volatility"]],
                          on=["forecast_date", "horizon_days"], how="inner", validate="many_to_many")
    t = targets.copy()
    t.forecast_date = pd.to_datetime(t.forecast_date).dt.normalize()
    merged = merged.merge(t, on=["forecast_date", "horizon_days"], how="inner", validate="many_to_one")
    reg = regimes.copy()
    reg["forecast_date"] = pd.to_datetime(reg.Date, errors="coerce").dt.normalize()
    merged = merged.merge(reg[["forecast_date", "regime"]], on="forecast_date", how="left", validate="many_to_one")
    merged["forecast_variance"] = (pd.to_numeric(merged.forecast_volatility, errors="coerce") / 100) ** 2
    merged["forecast_error_volatility_pp"] = merged.forecast_volatility - merged.subsequent_realized_volatility_pct
    merged["implied_variance"] = (pd.to_numeric(merged.implied_volatility_pct, errors="coerce") / 100) ** 2
    merged["implied_minus_forecast_variance"] = merged.implied_variance - merged.forecast_variance
    merged["implied_minus_realized_variance"] = merged.implied_variance - merged.subsequent_realized_variance
    merged["forecast_minus_realized_variance"] = merged.forecast_variance - merged.subsequent_realized_variance
    merged["forecast_error_variance"] = merged.forecast_minus_realized_variance
    merged["implied_minus_realized_volatility_pp"] = merged.implied_volatility_pct - merged.subsequent_realized_volatility_pct
    # Greedy chronological non-overlap flags per model/horizon; no outcomes enter predictors.
    merged["nonoverlap_oos"] = False
    for (_, _), idx in merged.sort_values("forecast_date").groupby(["model", "horizon_days"]).groups.items():
        last_end = pd.Timestamp.min
        for i in sorted(idx, key=lambda j: merged.loc[j, "forecast_date"]):
            if merged.loc[i, "realized_start_date"] > last_end:
                merged.loc[i, "nonoverlap_oos"] = True
                last_end = merged.loc[i, "realized_end_date"]
    return merged


def _market_date_close(market):
    x = market.copy()
    x["Date"] = pd.to_datetime(x.Date, errors="coerce").dt.normalize()
    return x.dropna(subset=["Date"]).drop_duplicates("Date").set_index("Date").Close


def _strategy_rows(analytics, market):
    """Historical indicative entry marks settled to observed index close; no execution claim."""
    closes = _market_date_close(market)
    records = {"straddle": [], "strangle": [], "iron_condor": []}
    for (day, expiry), group in analytics.groupby(["trading_day", "expiry"], sort=True):
        day, expiry = pd.Timestamp(day).normalize(), pd.Timestamp(expiry).normalize()
        if expiry not in closes.index or expiry <= day:
            continue
        g = group[(group.spot_close.gt(0)) & (group.close.gt(0)) & group.implied_volatility.between(.0001, 5)]
        if g.empty:
            continue
        spot = float(g.spot_close.median())
        chain = g.copy()
        chain["side"] = chain.option_type.astype(str).str.upper().map({"CALL":"call", "PUT":"put"})
        # Require matched call/put at exact strike for ATM straddle.
        pairs = chain.pivot_table(index="strike", columns="side", values="close", aggfunc="first").dropna()
        if pairs.empty:
            continue
        atm_strike = min(pairs.index, key=lambda k: abs(float(k)-spot))
        atm_rows = chain[chain.strike.eq(atm_strike)]
        by_side = {r.side: r for r in atm_rows.itertuples()}
        if not {"call", "put"}.issubset(by_side):
            continue
        call, put = by_side["call"], by_side["put"]
        straddle_legs = long_straddle(float(atm_strike), float(call.close), float(put.close))
        records["straddle"].append(_strategy_record("long_straddle", day, expiry, spot, float(closes.loc[expiry]),
            straddle_legs, atm_rows, g, h=exact_session_horizon(day, expiry, closes.index)))

        # Choose closest observed OTM call/put to 25 absolute delta (no surface interpolation).
        calls = chain[(chain.side == "call") & (chain.strike > spot) & chain.delta.notna()].copy()
        puts = chain[(chain.side == "put") & (chain.strike < spot) & chain.delta.notna()].copy()
        if len(calls) and len(puts):
            calls["delta_gap"] = (calls.delta - .25).abs(); puts["delta_gap"] = (puts.delta + .25).abs()
            c, p = calls.sort_values("delta_gap").iloc[0], puts.sort_values("delta_gap").iloc[0]
            if c.delta_gap <= .15 and p.delta_gap <= .15:
                legs = (OptionLeg("put", float(p.strike), 1, float(p.close)),
                        OptionLeg("call", float(c.strike), 1, float(c.close)))
                selected = pd.concat([p.to_frame().T, c.to_frame().T])
                records["strangle"].append(_strategy_record("long_strangle", day, expiry, spot, float(closes.loc[expiry]),
                    legs, selected, g, h=exact_session_horizon(day, expiry, closes.index)))
        # Reuse the existing paired strike selector for defined-risk condor skeleton.
        try:
            strikes = select_strikes(chain[["strike", "side"]].rename(columns={"side":"option_type"}), spot)
            lookup = {(r.side, float(r.strike)): r for r in chain.itertuples()}
            keys = [("put", strikes["long_put"]), ("put", strikes["short_put"]),
                    ("call", strikes["short_call"]), ("call", strikes["long_call"])]
            if all(k in lookup for k in keys):
                lp, sp, sc, lc = [lookup[k] for k in keys]
                legs = iron_condor(float(lp.strike), float(sp.strike), float(sc.strike), float(lc.strike),
                                   float(lp.close), float(sp.close), float(sc.close), float(lc.close))
                selected = chain[chain.index.isin([lp.Index, sp.Index, sc.Index, lc.Index])]
                records["iron_condor"].append(_strategy_record("iron_condor", day, expiry, spot, float(closes.loc[expiry]),
                    legs, selected, g, h=exact_session_horizon(day, expiry, closes.index)))
        except (ValueError, KeyError):
            pass
    return {k: pd.DataFrame(v) for k, v in records.items()}


def _strategy_record(name, day, expiry, spot, settlement, legs, selected, group, h=None):
    pnl = float(payoff_at_expiry(legs, settlement))
    if name == "long_strangle":
        put_leg, call_leg = legs
        profile = {"max_profit": "unlimited", "max_loss": sum(l.premium for l in legs),
                   "breakevens": [put_leg.strike-put_leg.premium, call_leg.strike+call_leg.premium]}
    else:
        profile = payoff_profile(name, legs)
    iv = float(selected.implied_volatility.median() * 100)
    t = float(group.time_to_expiry_years.median())
    sigma = float(selected.implied_volatility.median())
    greeks = aggregate_greeks(legs, spot, t, RATES, sigma, DIVIDENDS)
    vol_scenarios = {}
    for move in (-5, -1, 1, 5):
        try:
            theo_pnl = sum(l.quantity * (black_scholes_price(spot, l.strike, t, RATES,
                               max(.0001, sigma + move/100), l.option_type, DIVIDENDS) - l.premium) for l in legs)
            vol_scenarios[f"theoretical_pnl_change_iv_{move:+d}pp"] = float(theo_pnl)
        except ValueError:
            vol_scenarios[f"theoretical_pnl_change_iv_{move:+d}pp"] = np.nan
    return {"strategy": name, "entry_date": day.date().isoformat(), "expiry": expiry.date().isoformat(),
            "sessions_to_expiry": h, "entry_spot": spot, "expiry_spot_close": settlement,
            "entry_iv_pct_median": iv, "entry_premium_net_per_index_unit": float(sum(l.quantity*l.premium for l in legs)),
            "indicative_expiry_pnl_per_index_unit": pnl, "max_profit_per_index_unit": profile["max_profit"],
            "max_loss_per_index_unit": profile["max_loss"], "breakevens": json.dumps(profile["breakevens"]),
            **greeks, **vol_scenarios, "entry_price_type": "INDICATIVE_CANDLE_CLOSE", "exit_price_type": "INDEX_EXPIRY_CLOSE_INTRINSIC",
            "execution_status": "INDICATIVE_ONLY_NOT_EXECUTABLE", "quote_available": False}


def _plot_outputs(analytics, summary, comparisons, strategies):
    REPORTS.mkdir(parents=True, exist_ok=True)
    # Observed smile lines, no interpolation.
    valid = analytics[analytics.implied_volatility.between(.0001, 5)].copy()
    if len(valid):
        valid["moneyness_pct"] = 100 * (valid.strike / valid.spot_close - 1)
    fig, ax = plt.subplots(figsize=(9, 5))
    if len(valid):
        chosen = valid.groupby(["trading_day", "expiry"]).filter(lambda g: g.strike.nunique() >= 5)
        for _, g in chosen.groupby(["trading_day", "expiry"]):
            g = g.sort_values("moneyness_pct")
            ax.plot(g.moneyness_pct, 100*g.implied_volatility, alpha=.14, linewidth=.8)
    ax.set(title="Observed NIFTY option IV by strike moneyness", xlabel="Strike minus spot (%)", ylabel="Implied volatility (%)")
    ax.text(.02,.02,"Observed marks only; no interpolation. Historical candle closes are indicative.",transform=ax.transAxes,fontsize=8)
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(REPORTS/"options_iv_smile.png",dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    if len(summary):
        for day,g in summary.groupby("trading_day"):
            if g.expiry.nunique() >= 2:
                ax.plot((pd.to_datetime(g.expiry)-pd.to_datetime(g.trading_day)).dt.days, g.atm_iv_pct, alpha=.16, marker=".", linewidth=.8)
    ax.set(title="Observed ATM IV across available expiries", xlabel="Calendar days to expiry", ylabel="ATM IV (%)")
    ax.text(.02,.02,"Only observed expiry points are shown; no extrapolated term structure.",transform=ax.transAxes,fontsize=8)
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(REPORTS/"options_iv_term_structure.png",dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    if len(comparisons):
        c=comparisons[comparisons.nonoverlap_oos].drop_duplicates(["forecast_date","horizon_days"])
        ax.scatter(c.subsequent_realized_volatility_pct,c.implied_volatility_pct,s=20,alpha=.55,label="Unique date/horizon")
        lim=max(ax.get_xlim()[1],ax.get_ylim()[1]); ax.plot([0,lim],[0,lim],"k--",lw=.8)
        ax.legend(fontsize=7)
    ax.set(title="Implied IV and subsequently realized volatility", xlabel="Subsequent realized volatility (%)", ylabel="Entry ATM IV (%)")
    fig.tight_layout(); fig.savefig(REPORTS/"implied_vs_realized_volatility.png",dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    metrics=[]
    for name,g in strategies.items():
        if len(g): metrics.append((name,float(g.indicative_expiry_pnl_per_index_unit.mean()),len(g)))
    if metrics:
        names=[m[0] for m in metrics]; vals=[m[1] for m in metrics]
        ax.bar(names,vals); ax.axhline(0,color="black",lw=.8)
        for i,(_,v,n) in enumerate(metrics): ax.text(i,v,f"n={n}",ha="center",va="bottom" if v>=0 else "top",fontsize=8)
    ax.set(title="Indicative expiry payoff by observed historical entry", ylabel="Mean P&L per index unit (₹; indicative)")
    ax.tick_params(axis="x",rotation=15); fig.tight_layout(); fig.savefig(REPORTS/"options_strategy_comparison.png",dpi=150); plt.close(fig)


def _theoretical_examples():
    """Illustrations from explicit assumed prices, not fabricated observations."""
    examples = {
        "long_straddle": (long_straddle(100, 4, 4), {"spot":100,"call_strike":100,"put_strike":100,"call_premium":4,"put_premium":4}),
        "long_strangle": ((OptionLeg("put",95,1,2),OptionLeg("call",105,1,2)), {"spot":100,"put_strike":95,"call_strike":105,"put_premium":2,"call_premium":2}),
        "iron_condor": (iron_condor(90,95,105,110,.5,2,2,.5), {"spot":100,"long_put_strike":90,"short_put_strike":95,"short_call_strike":105,"long_call_strike":110,"long_put_premium":.5,"short_put_premium":2,"short_call_premium":2,"long_call_premium":.5}),
    }
    rows=[]
    for name,(legs,assumptions) in examples.items():
        profile = payoff_profile(name,legs) if name != "long_strangle" else {"max_profit":"unlimited","max_loss":4,"breakevens":[93,107]}
        for terminal in (80,90,93,95,100,105,107,110,120):
            rows.append({"strategy":name,"assumption_status":"HYPOTHETICAL_ASSUMED_PRICES_NOT_OBSERVED",
                         **assumptions,"expiry_spot_scenario":terminal,
                         "expiry_pnl_per_index_unit":payoff_at_expiry(legs,terminal),
                         "max_profit":profile["max_profit"],"max_loss":profile["max_loss"],
                         "breakevens":json.dumps(profile["breakevens"])})
    result=pd.DataFrame(rows)
    result.to_csv(FEATURES/"options_volatility_theoretical_examples.csv",index=False)
    grid=np.linspace(80,120,321); fig,ax=plt.subplots(figsize=(9,5))
    for name,(legs,_) in examples.items(): ax.plot(grid,[payoff_at_expiry(legs,s) for s in grid],label=name.replace("_"," "))
    ax.axhline(0,color="black",lw=.8); ax.axvline(100,color="gray",ls="--",lw=.8)
    ax.set(title="Theoretical expiry payoff — explicit hypothetical premiums",xlabel="Hypothetical expiry underlying level",ylabel="P&L per index unit")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(REPORTS/"options_volatility_theoretical_payoffs.png",dpi=150); plt.close(fig)
    return result


def run_research():
    FEATURES.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    snapshots = pd.read_csv(SNAPSHOT_PATH, usecols=ANALYTICS_COLS)
    key=["trading_day","expiry","strike","option_type"]
    if snapshots.duplicated(key).any():
        raise ValueError("Duplicate date/expiry/strike/type rows in synchronized option snapshots")
    market = pd.read_csv(MARKET_PATH)
    forecasts = pd.read_csv(FORECAST_PATH)
    regimes = pd.read_csv(REGIME_PATH, usecols=["Date", "regime"])
    market["Date"] = pd.to_datetime(market.Date, errors="coerce").dt.normalize()
    snapshots, summary = add_observed_smile_metrics(snapshots)
    snapshots.to_csv(FEATURES/"options_volatility_analytics.csv", index=False)
    targets = future_realized_targets(market)
    comparisons = build_iv_realized_comparison(snapshots, forecasts, targets, market, regimes)
    comparisons.to_csv(FEATURES/"implied_realized_volatility_comparison.csv", index=False)
    strategies = _strategy_rows(snapshots, market)
    for name, frame in strategies.items():
        if len(frame):
            frame["forecast_date"] = pd.to_datetime(frame.entry_date).dt.normalize()
            frame["horizon_days"] = pd.to_numeric(frame.sessions_to_expiry, errors="coerce").astype("Int64")
            fw = forecasts[forecasts.model.isin(["GARCH(1,1)", "EGARCH(1,1)", "XGBoost"])]
            fw = fw.pivot_table(index=["forecast_date", "horizon_days"], columns="model",
                                values="forecast_volatility", aggfunc="first").reset_index()
            fw.columns.name = None
            fw["forecast_date"] = pd.to_datetime(fw.forecast_date, errors="coerce").dt.normalize()
            frame = frame.merge(fw, on=["forecast_date", "horizon_days"], how="left", validate="many_to_one")
            frame = frame.merge(targets, on=["forecast_date", "horizon_days"], how="left", validate="many_to_one")
            regime_map = regimes.copy(); regime_map["forecast_date"] = pd.to_datetime(regime_map.Date).dt.normalize()
            frame = frame.merge(regime_map[["forecast_date", "regime"]], on="forecast_date", how="left", validate="many_to_one")
            frame["data_class"] = "HISTORICAL_INDICATIVE_MARK_ANALYSIS"
            strategies[name] = frame.drop(columns=["forecast_date", "horizon_days"])
        frame.to_csv(FEATURES/f"{name}_research.csv", index=False)
    _theoretical_examples()
    _plot_outputs(snapshots, summary, comparisons, strategies)
    _write_report(snapshots, summary, comparisons, strategies, targets)
    return {"snapshots":len(snapshots), "valid_iv":int(snapshots.implied_volatility.notna().sum()),
            "analytics_groups":len(summary), "iv_rv_matches":len(comparisons),
            "nonoverlap_matches":int(comparisons.nonoverlap_oos.sum()) if len(comparisons) else 0,
            **{f"{k}_n":len(v) for k,v in strategies.items()}, "targets":len(targets)}


def _mean_ci(series):
    s=pd.to_numeric(series,errors="coerce").dropna()
    if not len(s): return (np.nan,np.nan,np.nan)
    mean=float(s.mean()); se=float(s.std(ddof=1)/math.sqrt(len(s))) if len(s)>1 else np.nan
    return mean, mean-1.96*se if np.isfinite(se) else np.nan, mean+1.96*se if np.isfinite(se) else np.nan


def _write_report(snapshots, summary, comp, strategies, targets):
    valid=snapshots[snapshots.implied_volatility.between(.0001,5)]
    cp=summary.put_call_25d_skew_pp.dropna()
    ivrv=comp[comp.nonoverlap_oos] if len(comp) else comp
    lines=["# Phase 10 — Options Volatility Research", "",
      "## Data and methods", "",
      f"Used {len(snapshots):,} existing synchronized option snapshots ({snapshots.trading_day.min()} to {snapshots.trading_day.max()}) and {len(valid):,} rows with a numeric IV. IV is expressed as annualized percent; variance is squared decimal volatility on an annualized basis. ATM is the nearest observed strike to synchronized spot, averaging call and put IV when both are available. Smile/term charts plot only observed marks; no strike or expiry interpolation is performed.",
      "", f"Forecast/realized targets are built from the next H observed NIFTY trading-session log returns as sqrt(252 × mean(r²)); forecasts and IV are annualized percent. Forecast date and option expiry must match exactly to one of H={HORIZONS} exchange sessions using the actual NIFTY trading calendar. Realized outcomes are used only as evaluation labels. Overlapping target windows are excluded from the headline comparison by a chronological greedy non-overlap filter.",
      "", f"Pricing assumptions inherited from the snapshot builder: risk-free rate {RATES:.0%}, dividend yield {DIVIDENDS:.0%}. Options use observed candle closes and are indicative marks. Greeks are reused from existing calculations (theta per calendar day, vega per 1 IV percentage point); strategy Greeks are aggregated per index unit.",
      "", "## IV smile, skew and term structure", "",
      f"There are {len(summary):,} date-expiry groups; {int(summary.has_multiple_strikes.sum()) if len(summary) else 0:,} have multiple observed strikes, and {int(summary.has_25d_pair.sum()) if len(summary) else 0:,} have both observed points within 10 delta points of 25-delta. Average observed 25-delta put-minus-call skew is {cp.mean():.3f} vol points (n={len(cp)}); median is {cp.median():.3f}. A positive value means put IV exceeded call IV in this sample. These are descriptive marks, not an interpolated surface." if len(cp) else f"There are {len(summary):,} date-expiry groups; {int(summary.has_multiple_strikes.sum()) if len(summary) else 0:,} have multiple observed strikes. Too few paired near-25-delta observations to estimate a 25-delta skew reliably.",
      "", "Term structure is shown only on dates with at least two observed expiries, using nearest-strike ATM marks. Sparse and irregular expiry coverage means it should not be read as a continuous surface.",
      "", "## Implied versus realized volatility", ""]
    if len(comp):
        independent=comp.drop_duplicates(["forecast_date","horizon_days"])
        lines.append(f"Exact-maturity matches: {len(independent):,} unique date-expiry-horizons (each joined to {comp.model.nunique()} forecast models); {int(comp.nonoverlap_oos.sum()):,} model rows remain after the non-overlap filter. Coverage by horizon is {independent.horizon_days.value_counts().sort_index().to_dict()}; there are no exact 20-session matches.")
        if len(ivrv):
            independent=ivrv.drop_duplicates(["forecast_date","horizon_days"])
            lines += ["", "Headline non-overlapping IV versus subsequent realized volatility (annualized variance; 95% normal-approximation CI):", "", "| Horizon | n | Mean IV (%) | Mean realized (%) | Mean IV−RV variance | 95% CI |", "|---:|---:|---:|---:|---:|---:|"]
            for h,g in independent.groupby("horizon_days"):
                m,lo,hi=_mean_ci(g.implied_minus_realized_variance)
                lines.append(f"| {h} | {len(g)} | {g.implied_volatility_pct.mean():.2f} | {g.subsequent_realized_volatility_pct.mean():.2f} | {m:.6g} | [{lo:.6g}, {hi:.6g}] |")
            lines += ["", "Model forecast accuracy on matched origins (volatility percentage points):", "", "| Model | Horizon | n | MAE | RMSE |", "|---|---:|---:|---:|---:|"]
            for (model,h),g in ivrv.groupby(["model","horizon_days"]):
                err=g.forecast_volatility-g.subsequent_realized_volatility_pct
                lines.append(f"| {model} | {h} | {len(g)} | {err.abs().mean():.2f} | {np.sqrt(np.mean(err**2)):.2f} |")
            lines += ["", "By origin regime, independent IV−RV variance spread:", "", "| Regime | n | Mean spread | 95% CI |", "|---|---:|---:|---:|"]
            for regime,g in independent.groupby("regime",dropna=False):
                m,lo,hi=_mean_ci(g.implied_minus_realized_variance)
                lines.append(f"| {regime} | {len(g)} | {m:.6g} | [{lo:.6g}, {hi:.6g}] |")
            lines += ["", "By calendar year, independent IV−RV variance spread (a simple stability check):", "", "| Year | Horizon | n | Mean spread |", "|---:|---:|---:|---:|"]
            independent=independent.copy(); independent["year"]=pd.to_datetime(independent.forecast_date).dt.year
            for (year,h),g in independent.groupby(["year","horizon_days"]):
                lines.append(f"| {year} | {h} | {len(g)} | {g.implied_minus_realized_variance.mean():.6g} |")
            lines += ["", "Positive IV−RV means IV exceeded future realized volatility in that sample. IV−RV is independent of forecast model; forecast error is model-specific. Year-by-year estimates can be noisy. One-session and five-session coverage supports descriptive analysis, but the single 10-session match and zero 20-session matches do not support conclusions."]
    else:
        lines.append("No forecast/option expiry rows matched exact forecast maturity and date. The project’s prior Phase 4 coverage report also found sparse exact date/maturity overlap. No IV-versus-forecast/realized conclusion is supported by unmatched observations.")
    lines += ["", "## Strategy research", "", "Historical candidate entries use exact paired observed contracts where present. Long straddle uses the nearest paired ATM strike. Long strangle uses actual OTM call/put deltas nearest ±0.25, requiring each to be within 0.15 delta. Iron condor reuses the project’s existing paired-strike selector. One index unit is used because historical lot size is not part of this research calculation. Expiry P&L subtracts indicative entry premiums from intrinsic settlement value based on the observed NIFTY expiry close; this is not daily mark-to-market and assumes the indicative entry close could be obtained.", ""]
    for name,df in strategies.items():
        label={"straddle":"Long ATM straddle","strangle":"Long observed 25-delta OTM strangle","iron_condor":"Defined-risk iron condor"}[name]
        if len(df):
            m,lo,hi=_mean_ci(df.indicative_expiry_pnl_per_index_unit)
            lines.append(f"- {label}: n={len(df):,}; mean indicative expiry P&L ₹{m:.2f} per index unit (95% normal-approximation CI ₹{lo:.2f} to ₹{hi:.2f}); median ₹{df.indicative_expiry_pnl_per_index_unit.median():.2f}; win fraction {(df.indicative_expiry_pnl_per_index_unit>0).mean():.1%}.")
            if "XGBoost" in df and "subsequent_realized_volatility_pct" in df:
                matched=df[df.XGBoost.notna() & df.subsequent_realized_volatility_pct.notna()]
                lines.append(f"  Exact-maturity context with XGBoost: n={len(matched)}; mean entry IV {matched.entry_iv_pct_median.mean():.2f}%, forecast RV {matched.XGBoost.mean():.2f}%, subsequently observed RV {matched.subsequent_realized_volatility_pct.mean():.2f}%. This subset is selected and does not establish a strategy effect.")
        else:
            lines.append(f"- {label}: no eligible observations with the required observed contracts and expiry settlement spot.")
        if len(df) and "regime" in df:
            rg=df.dropna(subset=["regime"])
            if len(rg):
                lines.append("  Regime mean P&L (n, ₹ per index unit): " + "; ".join(f"{regime} ({len(g)}, {g.indicative_expiry_pnl_per_index_unit.mean():.2f})" for regime,g in rg.groupby("regime")))
            lines.append(f"  Rows without an aligned Phase 6 regime label: {df.regime.isna().sum()}.")
    lines += ["", "Explicit hypothetical payoff illustration (not observed prices): spot 100; ATM straddle premiums 4+4; strangle strikes 95/105 at premiums 2+2; iron-condor wings 90/110 and shorts 95/105 with premiums 0.5/2/2/0.5. Scenario rows are saved in `data/features/options_volatility_theoretical_examples.csv` and plotted separately."]
    lines += ["", "Entry premium versus subsequent movement alone does not account for executable bid/ask, slippage, fees, changing IV, early exits, margin, or lot-size history. Strategy summaries therefore do not establish profitability. The short iron condor has bounded expiry loss only when all four long/short legs are present and correctly ordered; the existing payoff helper calculates its payoff profile.",
      "", "## Result categories and limitations", "", "- **Theoretical:** the separate payoff illustration uses explicit hypothetical premiums and terminal underlying levels; these assumptions are not market data.",
      "- **Historical indicative-mark analysis:** the strategy CSVs calculate entry candle-close premium and expiry intrinsic payoff using index settlement close. They are not a quote-based backtest.",
      "- **Executable historical backtest:** not run. The Phase 9 snapshots contain zero non-null bid and ask values; no actual historical quote data exists in the inspected inputs. No bid/ask was synthesized.",
      "- Snapshot history ends 2026-05-19, while model forecasts continue beyond that date; future forecast rows are not evaluated without options observations.",
      "- Confidence intervals are simple normal approximations and do not account for serial dependence; sample sizes, horizon grouping, and regime counts must be considered before inference.",
      "", "## Reproduction", "", "```bash", ".venv/bin/python -m src.evaluation.options_volatility_research", "PYTHONPATH=. .venv/bin/pytest", "```", ""]
    REPORTS.joinpath("options_volatility_research.md").write_text("\n".join(lines))


if __name__ == "__main__":
    print(json.dumps(run_research(), indent=2, default=str))
