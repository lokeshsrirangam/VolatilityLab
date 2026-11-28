"""Payoff and risk helpers for defined options strategy research.

Payoff functions are independent of the historical data/backtest layer. Prices
and premiums are per underlying unit; apply lot_size when sizing a contract.
"""

from dataclasses import dataclass
from typing import Iterable

from src.pricing.black_scholes import calculate_greeks
import pandas as pd


@dataclass(frozen=True)
class OptionLeg:
    option_type: str
    strike: float
    quantity: int
    premium: float

    def __post_init__(self):
        if self.option_type not in {"call", "put"}:
            raise ValueError("option_type must be call or put")
        if self.strike <= 0 or self.premium < 0 or self.quantity == 0:
            raise ValueError("strike must be positive, premium nonnegative, quantity nonzero")


def payoff_at_expiry(legs: Iterable[OptionLeg], spot_at_expiry: float, lot_size: int = 1) -> float:
    """Net expiry P&L, including entry premiums, per complete lot bundle."""
    if spot_at_expiry < 0 or lot_size <= 0:
        raise ValueError("spot_at_expiry must be nonnegative and lot_size positive")
    pnl = 0.0
    for leg in legs:
        intrinsic = max(spot_at_expiry - leg.strike, 0.0) if leg.option_type == "call" else max(leg.strike - spot_at_expiry, 0.0)
        pnl += leg.quantity * (intrinsic - leg.premium) * lot_size
    return float(pnl)


def long_call(strike: float, premium: float):
    return (OptionLeg("call", strike, 1, premium),)


def long_put(strike: float, premium: float):
    return (OptionLeg("put", strike, 1, premium),)


def long_straddle(strike: float, call_premium: float, put_premium: float):
    return (OptionLeg("call", strike, 1, call_premium), OptionLeg("put", strike, 1, put_premium))


def long_strangle(put_strike: float, call_strike: float, put_premium: float, call_premium: float):
    """Long OTM put and call with ordered strikes."""
    if not 0 < put_strike < call_strike:
        raise ValueError("Long-strangle strikes must satisfy 0 < put_strike < call_strike")
    return (OptionLeg("put", put_strike, 1, put_premium),
            OptionLeg("call", call_strike, 1, call_premium))


def bull_call_spread(long_strike: float, short_strike: float, long_premium: float, short_premium: float):
    """Defined-risk call debit spread; long strike must be below short strike."""
    if not 0 < long_strike < short_strike:
        raise ValueError("Bull call spread requires long_strike < short_strike")
    return (OptionLeg("call", long_strike, 1, long_premium),
            OptionLeg("call", short_strike, -1, short_premium))


def bear_put_spread(long_strike: float, short_strike: float, long_premium: float, short_premium: float):
    """Defined-risk put debit spread; long strike must be above short strike."""
    if not 0 < short_strike < long_strike:
        raise ValueError("Bear put spread requires long_strike > short_strike")
    return (OptionLeg("put", long_strike, 1, long_premium),
            OptionLeg("put", short_strike, -1, short_premium))


def iron_condor(long_put_strike: float, short_put_strike: float, short_call_strike: float,
                long_call_strike: float, long_put_premium: float, short_put_premium: float,
                short_call_premium: float, long_call_premium: float):
    """Defined-risk short iron condor; strikes must be strictly ordered."""
    if not long_put_strike < short_put_strike < short_call_strike < long_call_strike:
        raise ValueError("Iron-condor strikes must be strictly ordered")
    return (
        OptionLeg("put", long_put_strike, 1, long_put_premium),
        OptionLeg("put", short_put_strike, -1, short_put_premium),
        OptionLeg("call", short_call_strike, -1, short_call_premium),
        OptionLeg("call", long_call_strike, 1, long_call_premium),
    )


def payoff_profile(strategy: str, legs: Iterable[OptionLeg]):
    """Return theoretical max profit/loss and breakevens where closed-form."""
    legs = tuple(legs)
    debit = sum(leg.quantity * leg.premium for leg in legs)
    if strategy in {"long_call", "long_put", "long_straddle", "long_strangle"}:
        max_loss = max(debit, 0.0)
        if strategy == "long_call":
            k, p = legs[0].strike, legs[0].premium
            return {"max_profit": "unlimited", "max_loss": max_loss, "breakevens": [k + p]}
        if strategy == "long_put":
            k, p = legs[0].strike, legs[0].premium
            return {"max_profit": max(k - p, 0.0), "max_loss": max_loss, "breakevens": [k - p]}
        if strategy == "long_strangle":
            put_leg = next(leg for leg in legs if leg.option_type == "put")
            call_leg = next(leg for leg in legs if leg.option_type == "call")
            return {"max_profit": "unlimited", "max_loss": max_loss,
                    "breakevens": [put_leg.strike-put_leg.premium, call_leg.strike+call_leg.premium]}
        k, premium = legs[0].strike, sum(leg.premium for leg in legs)
        return {"max_profit": "unlimited", "max_loss": max_loss,
                "breakevens": [k - premium, k + premium]}
    if strategy == "iron_condor":
        lp, sp, sc, lc = legs
        credit = -debit
        max_loss = max(sp.strike - lp.strike, lc.strike - sc.strike) - credit
        return {"max_profit": credit, "max_loss": max_loss,
                "breakevens": [sp.strike - credit, sc.strike + credit]}
    if strategy in {"bull_call_spread", "bear_put_spread"}:
        long_leg = next(leg for leg in legs if leg.quantity > 0)
        short_leg = next(leg for leg in legs if leg.quantity < 0)
        debit = long_leg.premium - short_leg.premium
        width = abs(long_leg.strike-short_leg.strike)
        if strategy == "bull_call_spread":
            return {"max_profit": max(width-debit, 0.0), "max_loss": max(debit, 0.0),
                    "breakevens": [long_leg.strike+debit]}
        return {"max_profit": max(width-debit, 0.0), "max_loss": max(debit, 0.0),
                "breakevens": [long_leg.strike-debit]}
    raise ValueError(f"Unknown strategy: {strategy}")


def aggregate_greeks(legs, spot, time_years, rate, sigma, dividend_yield=0.0,
                     lot_size=1, contracts=1):
    """Aggregate signed Greeks; vega/rho are per 1 percentage-point move."""
    if contracts <= 0 or lot_size <= 0:
        raise ValueError("contracts and lot_size must be positive")
    total = {"delta": 0.0, "gamma": 0.0, "theta_per_day": 0.0,
             "vega_per_1pct": 0.0, "rho_per_1pct": 0.0}
    for leg in legs:
        greeks = calculate_greeks(spot, leg.strike, time_years, rate, sigma, dividend_yield)[leg.option_type]
        scale = leg.quantity * contracts * lot_size
        for key in total:
            total[key] += scale * float(greeks[key])
    return total


def select_expiry(expiries, origin_date, target_sessions, trading_dates=None):
    """Choose nearest observed future expiry using the provided trading calendar."""
    if target_sessions <= 0:
        raise ValueError("target_sessions must be positive")
    origin = pd.Timestamp(origin_date).normalize()
    candidates = sorted(pd.Timestamp(value).normalize() for value in expiries
                        if pd.Timestamp(value).normalize() > origin)
    if not candidates:
        raise ValueError("No future expiry is available")
    if trading_dates is None:
        raise ValueError("trading_dates are required to map session horizon without holiday assumptions")
    calendar = sorted(pd.Timestamp(value).normalize() for value in trading_dates
                      if pd.Timestamp(value).normalize() > origin)
    if len(calendar) < target_sessions:
        raise ValueError("Trading calendar does not cover the target horizon")
    target = calendar[target_sessions - 1]
    return min(candidates, key=lambda value: (abs(value - target), value))


def select_strikes(chain, spot):
    """Select ATM call/put and a paired four-strike iron-condor skeleton."""
    required = {"strike", "option_type"}
    if required - set(chain.columns) or spot <= 0:
        raise ValueError("chain requires strike/option_type and spot must be positive")
    values = chain[["strike", "option_type"]].dropna().copy()
    values["option_type"] = values.option_type.astype(str).str.lower()
    pairs = values[values.option_type.isin(["call", "put"])].groupby("strike").option_type.agg(set)
    strikes = sorted(float(k) for k, types in pairs.items() if {"call", "put"}.issubset(types))
    if len(strikes) < 4:
        raise ValueError("At least four paired strikes are required")
    atm_idx = min(range(len(strikes)), key=lambda i: (abs(strikes[i] - spot), strikes[i]))
    if atm_idx < 1 or atm_idx > len(strikes) - 3:
        raise ValueError("Paired strike grid does not provide wings on both sides")
    return {"atm": strikes[atm_idx], "long_put": strikes[atm_idx - 2],
            "short_put": strikes[atm_idx - 1], "short_call": strikes[atm_idx + 1],
            "long_call": strikes[atm_idx + 2]}


def contracts_for_risk(max_loss_per_unit, capital, risk_fraction=0.01, lot_size=1):
    """Integer sizing from per-unit max loss, capital budget, and contract lot."""
    if max_loss_per_unit <= 0 or capital <= 0 or lot_size <= 0 or not 0 < risk_fraction <= 1:
        raise ValueError("Positive loss/capital/lot size and risk_fraction in (0, 1] required")
    import math
    return math.floor(capital * risk_fraction / (max_loss_per_unit * lot_size))
