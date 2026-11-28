import numpy as np
import pandas as pd
import pytest

from src.pricing.black_scholes import black_scholes_price, calculate_greeks
from src.strategies.options_payoffs import (
    OptionLeg, payoff_at_expiry, payoff_profile, long_call, long_put,
    long_straddle, iron_condor, aggregate_greeks, select_expiry,
    select_strikes, contracts_for_risk,
)
from src.backtesting.options_execution import (
    simulate_round_trip, ExecutionCosts, mark_to_market_positions, performance_metrics,
)


def test_long_option_and_straddle_payoffs():
    call = long_call(100, 7)
    put = long_put(100, 5)
    straddle = long_straddle(100, 7, 5)
    assert payoff_at_expiry(call, 120) == 13
    assert payoff_at_expiry(call, 90) == -7
    assert payoff_at_expiry(put, 80) == 15
    assert payoff_at_expiry(straddle, 100) == -12
    assert payoff_profile("long_straddle", straddle)["breakevens"] == [88, 112]
    assert payoff_profile("long_straddle", straddle)["max_loss"] == 12


def test_iron_condor_risk_and_shape():
    legs = iron_condor(90, 95, 105, 110, 1, 3, 3, 1)
    profile = payoff_profile("iron_condor", legs)
    assert profile == {"max_profit": 4, "max_loss": 1, "breakevens": [91, 109]}
    assert payoff_at_expiry(legs, 100) == 4
    assert payoff_at_expiry(legs, 90) == -1
    assert payoff_at_expiry(legs, 120) == -1
    with pytest.raises(ValueError):
        iron_condor(95, 90, 105, 110, 1, 3, 3, 1)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_black_scholes_greeks_match_finite_differences(option_type):
    S, K, T, r, sigma, q = 100.0, 103.0, 0.4, 0.03, 0.24, 0.01
    greeks = calculate_greeks(S, K, T, r, sigma, q)[option_type]
    price = lambda s=S, t=T, rate=r, vol=sigma: black_scholes_price(s, K, t, rate, vol, option_type, q)
    h = 0.01
    delta = (price(s=S + h) - price(s=S - h)) / (2 * h)
    gamma = (price(s=S + h) - 2 * price() + price(s=S - h)) / h**2
    vega_1pct = (price(vol=sigma + 0.01) - price(vol=sigma - 0.01)) / 2
    rho_1pct = (price(rate=r + 0.01) - price(rate=r - 0.01)) / 2
    theta_per_day = price(t=T - 1 / 365) - price(t=T)
    assert greeks["delta"] == pytest.approx(delta, abs=1e-5)
    assert greeks["gamma"] == pytest.approx(gamma, abs=1e-5)
    assert greeks["vega_per_1pct"] == pytest.approx(vega_1pct, abs=1e-4)
    assert greeks["rho_per_1pct"] == pytest.approx(rho_1pct, abs=1e-4)
    assert greeks["theta_per_day"] == pytest.approx(theta_per_day, abs=2e-4)


def test_strategy_greeks_signed_and_scaled():
    legs = (OptionLeg("call", 100, 1, 4), OptionLeg("call", 110, -1, 1))
    one = aggregate_greeks(legs, 100, 0.25, 0.03, 0.2)
    two = aggregate_greeks(legs, 100, 0.25, 0.03, 0.2, lot_size=25, contracts=2)
    assert two["delta"] == pytest.approx(one["delta"] * 50)
    assert two["gamma"] == pytest.approx(one["gamma"] * 50)


def test_expiry_strikes_and_position_sizing():
    calendar = ["2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]
    assert select_expiry(["2025-01-02", "2025-01-09"], "2024-12-30", 5, calendar) == pd.Timestamp("2025-01-09")
    with pytest.raises(ValueError):
        select_expiry(["2024-12-26"], "2024-12-30", 1, calendar)
    chain = pd.DataFrame({"strike": [90, 90, 95, 95, 100, 100, 105, 105, 110, 110],
                          "option_type": ["put", "call"] * 5})
    assert select_strikes(chain, 101) == {"atm": 100.0, "long_put": 90.0, "short_put": 95.0,
                                         "short_call": 105.0, "long_call": 110.0}
    assert contracts_for_risk(100, 1_000_000, 0.01, lot_size=50) == 2


def test_execution_refuses_candle_closes_and_applies_costs():
    with pytest.raises(ValueError, match="bid/ask"):
        simulate_round_trip({"timestamp": "2025-01-01", "close": 10, "side": "long"},
                            {"timestamp": "2025-01-02", "close": 12, "side": "long"}, 1, 50)
    result = simulate_round_trip(
        {"timestamp": "2025-01-01 09:15", "bid": 9.5, "ask": 10, "side": "long"},
        {"timestamp": "2025-01-02 15:25", "bid": 12, "ask": 12.5, "side": "long"},
        1, 50, ExecutionCosts(brokerage_per_order=20, slippage_per_unit=0.1),
    )
    assert result["gross_pnl"] == 100
    assert result["transaction_cost"] == pytest.approx(50)
    assert result["net_pnl"] == pytest.approx(50)


def test_daily_mark_to_market_uses_bid_ask_and_tracks_margin():
    positions = pd.DataFrame([{
        "trade_id": "T1", "strategy": "long_call", "contract_id": "C100",
        "quantity": 1, "lot_size": 50, "entry_timestamp": "2025-01-01 09:15",
        "exit_timestamp": "2025-01-03 15:25", "margin_required": 0,
    }])
    quotes = pd.DataFrame([
        ["2025-01-01 09:15", "C100", 9.5, 10.0],
        ["2025-01-02 15:25", "C100", 12.0, 12.5],
        ["2025-01-03 15:25", "C100", 13.0, 13.5],
    ], columns=["timestamp", "contract_id", "bid", "ask"])
    result = mark_to_market_positions(positions, quotes, 100_000,
                                      ExecutionCosts(brokerage_per_order=5), max_mark_age=pd.Timedelta(days=1))
    assert result.net_pnl.tolist() == pytest.approx([-30, 125, 45])
    assert result.equity.tolist() == pytest.approx([99_970, 100_095, 100_140])
    assert result.exposure_legs.tolist() == [1, 1, 0]
    assert result.margin.tolist() == [0, 0, 0]


def test_performance_metrics_are_net_and_capital_aware():
    pnl = pd.Series([-100.0, 50.0], index=pd.to_datetime(["2025-01-01", "2025-01-02"]))
    metrics = performance_metrics(pnl, 1000, trades=[100, -50], periods_per_year=2,
                                  exposure_fraction=0.5, turnover=300)
    assert metrics["total_return"] == pytest.approx(-0.05)
    assert metrics["max_drawdown"] == pytest.approx(-0.10)
    assert metrics["win_rate"] == pytest.approx(0.5)
    assert metrics["profit_factor"] == pytest.approx(2)
    assert metrics["exposure"] == pytest.approx(0.5)
    assert metrics["turnover"] == pytest.approx(300)
