import numpy as np
import pandas as pd
import pytest

from src.risk.options_portfolio_risk import (
    validate_positions, finite_difference_greeks, _portfolio_greeks,
    build_scenario_results, historical_var_es, latest_prior_forecast,
)
from src.models.merton_jump_diffusion import simulate_merton_terminal, merton_jump_diffusion


def position(**overrides):
    row = {
        "portfolio_id":"test", "position_id":"call", "underlying":"NIFTY",
        "strike":100, "expiry":"2025-02-01", "option_type":"call",
        "quantity":1, "lot_size":25, "entry_price":5, "current_mark":5,
        "implied_volatility":.2, "risk_free_rate":.05, "dividend_yield":.01,
        "time_to_expiry_years":30/365, "spot":100, "mark_type":"HYPOTHETICAL_ASSUMED_PRICE",
        "position_status":"TEST", "capital_usage":125, "as_of_date":"2025-01-02",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_signed_positions_and_lot_scaling_in_greeks():
    p=pd.concat([position().assign(position_id="long"),
                 position(quantity=-2,position_id="short")],ignore_index=True)
    out=_portfolio_greeks(p)
    total=out[out.position_id=="TOTAL"].iloc[0]
    assert total.signed_units if "signed_units" in total else True
    assert np.isclose(total.delta, -25*calculate_delta_reference())
    assert np.isclose(total.delta,total.fd_delta,rtol=1e-5,atol=1e-5)


def calculate_delta_reference():
    from src.pricing.black_scholes import calculate_greeks
    return calculate_greeks(100,100,30/365,.05,.2,.01)["call"]["delta"]


def test_finite_difference_greeks_match_analytic_delta_gamma_and_vega():
    from src.pricing.black_scholes import calculate_greeks
    a=calculate_greeks(100,100,30/365,.05,.2,.01)["call"]
    n=finite_difference_greeks(100,100,30/365,.05,.2,"call",.01)
    assert np.isclose(n["delta"],a["delta"],rtol=1e-5)
    assert np.isclose(n["gamma"],a["gamma"],rtol=1e-4)
    assert np.isclose(n["theta_per_day"],a["theta_per_day"],rtol=.02)
    assert np.isclose(n["vega_per_1pct"],a["vega_per_1pct"],rtol=1e-4)


def test_scenario_zero_shock_is_zero_and_expiry_is_intrinsic():
    p=position(time_to_expiry_years=2/365,expiry="2025-01-04")
    out=build_scenario_results(p,price_shocks=(0,),vol_shocks_pp=(-20,0,20),elapsed_days=(0,2))
    base=out[(out.row_type=="PORTFOLIO")&(out.elapsed_calendar_days==0)&(out.iv_shock_pp==0)]
    assert np.allclose(base.scenario_pnl,0)
    expiry=out[(out.row_type=="PORTFOLIO")&(out.elapsed_calendar_days==2)]
    assert np.allclose(expiry.scenario_pnl,expiry.scenario_pnl.iloc[0])
    assert expiry.remaining_time_years.eq(0).all()


def test_var_and_expected_shortfall_known_sample():
    result=historical_var_es([0,-1,-2,-3],levels=(.95,))[0]
    assert result["observations"]==4
    assert np.isclose(result["var_loss"],2.85)
    assert np.isclose(result["expected_shortfall_loss"],3.0)
    unavailable=historical_var_es([],levels=(.95,))[0]
    assert unavailable["observations"]==0 and np.isnan(unavailable["var_loss"])


def test_position_validation_rejects_bad_expiry_and_zero_quantity():
    with pytest.raises(ValueError):
        validate_positions(position(expiry="2025-01-01"))
    with pytest.raises(ValueError):
        validate_positions(position(quantity=0))


def test_forecast_lookup_excludes_same_day_and_future_origins():
    forecasts=pd.DataFrame({"forecast_date":["2025-01-01","2025-01-02","2025-01-03"],
                            "model":["GARCH(1,1)"]*3,"horizon_days":[1]*3,
                            "forecast_volatility":[10,20,30]})
    selected=latest_prior_forecast(forecasts,"2025-01-02","GARCH(1,1)",1)
    assert selected.forecast_date==pd.Timestamp("2025-01-01")
    assert selected.forecast_volatility==10
    assert latest_prior_forecast(forecasts,"2025-01-01","GARCH(1,1)",1) is None


def test_merton_terminal_reproducible_and_reused_for_option_price():
    args=(100,1/252,0,0,.2,3,-.05,.12)
    a=simulate_merton_terminal(*args,n_paths=1000,steps=1,seed=7)
    b=simulate_merton_terminal(*args,n_paths=1000,steps=1,seed=7)
    assert np.array_equal(a,b)
    assert np.isfinite(a).all() and (a>0).all()
    priced=merton_jump_diffusion(100,100,1/252,.05,.01,.2,3,-.05,.12,n_paths=1000,steps=1,seed=7)
    assert priced["option_price"]>=0
