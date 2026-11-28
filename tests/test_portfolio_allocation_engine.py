import numpy as np
import pandas as pd

from src.portfolio.allocation_engine import (
    STRATEGIES, allocation_weights, build_strategy_candidate, cap_weights,
    latest_prior_signal, risk_constraint_scale, run_walk_forward_allocation,
)
from src.strategies.options_payoffs import OptionLeg, long_call, long_put, long_straddle, iron_condor


def test_common_strategy_candidate_interface_covers_five_strategies():
    examples={
      "long_call":long_call(100,5),"long_put":long_put(100,4),
      "long_straddle":long_straddle(100,5,4),
      "long_strangle":(OptionLeg("put",95,1,2),OptionLeg("call",105,1,2)),
      "iron_condor":iron_condor(90,95,105,110,.5,2,2,.5),
    }
    for name,legs in examples.items():
        row=build_strategy_candidate(name,legs,spot=100,time_years=.1,rate=.05,
            dividend_yield=.01,sigma=.2,expiry="2025-02-01")
        assert row["strategy"]==name
        assert row["max_theoretical_loss_per_unit"]>0
        assert row["capital_required_per_unit"]==row["max_theoretical_loss_per_unit"]
        assert np.isfinite(row["delta"])


def test_weight_methods_respect_cap_and_signal_budget_changes():
    hist=pd.DataFrame(np.random.default_rng(4).normal(size=(25,5)),columns=STRATEGIES)
    equal,_=allocation_weights("equal_capital",hist)
    cheap,_=allocation_weights("risk_budget",hist,signal="IV_CHEAP")
    rich,_=allocation_weights("risk_budget",hist,signal="IV_RICH")
    assert np.isclose(equal.sum(),1)
    assert max(equal)<=.35+1e-9
    assert cheap[STRATEGIES.index("long_straddle")]>rich[STRATEGIES.index("long_straddle")]
    assert rich[STRATEGIES.index("iron_condor")]>cheap[STRATEGIES.index("iron_condor")]
    high,_=allocation_weights("risk_budget",hist,regime="HIGH_VOLATILITY")
    normal,_=allocation_weights("risk_budget",hist,regime="NORMAL_VOLATILITY")
    assert high[STRATEGIES.index("long_put")]>normal[STRATEGIES.index("long_put")]
    assert np.isclose(cap_weights([10,1,1,1,1]).sum(),1)
    assert max(cap_weights([10,1,1,1,1]))<=.35+1e-9


def test_prior_signal_lookup_excludes_same_day_and_future_signal():
    signals=pd.DataFrame({"snapshot_date":["2025-01-01","2025-01-02","2025-01-03"],
                          "expiry":["2025-01-10"]*3,"signal":["IV_CHEAP","IV_RICH","IV_CHEAP"]})
    signal,date=latest_prior_signal(signals,"2025-01-02","2025-01-10")
    assert signal=="IV_CHEAP" and date==pd.Timestamp("2025-01-01")


def test_prior_regime_lookup_excludes_entry_day():
    from src.portfolio.allocation_engine import latest_prior_regime
    regimes=pd.DataFrame({"Date":["2025-01-01","2025-01-02"],
                          "regime":["LOW_VOLATILITY","EXTREME_VOLATILITY"]})
    label,date=latest_prior_regime(regimes,"2025-01-02")
    assert label=="LOW_VOLATILITY" and date==pd.Timestamp("2025-01-01")


def test_risk_constraints_scale_down_excess_delta():
    weights=np.array([.2]*5);risk=np.ones(5)*100
    greeks=pd.DataFrame({"delta":[1000]*5,"gamma":[.01]*5,"vega_per_1pct":[10]*5})
    scale,exposure=risk_constraint_scale(weights,100_000,risk,greeks,
       limits={"max_capital":100_000,"max_portfolio_loss":100_000,
               "max_abs_delta":100,"max_abs_gamma":100,"max_abs_vega":100_000})
    assert scale<1
    assert abs(exposure[0]*scale)<=100+1e-9


def test_walk_forward_uses_past_only_and_identical_periods():
    entries=pd.date_range("2024-01-01",periods=23,freq="3D")
    rows=[]
    rng=np.random.default_rng(7)
    for i,day in enumerate(entries):
        expiry=day+pd.Timedelta(days=1)
        for strategy in STRATEGIES:
            rows.append({"strategy":strategy,"entry_date":day,"expiry":expiry,
              "candidate_return_on_max_loss":float(rng.normal(0,.05)),
              "sessions_to_expiry":1,"regime":"NORMAL_VOLATILITY",
              "prior_vrp_signal":"NO_PRIOR_SIGNAL","prior_vrp_signal_date":pd.NaT,
              "max_theoretical_loss_per_unit":100.,"delta":.1,"gamma":.001,"vega_per_1pct":1.})
    candidates=pd.DataFrame(rows)
    results,allocations,periods=run_walk_forward_allocation(candidates,training_window=20)
    assert len(periods)==23
    assert results.allocation_method.nunique()==4
    assert results.groupby("allocation_method").period_index.nunique().nunique()==1
    assert (pd.to_datetime(results.training_end_expiry)<pd.to_datetime(results.entry_date)).all()
    assert results.training_observations.eq(20).all()
    assert allocations.groupby(["allocation_method","period_index"]).weight.sum().le(1+1e-9).all()
    assert allocations.constraints_passed.all()
