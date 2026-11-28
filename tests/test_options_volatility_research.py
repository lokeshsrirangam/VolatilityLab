import numpy as np
import pandas as pd

from src.evaluation.options_volatility_research import (
    exact_session_horizon, future_realized_targets, add_observed_smile_metrics,
)
from src.strategies.options_payoffs import OptionLeg, payoff_at_expiry


def test_exact_session_horizon_uses_observed_trading_calendar():
    cal = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"])
    assert exact_session_horizon("2025-01-02", "2025-01-06", cal) == 2
    assert exact_session_horizon("2025-01-02", "2025-01-04", cal) is None


def test_future_realized_target_uses_only_next_sessions_and_annualizes():
    market = pd.DataFrame({"Date": pd.date_range("2025-01-01", periods=4),
                           "log_return": [0.0, .01, -.02, .03]})
    got = future_realized_targets(market, horizons=(1,))
    assert len(got) == 3
    assert np.isclose(got.iloc[0].subsequent_realized_variance, 252 * .01**2)
    assert got.iloc[0].realized_start_date == pd.Timestamp("2025-01-02")
    assert got.iloc[0].forecast_date < got.iloc[0].realized_start_date


def test_observed_iv_skew_never_interpolates_and_pairs_same_strike():
    chain = pd.DataFrame({
        "trading_day": ["2025-01-02"] * 4, "expiry": ["2025-01-09"] * 4,
        "strike": [99, 99, 101, 101], "option_type": ["PUT", "CALL", "PUT", "CALL"],
        "spot_close": [100] * 4, "close": [2, 2, 2, 2],
        "implied_volatility": [.22, .20, .21, .19], "delta": [-.25, .75, -.20, .80],
    })
    annotated, groups = add_observed_smile_metrics(chain)
    assert len(groups) == 1
    assert groups.iloc[0].observed_strike_count == 2
    assert groups.iloc[0].atm_iv_pct == 21  # paired call/put IV averaged at nearest strike
    assert groups.iloc[0].atm_iv_method == "PAIRED_CALL_PUT_AVERAGE"
    assert groups.iloc[0].exact_strike_call_put_iv_diff_pp == -2
    assert not bool(groups.iloc[0].has_25d_pair)  # no interpolated call near +.25 delta
    assert annotated.iv_observation_type.eq("OBSERVED_INDICATIVE_MARK").all()


def test_long_strangle_expiry_payoff_example():
    legs = (OptionLeg("put", 95, 1, 2), OptionLeg("call", 105, 1, 2))
    assert payoff_at_expiry(legs, 100) == -4
    assert payoff_at_expiry(legs, 110) == 1
