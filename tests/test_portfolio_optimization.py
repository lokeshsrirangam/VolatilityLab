import numpy as np
import pandas as pd

from src.portfolio.portfolio_optimization import (
    METHODS, aggregate_greeks, allocation_weights, check_risk_limits,
    estimate_covariance, portfolio_metrics, project_simplex, rebalance_weights,
    scale_to_risk_limits,
)


def test_six_allocation_methods_obey_long_only_concentration_and_sum_constraints():
    training = np.array([
        [.010, -.004, .003, .006, -.002, .002, .001],
        [-.003, .008, .002, -.004, .003, .001, -.002],
        [.005, .001, -.002, .003, .004, -.003, .002],
        [.002, -.002, .005, .001, -.001, .004, .003],
    ])
    for method in METHODS:
        weights, scale = allocation_weights(method, training)
        assert np.isclose(weights.sum(), 1)
        assert (weights >= 0).all()
        assert weights.max() <= .35 + 1e-8
        assert 0 < scale <= 1


def test_covariance_regularization_is_symmetric_positive_definite_for_collinear_data():
    x = np.array([[1, 2, -1], [2, 4, -2], [3, 6, -3]], dtype=float)
    cov = estimate_covariance(x)
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0


def test_weights_are_estimated_before_each_evaluated_date_and_costs_reduce_pnl():
    idx = pd.date_range('2025-01-01', periods=8, freq='B')
    panel = pd.DataFrame(np.tile([.01, -.005, .002, .003, -.001, .004, .002], (8, 1)),
                         index=idx, columns=[f's{i}' for i in range(7)])
    clean = rebalance_weights(panel, 'minimum_variance', lookback=3,
                              rebalance_every=2, transaction_cost_bps=0)
    changed = panel.copy()
    changed.iloc[3] = 100  # today's return must not change today's weights
    perturbed = rebalance_weights(changed, 'minimum_variance', lookback=3,
                                 rebalance_every=2, transaction_cost_bps=0)
    weight_cols = [f'weight_s{i}' for i in range(7)]
    assert clean.loc[0, 'training_end'] < clean.loc[0, 'date']
    assert np.allclose(clean.loc[0, weight_cols], perturbed.loc[0, weight_cols])
    assert np.allclose(clean.net_pnl, clean.net_return * clean.equity_start)
    assert clean.capital_utilization.between(0, 1).all()
    costly = rebalance_weights(panel, 'equal_capital', lookback=3,
                               transaction_cost_bps=50)
    assert (costly.transaction_cost_return >= 0).all()
    assert np.allclose(costly.net_return, costly.gross_return-costly.transaction_cost_return)


def test_greek_aggregation_signs_risk_limits_and_portfolio_pnl_metrics():
    weights = np.array([1., -1.])
    greeks = np.array([[.5, .01, -2., 3.], [-.2, .02, -1., 4.]])
    exposure = aggregate_greeks(weights, greeks)
    assert exposure == pytest.approx({'delta': .7, 'gamma': -.01, 'theta': -1., 'vega': -1.})
    assert check_risk_limits(exposure, {'delta': .5, 'vega': .5}) == {'delta': True, 'vega': True}
    scale, scaled = scale_to_risk_limits(np.array([.5, .5]), 1000, greeks,
        max_loss_per_strategy=[700, 500],
        limits={'max_capital': 800, 'max_portfolio_loss': 400, 'max_abs_delta': .05})
    assert scale == pytest.approx(1/3)
    assert abs(scaled['delta']) <= .05
    metrics = portfolio_metrics([.1, -.05, .02, -.01])
    assert metrics['total_return'] == pytest.approx(np.prod([1.1, .95, 1.02, .99])-1)
    assert metrics['max_drawdown'] < 0
    assert metrics['var_95'] >= 0


def test_simplex_rejects_infeasible_constraints_and_metrics_withhold_tiny_samples():
    try:
        project_simplex([1, 2], cap=.4)
    except ValueError:
        pass
    else:
        raise AssertionError('infeasible concentration cap was accepted')
    tiny = portfolio_metrics([.01])
    assert np.isnan(tiny['sharpe']) and np.isnan(tiny['var_95'])


import pytest
