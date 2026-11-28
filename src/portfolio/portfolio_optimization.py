"""Phase 19 portfolio allocation research over saved, non-executable results.

The persisted Phase 18 artifacts contain strategy-level validation-fold and
holdout summaries, not daily synchronized returns. This module uses the two
validation folds solely to estimate allocations and scores those frozen
allocations once on the final test summary. Separate reusable daily-series
helpers support a future point-in-time rebalance when proper daily inputs exist.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
os.environ.setdefault("MPLCONFIGDIR", "/tmp/volatilitylab-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/features"
REPORTS = ROOT / "reports"
STRATEGIES = (
    "long_call", "long_put", "bull_call_spread", "bear_put_spread",
    "long_straddle", "long_strangle", "iron_condor",
)
METHODS = (
    "equal_capital", "equal_risk", "volatility_targeted", "risk_budget",
    "minimum_variance", "maximum_sharpe",
)
RISK_BUDGET = np.array([.12, .12, .14, .14, .16, .16, .16], dtype=float)
DEFAULT_CONCENTRATION_CAP = .35


def project_simplex(values, cap=DEFAULT_CONCENTRATION_CAP):
    """Project nonnegative weights to sum to one under a feasible max cap."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or cap * len(x) < 1:
        raise ValueError("weights must be finite and the concentration cap feasible")
    x = np.maximum(x, 0)
    if x.sum() == 0:
        x = np.ones(len(x))
    x /= x.sum()
    for _ in range(200):
        over = x > cap + 1e-12
        if not over.any():
            break
        excess = float((x[over] - cap).sum())
        x[over] = cap
        free = ~over
        room = np.maximum(cap - x[free], 0)
        if not free.any() or room.sum() <= 0:
            break
        x[free] += excess * room / room.sum()
    return x / x.sum()


def estimate_covariance(returns, shrinkage=.25, ridge=1e-8):
    """Estimate a symmetric positive-definite covariance with diagonal shrinkage."""
    x = np.asarray(returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("at least two complete training observations are required")
    if not 0 <= shrinkage <= 1 or ridge <= 0:
        raise ValueError("invalid covariance regularization")
    cov = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
    diag = np.diag(np.maximum(np.diag(cov), ridge))
    cov = (1 - shrinkage) * cov + shrinkage * diag
    cov = (cov + cov.T) / 2 + ridge * np.eye(cov.shape[0])
    # Clip tiny negative eigenvalues from finite precision / near-collinearity.
    vals, vecs = np.linalg.eigh(cov)
    return (vecs * np.maximum(vals, ridge)) @ vecs.T


def allocation_weights(method, training_returns, *, target_vol=.01,
                       concentration_cap=DEFAULT_CONCENTRATION_CAP,
                       risk_budget=RISK_BUDGET, risk_free_per_period=0.0):
    """Estimate constrained long-only weights from training observations only."""
    x = np.asarray(training_returns, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        raise ValueError("complete chronological training returns (>=2 rows) required")
    n = x.shape[1]
    if method not in METHODS or concentration_cap * n < 1:
        raise ValueError("unknown method or infeasible concentration cap")
    equal = np.repeat(1 / n, n)
    cov = estimate_covariance(x)
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    scale = 1.0
    if method == "equal_capital":
        w = equal
    elif method == "equal_risk":
        w = 1 / vols
    elif method == "risk_budget":
        b = np.asarray(risk_budget, dtype=float)
        if b.shape != (n,) or (b < 0).any() or b.sum() <= 0:
            raise ValueError("risk budget does not match the strategy count")
        # Coordinate descent minimizes squared normalized risk-contribution error.
        b = b / b.sum()
        def objective(v):
            pvar = max(float(v @ cov @ v), 1e-16)
            rc = v * (cov @ v) / pvar
            return float(np.square(rc - b).sum())
        fit = minimize(objective, equal, method="SLSQP",
                       bounds=[(0, concentration_cap)] * n,
                       constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}],
                       options={"maxiter": 500, "ftol": 1e-12})
        w = fit.x if fit.success else 1 / vols
    elif method == "volatility_targeted":
        w = equal
        sigma = float(np.sqrt(max(w @ cov @ w, 0)))
        scale = min(1.0, target_vol / sigma) if sigma > 0 else 1.0
    elif method == "minimum_variance":
        fit = minimize(lambda v: float(v @ cov @ v), equal, method="SLSQP",
                       bounds=[(0, concentration_cap)] * n,
                       constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}],
                       options={"maxiter": 500, "ftol": 1e-12})
        w = fit.x if fit.success else 1 / vols
    else:  # maximum Sharpe, with a stable fallback for nonpositive excess means.
        mu = x.mean(axis=0) - float(risk_free_per_period)
        if np.max(mu) <= 0:
            w = 1 / vols
        else:
            def negative_sharpe(v):
                variance = max(float(v @ cov @ v), 1e-16)
                return -float(v @ mu) / np.sqrt(variance)
            fit = minimize(negative_sharpe, equal, method="SLSQP",
                           bounds=[(0, concentration_cap)] * n,
                           constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}],
                           options={"maxiter": 500, "ftol": 1e-12})
            w = fit.x if fit.success else 1 / vols
    return project_simplex(w, concentration_cap), float(scale)


def aggregate_greeks(weights, greeks):
    """Aggregate aligned per-strategy Greeks using supplied signed units/scales."""
    w = np.asarray(weights, dtype=float)
    g = np.asarray(greeks, dtype=float)
    if g.ndim != 2 or g.shape[0] != len(w) or g.shape[1] != 4 or not np.isfinite(g).all():
        raise ValueError("Greek matrix must contain aligned delta, gamma, theta and vega rows")
    return dict(zip(("delta", "gamma", "theta", "vega"), w @ g))


def check_risk_limits(exposure, limits):
    """Return research-only breaches for aggregate exposure values."""
    return {key: bool(abs(float(exposure[key])) > float(limit))
            for key, limit in limits.items() if key in exposure}


def scale_to_risk_limits(weights, capital, greeks, *, max_loss_per_strategy=None,
                         limits=None):
    """Scale a proposed allocation down to configured capital/loss/Greek caps."""
    limits = limits or {}
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or (w < 0).any() or not np.isfinite(w).all() or capital <= 0:
        raise ValueError("weights and capital must be finite, nonnegative and aligned")
    exposure = aggregate_greeks(w, greeks)
    scale = min(1.0, float(limits.get("max_capital", np.inf)) / float(capital))
    if max_loss_per_strategy is not None:
        losses = np.asarray(max_loss_per_strategy, dtype=float)
        if losses.shape != w.shape or not np.isfinite(losses).all() or (losses < 0).any():
            raise ValueError("maximum-loss inputs must align with strategy weights")
        loss = float(w @ losses)
        if loss > float(limits.get("max_portfolio_loss", np.inf)):
            scale = min(scale, float(limits["max_portfolio_loss"]) / loss)
    for greek in ("delta", "gamma", "theta", "vega"):
        limit = limits.get(f"max_abs_{greek}")
        if limit is not None and abs(exposure[greek]) > float(limit):
            scale = min(scale, float(limit) / abs(exposure[greek]))
    return max(0.0, float(scale)), {key: value * scale for key, value in exposure.items()}


def rebalance_weights(daily_returns, method, *, rebalance_every=1, lookback=20,
                      concentration_cap=DEFAULT_CONCENTRATION_CAP,
                      transaction_cost_bps=0.0, target_vol=.01,
                      initial_capital=1_000_000.0):
    """Walk forward over a daily panel; weights only see rows before each date.

    Returns daily portfolio rows with training_end, weights and turnover costs.
    Warmup dates are omitted. Transaction cost is charged on one-way turnover.
    """
    panel = daily_returns.copy().sort_index()
    if panel.index.has_duplicates or panel.isna().any().any() or not np.isfinite(panel.to_numpy(float)).all():
        raise ValueError("daily returns must be complete and have unique chronological dates")
    if rebalance_every < 1 or lookback < 2 or transaction_cost_bps < 0 or initial_capital <= 0:
        raise ValueError("invalid rebalance, lookback, or transaction cost")
    rows, prior, equity = [], np.zeros(panel.shape[1]), float(initial_capital)
    names = list(panel.columns)
    for i in range(lookback, len(panel)):
        if (i - lookback) % rebalance_every == 0:
            train = panel.iloc[max(0, i - lookback):i].to_numpy(float)
            w, scale = allocation_weights(method, train, target_vol=target_vol,
                                          concentration_cap=concentration_cap)
        turnover = float(np.abs(w - prior).sum())
        gross = float(w @ panel.iloc[i].to_numpy(float) * scale)
        cost = turnover * transaction_cost_bps / 10_000
        gross_pnl, cost_pnl = gross * equity, cost * equity
        net_pnl = gross_pnl - cost_pnl
        rows.append({"date": panel.index[i], "training_end": panel.index[i - 1],
                     "gross_return": gross, "transaction_cost_return": cost,
                     "net_return": gross - cost, "gross_pnl": gross_pnl,
                     "transaction_cost_pnl": cost_pnl, "net_pnl": net_pnl,
                     "equity_start": equity, "equity_end": equity + net_pnl,
                     "capital_utilization": scale, "turnover": turnover,
                     "exposure_scale": scale,
                     **{f"weight_{name}": float(value) for name, value in zip(names, w)}})
        equity += net_pnl
        prior = w.copy()
    return pd.DataFrame(rows)


def portfolio_metrics(net_returns, periods_per_year=252):
    """Calculate return, risk, VaR and ES metrics for an observed return series."""
    r = np.asarray(net_returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return {k: np.nan for k in ("total_return", "annualized_return", "sharpe", "sortino",
            "max_drawdown", "calmar", "volatility", "var_95", "es_95", "var_99", "es_99")}
    wealth = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, wealth])[1:]
    dd = wealth / peak - 1
    downside = r[r < 0]
    ann = float(np.mean(r) * periods_per_year)
    vol = float(np.std(r, ddof=1) * np.sqrt(periods_per_year))
    var = {q: float(-np.quantile(r, q)) for q in (.05, .01)}
    es = {q: float(-r[r <= np.quantile(r, q)].mean()) for q in (.05, .01)}
    years = len(r) / periods_per_year
    total = float(wealth[-1] - 1)
    cagr = float(wealth[-1] ** (1 / years) - 1) if wealth[-1] > 0 else np.nan
    sharpe = float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(periods_per_year)) if vol > 0 else np.nan
    sortino = float(np.mean(r) / np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(periods_per_year)) if (r < 0).any() else np.nan
    mdd = float(dd.min())
    return {"total_return": total, "annualized_return": cagr, "sharpe": sharpe,
            "sortino": sortino, "max_drawdown": mdd,
            "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "volatility": vol, "var_95": var[.05], "es_95": es[.05],
            "var_99": var[.01], "es_99": es[.01]}


def _write_plots(comparison, cost_rows, correlation):
    REPORTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(comparison.allocation_method.str.replace("_", " "),
           comparison.holdout_return_on_starting_capital * 100, color="#5286bc")
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(title="Frozen allocation methods — single indicative holdout aggregate",
           ylabel="Return on starting capital (%)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(REPORTS / "portfolio_optimization_holdout.png", dpi=160); plt.close(fig)

    corr = np.asarray(correlation, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(STRATEGIES)), STRATEGIES, rotation=35, ha="right")
    ax.set_yticks(range(len(STRATEGIES)), STRATEGIES)
    ax.set_title("Validation fold correlations — two observations, unstable")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout(); fig.savefig(REPORTS / "portfolio_optimization_correlation.png", dpi=160); plt.close(fig)

    cost = pd.DataFrame(cost_rows)
    fig, ax = plt.subplots(figsize=(11, 5))
    for method, group in cost.groupby("allocation_method", sort=False):
        ax.plot(group.cost_scenario, group.weighted_net_pnl_on_1000000, marker="o", label=method)
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(title="Frozen allocation cost sensitivity — indicative net P&L",
           ylabel="Net P&L on ₹1,000,000", xlabel="Existing Phase 18 cost scenario")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "portfolio_optimization_cost_stress.png", dpi=160); plt.close(fig)


def run_saved_allocation_comparison():
    """Fit on the two saved validation folds, score the frozen weights on test."""
    source = FEATURES / "options_strategy_robustness_periods.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing existing Phase 18 results: {source}")
    df = pd.read_csv(source)
    base = df[df.cost_scenario.eq("base") & df.status.eq("COMPLETED")]
    train = base[base.period.isin(["VALIDATION_FOLD_1", "VALIDATION_FOLD_2"])]
    holdout = base[base.period.eq("FINAL_TEST")]
    train_panel = train.pivot(index="period", columns="strategy", values="return_on_starting_capital").reindex(columns=STRATEGIES)
    test = holdout.set_index("strategy").reindex(STRATEGIES)
    if train_panel.shape != (2, len(STRATEGIES)) or train_panel.isna().any().any() or test.return_on_starting_capital.isna().any():
        raise RuntimeError("Saved strategy results do not form two complete validation folds and one complete holdout")
    x = train_panel.to_numpy(float)
    cov = estimate_covariance(x)
    pd.DataFrame(cov, index=STRATEGIES, columns=STRATEGIES).rename_axis("strategy").to_csv(FEATURES / "phase19_validation_covariance.csv")
    correlation = np.corrcoef(x, rowvar=False)
    pd.DataFrame(correlation, index=STRATEGIES, columns=STRATEGIES).rename_axis("strategy").to_csv(FEATURES / "phase19_validation_correlation.csv")
    rows, allocations, weights_by_method = [], [], {}
    test_vector = test.return_on_starting_capital.to_numpy(float)
    for method in METHODS:
        weights, scale = allocation_weights(method, x)
        weights_by_method[method] = weights
        portfolio_return = float(weights @ test_vector * scale)
        rows.append({"allocation_method": method, "pre_holdout_folds": 2,
                     "pre_holdout_observations": 2, "holdout_period": "FINAL_TEST",
                     "holdout_return_on_starting_capital": portfolio_return,
                     "holdout_net_pnl_on_1000000": portfolio_return * 1_000_000,
                     "volatility_target_scale": scale,
                     "risk_metrics_status": "INSUFFICIENT_DAILY_RETURN_HISTORY",
                     "covariance_warning": "Only two validation-fold observations; estimates are highly unstable",
                     "execution_class": "INDICATIVE_HISTORICAL_CLOSE_MARK"})
        for strategy, weight in zip(STRATEGIES, weights):
            allocations.append({"allocation_method": method, "strategy": strategy,
                                "weight": float(weight), "pre_holdout_estimate": True,
                                "holdout_strategy_return": float(test.loc[strategy, "return_on_starting_capital"])})
    comparison = pd.DataFrame(rows)
    alloc = pd.DataFrame(allocations)
    # Existing robustness runs already include configured baseline costs and
    # separately evaluated conservative/stress cost cases. Keep them distinct.
    cost_rows = []
    for scenario, period in [("base", "FINAL_TEST"), ("CONSERVATIVE_COST", "CONSERVATIVE_COST"), ("STRESS_COST", "STRESS_COST")]:
        block = df[(df.cost_scenario.eq(scenario)) & (df.period.eq(period)) & df.status.eq("COMPLETED")].set_index("strategy").reindex(STRATEGIES)
        if block.total_net_pnl.notna().all():
            strategy_pnl = block.total_net_pnl.to_numpy(float)
            for method in METHODS:
                cost_rows.append({"cost_scenario": scenario, "source_period": period,
                                  "allocation_method": method,
                                  "weighted_net_pnl_on_1000000": float(weights_by_method[method] @ strategy_pnl),
                                  "strategy_trade_count_total": int(block.trade_count.sum()),
                                  "note": "Frozen pre-holdout weights applied to existing net strategy P&L; one aggregate period, not an equity curve"})
    comparison.to_csv(FEATURES / "phase19_allocation_comparison.csv", index=False)
    alloc.to_csv(FEATURES / "phase19_allocations.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(FEATURES / "phase19_cost_scenarios.csv", index=False)
    _write_plots(comparison, cost_rows, correlation)
    summary = {
        "strategy_count": len(STRATEGIES), "strategies": list(STRATEGIES),
        "validation_folds": train_panel.index.astype(str).tolist(),
        "holdout_period": "FINAL_TEST", "holdout_strategies": int(test.return_on_starting_capital.notna().sum()),
        "holdout_trade_count": int(test.trade_count.sum()), "methods": list(METHODS),
        "execution_class": "INDICATIVE_HISTORICAL_CLOSE_MARK",
        "daily_rebalancing_available": False,
        "daily_rebalancing_reason": "Saved Phase 18 strategy outputs contain fold-level summaries, not aligned validation daily returns.",
        "portfolio_greeks_available": False,
        "portfolio_greeks_reason": "No common point-in-time per-strategy Greeks by saved fold; only individual trade snapshots exist.",
        "risk_limits_status": "ALLOCATION_WEIGHT_CONCENTRATION_LIMIT_APPLIED; GREEK_AND_CAPITAL_LIMITS_NOT_ESTIMABLE_FROM_FOLD_SUMMARIES",
        "risk_metrics_status": "INSUFFICIENT_DAILY_RETURN_HISTORY",
        "covariance_warning": "Only two validation-fold observations for seven strategies; regularized matrix is positive definite but statistically unreliable.",
        "holdout_returns": comparison.to_dict(orient="records"),
        "cost_scenarios": cost_rows,
    }
    (FEATURES / "phase19_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    REPORTS.mkdir(parents=True, exist_ok=True)
    lines = ["# Phase 19 — Portfolio Optimisation & Risk Management", "",
        "## Data and separation", "",
        "Reused the seven strategy summaries in `data/features/options_strategy_robustness_periods.csv`. Weights were estimated only from the two pre-holdout validation folds (`VALIDATION_FOLD_1` and `VALIDATION_FOLD_2`) and frozen before scoring `FINAL_TEST`. The final test was not used to fit weights.",
        "The saved summaries cover a 2024-11-28–2026-06-03 options segment; validation folds span 2025-08-25–2026-02-03 and the final holdout spans 2026-02-04–2026-06-03. There are two validation observations per strategy and one final test aggregate, not aligned daily validation returns. Therefore covariance optimization is only an implementation check on two observations, not a reliable estimate; daily rebalancing and full daily risk metrics are not available.",
        "", "## Allocation comparison", "",
        "| Method | Holdout return on starting capital | Holdout P&L on ₹1,000,000 |", "|---|---:|---:|"]
    for r in comparison.itertuples():
        lines.append(f"| {r.allocation_method} | {r.holdout_return_on_starting_capital:.4%} | ₹{r.holdout_net_pnl_on_1000000:,.2f} |")
    lines += ["", "All results are indicative close-mark research. The Phase 18 trades include its configured brokerage and charges; conservative and stress cases are separate scenario outputs. No genuine bid/ask series is available, so none of these are executable portfolio results.",
        "", "## Cost scenarios", "", "Frozen validation-derived weights applied to the existing strategy-level net P&L under each recorded cost case:", "", "| Scenario | Allocation | Net P&L on ₹1,000,000 | Aggregate strategy trades |", "|---|---|---:|---:|"]
    for r in cost_rows:
        lines.append(f"| {r['cost_scenario']} | {r['allocation_method']} | ₹{r['weighted_net_pnl_on_1000000']:,.2f} | {r['strategy_trade_count_total']} |")
    lines += ["", "Cost scenarios are one aggregate period each and do not form portfolio equity curves.",
        "", "## Risk, diversification and limitations", "",
        "A regularized covariance and correlation matrix is saved from validation folds for inspection. With seven strategies and only two fold-level observations, correlations are mechanically unstable. Sharpe, Sortino, CAGR, drawdown, volatility, VaR and Expected Shortfall require daily portfolio returns and are left unavailable rather than inferred from a single test aggregate.",
        "The reusable module contains constrained long-only allocation methods, pre-holdout walk-forward estimation, configurable rebalancing, transaction-cost deductions, gross/net portfolio P&L, capital utilization, Greek aggregation, risk-limit scaling and daily metrics for future aligned inputs. The saved fold summaries do not contain gross P&L or capital/margin utilization, so those values are not reported for this comparison. They also do not support actual daily allocation rebalancing, time-varying portfolio Greeks, or robust limits across the seven-strategy portfolio. Phase 12's five-strategy aggregate outputs are kept intact and are not mixed with this seven-strategy analysis.",
        "No profitability claim is made. Existing inputs are indicative option candle closes, not executable bid/ask quotes.",
        "", "## Charts", "", "`portfolio_optimization_holdout.png`, `portfolio_optimization_correlation.png`, and `portfolio_optimization_cost_stress.png` are saved under `reports/`; the correlation image is explicitly caveated because it uses only two folds.",
        "", "## Reproduction", "", "```bash", ".venv/bin/python -m src.portfolio.portfolio_optimization", "PYTHONPATH=. .venv/bin/pytest", "cd frontend && npm test && npm run build", "```", ""]
    (REPORTS / "portfolio_optimization_report.md").write_text("\n".join(lines))
    return {"strategies": len(STRATEGIES), "allocation_methods": len(METHODS),
            "validation_observations": len(train_panel), "holdout_trade_count": int(test.trade_count.sum()),
            "execution_class": "INDICATIVE_HISTORICAL_CLOSE_MARK",
            "risk_metrics": "INSUFFICIENT_DAILY_RETURN_HISTORY"}


if __name__ == "__main__":
    print(json.dumps(run_saved_allocation_comparison(), indent=2))
