import pandas as pd
from fastapi.testclient import TestClient

from backend.app import main as dashboard
from backend.app.main import app

client = TestClient(app)


def test_large_csv_helpers_filter_in_chunks_without_loading_unselected_columns(tmp_path, monkeypatch):
    path = tmp_path / "large.csv"
    pd.DataFrame({
        "trading_day": ["2021-05-24"] * 5000 + ["2021-05-25"] * 5000,
        "expiry": ["2021-06-03"] * 10000,
        "option_type": ["CALL"] * 5000 + ["PUT"] * 5000,
        "unused_payload": ["x" * 200] * 10000,
    }).to_csv(path, index=False)
    monkeypatch.setattr(dashboard, "get_dataset_file", lambda name: path)

    selected = dashboard._read_feature_csv(
        "options_chain_snapshots.csv",
        usecols=["trading_day", "option_type"],
        predicate=lambda frame: frame[frame.trading_day.eq("2021-05-25")],
    )
    summary = dashboard._snapshot_summary(path)

    assert len(selected) == 5000
    assert selected.option_type.eq("PUT").all()
    assert summary == {"rows": 10000, "valid_iv": 0, "expiries": 1}


def test_health_is_read_only_and_overview_matches_saved_outputs():
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["trading_enabled"] is False
    overview = client.get("/api/overview").json()
    snapshots = pd.read_csv("data/features/options_chain_snapshots.csv")
    assert overview["options"]["indicative_snapshots"] == len(snapshots)
    assert overview["options"]["valid_iv_observations"] == int(snapshots.iv_greek_status.eq("VALID_IV_AND_GREEKS").sum())
    assert overview["options"]["bid_ask_available"] is False
    assert overview["options"]["quote_rows"] == 0


def test_market_api_validates_ranges_and_caps_payloads():
    assert client.get("/api/market/prices?start=2025-01-02&end=2024-01-01").status_code == 422
    result = client.get("/api/market/prices?limit=100").json()
    assert len(result["data"]) <= 100
    assert result["source"] == "nifty_features.csv"
    assert client.get("/api/volatility/forecasts?horizon=3").status_code == 422


def test_options_filters_and_chain_keep_indicative_label_and_limit():
    filters = client.get("/api/options/filters").json()
    day = filters["dates"][0]
    expiry = filters["expiries"][0]
    result = client.get(f"/api/options/chain?day={day}&expiry={expiry}&limit=20").json()
    assert len(result["data"]) <= 20
    assert "not an executable" in result["label"]
    assert all(row["price_type"].startswith("indicative") for row in result["data"])
    assert client.get("/api/options/chain?strike_min=24000&strike_max=23000").status_code==422


def test_alpha_scope_is_explicit_and_strategy_payoff_uses_existing_payoff_layer():
    assert client.get("/api/alpha/summary?scope=NOT_A_SCOPE").status_code == 422
    result = client.post("/api/strategy/payoff", json={"strategy":"long_call","spot":100,
        "strike":100,"call_premium":10,"quantity":2,"lot_size":25,"days_to_expiry":30}).json()
    assert result["profile"]["max_loss"] == 500
    assert len(result["spot_grid"]) == len(result["expiry_pnl"]) == 101
    assert "not historical performance" in result["label"]


def test_strategy_endpoint_validates_iron_condor_strikes():
    response=client.post("/api/strategy/payoff",json={"strategy":"iron_condor","spot":100,
        "strike":100,"put_strike":95,"short_put_strike":98,"short_call_strike":102,
        "call_strike":105,"days_to_expiry":10})
    assert response.status_code==200
    bad=client.post("/api/strategy/payoff",json={"strategy":"iron_condor","spot":100,
        "strike":100,"put_strike":99,"short_put_strike":98,"short_call_strike":102,
        "call_strike":105,"days_to_expiry":10})
    assert bad.status_code==422


def test_payoff_explorer_supports_long_strangle_profile():
    result=client.post("/api/strategy/payoff",json={"strategy":"long_strangle","spot":100,
        "strike":100,"put_strike":95,"call_strike":105,"put_premium":2,
        "call_premium":3,"days_to_expiry":20}).json()
    assert result["profile"]["max_profit"]=="unlimited"
    assert result["profile"]["max_loss"]==5
    assert result["profile"]["breakevens"]==[93,108]


def test_strategy_backtest_catalog_and_debit_spread_payoff():
    catalog=client.get("/api/backtests/strategies").json()
    assert {x["id"] for x in catalog["strategies"]}=={
        "long_call","long_put","bull_call_spread","bear_put_spread",
        "long_straddle","long_strangle","iron_condor"}
    assert "forecast_vol_above_iv" in catalog["entry_signals"]
    result=client.post("/api/strategy/payoff",json={"strategy":"bull_call_spread","spot":100,
        "strike":100,"call_strike":110,"call_premium":8,"short_call_premium":3,"days_to_expiry":20}).json()
    assert result["profile"]["max_loss"]==5
    assert result["profile"]["max_profit"]==5
    assert client.get("/api/backtests/forecast-runs?options_dataset_id=not-a-uuid").status_code==404
    local_data=client.get("/api/backtests/local-data")
    assert local_data.status_code==200
    assert local_data.json()["available"] is True
    missing_workspace=client.post("/api/backtests/runs",json={"options_dataset_id":"not-a-uuid",
        "underlying_dataset_id":"not-a-uuid","strategy":"long_call"})
    assert missing_workspace.status_code==404


def test_research_views_expose_saved_oos_regime_and_quote_readiness():
    alpha=client.get("/api/alpha/summary?horizon=1&scope=PHASE5_OOS_REGIME").json()
    assert len(alpha["data"])>0
    assert len(alpha["disagreements"])>0
    assert all(r["evaluation_period"].startswith("REGIME:") for r in alpha["data"])
    quality=client.get("/api/data-quality").json()
    assert quality["quote_rows"]==0
    assert quality["execution_readiness"].startswith("BLOCKED")
    risk=client.get("/api/portfolio/risk").json()
    assert len(risk["var_es"])>0


def test_phase19_optimization_endpoint_labels_holdout_and_insufficient_risk_history():
    response=client.get('/api/portfolio/optimization')
    assert response.status_code==200
    data=response.json()
    assert data['available'] is True
    assert len(data['comparison'])==6
    assert len(data['allocations'])==42
    assert data['summary']['holdout_period']=='FINAL_TEST'
    assert data['summary']['risk_metrics_status']=='INSUFFICIENT_DAILY_RETURN_HISTORY'
    assert 'not executable' in data['label']


def test_paper_dashboard_defaults_to_virtual_only_and_unconfigured_provider():
    status=client.get('/api/paper/status')
    assert status.status_code==200
    data=status.json()
    assert data['paper_only'] is True and data['real_orders_enabled'] is False
    assert data['provider']['status']=='NOT_CONFIGURED'
    assert data['scheduler']['status']=='DISABLED'
    assert data['last_snapshot'] is None and data['positions']==[]
    assert data['model_health']['status']=='UNAVAILABLE'
    assert client.post('/api/paper/start').status_code==409
    refreshed=client.post('/api/paper/refresh').json()
    assert refreshed['status']=='MARKET_DATA_UNAVAILABLE'
    assert client.get('/api/paper/report.csv?kind=trades').headers['content-type'].startswith('text/csv')
    assert client.get('/api/paper/report.csv?kind=forecasts').headers['content-type'].startswith('text/csv')
