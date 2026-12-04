import pandas as pd
import pytest

from src.strategies.options_payoffs import bull_call_spread, bear_put_spread, payoff_at_expiry, payoff_profile
import src.backtesting.historical_strategy_backtest as engine


def test_debit_spread_payoffs_and_defined_risk():
    bull=bull_call_spread(100,110,8,3)
    assert payoff_at_expiry(bull,100)==-5
    assert payoff_at_expiry(bull,120)==5
    assert payoff_profile("bull_call_spread",bull)=={"max_profit":5,"max_loss":5,"breakevens":[105]}
    bear=bear_put_spread(110,100,9,4)
    assert payoff_at_expiry(bear,90)==5
    assert payoff_at_expiry(bear,110)==-5
    assert payoff_profile("bear_put_spread",bear)["max_loss"]==5


def test_forecast_entry_uses_only_a_prior_origin():
    assert pd.isna(engine._prior_forecast_value({pd.Timestamp("2024-01-02").date():.2},pd.Timestamp("2024-01-02").date()))
    assert engine._prior_forecast_value({pd.Timestamp("2024-01-02").date():.2},pd.Timestamp("2024-01-03").date())==pytest.approx(.2)


def test_date_only_expiry_uses_configured_local_close():
    value=engine._expiry_timestamp(pd.Timestamp("2024-01-12",tz="UTC"),"Asia/Kolkata","15:30")
    assert value==pd.Timestamp("2024-01-12 10:00:00",tz="UTC")


def test_backtest_metrics_replace_non_finite_values_with_json_null():
    assert engine._json_safe({"undefined":float("nan"),"infinite":float("inf"),"nested":[float("-inf")]}) == {
        "undefined":None,"infinite":None,"nested":[None]
    }


def _synthetic_workspace():
    dates=pd.date_range("2024-01-02",periods=6,freq="B",tz="UTC")
    day_close=[100,101,99,102,103,100]
    spot=pd.DataFrame({"underlying":["NIFTY"]*12,
        "timestamp":list(dates+pd.Timedelta(hours=9))+list(dates+pd.Timedelta(hours=11)),
        "close":day_close+[999]*6})
    rows=[]
    for day_no,day in enumerate(dates):
        for strike in (90,100,110):
            for side in ("CALL","PUT"):
                intrinsic=max(100-strike,0) if side=="PUT" else max(strike-100,0)
                rows.append({"underlying":"NIFTY","timestamp":day+pd.Timedelta(hours=10),
                    "expiry":pd.Timestamp("2024-01-12",tz="UTC"),"strike":strike,"option_type":side,
                    "market_price":float(10+intrinsic+day_no*.25)})
    return pd.DataFrame(rows),spot


def test_indicative_backtest_is_workspace_scoped_and_persisted(tmp_path,monkeypatch):
    options,spot=_synthetic_workspace()
    monkeypatch.setattr(engine,"load_dataset",lambda dataset_id,kind:(options.copy(),{"sha256":"options"}) if kind=="historical_options" else (spot.copy(),{"sha256":"spot","context":{"timezone":"UTC"}}))
    monkeypatch.setattr(engine,"_dir",lambda dataset_id:tmp_path)
    result=engine.run_backtest("options-id","spot-id",{"strategy":"long_call","entry_signal":"always",
        "execution_mode":"indicative_close","underlying":"NIFTY","max_holding_sessions":1,
        "target_expiry_days":10,"starting_capital":100000,"risk_fraction":.1,"quantity":1,"lot_size":1})
    assert result["metrics"]["trade_count"]>0
    assert result["metrics"]["execution_class"]=="INDICATIVE_HISTORICAL_MARK"
    assert "not executable" in result["label"].lower()
    assert result["trades"][0]["entry_spot"]==103
    assert len(result["daily_pnl"])==2
    assert sum(row["net_pnl"] for row in result["daily_pnl"])==pytest.approx(result["metrics"]["total_net_pnl"])
    assert result["trades"][0]["gross_pnl"]-result["trades"][0]["transaction_cost"]==pytest.approx(result["trades"][0]["net_pnl"])
    assert (tmp_path/"research_runs"/"backtests"/result["run"]["run_id"]/"trades.csv").exists()


def test_executable_mode_rejects_close_only_input(tmp_path,monkeypatch):
    options,spot=_synthetic_workspace()
    monkeypatch.setattr(engine,"load_dataset",lambda dataset_id,kind:(options.copy(),{}) if kind=="historical_options" else (spot.copy(),{"context":{"timezone":"UTC"}}))
    monkeypatch.setattr(engine,"_dir",lambda dataset_id:tmp_path)
    with pytest.raises(ValueError,match="genuine validated bid/ask"):
        engine.run_backtest("o","s",{"strategy":"long_call","execution_mode":"executable_quotes","underlying":"NIFTY"})


def test_iron_condor_strike_steps_control_wing_selection():
    rows=[]
    for strike in (80,85,90,95,100,105,110,115,120):
        for side in ("CALL","PUT"):
            rows.append({"strike":strike,"option_type":side,"mark":5.0,"expiry":pd.Timestamp("2024-02-01",tz="UTC"),"contract_id":f"{strike}-{side}"})
    chain=pd.DataFrame(rows)
    one=engine._legs("iron_condor",chain,100,{"strike_steps":1})
    two=engine._legs("iron_condor",chain,100,{"strike_steps":2})
    assert [leg["strike"] for leg in one]==[90.0,95.0,105.0,110.0]
    assert [leg["strike"] for leg in two]==[85.0,90.0,110.0,115.0]


def test_momentum_signal_does_not_read_spot_close_after_option_decision(tmp_path,monkeypatch):
    options,spot=_synthetic_workspace()
    spot["close"]=[100]*6+[100,100,100,100,2000,100]
    monkeypatch.setattr(engine,"load_dataset",lambda dataset_id,kind:(options.copy(),{}) if kind=="historical_options" else (spot.copy(),{"context":{"timezone":"UTC"}}))
    monkeypatch.setattr(engine,"_dir",lambda dataset_id:tmp_path)
    result=engine.run_backtest("options-id","spot-id",{"strategy":"long_call","entry_signal":"momentum_up",
        "signal_threshold":.05,"execution_mode":"indicative_close","underlying":"NIFTY","max_holding_sessions":1,
        "target_expiry_days":10,"starting_capital":100000,"risk_fraction":.1,"quantity":1,"lot_size":1})
    assert result["metrics"]["trade_count"]==0
