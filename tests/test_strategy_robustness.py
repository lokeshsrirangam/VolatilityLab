from datetime import date, timedelta

import pandas as pd
import numpy as np
import pytest

import backend.app.services.strategy_robustness as robustness
from src.backtesting.historical_strategy_backtest import _prior_forecast_value


def test_walk_forward_windows_are_ordered_disjoint_and_reserve_final_holdout():
    days=[date(2024,1,1)+timedelta(days=i) for i in range(200)]
    folds=robustness.walk_forward_windows(days)
    assert [x["name"] for x in folds]==["VALIDATION_FOLD_1","VALIDATION_FOLD_2","FINAL_TEST"]
    assert folds[0]["start"]<=folds[0]["end"]<folds[1]["start"]<=folds[1]["end"]<folds[2]["start"]<=folds[2]["end"]
    assert folds[0]["start"]==days[100]
    assert folds[1]["start"]==days[130]
    assert folds[2]["start"]==days[160]
    assert folds[2]["end"]==days[-1]


def test_candidate_grid_covers_requested_signal_and_parameter_families():
    candidates=robustness.candidate_grid()
    ids=[row["candidate_id"] for row in candidates]
    assert len(ids)==len(set(ids))
    categories={row["category"] for row in candidates}
    assert {"entry_signal","forecast_signal","strike_selection","expiry_selection",
            "holding_period","exit_threshold","position_sizing","transaction_cost"}.issubset(categories)
    assert any(x["changes"].get("entry_signal")=="momentum_down" for x in candidates)
    assert any(x["changes"].get("entry_signal")=="iv_cheap_vs_realized" for x in candidates)
    assert any(x["changes"].get("entry_signal")=="put_skew_rich" for x in candidates)
    assert any(x["changes"].get("forecast_model")=="EGARCH(1,1)" for x in candidates)


def test_forecast_lookup_uses_only_an_origin_strictly_before_entry():
    forecast={date(2024,1,3):.10,date(2024,1,5):.20,date(2024,1,8):.30}
    origins=sorted(forecast)
    assert _prior_forecast_value(forecast,date(2024,1,5),origins)==.10
    assert _prior_forecast_value(forecast,date(2024,1,6),origins)==.20
    assert pd.isna(_prior_forecast_value(forecast,date(2024,1,2),origins))


def test_robustness_orchestrator_freezes_before_final_test(tmp_path,monkeypatch):
    days=pd.bdate_range("2024-01-01",periods=150,tz="Asia/Kolkata")
    options=pd.DataFrame({"timestamp":days,"underlying":"NIFTY"})
    spot=pd.DataFrame({"timestamp":days,"underlying":"NIFTY","close":np.linspace(20000,21000,len(days))})
    source={"dataset_kind":"fixture","source_is_synthetic":True}
    monkeypatch.setattr(robustness,"prepare_local",lambda config:(options.copy(),spot.copy(),source))
    monkeypatch.setattr(robustness,"local_forecast_data",lambda:pd.DataFrame({
        "model":["GARCH(1,1)"],"forecast_date":[days[0].date()],"horizon_days":[1],"forecast_volatility":[15.0]}))
    monkeypatch.setattr(robustness,"LOCAL_OUTPUT_ROOT",tmp_path/"prior_runs")
    monkeypatch.setattr(robustness,"FEATURES",tmp_path/"features")
    monkeypatch.setattr(robustness,"REPORTS",tmp_path/"reports")
    monkeypatch.setattr(robustness,"ROOT",tmp_path)
    monkeypatch.setattr(robustness,"_plot_outputs",lambda *args:None)
    observed=[]

    def fake_backtest(options_id,spot_id,config,**kwargs):
        observed.append(config.copy())
        pnl=10.0 if config.get("entry_signal")=="always" else -1.0
        return {"metrics":{"strategy":config["strategy"],"status":"COMPLETED","trade_count":3,
                "total_net_pnl":pnl,"return_on_starting_capital":pnl/1000,"cagr":np.nan,
                "sharpe_ratio":np.nan,"sortino_ratio":np.nan,"max_drawdown":0.,
                "profit_factor":1.,"win_rate":.5,"average_holding_sessions":1.},
            "trades":[{"net_pnl":pnl,"origin_volatility_regime":"NORMAL_VOLATILITY"}],
            "daily_pnl":[{"date":str(days[-1].date()),"equity":1000+pnl,"drawdown":0.}]}

    monkeypatch.setattr(robustness,"run_backtest",fake_backtest)
    result=robustness.run_local_robustness({"start_date":"2024-01-01","end_date":"2024-07-26"},["long_call"])
    selected=result["selected"][0]
    assert selected["selected_candidate"]=="baseline"
    assert result["folds"][-1]["name"]=="FINAL_TEST"
    assert result["final_test"][0]["period"]=="FINAL_TEST"
    validation=[cfg for cfg in observed if cfg.get("evaluation_label","").startswith("VALIDATION")]
    final=[cfg for cfg in observed if cfg.get("evaluation_label")=="FINAL_TEST"]
    assert validation and final
    assert max(pd.Timestamp(x["holdout_end_date"]).date() for x in validation)<pd.Timestamp(final[0]["holdout_start_date"]).date()
    assert (tmp_path/"features/options_strategy_robustness_sensitivity.csv").is_file()
    assert (tmp_path/"reports/options_strategy_robustness.md").is_file()
