import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import app
import backend.app.services.workspaces as workspaces
from backend.app.services.historical_research import _prepare_options, _score_forecasts


def _upload(client,kind,name,frame):
    response=client.post(f"/api/workspaces/upload?dataset_kind={kind}&source_id=synthetic_test&license_tag=test_fixture_only",
        content=frame.to_csv(index=False).encode(),headers={"X-Filename":name,"Content-Type":"application/octet-stream"})
    assert response.status_code==200,response.text
    return response.json()


def _validate(client,upload,context):
    response=client.post(f"/api/workspaces/{upload['metadata']['dataset_id']}/validate",
        json={"mapping":upload["suggested_mapping"],"context":context})
    assert response.status_code==200,response.text
    assert response.json()["valid_rows"]>0,response.text
    return response.json()


def test_option_spot_join_is_backward_only_and_within_tolerance():
    tz="Asia/Kolkata"
    option_time=pd.Timestamp("2024-01-02 10:00",tz=tz).tz_convert("UTC")
    options=pd.DataFrame([{"underlying":"NIFTY","timestamp":option_time,"expiry":pd.Timestamp("2024-02-29",tz="UTC"),
        "strike":100,"option_type":"CALL","market_price":5.0}])
    spot=pd.DataFrame([{"underlying":"NIFTY","timestamp":pd.Timestamp("2024-01-02 09:59",tz=tz).tz_convert("UTC"),"close":100.0},
        {"underlying":"NIFTY","timestamp":pd.Timestamp("2024-01-02 10:01",tz=tz).tz_convert("UTC"),"close":999.0}])
    matched,_=_prepare_options(options,spot,{"timezone":tz,"max_spot_age_minutes":5})
    assert matched.loc[0,"sync_status"]=="MATCHED_BACKWARD_ASOF"
    assert matched.loc[0,"spot_close"]==100.0
    assert matched.loc[0,"spot_timestamp"]<matched.loc[0,"timestamp"]


def test_historical_upload_pair_runs_and_saves_isolated_research(tmp_path,monkeypatch):
    monkeypatch.setattr(workspaces,"WORKSPACE_ROOT",tmp_path/"user_workspaces")
    client=TestClient(app)
    dates=pd.bdate_range("2024-01-02",periods=150)
    rng=np.random.default_rng(177)
    returns=rng.normal(0,.006,len(dates))
    close=23000*np.exp(np.cumsum(returns))
    spot=pd.DataFrame({"symbol":"NIFTY","timestamp":dates.strftime("%Y-%m-%d")+" 15:30:00","open":close*.999,
        "high":close*1.002,"low":close*.998,"close":close,"volume":100000+np.arange(len(dates))*100})
    options=pd.DataFrame({"symbol":"NIFTY","timestamp":dates.strftime("%Y-%m-%d")+" 15:30:00","expiry":"2025-12-25",
        "strike":np.round(close/50)*50,"option_type":"CE","close":2500.0,"volume":10,"open_interest":1000})
    option_upload=_upload(client,"historical_options","options.csv",options)
    spot_upload=_upload(client,"underlying_history","spot.csv",spot)
    context={"underlying":"NIFTY","timezone":"Asia/Kolkata"}
    option_validation=_validate(client,option_upload,context)
    spot_validation=_validate(client,spot_upload,context)
    option_id=option_upload["metadata"]["dataset_id"];spot_id=spot_upload["metadata"]["dataset_id"]
    catalog=client.get("/api/research/datasets").json()["datasets"]
    assert {option_id,spot_id}.issubset({x["dataset_id"] for x in catalog})
    compatibility=client.post("/api/research/compatibility",json={"options_dataset_id":option_id,"underlying_dataset_id":spot_id})
    assert compatibility.status_code==200 and compatibility.json()["compatible"] is True
    assert (tmp_path/"user_workspaces"/option_id/"validated_dataset.parquet").exists()
    assert (tmp_path/"user_workspaces"/spot_id/"validated_dataset.parquet").exists()
    body={"options_dataset_id":option_id,"underlying_dataset_id":spot_id,"models":["Rolling Historical Volatility (20d)"],
        "horizons":[1,5],"assumptions":{"underlying":"NIFTY","timezone":"Asia/Kolkata","max_spot_age_minutes":5,
            "risk_free_rate":.05,"dividend_yield":.01,"expiry_time":"15:30","price_basis":"market_price"}}
    validation=client.post("/api/research/validate",json=body)
    assert validation.status_code==200,validation.text
    checked=validation.json()
    assert checked["backward_only_matching"] is True
    assert checked["unmatched_rows"]==0
    features=client.post("/api/research/features",json={"options_dataset_id":option_id,"underlying_dataset_id":spot_id,"assumptions":body["assumptions"]})
    assert features.status_code==200,features.text
    assert features.json()["backward_only_matching"] is True
    assert "realized_volatility_20d" in features.json()["daily_features"]
    assert "volume_change_pct_prior" in features.json()["option_features"]
    run=client.post("/api/research/runs",json=body)
    assert run.status_code==200,run.text
    result=run.json();meta=result["run"]
    assert meta["status"]=="COMPLETED"
    assert meta["options_dataset_id"]==option_id and meta["underlying_dataset_id"]==spot_id
    assert meta["options_sha256"]==option_upload["metadata"]["sha256"]
    assert meta["validation"]["matched_option_rows"]==len(options)
    assert meta["validation"]["valid_iv_rows"]>0
    assert result["metrics"]
    assert all(pd.Timestamp(r["forecast_date"])<pd.Timestamp(r["realized_start_date"]) for r in result["forecasts"])
    assert "not executable" in result["result_label"]
    run_folder=tmp_path/"user_workspaces"/option_id/"research_runs"/meta["run_id"]
    assert {"metadata.json","validation.json","option_analytics.parquet","synchronized_options.parquet","forecasts.csv","metrics.csv"}.issubset({p.name for p in run_folder.iterdir()})
    history=client.get(f"/api/research/runs?options_dataset_id={option_id}").json()["runs"]
    assert len(history)==1 and history[0]["run_id"]==meta["run_id"]
    loaded=client.get(f"/api/research/runs/{meta['run_id']}?options_dataset_id={option_id}").json()
    assert loaded["run"]["run_id"]==meta["run_id"]
    assert client.get(f"/api/research/runs/{meta['run_id']}?options_dataset_id={spot_id}").status_code==404


def test_model_compatibility_reports_insufficient_daily_sample(tmp_path):
    dates=pd.date_range("2024-01-01",periods=30)
    daily=pd.DataFrame({"underlying":"NIFTY","Date":dates,"close":100*np.exp(np.arange(30)*.001)})
    forecasts,metrics,status=_score_forecasts(daily,["Rolling Historical Volatility (20d)"],[1],tmp_path)
    assert forecasts.empty and metrics.empty
    assert status["status"]=="INSUFFICIENT_SAMPLE"


def test_existing_garch_and_xgboost_models_run_on_supported_uploaded_daily_data(tmp_path):
    dates=pd.bdate_range("2022-01-03",periods=270)
    rng=np.random.default_rng(2026)
    returns=rng.normal(.0001,.007,len(dates))
    close=23000*np.exp(np.cumsum(returns))
    daily=pd.DataFrame({"underlying":"NIFTY","Date":dates,"open":close*.999,"high":close*1.003,
        "low":close*.997,"close":close,"volume":200000+np.arange(len(dates))*25})
    garch,_,garch_status=_score_forecasts(daily,["GARCH(1,1)"],[1,5],tmp_path/"garch")
    assert garch_status["status"]=="COMPLETED"
    assert set(garch.model)=={"GARCH(1,1)"}
    egarch,_,egarch_status=_score_forecasts(daily,["EGARCH(1,1)"],[1],tmp_path/"egarch")
    assert egarch_status["status"]=="COMPLETED",egarch_status
    assert set(egarch.model)=={"EGARCH(1,1)"}
    xgb,_,xgb_status=_score_forecasts(daily,["XGBoost"],[1],tmp_path/"xgb")
    assert xgb_status["status"]=="COMPLETED",xgb_status
    assert set(xgb.model)=={"XGBoost"}
    assert (tmp_path/"xgb"/"feature_importance.csv").exists()
    assert not (tmp_path/"xgb"/"_ml_input.csv").exists()
