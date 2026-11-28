import json

import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import app
import backend.app.services.workspaces as workspaces


def test_isolated_current_chain_upload_validate_and_analyze(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces,"WORKSPACE_ROOT",tmp_path/"user_workspaces")
    client=TestClient(app)
    rows=pd.DataFrame([
        {"symbol":"NIFTY","date":"2026-11-27 12:00:00+05:30","expiry":"2026-12-31","strike":23000,"option_type":"CE","close":800,"bid":790,"ask":810},
        {"symbol":"NIFTY","date":"2026-11-27 12:00:00+05:30","expiry":"2026-12-31","strike":23000,"option_type":"CE","close":805,"bid":790,"ask":810},
        {"symbol":"NIFTY","date":"2026-11-27 12:00:00+05:30","expiry":"2026-12-31","strike":23000,"option_type":"PE","close":800,"bid":790,"ask":810},
        {"symbol":"NIFTY","date":"2026-11-27 12:00:00+05:30","expiry":"2026-12-31","strike":23500,"option_type":"CE","close":600,"bid":590,"ask":610},
    ])
    upload=client.post("/api/workspaces/upload?dataset_kind=current_chain&source_id=fixture&license_tag=synthetic_test_only",
        content=rows.to_csv(index=False).encode(),headers={"X-Filename":"synthetic-chain.csv","Content-Type":"application/octet-stream"})
    assert upload.status_code==200,upload.text
    uploaded=upload.json();dataset_id=uploaded["metadata"]["dataset_id"]
    assert uploaded["metadata"]["source_id"]=="fixture"
    assert "close" in uploaded["columns"]
    context={"underlying":"NIFTY","spot":23000,"valuation_datetime":"2026-11-27T12:00:00","expiry_time":"15:30","risk_free_rate":0.05,"dividend_yield":0.01}
    validation=client.post(f"/api/workspaces/{dataset_id}/validate",json={"mapping":uploaded["suggested_mapping"],"context":context})
    assert validation.status_code==200,validation.text
    validated=validation.json()
    assert validated["row_count"]==4
    assert validated["conflicting_duplicate_rows_excluded"]==2
    assert validated["valid_rows"]==2
    analysis=client.post(f"/api/workspaces/{dataset_id}/analyze-chain",json={"expiry":"2026-12-31","price_basis":"mid"})
    assert analysis.status_code==200,analysis.text
    result=analysis.json()
    assert result["summary"]["input_rows"]==2
    assert result["summary"]["valid_iv_rows"]==2
    assert all(x["price_class"]=="USER_UPLOADED_MID_NOT_EXECUTABLE" for x in result["data"])
    assert "not executable" in result["label"]
    assert client.get(f"/api/workspaces/{dataset_id}").json()["analysis"]["result_class"]=="USER_UPLOADED_MARK_ANALYSIS_NOT_EXECUTABLE"
    assert list(tmp_path.glob("user_workspaces/*/source.csv"))


def test_workspace_rejects_unmapped_columns_and_bad_bid_ask(tmp_path, monkeypatch):
    monkeypatch.setattr(workspaces,"WORKSPACE_ROOT",tmp_path/"user_workspaces")
    client=TestClient(app)
    csv=b"timestamp,expiry,strike,option_type,close,bid,ask\n2026-11-27,2026-12-31,23000,PE,5,7,6\n"
    upload=client.post("/api/workspaces/upload?dataset_kind=historical_options",content=csv,
        headers={"X-Filename":"fixture.csv","Content-Type":"application/octet-stream"})
    wid=upload.json()["metadata"]["dataset_id"]
    mapping=upload.json()["suggested_mapping"]
    response=client.post(f"/api/workspaces/{wid}/validate",json={"mapping":mapping,"context":{"underlying":"NIFTY"}})
    assert response.status_code==200,response.text
    result=response.json()
    assert result["valid_rows"]==0
    assert result["quality_counts"]["INVALID_BID_ASK"]==1
    assert client.post(f"/api/workspaces/{wid}/analyze-chain",json={}).status_code==409


def test_workspace_upload_rejects_unsupported_format():
    client=TestClient(app)
    response=client.post("/api/workspaces/upload?dataset_kind=current_chain",content=b"x",
        headers={"X-Filename":"not-a-market-file.txt"})
    assert response.status_code==415
