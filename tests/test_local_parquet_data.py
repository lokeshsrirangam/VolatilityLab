import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from backend.app.services import local_parquet_data as adapter


def _write_fixture(tmp_path, monkeypatch):
    options_root = tmp_path / "options_clean"
    part = options_root / "expiry=2024-12-05" / "part-0.parquet"
    part.parent.mkdir(parents=True)
    local = pd.Timestamp("2024-12-02 10:00", tz="Asia/Kolkata")
    source = pd.DataFrame({
        "timestamp": [local, local, local], "trading_day": [local.date()] * 3,
        "expiry": ["2024-12-05"] * 3, "expiry_date": [local.date()] * 3,
        "strike": [22000.0, 22000.0, 22100.0],
        "option_type": ["CE", "PE", "CE"], "close": [100.0, 110.0, 50.0],
        "underlying": ["NIFTY"] * 3, "ohlc_valid": [True] * 3,
        "spot_synchronized": [True] * 3, "spot_age_seconds": [0.0] * 3,
    })
    pq.write_table(pa.Table.from_pandas(source, preserve_index=False), part)
    spot_path = tmp_path / "spot.parquet"
    spot_times = pd.to_datetime(["2024-12-02 09:59:00+05:30", "2024-12-02 10:01:00+05:30"])
    spot = pd.DataFrame({"timestamp": spot_times, "close": [24000.0, 24010.0], "symbol": ["NIFTY"] * 2})
    pq.write_table(pa.Table.from_pandas(spot, preserve_index=False), spot_path)
    audit = tmp_path / "audit.csv"
    pd.DataFrame({"source_file": ["2024-12-05.parquet"]}).to_csv(audit, index=False)
    monkeypatch.setattr(adapter, "OPTIONS_ROOT", options_root)
    monkeypatch.setattr(adapter, "SPOT_PATH", spot_path)
    monkeypatch.setattr(adapter, "AUDIT_PATH", audit)


def test_local_adapter_filters_and_uses_backward_spot_match(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    loaded = adapter.load_local_parquet(
        start_date="2024-12-02", end_date="2024-12-02", expiry="2024-12-05",
        strike_min=22000, strike_max=22000, option_type="CALL", max_spot_age_seconds=90,
    )
    assert len(loaded.options) == 1
    assert loaded.options.iloc[0].option_type == "CALL"
    assert loaded.options.iloc[0].spot_close == 24000
    assert loaded.options.iloc[0].spot_age_seconds == 60
    assert loaded.metadata["backward_spot_matches"] == 1


def test_local_adapter_rejects_future_only_spot_match(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    try:
        adapter.load_local_parquet(
            start_date="2024-12-02", end_date="2024-12-02", expiry="2024-12-05",
            option_type="PUT", max_spot_age_seconds=30,
        )
    except ValueError as exc:
        assert "No options marks" in str(exc) or "No prior" in str(exc)
    else:
        raise AssertionError("Future spot print must not be used to match an options observation")


def test_local_adapter_filters_canonical_call_put_values(tmp_path, monkeypatch):
    _write_fixture(tmp_path, monkeypatch)
    part = next(adapter.OPTIONS_ROOT.glob("expiry=*/part-0.parquet"))
    frame = pd.read_parquet(part)
    frame["option_type"] = ["CALL", "PUT", "CALL"]
    frame.to_parquet(part, index=False)

    loaded = adapter.load_local_parquet(
        start_date="2024-12-02", end_date="2024-12-02", expiry="2024-12-05",
        strike_min=22000, strike_max=22000, option_type="CALL", max_spot_age_seconds=90,
    )

    assert len(loaded.options) == 1
    assert loaded.options.iloc[0].option_type == "CALL"


def test_local_adapter_rejects_broad_all_expiry_scan_before_reading_partitions():
    try:
        adapter.load_local_parquet(start_date="2021-05-24", end_date="2026-06-03", expiry=None)
    except ValueError as exc:
        assert "Select one expiry" in str(exc)
        assert "45 calendar days" in str(exc)
    else:
        raise AssertionError("Unbounded all-expiry scans must be rejected before loading Parquet data")
