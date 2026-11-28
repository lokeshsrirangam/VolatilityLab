import numpy as np
import pandas as pd
import pytest

from src.data.clean_options_dataset import (
    normalize_and_deduplicate, canonical_contract_id, _synchronize_spot, _build_snapshot,
    TIMEZONE,
)
from src.pricing.black_scholes import black_scholes_price


def raw_row(timestamp, option_type="CE", close=5.0, volume=0, open_interest=0,
            trading_day="2025-01-02", expiry="2025-01-09", strike=100):
    return {
        "timestamp": timestamp, "trading_day": trading_day, "expiry": expiry,
        "symbol": "NIFTY", "strike": strike, "option_type": option_type,
        "open": close, "high": close, "low": close, "close": close,
        "volume": volume, "open_interest": open_interest,
    }


def test_contract_identifier_is_canonical():
    assert canonical_contract_id(" nifty ", "2025-01-09", 100.0, "call") == "NIFTY|2025-01-09|100|CALL"
    with pytest.raises(ValueError):
        canonical_contract_id("NIFTY", "2025-01-09", np.nan, "CALL")


def test_exact_duplicates_collapse_and_conflicts_are_quarantined_whole():
    call = raw_row("2025-01-02 15:24:00+05:30", "CE", 5.0, volume=10)
    put = raw_row("2025-01-02 15:24:00+05:30", "PE", 6.0, volume=4)
    conflict = raw_row("2025-01-02 15:24:00+05:30", "CE", 5.5, volume=10)
    raw = pd.DataFrame([call, call.copy(), put, conflict])
    clean, quarantine, stats = normalize_and_deduplicate(raw, pd.Timestamp("2025-01-09").date(), "2025-01-09.parquet")
    assert stats["exact_duplicate_extra_rows_removed"] == 1
    assert stats["repeated_key_rows_before_exact_dedup"] == 3
    assert stats["repeated_key_groups_before_exact_dedup"] == 1
    assert stats["price_conflict_groups"] == 1
    assert stats["rows_cleaned"] == 1
    assert clean.option_type.tolist() == ["PUT"]
    assert len(quarantine) == 2
    assert set(quarantine.quarantine_reason) == {"CONFLICTING_ROWS_FOR_CONTRACT_TIMESTAMP_KEY"}
    assert clean.contract_id.iloc[0] == "NIFTY|2025-01-09|100|PUT"
    assert str(clean.timestamp.iloc[0].tz) == TIMEZONE


def test_spot_synchronization_is_backward_only():
    raw = pd.DataFrame([raw_row("2025-01-02 15:24:30+05:30", close=5.0)])
    clean, _, _ = normalize_and_deduplicate(raw, pd.Timestamp("2025-01-09").date())
    spot = pd.DataFrame({
        "spot_timestamp": pd.to_datetime(["2025-01-02 15:24:00+05:30", "2025-01-02 15:25:00+05:30"]),
        "spot_close": [99.0, 101.0],
    })
    result = _synchronize_spot(clean, spot)
    assert result.spot_close.iloc[0] == 99.0
    assert result.spot_timestamp.iloc[0] < result.timestamp.iloc[0]
    assert result.spot_synchronized.iloc[0]


def test_snapshot_calculates_iv_and_greeks_only_for_valid_close_and_keeps_zero_activity():
    timestamp = pd.Timestamp("2025-01-02 15:24:00", tz=TIMEZONE)
    expiry = pd.Timestamp("2025-01-09 15:30:00", tz=TIMEZONE)
    t = (expiry - timestamp).total_seconds() / (365 * 24 * 3600)
    premium = black_scholes_price(100, 100, t, 0.05, 0.20, "call", 0.01)
    raw = pd.DataFrame([raw_row(timestamp, "CE", premium, volume=0, open_interest=0)])
    clean, _, _ = normalize_and_deduplicate(raw, pd.Timestamp("2025-01-09").date())
    spot = pd.DataFrame({"spot_timestamp": [timestamp], "spot_close": [100.0]})
    snapshot = _build_snapshot(_synchronize_spot(clean, spot))
    assert len(snapshot) == 1
    row = snapshot.iloc[0]
    assert row.volume == 0 and row.open_interest == 0
    assert row.iv_greek_status == "VALID_IV_AND_GREEKS"
    assert row.implied_volatility == pytest.approx(0.20, abs=1e-5)
    assert np.isfinite([row.delta, row.gamma, row.theta_per_calendar_day, row.vega_per_1pct_iv]).all()
    assert row.price_type == "indicative_1m_candle_close_not_executable_quote"
    assert row.bar_available_at == row.timestamp + pd.Timedelta(minutes=1)
    assert row.bar_available_at <= row.snapshot_available_at
    assert pd.isna(row.bid) and pd.isna(row.ask)
