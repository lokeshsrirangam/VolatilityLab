import pandas as pd
import pytest

from src.data.historical_options_quotes import (
    CANONICAL_COLUMNS, DelimitedQuoteAdapter, canonical_contract_id, validate_quotes,
)
from src.backtesting.options_execution import (
    ExecutionCosts, simulate_multileg_fill, settle_expired_option_leg,
)


def fixture_quote(**changes):
    row = {
        "exchange": "NSE", "underlying": "NIFTY", "timestamp": "2025-01-02T09:15:00+05:30",
        "expiry": "2025-01-30", "strike": 23000, "option_type": "CE",
        "bid_price": 100, "ask_price": 101, "bid_quantity": 50, "ask_quantity": 100,
        "last_traded_price": 100.5, "volume": 2000, "open_interest": 5000,
        "source_id": "fixture", "source_file": "synthetic_test_fixture.csv",
        "source_record_id": "1", "source_timestamp": "2025-01-02T09:15:00+05:30",
        "ingested_at": "2025-01-02T04:00:01Z", "license_tag": "SYNTHETIC_TEST_ONLY",
    }
    row["contract_id"] = canonical_contract_id("NSE", "NIFTY", "2025-01-30", 23000, "CALL")
    row.update(changes)
    return row


def test_canonical_schema_normalizes_and_keeps_missing_optionals_null():
    source = pd.DataFrame([{"stamp": "2025-01-02T09:15:00+05:30", "exp": "2025-01-30",
                            "strike": 23000, "kind": "CE", "bid": 100, "ask": 101}])
    adapter = DelimitedQuoteAdapter()
    result = adapter.normalize(source, source_id="test", column_map={
        "timestamp": "stamp", "expiry": "exp", "strike": "strike", "option_type": "kind",
        "underlying": "underlying_missing", "bid_price": "bid", "ask_price": "ask",
    }, ingested_at="2025-01-02T04:00:01Z")
    assert list(result.columns) == CANONICAL_COLUMNS
    assert result.bid_price.iloc[0] == 100
    assert pd.isna(result.bid_quantity.iloc[0])
    assert result.exchange.iloc[0] == "NSE"


def test_validation_accepts_good_quote_and_quarantines_bad_contract_or_crossed_market():
    rows = [fixture_quote(), fixture_quote(source_record_id="2", ask_price=99),
            fixture_quote(source_record_id="3", contract_id="wrong")]
    good, quarantine, counts, stats = validate_quotes(pd.DataFrame(rows))
    assert len(good) == 1
    assert len(quarantine) == 2
    assert set(quarantine.quality_reason) == {"CROSSED_MARKET", "CONTRACT_ID_MISMATCH"}
    assert stats["accepted_rows"] == 1


def test_exact_duplicate_collapses_and_conflicting_duplicate_is_quarantined():
    original = fixture_quote()
    exact_copy = dict(original, source_record_id="2", ingested_at="2025-01-02T04:01:00Z")
    accepted, quarantine, _, stats = validate_quotes(pd.DataFrame([original, exact_copy]))
    assert len(accepted) == 1 and len(quarantine) == 0
    assert stats["exact_duplicate_extra_rows"] == 1
    conflict = dict(original, source_record_id="3", ask_price=102)
    accepted, quarantine, _, stats = validate_quotes(pd.DataFrame([original, conflict]))
    assert len(accepted) == 0 and len(quarantine) == 2
    assert stats["conflicting_key_groups"] == 1


def test_stale_and_future_reference_quotes_are_quarantined():
    rows = [fixture_quote(), fixture_quote(source_record_id="2", timestamp="2025-01-02T09:00:00+05:30"),
            fixture_quote(source_record_id="3", timestamp="2025-01-02T09:16:00+05:30")]
    accepted, quarantine, _, _ = validate_quotes(pd.DataFrame(rows), reference_time="2025-01-02T09:15:30+05:30",
                                                   max_quote_age="2min")
    assert len(accepted) == 1
    assert set(quarantine.quality_reason) == {"STALE_QUOTE", "FUTURE_TIMESTAMP"}


def test_multileg_execution_is_asof_directional_and_size_capped():
    t = "2025-01-02T09:15:00Z"
    quotes = pd.DataFrame([
        {"timestamp": t, "contract_id": "C1", "bid_price": 99, "ask_price": 100,
         "bid_quantity": 50, "ask_quantity": 100, "source_id": "real-file"},
        {"timestamp": "2025-01-02T09:16:00Z", "contract_id": "C2", "bid_price": 199,
         "ask_price": 200, "bid_quantity": 100, "ask_quantity": 100, "source_id": "future"},
    ])
    legs = pd.DataFrame([
        {"contract_id": "C1", "side": "buy", "requested_contracts": 2, "lot_size": 50},
    ])
    result = simulate_multileg_fill(legs, quotes, t, ExecutionCosts(brokerage_per_order=5, slippage_per_unit=.1))
    assert result.fill_price.tolist() == [100]
    assert result.filled_contracts.tolist() == [2]
    assert result.modeled_fill_price_after_slippage.tolist() == [100.1]
    assert result.transaction_cost.tolist() == pytest.approx([15])
    assert result.attrs["strategy_fill_status"] == "FILLED"
    # A request after the only eligible quote cannot use the later quote for C2.
    future_leg = pd.DataFrame([{"contract_id": "C2", "side": "sell", "requested_contracts": 1, "lot_size": 50}])
    with pytest.raises(ValueError, match="No quote at or before"):
        simulate_multileg_fill(future_leg, quotes, t)


def test_multileg_reports_partial_fill_when_top_size_is_insufficient():
    quotes = pd.DataFrame([{"timestamp": "2025-01-02T09:15:00Z", "contract_id": "C1",
        "bid": 99, "ask": 100, "bid_size": 50, "ask_size": 75}])
    legs = pd.DataFrame([{"contract_id": "C1", "side": "buy", "requested_contracts": 2, "lot_size": 50}])
    result = simulate_multileg_fill(legs, quotes, "2025-01-02T09:15:00Z")
    assert result.filled_contracts.iloc[0] == 1
    assert result.execution_status.iloc[0] == "PARTIAL_FILL"
    assert result.attrs["strategy_fill_status"] == "PARTIAL_OR_UNHEDGED"


def test_expiry_settlement_requires_explicit_provenance_and_uses_historical_lot_size():
    result = settle_expired_option_leg("CE", 100, "2025-01-30T10:00:00Z",
        "2025-01-30T10:01:00Z", 110, signed_contracts=2, lot_size=25,
        entry_fill=8, settlement_source="official_settlement_fixture", settlement_cost=10)
    assert result["intrinsic_value"] == 10
    assert result["settlement_cash"] == 500
    assert result["entry_premium_cash"] == -400
    assert result["net_pnl"] == 90
    with pytest.raises(ValueError, match="settlement provenance"):
        settle_expired_option_leg("PE", 100, "2025-01-30", "2025-01-30", 90,
                                  1, 25, 2, "")
    with pytest.raises(ValueError, match="precede"):
        settle_expired_option_leg("PE", 100, "2025-01-30T10:00:00Z",
                                  "2025-01-30T09:59:00Z", 90, 1, 25, 2, "official")

