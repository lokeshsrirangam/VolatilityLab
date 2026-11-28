from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from src.paper_trading.truedata_provider import (
    TrueDataMarketDataProvider, provider_from_environment,
)
from src.paper_trading.engine import validate_snapshot
from src.paper_trading.engine import PaperTradingEngine
from src.paper_trading.model_context import FreshModelContextProvider


class FakeTrueDataClient:
    def __init__(self, timestamp):
        self.timestamp = timestamp

    def get_spot_snapshot(self, symbol):
        assert symbol == "NIFTY 50"
        return {"timestamp": self.timestamp, "ltp": 24000.0}

    def get_option_chain(self, symbol, expiry):
        assert symbol == "NIFTY" and expiry == date(2026, 12, 3)
        return pd.DataFrame([{
            "symbols": "NIFTY26120324000CE", "strike": 24000,
            "type": "CE", "ltp": 125, "ltt": self.timestamp,
            "bid": 124, "bid_qty": 650, "ask": 126,
            "ask_qty": 650, "volume": 10000, "oi": 25000,
        }])


def test_truedata_adapter_converts_observed_fields_to_canonical_snapshot():
    stamp = pd.Timestamp("2026-11-27T10:00:00+05:30")
    provider = TrueDataMarketDataProvider("user", "secret", "2026-12-03", 65,
        client=FakeTrueDataClient(stamp))
    provider._capture_bidask({"symbol":"NIFTY26120324000CE", "timestamp":stamp,
        "bid":[(124,650)], "ask":[(126,650)]})
    payload = provider.fetch_snapshot()
    assert payload["source_kind"] == "LIVE"
    assert payload["spot"] == 24000
    quote = payload["options"][0]
    assert (quote["bid_price"], quote["ask_price"]) == (124, 126)
    assert quote["bid_quantity"] == quote["ask_quantity"] == 650
    assert quote["lot_size"] == 65
    assert quote["option_type"] == "CALL"
    assert quote["timestamp"] == stamp.tz_convert("UTC")
    checked = validate_snapshot(payload, now=stamp, max_age_seconds=30)
    assert checked.source_id == "TrueData NSE/NFO Level 1"
    assert checked.options[0]["contract_id"] == "NIFTY26120324000CE"


def test_environment_configuration_is_opt_in_and_requires_all_nonsecret_metadata():
    assert provider_from_environment({}) is None
    with pytest.raises(ValueError, match="TRUEDATA_USERNAME"):
        provider_from_environment({"VOLATILITYLAB_MARKET_PROVIDER": "truedata"})
    env = {"VOLATILITYLAB_MARKET_PROVIDER": "truedata",
           "TRUEDATA_USERNAME": "test-user", "TRUEDATA_PASSWORD": "test-only",
           "TRUEDATA_NIFTY_EXPIRY": "2026-12-03", "TRUEDATA_NIFTY_LOT_SIZE": "65"}
    adapter = provider_from_environment(env)
    assert adapter.name == "TRUEDATA"
    with pytest.raises(ValueError, match="live WebSocket feed only"):
        TrueDataMarketDataProvider("user", "pass", "2026-12-03", 65, source_kind="DELAYED")


def test_connection_failure_stops_paper_engine_and_clears_signals(tmp_path):
    class BrokenProvider:
        name = "TRUEDATA"
        def fetch_snapshot(self):
            raise TimeoutError("test-only outage")

    engine = PaperTradingEngine(tmp_path / "paper.sqlite3", provider=BrokenProvider(),
        clock=lambda: pd.Timestamp("2026-11-27T10:00:00Z"))
    result = engine.refresh()
    assert result["status"] == "MARKET_DATA_UNAVAILABLE"
    assert result["signals"] == []
    assert engine.status()["provider"]["status"] == "NO_DATA"
    assert engine.status()["running"] is False


def test_fresh_models_reject_spot_return_when_prior_session_features_are_missing(tmp_path):
    import shutil
    from pathlib import Path

    source = Path("data/features/nifty_features.csv")
    if not source.exists():
        pytest.skip("Project NIFTY feature source is unavailable")
    shutil.copy(source, tmp_path / "nifty_features.csv")
    last_date = pd.read_csv(source, usecols=["Date"]).Date.pipe(pd.to_datetime).max()
    market_date = last_date + pd.offsets.BDay(2)
    snapshot = SimpleNamespace(timestamp=pd.Timestamp(market_date.date()).tz_localize("Asia/Kolkata"), spot=24000)
    context_provider = FreshModelContextProvider(tmp_path)
    with pytest.raises(ValueError, match="immediately prior session"):
        context_provider.context_asof_snapshot(snapshot)


def test_feature_refresh_rebuilds_atomically_from_newer_completed_local_spot_file(tmp_path):
    from src.paper_trading.model_context import FreshModelContextProvider
    raw = tmp_path / "raw" / "spot" / "nifty_50_daily.csv"
    raw.parent.mkdir(parents=True)
    dates = pd.bdate_range("2026-01-01", periods=5)
    pd.DataFrame({"Date":dates, "Open":[100,101,102,103,104],
        "High":[101,102,103,104,105], "Low":[99,100,101,102,103],
        "Close":[100,101,102,103,104], "Volume":[1000]*5}).to_csv(raw,index=False)
    provider = FreshModelContextProvider(tmp_path / "features")
    assert provider.refresh_completed_session_features() is True
    output = pd.read_csv(provider.feature_file, parse_dates=["Date"])
    assert output.Date.max() == dates[-1]
    assert {"log_return", "volatility_20d", "volatility_60d"}.issubset(output.columns)
    assert provider.refresh_completed_session_features() is False
