"""Optional TrueData adapter for the Phase 20 canonical market snapshot.

The adapter imports the vendor SDK lazily. It never creates orders. Credentials,
expiry and the applicable NIFTY lot size are deployment configuration, not data
inferred from a price feed.
"""
from __future__ import annotations

from datetime import date, datetime, time
import os
from threading import RLock
import time as time_module
from zoneinfo import ZoneInfo

import pandas as pd


IST = ZoneInfo("Asia/Kolkata")


class ProviderDataUnavailable(RuntimeError):
    """A connected feed has not delivered a usable initial quote yet."""


def _as_dict(value):
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return {key: getattr(value, key) for key in
            ("timestamp", "symbol", "ltp", "last_price", "price", "bid", "ask",
             "bid_qty", "ask_qty", "strike", "type", "volume", "oi")
            if hasattr(value, key)}


def _level_one(value, fallback_size=None):
    """Read the documented NSE Level 1 [(price, displayed_size)] payload."""
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        if isinstance(first, (list, tuple)) and len(first) >= 2:
            return float(first[0]), float(first[1])
    if isinstance(value, dict):
        return float(value.get("price")), float(value.get("quantity", fallback_size))
    if value is not None and fallback_size is not None:
        return float(value), float(fallback_size)
    raise ValueError("Level 1 side has no price and displayed size")


class TrueDataMarketDataProvider:
    """Fetch one observed NIFTY spot + bid/ask option chain from TrueData.

    `client` injection is intended for deterministic integration tests. The
    production client follows the documented TrueData `TD_live` interface.
    """
    name = "TRUEDATA"

    def __init__(self, username, password, expiry, lot_size, *, source_kind="LIVE",
                 chain_length=20, client=None, client_factory=None):
        if not username or not password:
            raise ValueError("TrueData username and password are required")
        if not lot_size or int(lot_size) <= 0:
            raise ValueError("Configure the applicable NIFTY contract lot size")
        self.username = username
        self.password = password
        self.expiry_date = pd.Timestamp(expiry).date()
        self.lot_size = int(lot_size)
        self.source_kind = str(source_kind).upper()
        if self.source_kind != "LIVE":
            raise ValueError("This TrueData adapter implements the live WebSocket feed only; delayed mode needs a separately verified vendor interface")
        self.chain_length = int(chain_length)
        if self.chain_length < 1 or self.chain_length > 100:
            raise ValueError("chain_length must be between 1 and 100")
        self.client = client
        self._chain = None
        self._client_factory = client_factory
        self._injected_client = client is not None
        self._lock = RLock()
        self._reconnect_count = 0
        self._consecutive_failures = 0
        self._last_success_at = None
        self._last_failure_at = None
        self._last_failure_type = None
        self._latest_bidask = {}

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        required = ["TRUEDATA_USERNAME", "TRUEDATA_PASSWORD",
                    "TRUEDATA_NIFTY_EXPIRY", "TRUEDATA_NIFTY_LOT_SIZE"]
        missing = [key for key in required if not str(env.get(key, "")).strip()]
        if missing:
            raise ValueError("Missing required provider environment variables: " + ", ".join(missing))
        return cls(env["TRUEDATA_USERNAME"], env["TRUEDATA_PASSWORD"],
                   env["TRUEDATA_NIFTY_EXPIRY"], env["TRUEDATA_NIFTY_LOT_SIZE"],
                   source_kind=env.get("TRUEDATA_SOURCE_KIND", "LIVE"),
                   chain_length=int(env.get("TRUEDATA_CHAIN_LENGTH", "20")))

    def _connect(self):
        if self.client is not None and (self._chain is not None or hasattr(self.client, "get_option_chain")):
            return
        if self._client_factory is not None:
            client = self._client_factory(self.username, self.password)
        else:
            try:
                from truedata import TD_live
            except ImportError as exc:
                raise RuntimeError("TrueData SDK is unavailable; install the vendor SDK from your licensed account documentation") from exc
            client = TD_live(self.username, self.password)
        self.client = client
        self._chain = None
        callback = getattr(client, "bidask_callback", None)
        if callable(callback):
            callback(self._capture_bidask)
        client.start_live_data(["NIFTY 50"])
        self._chain = client.start_option_chain(
            "NIFTY", datetime.combine(self.expiry_date, time(15, 30)),
            chain_length=self.chain_length, bid_ask=True, greek=False)
        time_module.sleep(0.5)  # bounded first-tick warm-up; later reads are non-blocking

    def _capture_bidask(self, event):
        """Keep the latest timestamped Level 1 callback per exchange symbol."""
        try:
            row = _as_dict(event)
            symbol = str(row["symbol"]).strip()
            stamp = pd.Timestamp(row["timestamp"])
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize(IST)
            bid, bid_size = _level_one(row.get("bid"), row.get("bid_qty"))
            ask, ask_size = _level_one(row.get("ask"), row.get("ask_qty"))
            if symbol:
                with self._lock:
                    self._latest_bidask[symbol] = {"timestamp": stamp.tz_convert("UTC"),
                        "bid": bid, "bid_qty": bid_size, "ask": ask, "ask_qty": ask_size}
        except (KeyError, TypeError, ValueError):
            return

    def _disconnect(self):
        if self._chain is not None and hasattr(self._chain, "stop_option_chain"):
            try:
                self._chain.stop_option_chain()
            except Exception:
                pass
        if self.client is not None and hasattr(self.client, "disconnect"):
            try:
                self.client.disconnect()
            except Exception:
                pass
        self.client = None
        self._chain = None

    def _chain_frame(self):
        if self.client is not None and hasattr(self.client, "get_option_chain"):
            frame = self.client.get_option_chain("NIFTY", self.expiry_date)
        else:
            self._connect()
            frame = self._chain.get_option_chain()
        if isinstance(frame, pd.DataFrame):
            return frame.copy()
        return pd.DataFrame(frame)

    def _spot(self):
        self._connect()
        if hasattr(self.client, "get_spot_snapshot"):
            row = _as_dict(self.client.get_spot_snapshot("NIFTY 50"))
        else:
            live = getattr(self.client, "live_data", {})
            row = _as_dict(live.get("NIFTY 50") if isinstance(live, dict) else None)
        price = row.get("ltp", row.get("last_price", row.get("price")))
        stamp = row.get("timestamp", row.get("time"))
        if price is None or stamp is None:
            raise ProviderDataUnavailable("TrueData NIFTY spot tick is not available yet")
        stamp = pd.Timestamp(stamp)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(IST)
        return float(price), stamp.tz_convert("UTC")

    def _fetch_snapshot_once(self):
        frame = self._chain_frame()
        if frame.empty:
            raise ProviderDataUnavailable("TrueData option chain has not delivered an initial snapshot")
        spot, spot_time = self._spot()
        required = {"symbols", "strike", "type", "bid", "bid_qty", "ask", "ask_qty", "ltt"}
        if not required.issubset(frame.columns):
            raise RuntimeError(f"TrueData option chain lacks required fields: {sorted(required - set(frame.columns))}")
        expiry = pd.Timestamp(datetime.combine(self.expiry_date, time(15, 30), tzinfo=IST))
        quotes = []
        timestamps = [spot_time]
        for row in frame.to_dict("records"):
            try:
                contract_id = str(row["symbols"]).strip()
                live_quote = self._latest_bidask.get(contract_id)
                if live_quote is not None:
                    qt = pd.Timestamp(live_quote["timestamp"])
                    bid, bid_qty = live_quote["bid"], live_quote["bid_qty"]
                    ask, ask_qty = live_quote["ask"], live_quote["ask_qty"]
                else:
                    quote_stamp = row.get("quote_timestamp", row.get("timestamp"))
                    if quote_stamp is None or pd.isna(quote_stamp):
                        # `ltt` is last trade time, not a timestamp for best-bid/ask.
                        continue
                    qt = pd.Timestamp(quote_stamp)
                    bid, bid_qty = _level_one(row.get("bid"), row.get("bid_qty"))
                    ask, ask_qty = _level_one(row.get("ask"), row.get("ask_qty"))
                if qt.tzinfo is None:
                    qt = qt.tz_localize(IST)
                qt = qt.tz_convert("UTC")
                typ = str(row["type"]).upper()
                option_type = "CALL" if typ in {"CE", "CALL"} else "PUT" if typ in {"PE", "PUT"} else None
                if not option_type:
                    continue
                if not contract_id:
                    continue
                suffix = "CE" if option_type == "CALL" else "PE"
                expected_id = f"NIFTY{self.expiry_date:%y%m%d}{int(float(row['strike']))}{suffix}"
                if contract_id.upper() != expected_id:
                    continue
                quotes.append({
                    "timestamp": qt, "contract_id": contract_id,
                    "strike": float(row["strike"]), "option_type": option_type,
                    "expiry_timestamp": expiry, "bid_price": float(bid),
                    "ask_price": float(ask), "bid_quantity": float(bid_qty),
                    "ask_quantity": float(ask_qty), "lot_size": self.lot_size,
                    "last_traded_price": row.get("ltp"), "volume": row.get("volume"),
                    "open_interest": row.get("oi"),
                    "quote_source": "TrueData Level 1 observed bid/ask",
                })
                timestamps.append(qt)
            except (TypeError, ValueError, KeyError):
                continue
        if not quotes:
            raise ProviderDataUnavailable("TrueData has not supplied timestamped option bid/ask callbacks for the selected expiry")
        return {"timestamp": max(timestamps), "spot_timestamp": spot_time,
                "source_kind": self.source_kind, "source_id": "TrueData NSE/NFO Level 1",
                "underlying": "NIFTY", "spot": spot, "options": quotes}

    def fetch_snapshot(self):
        with self._lock:
            attempts = 2 if not self._injected_client else 1
            for attempt in range(attempts):
                try:
                    self._connect()
                    payload = self._fetch_snapshot_once()
                    self._last_success_at = pd.Timestamp.now(tz="UTC").isoformat()
                    self._consecutive_failures = 0
                    self._last_failure_type = None
                    return payload
                except ProviderDataUnavailable as exc:
                    self._consecutive_failures += 1
                    self._last_failure_at = pd.Timestamp.now(tz="UTC").isoformat()
                    self._last_failure_type = type(exc).__name__
                    raise
                except Exception as exc:
                    self._consecutive_failures += 1
                    self._last_failure_at = pd.Timestamp.now(tz="UTC").isoformat()
                    self._last_failure_type = type(exc).__name__
                    if attempt + 1 >= attempts:
                        raise
                    self._disconnect()
                    self._reconnect_count += 1
            return None

    def health_status(self):
        return {"reconnect_count": self._reconnect_count,
                "consecutive_failures": self._consecutive_failures,
                "last_success_at": self._last_success_at,
                "last_failure_at": self._last_failure_at,
                "last_failure_type": self._last_failure_type}

    def close(self):
        with self._lock:
            self._disconnect()


def provider_from_environment(environ=None):
    """Return no provider unless explicitly configured and fully credentialed."""
    env = os.environ if environ is None else environ
    selected = str(env.get("VOLATILITYLAB_MARKET_PROVIDER", "")).strip().lower()
    if not selected:
        return None
    if selected != "truedata":
        raise ValueError(f"Unsupported VOLATILITYLAB_MARKET_PROVIDER: {selected}")
    return TrueDataMarketDataProvider.from_env(env)
