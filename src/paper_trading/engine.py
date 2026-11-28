"""Virtual-only options paper trading over licensed, fresh market quotes.

There is intentionally no broker/exchange client in this package. Provider
adapters can only return market data; every order is persisted as a simulation.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import wraps
import json
from pathlib import Path
import sqlite3
from threading import RLock
from time import perf_counter
from typing import Protocol
from uuid import uuid4

import numpy as np
import pandas as pd

from src.backtesting.historical_strategy_backtest import STRATEGIES, _legs as select_strategy_legs
from src.backtesting.options_execution import settle_expired_option_leg
from src.pricing.implied_volatility import calculate_iv
from src.strategies.options_payoffs import OptionLeg, payoff_profile, aggregate_greeks


SOURCE_KINDS = {"LIVE", "DELAYED", "HISTORICAL", "SIMULATED"}
TRADEABLE_SOURCE_KINDS = {"LIVE", "DELAYED"}
DEFAULT_CONFIG = {
    "virtual_capital": 1_000_000.0,
    "brokerage_per_leg_order": 20.0,
    "exchange_charge_per_leg_order": 0.0,
    "regulatory_charge_per_leg_order": 0.0,
    "taxes_per_leg_order": 0.0,
    "slippage_per_unit": 0.0,
    "risk_free_rate": 0.05,
    "dividend_yield": 0.01,
    "max_market_age_seconds": 30.0,
    "max_model_age_days": 3.0,
    "max_positions": 5,
    "max_daily_loss": 20_000.0,
    "max_drawdown_fraction": 0.20,
    "max_position_risk_fraction": 0.02,
    "max_portfolio_risk_fraction": 0.10,
    "max_abs_delta": 10.0,
    "max_abs_gamma": 0.1,
    "max_abs_vega_per_1pct": 500.0,
    "signal_threshold_vol_points": 2.0,
    "direction_threshold": 0.5,
    "stop_loss_pnl": None,
    "profit_target_pnl": None,
}


class MarketDataProvider(Protocol):
    """Provider adapter contract. Data provenance is mandatory."""
    name: str

    def fetch_snapshot(self) -> dict | None:
        """Return one canonical market snapshot or None when unavailable."""


class ModelContextProvider(Protocol):
    def context_asof(self, timestamp: pd.Timestamp) -> dict | None:
        """Return already-computed GARCH/EGARCH/ML/regime features as of time."""


class NoMarketDataProvider:
    name = "NOT_CONFIGURED"

    def fetch_snapshot(self):
        return None


@dataclass(frozen=True)
class MarketSnapshot:
    timestamp: pd.Timestamp
    source_kind: str
    source_id: str
    underlying: str
    spot: float
    options: tuple[dict, ...]
    settlements: tuple[dict, ...] = ()


def validate_snapshot(payload, *, now=None, max_age_seconds=30, allow_simulated=False):
    """Validate canonical spot/option quotes and reject stale/future prices."""
    if not isinstance(payload, dict):
        raise ValueError("Provider returned no canonical market snapshot")
    kind = str(payload.get("source_kind", "")).upper()
    if kind not in SOURCE_KINDS:
        raise ValueError("Market source kind must be LIVE, DELAYED, HISTORICAL, or SIMULATED")
    if kind not in TRADEABLE_SOURCE_KINDS and not (allow_simulated and kind == "SIMULATED"):
        raise ValueError(f"{kind} data cannot be used to create paper orders")
    source_id = str(payload.get("source_id", "")).strip()
    if not source_id:
        raise ValueError("Provider must identify the market-data source")
    timestamp = pd.Timestamp(payload.get("timestamp"))
    if timestamp.tzinfo is None:
        raise ValueError("Snapshot timestamp must include a timezone")
    timestamp = timestamp.tz_convert("UTC")
    current = pd.Timestamp(now or datetime.now(timezone.utc))
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    age = (current - timestamp).total_seconds()
    if age < 0:
        raise ValueError("Future-dated market snapshots are rejected")
    if age > float(max_age_seconds):
        raise ValueError(f"Stale market snapshot ({age:.1f}s old)")
    spot_timestamp = pd.Timestamp(payload.get("spot_timestamp", payload.get("timestamp")))
    if spot_timestamp.tzinfo is None:
        raise ValueError("Underlying spot timestamp must include a timezone")
    spot_timestamp = spot_timestamp.tz_convert("UTC")
    spot_age = (timestamp - spot_timestamp).total_seconds()
    if spot_age < 0 or spot_age > float(max_age_seconds):
        raise ValueError("Underlying spot is future-dated or stale relative to the options snapshot")
    spot = float(payload.get("spot", np.nan))
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("Snapshot requires a positive observed underlying price")
    raw = payload.get("options") or []
    quotes = []
    for q in raw:
        if not isinstance(q, dict):
            continue
        try:
            qt = pd.Timestamp(q.get("timestamp", payload["timestamp"]))
            if qt.tzinfo is None:
                continue
            qt = qt.tz_convert("UTC")
            bid, ask = float(q["bid_price"]), float(q["ask_price"])
            bid_size, ask_size = float(q["bid_quantity"]), float(q["ask_quantity"])
            strike = float(q["strike"])
            lot = int(q["lot_size"])
            expiry = pd.Timestamp(q.get("expiry_timestamp", q.get("expiry")))
            if expiry.tzinfo is None:
                continue
            expiry = expiry.tz_convert("UTC")
            option_type = str(q["option_type"]).strip().upper()
            if option_type in {"CE", "CALL"}: option_type = "CALL"
            elif option_type in {"PE", "PUT"}: option_type = "PUT"
            else: continue
            if not str(q.get("contract_id", "")).strip(): continue
            if not all(np.isfinite(v) for v in (bid, ask, bid_size, ask_size, strike)):
                continue
            if bid <= 0 or ask < bid or min(bid_size, ask_size) < 0 or strike <= 0 or lot <= 0:
                continue
            quote_age = (timestamp - qt).total_seconds()
            if quote_age < 0 or quote_age > float(max_age_seconds) or expiry <= timestamp:
                continue
            quotes.append({**q, "timestamp": qt, "expiry": expiry,
                           "option_type": option_type, "bid_price": bid,
                           "ask_price": ask, "bid_quantity": bid_size,
                           "ask_quantity": ask_size, "strike": strike,
                           "lot_size": lot, "contract_id": str(q["contract_id"]),
                           "mid": (bid + ask) / 2})
        except (TypeError, ValueError, KeyError, OverflowError):
            continue
    if not quotes and not payload.get("settlements"):
        raise ValueError("No fresh, valid, sized bid/ask option quotes in provider snapshot")
    ids = [q["contract_id"] for q in quotes]
    if len(ids) != len(set(ids)):
        raise ValueError("Provider snapshot contains duplicate contract quotes")
    settlements = []
    for item in payload.get("settlements", []):
        try:
            settled_at = pd.Timestamp(item["settlement_timestamp"])
            value = float(item["underlying_settlement"])
            if settled_at.tzinfo is None or settled_at.tz_convert("UTC") > timestamp or value < 0:
                continue
            if not str(item.get("settlement_source", "")).strip() or not str(item.get("contract_id", "")).strip():
                continue
            settlements.append({**item, "settlement_timestamp": settled_at.tz_convert("UTC"),
                                "underlying_settlement": value})
        except (KeyError, TypeError, ValueError):
            continue
    return MarketSnapshot(timestamp, kind, source_id,
                          str(payload.get("underlying", "NIFTY")).upper(),
                          spot, tuple(quotes), tuple(settlements))


def generate_signals(snapshot: MarketSnapshot, context, *, config=None):
    """Combine fresh existing-model forecasts, IV and regimes into watch signals."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if not context:
        return [{"strategy": s, "status": "UNAVAILABLE", "reason": "No existing-model context supplied"}
                for s in STRATEGIES]
    try:
        asof = pd.Timestamp(context["as_of"])
        if asof.tzinfo is None: raise ValueError
        asof = asof.tz_convert("UTC")
    except (KeyError, TypeError, ValueError):
        return [{"strategy": s, "status": "UNAVAILABLE", "reason": "Model context has no valid as-of timestamp"}
                for s in STRATEGIES]
    age_days = (snapshot.timestamp - asof).total_seconds() / 86400
    if age_days < 0 or age_days > cfg["max_model_age_days"]:
        return [{"strategy": s, "status": "UNAVAILABLE", "reason": "Model context is future-dated or stale"}
                for s in STRATEGIES]
    forecasts = [float(context[k]) for k in (
        "garch_forecast_volatility_pct", "egarch_forecast_volatility_pct",
        "xgboost_forecast_volatility_pct") if context.get(k) is not None and
        np.isfinite(float(context[k])) and float(context[k]) > 0]
    iv = context.get("atm_iv_pct")
    if iv is not None:
        iv = float(iv)
        if not np.isfinite(iv) or iv <= 0: iv = None
    direction = context.get("market_feature_combo_z")
    direction = float(direction) if direction is not None and np.isfinite(float(direction)) else None
    regime = str(context.get("regime", "UNKNOWN")).upper()
    forecast = float(np.mean(forecasts)) if forecasts else None
    spread = forecast - iv if forecast is not None and iv is not None else None
    checks = {
        "long_call": direction is not None and direction >= cfg["direction_threshold"],
        "long_put": direction is not None and direction <= -cfg["direction_threshold"],
        "bull_call_spread": direction is not None and direction >= cfg["direction_threshold"],
        "bear_put_spread": direction is not None and direction <= -cfg["direction_threshold"],
        "long_straddle": spread is not None and spread >= cfg["signal_threshold_vol_points"],
        "long_strangle": spread is not None and spread >= cfg["signal_threshold_vol_points"],
        "iron_condor": spread is not None and spread <= -cfg["signal_threshold_vol_points"] and
                       regime in {"LOW_VOLATILITY", "NORMAL_VOLATILITY", "HIGH_VOLATILITY"},
    }
    rows = []
    for strategy in STRATEGIES:
        if checks[strategy]:
            reason = "Existing forecast/market-feature rule passed; paper order still requires fresh sized quotes and risk checks"
            status = "READY_FOR_PAPER_REVIEW"
        else:
            required = ("fresh direction feature" if strategy in {"long_call", "long_put", "bull_call_spread", "bear_put_spread"}
                        else "fresh IV and at least one volatility forecast")
            reason = f"{required} not present or configured threshold not met"
            status = "NO_SIGNAL"
        rows.append({"strategy": strategy, "status": status, "reason": reason,
                     "model_as_of": asof.isoformat(), "model_age_seconds": age_days * 86400,
                     "forecast_horizon_days": context.get("forecast_horizon_days"),
                     "training_cutoff_date": context.get("training_cutoff_date"),
                     "model_version": context.get("model_version"),
                     "data_provenance": context.get("data_provenance"),
                     "feature_data_date": context.get("historical_feature_date"),
                     "regime": regime, "implied_volatility_pct": iv,
                     "mean_forecast_volatility_pct": forecast,
                     "forecast_minus_iv_points": spread,
                     "direction_feature_z": direction,
                     "models_used": [k.removesuffix("_forecast_volatility_pct") for k in
                                     ("garch_forecast_volatility_pct", "egarch_forecast_volatility_pct", "xgboost_forecast_volatility_pct")
                                     if context.get(k) is not None]})
    return rows


def _observed_atm_iv_pct(snapshot, config):
    """Calculate nearest-expiry paired ATM IV only from valid observed quotes."""
    expiry = min((q["expiry"] for q in snapshot.options if q["expiry"] > snapshot.timestamp), default=None)
    if expiry is None:
        return None
    chain = [q for q in snapshot.options if q["expiry"] == expiry]
    calls = {q["strike"] for q in chain if q["option_type"] == "CALL"}
    puts = {q["strike"] for q in chain if q["option_type"] == "PUT"}
    pairs = sorted(calls & puts)
    if not pairs:
        return None
    strike = min(pairs, key=lambda k: abs(k - snapshot.spot))
    years = (expiry - snapshot.timestamp).total_seconds() / (365.25 * 86400)
    ivs = []
    for kind in ("CALL", "PUT"):
        q = next(r for r in chain if r["option_type"] == kind and r["strike"] == strike)
        try:
            quoted_iv = float(q.get("implied_volatility", np.nan))
        except (TypeError, ValueError):
            quoted_iv = np.nan
        if not np.isfinite(quoted_iv) or not 0 < quoted_iv < 5:
            try:
                quoted_iv = calculate_iv(q["mid"], snapshot.spot, strike, years,
                    float(config["risk_free_rate"]), float(config["dividend_yield"]),
                    "call" if kind == "CALL" else "put")
            except (ValueError, RuntimeError):
                continue
        ivs.append(quoted_iv)
    return float(np.mean(ivs) * 100) if ivs else None


def _serialized(method):
    """Serialize account mutations within one API worker process."""
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapped


class PaperTradingEngine:
    """Persistent, simulated paper-account state; no real-order capability."""

    def __init__(self, db_path, provider=None, context_provider=None, *, clock=None,
                 allow_simulated_fixtures=False):
        self.db_path = Path(db_path)
        self.provider = provider or NoMarketDataProvider()
        self.context_provider = context_provider
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.allow_simulated_fixtures = bool(allow_simulated_fixtures)
        self._lock = RLock()
        self._last_validated_snapshot = None

    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("CREATE TABLE IF NOT EXISTS paper_state (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)")
        conn.commit()
        return conn

    def _default_state(self):
        return {"config": dict(DEFAULT_CONFIG), "running": False, "emergency_stopped": False,
                "provider": {"name": self.provider.name, "status": "NOT_CONFIGURED"},
                "last_snapshot": None, "signals": [], "positions": [], "trades": [],
                "orders": [], "events": [], "realized_pnl": 0.0, "daily_realized": {},
                "peak_equity": float(DEFAULT_CONFIG["virtual_capital"]),
                "max_drawdown_observed_fraction": 0.0}

    def _read_state(self):
        with self._connect() as db:
            row = db.execute("SELECT payload FROM paper_state WHERE id=1").fetchone()
            if row is None:
                state = self._default_state()
                db.execute("INSERT INTO paper_state(id,payload) VALUES(1,?)", (json.dumps(state),))
                return state
            state = json.loads(row[0])
            state["config"] = {**DEFAULT_CONFIG, **state.get("config", {})}
            equity = float(state.get("config", {}).get("virtual_capital", DEFAULT_CONFIG["virtual_capital"])) \
                + float(state.get("realized_pnl", 0.0)) \
                + sum(float(p.get("unrealized_pnl", 0.0)) for p in state.get("positions", []))
            state.setdefault("peak_equity", max(equity, float(state.get("config", {}).get("virtual_capital", DEFAULT_CONFIG["virtual_capital"]))))
            state.setdefault("max_drawdown_observed_fraction", 0.0)
            state.setdefault("model_health", {"status": "UNAVAILABLE", "last_error": None})
            previous = state.get("provider", {})
            if previous.get("name") != self.provider.name:
                state["provider"] = {"name": self.provider.name,
                                     "status": "CONFIGURED" if self.provider.name != "NOT_CONFIGURED" else "NOT_CONFIGURED"}
            return state

    def _write_state(self, state):
        with self._connect() as db:
            db.execute("INSERT INTO paper_state(id,payload) VALUES(1,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                       (json.dumps(state, default=str, allow_nan=False),))

    @_serialized
    def configure(self, values):
        state = self._read_state()
        cfg = {**state["config"], **values}
        nonnegative = ("brokerage_per_leg_order", "exchange_charge_per_leg_order",
                      "regulatory_charge_per_leg_order", "taxes_per_leg_order", "slippage_per_unit",
                      "max_model_age_days", "max_market_age_seconds", "max_positions",
                      "max_daily_loss", "max_position_risk_fraction", "max_abs_delta",
                      "max_portfolio_risk_fraction", "max_abs_gamma", "max_abs_vega_per_1pct", "signal_threshold_vol_points",
                      "direction_threshold", "max_drawdown_fraction")
        if any(not np.isfinite(float(cfg[k])) or float(cfg[k]) < 0 for k in nonnegative):
            raise ValueError("Costs, thresholds and risk limits must be finite and nonnegative")
        if not np.isfinite(cfg["virtual_capital"]) or cfg["virtual_capital"] <= 0:
            raise ValueError("Virtual capital must be positive")
        if cfg["max_positions"] < 1 or cfg["max_position_risk_fraction"] > 1 or cfg["max_portfolio_risk_fraction"] > 1 or cfg["max_drawdown_fraction"] > 1:
            raise ValueError("Position count or risk fraction is outside its valid range")
        if len(state["positions"]) and float(cfg["virtual_capital"]) != float(state["config"]["virtual_capital"]):
            raise ValueError("Virtual capital cannot change while positions are open")
        if float(cfg["virtual_capital"]) != float(state["config"]["virtual_capital"]):
            state["peak_equity"] = float(cfg["virtual_capital"]) + float(state.get("realized_pnl", 0.0))
            state["max_drawdown_observed_fraction"] = 0.0
        state["config"] = cfg
        self._write_state(state)
        return self.status()

    @_serialized
    def start(self):
        if self.provider.name == "NOT_CONFIGURED":
            raise RuntimeError("No licensed market-data provider is configured; paper account remains stopped")
        state = self._read_state()
        if state["emergency_stopped"]:
            raise RuntimeError("Emergency stop is active; explicitly reset it before starting")
        refreshed = self.refresh()
        if refreshed["status"] != "CONNECTED":
            raise RuntimeError("A fresh valid provider snapshot is required before starting")
        state = self._read_state()
        state["running"] = True
        state["events"].append(self._event("PAPER_ACCOUNT_STARTED", "Virtual account started; no real orders are possible"))
        self._write_state(state)
        return self.status()

    @_serialized
    def stop(self, emergency=False, reason="user stop"):
        state = self._read_state()
        state["running"] = False
        state["emergency_stopped"] = bool(emergency)
        state["events"].append(self._event("EMERGENCY_STOP" if emergency else "PAPER_ACCOUNT_STOPPED", reason))
        self._write_state(state)
        return self.status()

    @_serialized
    def reset_emergency_stop(self):
        state = self._read_state()
        state["emergency_stopped"] = False
        state["running"] = False
        state["events"].append(self._event("EMERGENCY_STOP_RESET", "Manual paper-account reset; remains stopped"))
        self._write_state(state)
        return self.status()

    def _event(self, event_type, message):
        return {"event_id": str(uuid4()), "timestamp": pd.Timestamp(self.clock()).isoformat(),
                "event_type": event_type, "message": str(message)}

    @staticmethod
    def _update_drawdown(state):
        equity = float(state["config"]["virtual_capital"]) + float(state.get("realized_pnl", 0.0)) + \
            sum(float(p.get("unrealized_pnl", 0.0)) for p in state.get("positions", []))
        peak = max(float(state.get("peak_equity", state["config"]["virtual_capital"])), equity)
        drawdown = max(0.0, (peak - equity) / peak) if peak > 0 else 0.0
        state["peak_equity"] = peak
        state["max_drawdown_observed_fraction"] = max(
            float(state.get("max_drawdown_observed_fraction", 0.0)), drawdown)
        return equity, drawdown

    def _fetch(self):
        if self.provider.name == "NOT_CONFIGURED":
            return None, "No market-data provider is configured"
        try:
            started = perf_counter()
            payload = self.provider.fetch_snapshot()
        except Exception as exc:  # provider boundary: fail closed on adapter/network errors
            self._last_fetch_latency_ms = round((perf_counter() - started) * 1000, 2)
            return None, f"Provider fetch failed ({type(exc).__name__})"
        self._last_fetch_latency_ms = round((perf_counter() - started) * 1000, 2)
        if payload is None:
            return None, "Provider returned no market snapshot"
        state = self._read_state()
        snapshot = validate_snapshot(payload, now=self.clock(),
            max_age_seconds=state["config"]["max_market_age_seconds"],
            allow_simulated=self.allow_simulated_fixtures)
        self._last_validated_snapshot = snapshot
        return snapshot, None

    def _provider_health(self):
        health = getattr(self.provider, "health_status", None)
        if not callable(health):
            return {}
        try:
            value = health()
            return value if isinstance(value, dict) else {}
        except Exception:
            return {"health_status_error": "Provider health could not be read"}

    @_serialized
    def refresh(self):
        state = self._read_state()
        try:
            snapshot, error = self._fetch()
        except (ValueError, RuntimeError) as exc:
            state["running"] = False
            state["provider"] = {"name": self.provider.name, "status": "STALE_OR_INVALID", "message": str(exc)}
            state["provider"].update(self._provider_health())
            state["signals"] = []
            state["model_health"] = {"status": "UNAVAILABLE", "as_of": None,
                                      "last_error": "Fresh validated market snapshot required"}
            state["events"].append(self._event("MARKET_DATA_REJECTED", str(exc)))
            self._write_state(state)
            return {"status": "MARKET_DATA_REJECTED", "error": str(exc), "snapshot": None, "signals": []}
        if snapshot is None:
            state["running"] = False
            state["provider"] = {"name": self.provider.name, "status": "NOT_CONFIGURED" if self.provider.name == "NOT_CONFIGURED" else "NO_DATA",
                                  "message": error,
                                  "fetch_latency_ms": getattr(self, "_last_fetch_latency_ms", None)}
            state["provider"].update(self._provider_health())
            state["signals"] = []
            state["model_health"] = {"status": "UNAVAILABLE", "as_of": None,
                                      "last_error": error}
            self._write_state(state)
            return {"status": "MARKET_DATA_UNAVAILABLE", "error": error, "snapshot": None, "signals": []}
        model_error = None
        try:
            if self.context_provider and hasattr(self.context_provider, "context_asof_snapshot"):
                ctx = self.context_provider.context_asof_snapshot(snapshot)
            else:
                ctx = self.context_provider.context_asof(snapshot.timestamp) if self.context_provider else None
        except Exception as exc:
            ctx = None
            model_error = str(exc).strip()[:240] or f"Model refresh failed ({type(exc).__name__})"
        if ctx is not None:
            ctx = dict(ctx)
            ctx["atm_iv_pct"] = _observed_atm_iv_pct(snapshot, state["config"])
        signals = generate_signals(snapshot, ctx, config=state["config"])
        state["provider"] = {"name": self.provider.name, "status": "CONNECTED",
                              "source_kind": snapshot.source_kind, "source_id": snapshot.source_id,
                              "market_timestamp": snapshot.timestamp.isoformat(),
                              "quote_count": len(snapshot.options),
                              "oldest_quote_age_seconds": round(max((snapshot.timestamp - q["timestamp"]).total_seconds()
                                                                      for q in snapshot.options), 2) if snapshot.options else None,
                              "fetch_latency_ms": getattr(self, "_last_fetch_latency_ms", None),
                              "last_error": None}
        state["provider"].update(self._provider_health())
        state["last_snapshot"] = {"timestamp": snapshot.timestamp.isoformat(),
                                  "source_kind": snapshot.source_kind,
                                  "source_id": snapshot.source_id,
                                  "underlying": snapshot.underlying, "spot": snapshot.spot,
                                  "quote_count": len(snapshot.options)}
        state["signals"] = signals
        state["model_health"] = ({"status": "FRESH" if ctx and ctx.get("models_status") == "FRESH" else
                                  "AVAILABLE" if ctx else "UNAVAILABLE",
                                  "as_of": ctx.get("as_of") if ctx else None,
                                  "forecast_horizon_days": ctx.get("forecast_horizon_days") if ctx else None,
                                  "training_rows": ctx.get("xgboost_training_rows") if ctx else None,
                                  "training_cutoff_date": ctx.get("training_cutoff_date") if ctx else None,
                                  "model_version": ctx.get("model_version") if ctx else None,
                                  "data_provenance": ctx.get("data_provenance") if ctx else None,
                                  "last_error": model_error})
        state["events"].append(self._event("MARKET_SNAPSHOT_ACCEPTED", f"{snapshot.source_kind} snapshot from {snapshot.source_id}"))
        forecast_event = self._event("MODEL_FORECAST_GENERATED" if ctx else "MODEL_FORECAST_UNAVAILABLE",
                                     "One-session model context evaluated for the accepted market snapshot")
        forecast_event.update({k: (ctx or {}).get(k) for k in (
            "as_of", "forecast_horizon_days", "training_cutoff_date", "model_version",
            "data_provenance", "garch_forecast_volatility_pct", "egarch_forecast_volatility_pct",
            "xgboost_forecast_volatility_pct", "xgboost_training_rows", "xgboost_last_matured_target_date",
            "historical_feature_date", "regime", "regime_thresholds_pct")})
        forecast_event["model_error"] = model_error
        state["events"].append(forecast_event)
        self._write_state(state)
        return {"status": "CONNECTED", "snapshot": state["last_snapshot"], "signals": signals}

    def _fresh_snapshot_and_signal(self, strategy):
        result = self.refresh()
        if result["status"] != "CONNECTED":
            raise RuntimeError(result.get("error", "Fresh market data unavailable"))
        signal = next((r for r in result["signals"] if r["strategy"] == strategy), None)
        if not signal or signal["status"] != "READY_FOR_PAPER_REVIEW":
            raise RuntimeError("No current eligible model signal for this strategy")
        state = self._read_state()
        cached = self._last_validated_snapshot
        if cached is None:
            raise RuntimeError("Fresh provider snapshot is unavailable")
        payload = {"timestamp": cached.timestamp, "source_kind": cached.source_kind,
                   "source_id": cached.source_id, "underlying": cached.underlying,
                   "spot": cached.spot, "options": list(cached.options),
                   "settlements": list(cached.settlements)}
        return validate_snapshot(payload, now=self.clock(), max_age_seconds=state["config"]["max_market_age_seconds"],
                                 allow_simulated=self.allow_simulated_fixtures), signal

    @_serialized
    def place_order(self, strategy, contracts=1):
        if strategy not in STRATEGIES or int(contracts) < 1:
            raise ValueError("Unknown strategy or invalid contract quantity")
        state = self._read_state()
        if not state["running"] or state["emergency_stopped"]:
            raise RuntimeError("Paper account is stopped or emergency stop is active")
        snapshot, signal = self._fresh_snapshot_and_signal(strategy)
        state = self._read_state()
        today = snapshot.timestamp.date().isoformat()
        if not self._mark_open_positions(state, snapshot):
            state["running"] = False
            state["events"].append(self._event("OPEN_POSITION_MARK_UNAVAILABLE", "Paper account paused because an open leg lacks a fresh quote"))
            self._write_state(state)
            raise RuntimeError("Fresh quotes for every open position are required before adding risk")
        open_pnl = sum(float(p.get("unrealized_pnl", 0.0)) - float(p.get("daily_start_unrealized_pnl", 0.0))
                       for p in state["positions"])
        day_pnl = float(state["daily_realized"].get(today, 0.0)) + open_pnl
        if day_pnl <= -float(state["config"]["max_daily_loss"]):
            state["running"] = False
            state["events"].append(self._event("MAX_DAILY_LOSS_STOP", "New paper orders blocked after daily loss limit"))
            self._write_state(state)
            raise RuntimeError("Maximum daily loss reached; new paper orders are blocked")
        _, drawdown = self._update_drawdown(state)
        if drawdown >= float(state["config"]["max_drawdown_fraction"]):
            state["running"] = False
            state["events"].append(self._event("MAX_DRAWDOWN_STOP", "New paper orders blocked after maximum drawdown"))
            self._write_state(state)
            raise RuntimeError("Maximum paper-account drawdown reached; new orders are blocked")
        if len(state["positions"]) >= int(state["config"]["max_positions"]):
            raise RuntimeError("Maximum open paper positions reached")
        quote_rows = []
        expiries = sorted({q["expiry"] for q in snapshot.options if q["expiry"] > snapshot.timestamp})
        if not expiries:
            raise RuntimeError("No unexpired option contracts in the fresh snapshot")
        expiry = expiries[0]
        for q in snapshot.options:
            if q["expiry"] == expiry:
                quote_rows.append({**q, "mark": q["mid"], "contract_id": q["contract_id"], "expiry": q["expiry"]})
        chain = pd.DataFrame(quote_rows)
        selected = select_strategy_legs(strategy, chain, snapshot.spot,
                                        {"execution_mode": "executable_quotes", "strike_steps": 1})
        # Multi-leg fills are kept in ratio: fill only the common strategy units
        # supported by every leg's actual displayed size.
        capacities = []
        for leg in selected:
            q = leg["entry_row"]
            size = q.ask_quantity if leg["quantity"] > 0 else q.bid_quantity
            capacities.append(int(size // (int(leg["entry_row"].lot_size) * abs(int(leg["quantity"])))))
        filled = min(int(contracts), *capacities)
        order = {"order_id": str(uuid4()), "strategy": strategy, "requested_contracts": int(contracts),
                 "filled_contracts": filled, "status": "REJECTED_NO_SIZE" if filled == 0 else
                 "FILLED" if filled == int(contracts) else "PARTIAL_FILLED_IN_RATIO",
                 "signal": signal, "market_timestamp": snapshot.timestamp.isoformat(),
                 "source_kind": snapshot.source_kind, "source_id": snapshot.source_id,
                 "legs": [], "transaction_cost": 0.0}
        if filled == 0:
            state["orders"].append(order); state["events"].append(self._event("PAPER_ORDER_NO_FILL", "Displayed quote size cannot support one complete strategy unit"))
            self._write_state(state)
            raise RuntimeError("Displayed quote size cannot support a complete multi-leg strategy unit")
        cfg = state["config"]
        fee_per_leg = sum(float(cfg[k]) for k in ("brokerage_per_leg_order", "exchange_charge_per_leg_order",
                                                     "regulatory_charge_per_leg_order", "taxes_per_leg_order"))
        for leg in selected:
            row = leg["entry_row"]
            side = "BUY" if leg["quantity"] > 0 else "SELL"
            raw_fill = float(row.ask_price if side == "BUY" else row.bid_price)
            slip = float(cfg["slippage_per_unit"])
            modeled_fill = max(0.0, raw_fill + slip if side == "BUY" else raw_fill - slip)
            signed_units = int(leg["quantity"] * filled * int(row.lot_size))
            order["transaction_cost"] += fee_per_leg + abs(signed_units) * slip
            order["legs"].append({"contract_id": leg["contract_id"], "option_type": leg["option_type"],
                "strike": float(leg["strike"]), "signed_units": signed_units,
                "lot_size": int(row.lot_size), "expiry": leg["expiry"].isoformat(),
                "entry_price": raw_fill, "entry_quote_price": raw_fill,
                "modeled_entry_fill_after_slippage": modeled_fill,
                "entry_side": side, "entry_timestamp": snapshot.timestamp.isoformat(),
                "entry_fee": fee_per_leg, "slippage_per_unit": slip})
        optionlegs = tuple(OptionLeg(l["option_type"], l["strike"], l["quantity"], l["premium"])
                           for l in selected)
        profile = payoff_profile(strategy, optionlegs)
        max_loss = float(profile["max_loss"]) * filled * int(selected[0]["entry_row"].lot_size)
        current_equity = float(cfg["virtual_capital"] + state["realized_pnl"] +
                               sum(float(p.get("unrealized_pnl", 0.0)) for p in state["positions"]))
        if current_equity <= 0 or max_loss > current_equity * float(cfg["max_position_risk_fraction"]):
            raise RuntimeError("Position maximum loss exceeds configured virtual-capital risk limit")
        existing_risk = sum(float(p.get("max_loss_estimate", 0.0)) for p in state["positions"])
        if existing_risk + max_loss > current_equity * float(cfg["max_portfolio_risk_fraction"]):
            raise RuntimeError("Aggregate open-position maximum loss exceeds virtual portfolio risk limit")
        # IV and Greeks must be computable from observed midpoint marks. Do not
        # invent IV when source quotes or exact expiry times are inadequate.
        years = (selected[0]["expiry"] - snapshot.timestamp).total_seconds() / (365.25 * 86400)
        ivs = []
        for leg in selected:
            try:
                ivs.append(calculate_iv(float(leg["premium"]), snapshot.spot, leg["strike"], years,
                    float(cfg["risk_free_rate"]), float(cfg["dividend_yield"]), leg["option_type"]))
            except (ValueError, RuntimeError, TypeError):
                pass
        if len(ivs) != len(selected):
            raise RuntimeError("Observed quote midpoint does not support valid IV/Greeks; paper order blocked")
        sigma = float(np.mean(ivs))
        greek_legs = tuple(OptionLeg(l["option_type"], l["strike"], l["quantity"], l["premium"]) for l in selected)
        greeks = aggregate_greeks(greek_legs, snapshot.spot, years, float(cfg["risk_free_rate"]),
                                  sigma, float(cfg["dividend_yield"]),
                                  lot_size=int(selected[0]["entry_row"].lot_size), contracts=filled)
        current_exposure = self._portfolio_greeks(state["positions"])
        for field, limit_key in (("delta", "max_abs_delta"), ("gamma", "max_abs_gamma"), ("vega_per_1pct", "max_abs_vega_per_1pct")):
            if abs(current_exposure.get(field, 0.0) + greeks[field]) > float(cfg[limit_key]):
                raise RuntimeError(f"Paper order exceeds configured {field} exposure limit")
        trade_id = str(uuid4())
        position = {"position_id": trade_id, "strategy": strategy, "contracts": filled,
                    "opened_at": snapshot.timestamp.isoformat(), "expiry": selected[0]["expiry"].isoformat(),
                    "underlying": snapshot.underlying, "entry_spot": snapshot.spot,
                    "entry_iv": sigma, "max_loss_estimate": max_loss,
                    "greeks": greeks, "legs": order["legs"],
                    "entry_cost": float(order["transaction_cost"]),
                    "unrealized_pnl": 0.0, "mark_status": "AWAITING_NEXT_FRESH_MARK"}
        order["trade_id"] = trade_id
        order["position_id"] = trade_id
        order["status"] = "FILLED" if filled == int(contracts) else "PARTIAL_FILLED_IN_RATIO"
        state["orders"].append(order); state["positions"].append(position)
        state["events"].append(self._event("PAPER_ORDER_FILLED", f"{strategy} simulated against observed bid/ask"))
        self._write_state(state)
        return order

    def _portfolio_greeks(self, positions):
        totals = {k: 0.0 for k in ("delta", "gamma", "theta_per_day", "vega_per_1pct")}
        for pos in positions:
            greeks = pos.get("current_greeks") or pos.get("greeks", {})
            for k in totals:
                totals[k] += float(greeks.get(k, 0.0))
        return totals

    @_serialized
    def update_marks_and_exits(self):
        """Mark open trades to immediate liquidation side and apply exit controls."""
        result = self.refresh()
        if result["status"] != "CONNECTED":
            return {"status": result["status"], "updated_positions": 0, "error": result.get("error")}
        state = self._read_state()
        snapshot = self._last_validated_snapshot
        if snapshot is None: return {"status": "MARKET_DATA_UNAVAILABLE", "updated_positions": 0}
        quotes = {q["contract_id"]: q for q in snapshot.options}
        now = snapshot.timestamp
        updated = 0
        for pos in list(state["positions"]):
            if now >= pd.Timestamp(pos["expiry"]):
                settlements = {s["contract_id"]: s for s in snapshot.settlements}
                if all(leg["contract_id"] in settlements and
                       settlements[leg["contract_id"]]["settlement_timestamp"] >= pd.Timestamp(leg["expiry"])
                       for leg in pos["legs"]):
                    self._settle_expired_position(state, pos, snapshot, settlements)
                else:
                    pos["mark_status"] = "OFFICIAL_SETTLEMENT_REQUIRED"
                    state["running"] = False
                    state["events"].append(self._event("EXPIRY_SETTLEMENT_MISSING",
                        f"{pos['strategy']} paused pending authoritative settlement data"))
                continue
            if not self._mark_position(pos, snapshot, quotes, state["config"]):
                continue
            net = float(pos["unrealized_pnl"])
            updated += 1
            cfg = state["config"]
            exit_reason = None
            if now >= pd.Timestamp(pos["expiry"]): exit_reason = "EXPIRY_REACHED"
            elif cfg["stop_loss_pnl"] is not None and net <= -float(cfg["stop_loss_pnl"]): exit_reason = "STOP_LOSS"
            elif cfg["profit_target_pnl"] is not None and net >= float(cfg["profit_target_pnl"]): exit_reason = "PROFIT_TARGET"
            if exit_reason:
                self._close_position_from_snapshot(state, pos, snapshot, quotes, exit_reason)
        today = now.date().isoformat()
        open_today = sum(float(p.get("unrealized_pnl", 0.0)) - float(p.get("daily_start_unrealized_pnl", 0.0))
                         for p in state["positions"])
        day_pnl = float(state["daily_realized"].get(today, 0.0)) + open_today
        if day_pnl <= -float(state["config"]["max_daily_loss"]):
            if state["running"]:
                state["running"] = False
                state["events"].append(self._event("MAX_DAILY_LOSS_STOP", "Paper account paused after daily loss limit"))
        _, drawdown = self._update_drawdown(state)
        if drawdown >= float(state["config"]["max_drawdown_fraction"]) and state["running"]:
            state["running"] = False
            state["events"].append(self._event("MAX_DRAWDOWN_STOP", "Paper account paused after maximum drawdown"))
        self._write_state(state)
        return {"status": "CONNECTED", "updated_positions": updated,
                "positions": state["positions"], "trades": state["trades"][-100:]}

    def _settle_expired_position(self, state, pos, snapshot, settlements):
        cfg = state["config"]
        fee = sum(float(cfg[k]) for k in ("brokerage_per_leg_order", "exchange_charge_per_leg_order",
                   "regulatory_charge_per_leg_order", "taxes_per_leg_order"))
        gross = 0.0; exit_fees = 0.0
        for leg in pos["legs"]:
            settlement = settlements[leg["contract_id"]]
            lot = int(leg["lot_size"])
            contracts = int(leg["signed_units"] / lot)
            result = settle_expired_option_leg(leg["option_type"], leg["strike"], leg["expiry"],
                settlement["settlement_timestamp"], settlement["underlying_settlement"],
                contracts, lot, leg["entry_price"], settlement["settlement_source"], settlement_cost=fee)
            gross += result["gross_pnl"]
            exit_fees += fee
        cost = float(pos["entry_cost"] + exit_fees)
        net = gross - cost
        trade = {"trade_id": pos["position_id"], "strategy": pos["strategy"],
                 "opened_at": pos["opened_at"], "closed_at": snapshot.timestamp.isoformat(),
                 "exit_reason": "OFFICIAL_EXPIRY_SETTLEMENT", "contracts": pos["contracts"],
                 "source_kind": snapshot.source_kind, "source_id": snapshot.source_id,
                 "gross_pnl": gross, "transaction_cost": cost, "net_pnl": net,
                 "settlement_sources": sorted({str(settlements[l["contract_id"]]["settlement_source"])
                                                for l in pos["legs"]}),
                 "execution_class": "PAPER_SIMULATED_WITH_AUTHORITATIVE_SETTLEMENT"}
        state["trades"].append(trade)
        state["realized_pnl"] += net
        day = snapshot.timestamp.date().isoformat()
        daily_change = net - float(pos.get("daily_start_unrealized_pnl", 0.0))
        state["daily_realized"][day] = float(state["daily_realized"].get(day, 0.0)) + daily_change
        state["positions"].remove(pos)
        state["events"].append(self._event("PAPER_POSITION_SETTLED", f"{pos['strategy']} settled from source data"))

    def _mark_open_positions(self, state, snapshot):
        quotes = {q["contract_id"]: q for q in snapshot.options}
        complete = True
        for pos in state["positions"]:
            complete = self._mark_position(pos, snapshot, quotes, state["config"]) and complete
        return complete

    @staticmethod
    def _mark_position(pos, snapshot, quotes, config):
        mark_day = snapshot.timestamp.date().isoformat()
        if pos.get("daily_mark_date") != mark_day:
            pos["daily_start_unrealized_pnl"] = float(pos.get("unrealized_pnl", 0.0)) if pos.get("marked_at") else 0.0
            pos["daily_mark_date"] = mark_day
        unrealized = 0.0
        fees = 0.0
        greek_legs = []
        greek_ivs = []
        for leg in pos["legs"]:
            q = quotes.get(leg["contract_id"])
            if not q:
                pos["mark_status"] = "MISSING_OR_STALE_LEG_QUOTE"
                return False
            close_side_price = q["bid_price"] if leg["signed_units"] > 0 else q["ask_price"]
            slip = float(config["slippage_per_unit"])
            unrealized += leg["signed_units"] * (close_side_price - leg["entry_price"])
            fees += sum(float(config[k]) for k in ("brokerage_per_leg_order", "exchange_charge_per_leg_order",
                       "regulatory_charge_per_leg_order", "taxes_per_leg_order")) + abs(leg["signed_units"]) * slip
            years = (pd.Timestamp(leg["expiry"]) - snapshot.timestamp).total_seconds() / (365.25 * 86400)
            try:
                sigma = calculate_iv(q["mid"], snapshot.spot, leg["strike"], years,
                    float(config["risk_free_rate"]), float(config["dividend_yield"]), leg["option_type"])
                greek_ivs.append(sigma)
                greek_legs.append(OptionLeg(leg["option_type"], leg["strike"],
                                            int(leg["signed_units"]), float(q["mid"])))
            except (ValueError, RuntimeError, TypeError):
                greek_legs = []; greek_ivs = []; break
        pos["unrealized_pnl"] = float(unrealized - fees - pos["entry_cost"])
        pos["mark_status"] = "FRESH_BID_ASK_LIQUIDATION_MARK"
        pos["marked_at"] = snapshot.timestamp.isoformat()
        pos["liquidation_cost_estimate"] = float(fees)
        if len(greek_legs) == len(pos["legs"]):
            try:
                pos["current_greeks"] = aggregate_greeks(greek_legs, snapshot.spot,
                    (pd.Timestamp(pos["expiry"]) - snapshot.timestamp).total_seconds() / (365.25 * 86400),
                    float(config["risk_free_rate"]), float(np.mean(greek_ivs)),
                    float(config["dividend_yield"]))
                pos["greeks_mark_status"] = "REPRICED_FROM_FRESH_QUOTE_MIDPOINTS"
            except (ValueError, RuntimeError, TypeError):
                pos["greeks_mark_status"] = "ENTRY_GREEKS_ONLY"
        else:
            pos["greeks_mark_status"] = "ENTRY_GREEKS_ONLY"
        return True

    def _close_position_from_snapshot(self, state, pos, snapshot, quotes, reason):
        cost = 0.0; gross = 0.0
        cfg = state["config"]
        fee = sum(float(cfg[k]) for k in ("brokerage_per_leg_order", "exchange_charge_per_leg_order",
                   "regulatory_charge_per_leg_order", "taxes_per_leg_order"))
        for leg in pos["legs"]:
            q = quotes[leg["contract_id"]]
            px = q["bid_price"] if leg["signed_units"] > 0 else q["ask_price"]
            slip = float(cfg["slippage_per_unit"])
            gross += leg["signed_units"] * (px - leg["entry_price"])
            cost += fee + abs(leg["signed_units"]) * slip
        total_cost = cost + float(pos["entry_cost"])
        net = gross - total_cost
        trade = {"trade_id": pos["position_id"], "strategy": pos["strategy"],
                 "opened_at": pos["opened_at"], "closed_at": snapshot.timestamp.isoformat(),
                 "exit_reason": reason, "contracts": pos["contracts"],
                 "source_kind": snapshot.source_kind, "source_id": snapshot.source_id,
                 "gross_pnl": gross, "transaction_cost": total_cost, "net_pnl": net,
                 "execution_class": "PAPER_SIMULATED_AGAINST_OBSERVED_BID_ASK"}
        state["trades"].append(trade)
        state["realized_pnl"] += net
        day = snapshot.timestamp.date().isoformat()
        daily_change = net - float(pos.get("daily_start_unrealized_pnl", 0.0))
        state["daily_realized"][day] = float(state["daily_realized"].get(day, 0.0)) + daily_change
        state["positions"].remove(pos)
        state["events"].append(self._event("PAPER_POSITION_CLOSED", f"{pos['strategy']} closed: {reason}"))

    @_serialized
    def close_position(self, position_id):
        result = self.refresh()
        if result["status"] != "CONNECTED":
            raise RuntimeError(result.get("error", "Fresh market data unavailable"))
        state = self._read_state(); snapshot = self._last_validated_snapshot
        if snapshot is None: raise RuntimeError("Fresh provider snapshot is unavailable")
        pos = next((p for p in state["positions"] if p["position_id"] == position_id), None)
        if pos is None: raise ValueError("Unknown paper position")
        quotes = {q["contract_id"]: q for q in snapshot.options}
        if any(l["contract_id"] not in quotes for l in pos["legs"]):
            raise RuntimeError("Cannot close multi-leg position: a leg quote is missing")
        self._mark_position(pos, snapshot, quotes, state["config"])
        # Refuse to leave a partially hedged virtual position.
        for leg in pos["legs"]:
            q = quotes[leg["contract_id"]]
            size = q["bid_quantity"] if leg["signed_units"] > 0 else q["ask_quantity"]
            if size < abs(leg["signed_units"]):
                raise RuntimeError("Displayed quote size cannot support an all-leg position exit")
        self._close_position_from_snapshot(state, pos, snapshot, quotes, "MANUAL_EXIT")
        self._write_state(state)
        return state["trades"][-1]

    def status(self):
        state = self._read_state()
        provider_status = dict(state["provider"])
        provider_status.update(self._provider_health())
        config_error = getattr(self, "provider_config_error", None)
        if config_error and provider_status.get("status") == "NOT_CONFIGURED":
            provider_status.update({"status": "CONFIGURATION_ERROR", "message": config_error})
        if state["last_snapshot"]:
            last_time = pd.Timestamp(state["last_snapshot"]["timestamp"])
            age = (pd.Timestamp(self.clock()) - last_time).total_seconds()
            if age < 0 or age > float(state["config"]["max_market_age_seconds"]):
                provider_status["status"] = "STALE"
                provider_status["age_seconds"] = age
        unrealized = float(sum(float(p.get("unrealized_pnl", 0.0)) for p in state["positions"]))
        capital_at_risk = float(sum(float(p.get("max_loss_estimate", 0.0)) for p in state["positions"]))
        equity = float(state["config"]["virtual_capital"] + state["realized_pnl"] + unrealized)
        peak = max(float(state.get("peak_equity", state["config"]["virtual_capital"])), equity)
        drawdown = max(0.0, (peak-equity)/peak) if peak > 0 else 0.0
        return {"paper_only": True, "real_orders_enabled": False,
                "running": bool(state["running"]), "emergency_stopped": bool(state["emergency_stopped"]),
                "provider": provider_status, "last_snapshot": state["last_snapshot"],
                "model_health": state.get("model_health", {"status": "UNAVAILABLE", "last_error": None}),
                "config": state["config"], "virtual_capital": float(state["config"]["virtual_capital"]),
                "realized_pnl": float(state["realized_pnl"]), "unrealized_pnl": unrealized,
                "equity": equity, "capital_at_risk": capital_at_risk,
                "current_drawdown_fraction": drawdown,
                "max_drawdown_observed_fraction": max(float(state.get("max_drawdown_observed_fraction", 0.0)), drawdown),
                "available_virtual_capital": max(0.0, equity-capital_at_risk),
                "portfolio_greeks": self._portfolio_greeks(state["positions"]),
                "positions": state["positions"], "trades": state["trades"][-100:],
                "orders": state["orders"][-100:], "signals": [] if provider_status["status"] == "STALE" else state["signals"],
                "events": state["events"][-100:], "execution_class": "SIMULATED_ONLY"}

    def export_records(self, kind):
        allowed = {"trades", "orders", "positions", "signals", "events", "forecasts"}
        if kind not in allowed:
            raise ValueError(f"Report kind must be one of {sorted(allowed)}")
        state = self._read_state()
        if kind == "forecasts":
            return [row for row in state.get("events", []) if row.get("event_type", "").startswith("MODEL_FORECAST_")]
        return state.get(kind, [])


class SavedModelContextProvider:
    """Use existing saved OOS forecasts only when their origin is recent."""
    def __init__(self, features_dir, max_age_days=3):
        self.features_dir = Path(features_dir)
        self.max_age_days = float(max_age_days)
        self._signals = None

    def _load(self):
        if self._signals is not None: return self._signals
        path = self.features_dir / "volatility_alpha_signals.csv"
        if not path.exists(): self._signals = pd.DataFrame(); return self._signals
        frame = pd.read_csv(path)
        if "phase5_oos_forecast_available" in frame:
            frame = frame[frame.phase5_oos_forecast_available.astype(str).str.lower().eq("true")]
        frame["forecast_date"] = pd.to_datetime(frame.forecast_date, utc=True, errors="coerce")
        self._signals = frame.dropna(subset=["forecast_date"]).sort_values("forecast_date")
        return self._signals

    def context_asof(self, timestamp):
        rows = self._load()
        if rows.empty: return None
        day = pd.Timestamp(timestamp).normalize()
        prior = rows[rows.forecast_date < day]
        if prior.empty: return None
        row = prior.iloc[-1]
        age = (pd.Timestamp(timestamp) - row.forecast_date).total_seconds() / 86400
        if age > self.max_age_days: return None
        return {"as_of": row.forecast_date.isoformat(),
                "garch_forecast_volatility_pct": row.get("garch_forecast_volatility"),
                "egarch_forecast_volatility_pct": row.get("egarch_forecast_volatility"),
                "xgboost_forecast_volatility_pct": row.get("xgboost_forecast_volatility"),
                "market_feature_combo_z": row.get("market_feature_combo_z"),
                "regime": row.get("regime", "UNKNOWN")}
