"""Execution-aware option backtest primitives.

This module deliberately requires observed bid and ask columns. Candle close
prices are marks and must not be silently substituted for executable quotes.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionCosts:
    brokerage_per_order: float = 0.0
    exchange_charge_per_order: float = 0.0
    regulatory_charge_per_order: float = 0.0
    slippage_per_unit: float = 0.0
    capital: float = 1_000_000.0

    def __post_init__(self):
        if min(self.brokerage_per_order, self.exchange_charge_per_order,
               self.regulatory_charge_per_order, self.slippage_per_unit) < 0 or self.capital <= 0:
            raise ValueError("Costs must be nonnegative and capital positive")

    @property
    def order_cost(self):
        return self.brokerage_per_order + self.exchange_charge_per_order + self.regulatory_charge_per_order


def simulate_round_trip(entry, exit_, quantity, lot_size, costs=ExecutionCosts()):
    """Simulate one option leg using executable bid/ask observations.

    entry/exit are mappings with timestamp, bid, ask, and side ('long'/'short').
    Brokerage is charged on both orders; slippage is an explicit cost stress,
    never an invented bid/ask quote.
    """
    for label, row in (("entry", entry), ("exit", exit_)):
        missing = {"timestamp", "bid", "ask", "side"} - set(row)
        if missing:
            raise ValueError(f"{label} requires executable bid/ask fields; missing {sorted(missing)}")
        if pd.isna(row["timestamp"]) or pd.isna(row["bid"]) or pd.isna(row["ask"]):
            raise ValueError(f"{label} timestamp and bid/ask must be valid")
        if row["bid"] <= 0 or row["ask"] < row["bid"]:
            raise ValueError(f"{label} requires positive, non-crossed bid/ask")
        if row["side"] not in {"long", "short"}:
            raise ValueError("side must be long or short")
    if entry["side"] != exit_["side"]:
        raise ValueError("entry and exit side must describe the same held position")
    if pd.Timestamp(exit_["timestamp"]) <= pd.Timestamp(entry["timestamp"]):
        raise ValueError("exit timestamp must follow entry timestamp")
    if quantity <= 0 or lot_size <= 0:
        raise ValueError("quantity and lot_size must be positive")
    entry_price = entry["ask"] if entry["side"] == "long" else entry["bid"]
    exit_price = exit_["bid"] if entry["side"] == "long" else exit_["ask"]
    units = quantity * lot_size
    gross = (exit_price - entry_price) * units if entry["side"] == "long" else (entry_price - exit_price) * units
    orders = 2
    return {"entry_price": float(entry_price), "exit_price": float(exit_price),
            "gross_pnl": float(gross),
            "transaction_cost": float(orders * costs.order_cost + 2 * units * costs.slippage_per_unit),
            "net_pnl": float(gross - orders * costs.order_cost - 2 * units * costs.slippage_per_unit),
            "turnover": float((entry_price + exit_price) * units),
            "capital": float(costs.capital)}


def simulate_multileg_fill(legs, quotes, decision_timestamp, costs=ExecutionCosts(),
                           max_quote_age=pd.Timedelta("5min")):
    """Fill a multi-leg order against observed top-of-book quotes and sizes.

    ``legs`` requires contract_id, side (buy/sell), requested_contracts and
    historical lot_size. Quote rows may use canonical bid_price/ask_price and
    bid_quantity/ask_quantity, or the existing execution helper bid/ask names.
    Quote selection is strictly as-of; a quote after decision_timestamp is
    never considered. Quantities are interpreted as option units, so supported
    contracts are floored to whole historical lots. Any shortfall is reported
    as a partial fill and leaves the strategy leg unhedged in the result.
    Slippage is an explicit cost stress applied in the adverse direction.
    """
    required = {"contract_id", "side", "requested_contracts", "lot_size"}
    if required - set(legs):
        raise ValueError(f"legs missing fields: {sorted(required-set(legs))}")
    q = quotes.copy()
    rename = {"bid_price":"bid", "ask_price":"ask",
              "bid_quantity":"bid_size", "ask_quantity":"ask_size"}
    q = q.rename(columns={a:b for a,b in rename.items() if a in q and b not in q})
    for c in {"timestamp", "contract_id", "bid", "ask", "bid_size", "ask_size"}:
        if c not in q:
            q[c] = np.nan
    q["timestamp"] = pd.to_datetime(q.timestamp, utc=True, errors="coerce")
    when = pd.Timestamp(decision_timestamp)
    when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
    q = q[q.timestamp <= when]
    if q.duplicated(["timestamp", "contract_id"]).any():
        raise ValueError("duplicate quote contract/timestamp rows")
    output = []
    for leg in legs.itertuples(index=False):
        if leg.side not in {"buy", "sell"} or int(leg.lot_size) <= 0 or int(leg.requested_contracts) <= 0:
            raise ValueError("leg side, requested contracts and lot size are invalid")
        rows = q[q.contract_id.astype(str).eq(str(leg.contract_id))]
        if rows.empty:
            raise ValueError(f"No quote at or before order time for {leg.contract_id}")
        row = rows.sort_values("timestamp").iloc[-1]
        age = when - row.timestamp
        if age > max_quote_age:
            raise ValueError(f"Stale quote for {leg.contract_id}: age={age}")
        if pd.isna(row.bid) or pd.isna(row.ask) or row.bid <= 0 or row.ask <= 0 or row.ask < row.bid:
            raise ValueError(f"Invalid bid/ask for {leg.contract_id}")
        size_col = "ask_size" if leg.side == "buy" else "bid_size"
        if pd.isna(row[size_col]) or row[size_col] < 0:
            raise ValueError(f"Missing/invalid {size_col} for {leg.contract_id}; cannot claim size-supported fills")
        capacity = int(row[size_col] // int(leg.lot_size))
        filled = min(int(leg.requested_contracts), capacity)
        raw_price = float(row.ask if leg.side == "buy" else row.bid)
        slippage = costs.slippage_per_unit
        modeled_price = raw_price + slippage if leg.side == "buy" else raw_price - slippage
        modeled_price = max(0.0, modeled_price)
        units = filled * int(leg.lot_size)
        fee = costs.order_cost if filled else 0.0
        slippage_cost = units * slippage
        output.append({"contract_id":str(leg.contract_id), "side":leg.side,
                       "quote_timestamp":row.timestamp, "quote_age_seconds":age.total_seconds(),
                       "requested_contracts":int(leg.requested_contracts), "filled_contracts":filled,
                       "lot_size":int(leg.lot_size), "fill_price":raw_price,
                       "modeled_fill_price_after_slippage":modeled_price,
                       "raw_executable_price":raw_price, "brokerage_cost":float(fee),
                       "slippage_cost":float(slippage_cost),
                       "transaction_cost":float(fee + slippage_cost),
                       "source_id":getattr(row,"source_id",None),
                       "execution_status":"FILLED" if filled == int(leg.requested_contracts) else
                                          "PARTIAL_FILL" if filled else "NO_FILL"})
    fills = pd.DataFrame(output)
    fills.attrs["strategy_fill_status"] = ("FILLED" if fills.execution_status.eq("FILLED").all()
        else "PARTIAL_OR_UNHEDGED" if fills.execution_status.ne("NO_FILL").any() else "NO_FILL")
    fills.attrs["decision_timestamp"] = when
    return fills


def settle_expired_option_leg(option_type, strike, expiry_timestamp, settlement_timestamp,
                              underlying_settlement, signed_contracts, lot_size,
                              entry_fill, settlement_source, settlement_cost=0.0):
    """Cash-settle one option leg from an explicitly supplied official value.

    This function does not look up or infer a settlement value. Callers must
    provide the contract's authoritative expiry settlement and its provenance.
    Positive signed_contracts are long; negative are short.
    """
    side = str(option_type).strip().lower()
    if side not in {"call", "put", "ce", "pe"}:
        raise ValueError("option_type must be call/put or CE/PE")
    side = "call" if side in {"call", "ce"} else "put"
    expiry, settled = pd.Timestamp(expiry_timestamp), pd.Timestamp(settlement_timestamp)
    if expiry.tzinfo is None:
        expiry = expiry.tz_localize("UTC")
    if settled.tzinfo is None:
        settled = settled.tz_localize("UTC")
    if settled < expiry:
        raise ValueError("settlement timestamp cannot precede contract expiry")
    vals = [strike, underlying_settlement, entry_fill, settlement_cost]
    if any(pd.isna(v) or not np.isfinite(float(v)) for v in vals):
        raise ValueError("strike, settlement, entry fill and cost must be finite")
    if strike <= 0 or underlying_settlement < 0 or entry_fill < 0 or settlement_cost < 0:
        raise ValueError("prices and costs are outside valid ranges")
    if signed_contracts == 0 or lot_size <= 0 or not settlement_source:
        raise ValueError("nonzero position, positive historical lot size, and settlement provenance required")
    intrinsic = max(underlying_settlement - strike, 0.0) if side == "call" else max(strike - underlying_settlement, 0.0)
    units = abs(int(signed_contracts)) * int(lot_size)
    sign = 1 if signed_contracts > 0 else -1
    settlement_cash = sign * intrinsic * units
    entry_cash = -sign * float(entry_fill) * units
    gross_pnl = settlement_cash + entry_cash
    return {"option_type": side, "intrinsic_value": float(intrinsic),
            "settlement_cash": float(settlement_cash), "entry_premium_cash": float(entry_cash),
            "gross_pnl": float(gross_pnl), "settlement_cost": float(settlement_cost),
            "net_pnl": float(gross_pnl - settlement_cost),
            "settlement_source": str(settlement_source), "settlement_timestamp": settled,
            "contracts": abs(int(signed_contracts)), "lot_size": int(lot_size)}


def performance_metrics(daily_pnl, starting_capital, trades=None, periods_per_year=252,
                        exposure_fraction=None, turnover=float("nan")):
    """Summarize a dated daily net-P&L series; missing days are not fabricated."""
    pnl = pd.Series(daily_pnl, dtype=float)
    if not isinstance(pnl.index, pd.DatetimeIndex):
        raise ValueError("daily_pnl must have a DatetimeIndex")
    if pnl.index.has_duplicates or not pnl.index.is_monotonic_increasing:
        raise ValueError("daily P&L dates must be unique and chronological")
    if starting_capital <= 0 or periods_per_year <= 0:
        raise ValueError("starting_capital and periods_per_year must be positive")
    pnl = pnl.dropna()
    if (starting_capital + pnl.cumsum() <= 0).any():
        raise ValueError("Equity must remain positive")
    equity = starting_capital + pnl.cumsum()
    equity_with_initial = pd.concat([pd.Series([starting_capital], index=[pnl.index[0] - pd.Timedelta(days=1)]) if len(pnl) else pd.Series(dtype=float), equity])
    returns = pnl / (starting_capital + pnl.cumsum().shift(1, fill_value=0))
    downside = returns[returns < 0]
    std = returns.std(ddof=1)
    downside_std = downside.std(ddof=1)
    years = len(pnl) / periods_per_year
    total_return = float(equity.iloc[-1] / starting_capital - 1) if len(equity) else float("nan")
    cagr = float((equity.iloc[-1] / starting_capital) ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else float("nan")
    drawdown = equity_with_initial / equity_with_initial.cummax() - 1
    trades = pd.Series([], dtype=float) if trades is None else pd.Series(trades, dtype=float).dropna()
    wins, losses = trades[trades > 0], trades[trades < 0]
    return {
        "total_return": total_return, "cagr": cagr,
        "sharpe": float(returns.mean() / std * periods_per_year**0.5) if pd.notna(std) and std > 0 else float("nan"),
        "sortino": float(returns.mean() / downside_std * periods_per_year**0.5) if pd.notna(downside_std) and downside_std > 0 else float("nan"),
        "max_drawdown": float(drawdown.min()) if len(drawdown) else float("nan"),
        "win_rate": float((trades > 0).mean()) if len(trades) else float("nan"),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) else float("nan"),
        "average_profit": float(wins.mean()) if len(wins) else float("nan"),
        "average_loss": float(losses.mean()) if len(losses) else float("nan"),
        "number_of_trades": int(len(trades)),
        "exposure": float(exposure_fraction) if exposure_fraction is not None else float("nan"),
        "turnover": float(turnover),  # requires observed entry/exit notionals
    }


def mark_to_market_positions(positions, quotes, starting_capital, costs=ExecutionCosts(),
                            max_mark_age=pd.Timedelta("5min")):
    """Daily portfolio MTM from observed executable bid/ask quotes.

    Positions contain one row per option leg and columns ``trade_id``,
    ``strategy``, ``contract_id``, signed ``quantity``, ``lot_size``,
    ``entry_timestamp``, ``exit_timestamp``, and ``margin_required``.
    Quote rows contain ``timestamp``, ``contract_id``, ``bid``, and ``ask``.
    Dates are valued at the last timestamp available that day; every active
    position must have a quote no older than max_mark_age.
    """
    pos_required = {"trade_id", "strategy", "contract_id", "quantity", "lot_size",
                    "entry_timestamp", "exit_timestamp", "margin_required"}
    quote_required = {"timestamp", "contract_id", "bid", "ask"}
    if pos_required - set(positions) or quote_required - set(quotes):
        raise ValueError("positions/quotes are missing required execution fields")
    if starting_capital <= 0:
        raise ValueError("starting_capital must be positive")
    p = positions.copy()
    q = quotes.copy()
    p["entry_timestamp"] = pd.to_datetime(p.entry_timestamp)
    p["exit_timestamp"] = pd.to_datetime(p.exit_timestamp)
    q["timestamp"] = pd.to_datetime(q.timestamp)
    if (p.quantity == 0).any() or (p.lot_size <= 0).any() or (p.margin_required < 0).any():
        raise ValueError("positions require nonzero quantity, positive lot size, nonnegative margin")
    if (p.exit_timestamp <= p.entry_timestamp).any():
        raise ValueError("every exit must follow entry")
    if q.duplicated(["timestamp", "contract_id"]).any():
        raise ValueError("duplicate contract/timestamp quotes")
    if ((q.bid <= 0) | (q.ask < q.bid)).any():
        raise ValueError("quotes must be positive and non-crossed")

    quote_groups = {key: group.sort_values("timestamp").reset_index(drop=True)
                    for key, group in q.groupby("contract_id", sort=False)}

    def asof(contract_id, timestamp):
        group = quote_groups.get(contract_id)
        if group is None:
            raise ValueError(f"No executable quotes for contract {contract_id}")
        idx = group.timestamp.searchsorted(timestamp, side="right") - 1
        if idx < 0:
            raise ValueError(f"No quote at or before {timestamp} for {contract_id}")
        row = group.iloc[idx]
        if timestamp - row.timestamp > max_mark_age:
            raise ValueError(f"Stale/missing quote for {contract_id} at {timestamp}")
        return row

    # Entry and exit fills must each be supported by an actual quote.
    entry_fills, exit_fills = [], []
    for row in p.itertuples():
        entry_quote = asof(row.contract_id, row.entry_timestamp)
        exit_quote = asof(row.contract_id, row.exit_timestamp)
        entry_fills.append(float(entry_quote.ask if row.quantity > 0 else entry_quote.bid))
        exit_fills.append(float(exit_quote.bid if row.quantity > 0 else exit_quote.ask))
    p["entry_fill"] = entry_fills
    p["exit_fill"] = exit_fills

    valuation_times = q["timestamp"].groupby(q.timestamp.dt.normalize()).max().tolist()
    output = []
    strategies = sorted(p.strategy.unique())
    for stamp in valuation_times:
        day_positions = p[p.entry_timestamp <= stamp]
        for strategy in strategies:
            cohort = day_positions[day_positions.strategy == strategy]
            if cohort.empty:
                continue
            total_pnl = 0.0
            margin = 0.0
            exposure = 0
            for row in cohort.itertuples():
                units = abs(int(row.quantity)) * int(row.lot_size)
                entry_cost = costs.order_cost + costs.slippage_per_unit * units
                exit_cost = costs.order_cost + costs.slippage_per_unit * units
                if stamp >= row.exit_timestamp:
                    gross = row.quantity * (row.exit_fill - row.entry_fill) * row.lot_size
                    total_pnl += gross - entry_cost - exit_cost
                else:
                    mark = asof(row.contract_id, stamp)
                    liquidation = mark.bid if row.quantity > 0 else mark.ask
                    total_pnl += row.quantity * (liquidation - row.entry_fill) * row.lot_size - entry_cost
                    margin += float(row.margin_required)
                    exposure += 1
            output.append({"date": pd.Timestamp(stamp).normalize(), "strategy": strategy,
                           "net_pnl_to_date": total_pnl, "margin": margin,
                           "available_capital": starting_capital + total_pnl - margin,
                           "exposure_legs": exposure})
    daily = pd.DataFrame(output)
    if daily.empty:
        return pd.DataFrame(columns=["date", "strategy", "gross_pnl", "transaction_cost", "net_pnl", "equity", "margin", "available_capital", "exposure_legs"])
    daily = daily.sort_values(["strategy", "date"])
    daily["net_pnl"] = daily.groupby("strategy").net_pnl_to_date.diff().fillna(daily.net_pnl_to_date)
    daily["equity"] = starting_capital + daily.net_pnl_to_date
    daily["gross_pnl"] = np.nan  # gross and transaction cost can be derived from per-trade ledger
    daily["transaction_cost"] = np.nan
    return daily.drop(columns="net_pnl_to_date").reset_index(drop=True)
