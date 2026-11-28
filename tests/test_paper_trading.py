from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.paper_trading.engine import (
    DEFAULT_CONFIG, NoMarketDataProvider, PaperTradingEngine,
    generate_signals, validate_snapshot,
)
from src.pricing.black_scholes import black_scholes_price


class FixedClock:
    def __init__(self, value): self.value = pd.Timestamp(value)
    def __call__(self): return self.value


class StaticProvider:
    def __init__(self, payload, name="licensed-test-adapter"):
        self.payload=payload;self.name=name
    def fetch_snapshot(self): return self.payload


class StaticContext:
    def __init__(self, value): self.value=value
    def context_asof(self, timestamp): return dict(self.value)


def make_payload(now, *, spot=23000, source_kind="SIMULATED", size=25, iv=.30):
    timestamp=pd.Timestamp(now)-pd.Timedelta(seconds=5)
    expiry=timestamp+pd.Timedelta(days=30)
    T=(expiry-timestamp).total_seconds()/(365.25*86400)
    options=[]
    for strike in [22000,22500,23000,23500,24000]:
        for option_type in ["CALL","PUT"]:
            mid=black_scholes_price(spot,strike,T,.05,iv,
                                    option_type.lower(),.01)
            options.append({"timestamp":timestamp,"expiry_timestamp":expiry,
                "contract_id":f"NIFTY|{expiry.date()}|{strike}|{option_type}",
                "strike":strike,"option_type":option_type,
                "bid_price":max(.05,mid-.5),"ask_price":mid+.5,
                "bid_quantity":size,"ask_quantity":size,"lot_size":25,
                "implied_volatility":iv})
    return {"timestamp":timestamp,"source_kind":source_kind,"source_id":"synthetic-test-only",
            "underlying":"NIFTY","spot":spot,"options":options}


def context(now, *, z=.8, forecast=40, iv=30, regime="NORMAL_VOLATILITY"):
    return {"as_of":(pd.Timestamp(now)-pd.Timedelta(hours=1)).isoformat(),
            "garch_forecast_volatility_pct":forecast,
            "egarch_forecast_volatility_pct":forecast,
            "xgboost_forecast_volatility_pct":forecast,
            "atm_iv_pct":iv,"market_feature_combo_z":z,"regime":regime}


def make_engine(tmp_path, now, *, size=25, context_data=None):
    clock=FixedClock(now);payload=make_payload(clock.value,size=size)
    provider=StaticProvider(payload)
    ctx=StaticContext(context_data or context(clock.value))
    engine=PaperTradingEngine(tmp_path/'paper.sqlite3',provider,ctx,clock=clock,
                              allow_simulated_fixtures=True)
    engine.configure({"virtual_capital":1_000_000,"max_position_risk_fraction":.2,
        "max_portfolio_risk_fraction":.5,"max_abs_delta":100,"max_abs_gamma":10,
        "max_abs_vega_per_1pct":10_000})
    return engine,provider,clock


def test_provider_snapshot_validation_rejects_stale_future_historical_and_bad_quotes():
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    payload=make_payload(now)
    with pytest.raises(ValueError,match='cannot be used'):
        validate_snapshot(payload,now=now,max_age_seconds=30)
    snap=validate_snapshot(payload,now=now,max_age_seconds=30,allow_simulated=True)
    assert snap.source_kind=='SIMULATED' and snap.spot==23000
    stale=make_payload(now-pd.Timedelta(minutes=2))
    with pytest.raises(ValueError,match='Stale'):
        validate_snapshot(stale,now=now,max_age_seconds=30,allow_simulated=True)
    future=make_payload(now+pd.Timedelta(minutes=1))
    with pytest.raises(ValueError,match='Future-dated'):
        validate_snapshot(future,now=now,max_age_seconds=30,allow_simulated=True)
    stale_spot=make_payload(now);stale_spot['spot_timestamp']=stale_spot['timestamp']-pd.Timedelta(minutes=2)
    with pytest.raises(ValueError,match='spot is future-dated or stale'):
        validate_snapshot(stale_spot,now=now,max_age_seconds=30,allow_simulated=True)
    bad=make_payload(now);bad['options'][0]['ask_price']=0
    filtered=validate_snapshot(bad,now=now,max_age_seconds=30,allow_simulated=True)
    assert len(filtered.options)==len(payload['options'])-1


def test_existing_model_signal_logic_covers_seven_strategies_and_blocks_stale_context():
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    snap=validate_snapshot(make_payload(now),now=now,max_age_seconds=30,allow_simulated=True)
    signals=generate_signals(snap,context(now),config=DEFAULT_CONFIG)
    assert {x['strategy'] for x in signals}=={
        'long_call','long_put','bull_call_spread','bear_put_spread',
        'long_straddle','long_strangle','iron_condor'}
    assert {x['strategy'] for x in signals if x['status']=='READY_FOR_PAPER_REVIEW'}=={
        'long_call','bull_call_spread','long_straddle','long_strangle'}
    old=context(now);old['as_of']=(now-pd.Timedelta(days=10)).isoformat()
    assert all(x['status']=='UNAVAILABLE' for x in generate_signals(snap,old))
    missing=generate_signals(snap,None)
    assert all(x['status']=='UNAVAILABLE' for x in missing)


def test_no_provider_stays_stopped_and_does_not_create_prices(tmp_path):
    engine=PaperTradingEngine(tmp_path/'paper.sqlite3',clock=lambda:pd.Timestamp('2026-11-27T10:00:00Z'))
    refreshed=engine.refresh();status=engine.status()
    assert refreshed['status']=='MARKET_DATA_UNAVAILABLE'
    assert refreshed['snapshot'] is None
    assert status['provider']['status']=='NOT_CONFIGURED'
    assert status['last_snapshot'] is None and not status['running']
    with pytest.raises(RuntimeError,match='No licensed market-data provider'):
        engine.start()


def test_paper_order_partial_multileg_fill_close_accounting_and_persistence(tmp_path):
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    engine,provider,clock=make_engine(tmp_path,now,size=25)
    engine.start()
    order=engine.place_order('long_straddle',contracts=2)
    assert order['status']=='PARTIAL_FILLED_IN_RATIO'
    assert order['filled_contracts']==1
    assert {leg['entry_side'] for leg in order['legs']}=={'BUY'}
    assert len(engine.status()['positions'])==1
    # Updated observed quotes provide a true bid-side close mark for the long.
    clock.value=clock.value+pd.Timedelta(seconds=2)
    provider.payload=make_payload(clock.value,spot=23100,size=100,iv=.30)
    trade=engine.close_position(order['position_id'])
    assert trade['execution_class']=='PAPER_SIMULATED_AGAINST_OBSERVED_BID_ASK'
    assert trade['gross_pnl']>0
    assert trade['transaction_cost']>0
    assert trade['net_pnl']==pytest.approx(trade['gross_pnl']-trade['transaction_cost'])
    restored=PaperTradingEngine(tmp_path/'paper.sqlite3',provider,StaticContext(context(clock.value)),
        clock=clock,allow_simulated_fixtures=True)
    assert restored.status()['trades'][-1]['trade_id']==trade['trade_id']
    assert restored.status()['positions']==[]


def test_risk_controls_emergency_stop_and_quote_capacity_block_new_orders(tmp_path):
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    engine,provider,clock=make_engine(tmp_path,now,size=25)
    engine.configure({"max_abs_delta":.01})
    engine.start()
    with pytest.raises(RuntimeError,match='delta exposure limit'):
        engine.place_order('long_call',1)
    engine.configure({"max_abs_delta":100})
    engine.stop(emergency=True,reason='test')
    with pytest.raises(RuntimeError,match='stopped or emergency'):
        engine.place_order('long_call',1)
    engine.reset_emergency_stop()
    # Insufficient visible size supports no full strategy unit.
    provider.payload=make_payload(clock.value,size=1)
    engine.start()
    with pytest.raises(RuntimeError,match='Displayed quote size'):
        engine.place_order('long_call',1)


def test_model_signals_require_forecasts_and_iron_condor_respects_extreme_regime(tmp_path):
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    snap=validate_snapshot(make_payload(now),now=now,max_age_seconds=30,allow_simulated=True)
    rich=context(now,z=0,forecast=20,iv=30,regime='NORMAL_VOLATILITY')
    out={x['strategy']:x for x in generate_signals(snap,rich)}
    assert out['iron_condor']['status']=='READY_FOR_PAPER_REVIEW'
    rich['regime']='EXTREME_VOLATILITY'
    out={x['strategy']:x for x in generate_signals(snap,rich)}
    assert out['iron_condor']['status']=='NO_SIGNAL'


def test_daily_loss_limit_pauses_account_from_fresh_open_position_mark(tmp_path):
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    engine,provider,clock=make_engine(tmp_path,now,size=100)
    engine.configure({"max_daily_loss":100})
    engine.start()
    engine.place_order('long_call',1)
    clock.value=clock.value+pd.Timedelta(seconds=2)
    provider.payload=make_payload(clock.value,spot=22000,size=100,iv=.30)
    marked=engine.update_marks_and_exits()
    assert marked['status']=='CONNECTED'
    assert engine.status()['running'] is False
    assert any(e['event_type']=='MAX_DAILY_LOSS_STOP' for e in engine.status()['events'])


def test_maximum_drawdown_pauses_virtual_account(tmp_path):
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    engine,provider,clock=make_engine(tmp_path,now,size=100)
    engine.configure({"max_daily_loss":1_000_000,"max_drawdown_fraction":.001})
    engine.start()
    engine.place_order('long_call',1)
    clock.value=clock.value+pd.Timedelta(seconds=2)
    provider.payload=make_payload(clock.value,spot=18000,size=100,iv=.30)
    engine.update_marks_and_exits()
    status=engine.status()
    assert status['running'] is False
    assert status['current_drawdown_fraction'] >= .001
    assert any(e['event_type']=='MAX_DRAWDOWN_STOP' for e in status['events'])


def test_expiry_requires_authoritative_settlement_and_never_invents_it(tmp_path):
    now=pd.Timestamp('2026-11-27T10:00:00Z')
    engine,provider,clock=make_engine(tmp_path,now,size=100)
    engine.start();order=engine.place_order('long_straddle',1)
    expiry=pd.Timestamp(order['legs'][0]['expiry'])
    clock.value=expiry+pd.Timedelta(hours=2)
    legs=order['legs']
    provider.payload={"timestamp":clock.value-pd.Timedelta(seconds=5),
        "source_kind":"SIMULATED","source_id":"synthetic-test-only",
        "underlying":"NIFTY","spot":23100,"options":[],
        "settlements":[{"contract_id":leg['contract_id'],"settlement_timestamp":expiry+pd.Timedelta(minutes=1),
            "underlying_settlement":23100,"settlement_source":"synthetic official-settlement fixture"}
            for leg in legs]}
    result=engine.update_marks_and_exits()
    assert result['trades'][-1]['execution_class']=='PAPER_SIMULATED_WITH_AUTHORITATIVE_SETTLEMENT'
    assert result['positions']==[]
