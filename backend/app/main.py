"""Read-only FastAPI research API over materialized VolatilityLab outputs."""
from __future__ import annotations

from datetime import date
from contextlib import asynccontextmanager
import asyncio
import json
import logging
import os
from threading import Lock
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import fcntl
except ImportError:  # pragma: no cover - supported macOS/Linux hosts provide this
    fcntl = None
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from src.strategies.options_payoffs import (
    OptionLeg, payoff_at_expiry, payoff_profile, aggregate_greeks,
    long_call, long_put, long_straddle, long_strangle, iron_condor,
    bull_call_spread, bear_put_spread,
)

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data/features"
REPORTS = ROOT / "reports"
logger = logging.getLogger("volatilitylab.paper_refresh")
from backend.app.services.dataset_files import dataset_status, get_dataset_file


async def _scheduled_paper_refresh(interval_seconds):
    """One periodic refresh task; a process lock prevents multi-worker duplicates."""
    lock_path = ROOT / "data/paper_trading/scheduled_refresh.lock"
    while True:
        lock_fd = None
        try:
            if fcntl is not None:
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(lock_fd)
                    lock_fd = None
                    await asyncio.sleep(interval_seconds)
                    continue
            await asyncio.to_thread(app.state.paper_engine.update_marks_and_exits)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Scheduled paper refresh failed (%s)", type(exc).__name__)
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                finally:
                    os.close(lock_fd)
        await asyncio.sleep(interval_seconds)


@asynccontextmanager
async def app_lifespan(application):
    task = None
    try:
        interval = float(os.environ.get("VOLATILITYLAB_PAPER_REFRESH_INTERVAL_SECONDS", "0"))
    except (TypeError, ValueError):
        interval = 0
    provider_ready = getattr(application.state, "paper_engine", None) is not None and \
        application.state.paper_engine.provider.name != "NOT_CONFIGURED"
    # Without an OS-level lock, multiple Uvicorn workers could each refresh
    # the same paper account. Keep automation disabled on unsupported hosts.
    if 5 <= interval <= 86400 and provider_ready and fcntl is not None:
        task = asyncio.create_task(_scheduled_paper_refresh(interval), name="volatilitylab-paper-refresh")
        application.state.scheduler_status = {"status": "ENABLED", "interval_seconds": interval}
    else:
        application.state.scheduler_status = {"status": "DISABLED", "interval_seconds": None}
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        provider = getattr(getattr(application.state, "paper_engine", None), "provider", None)
        close = getattr(provider, "close", None)
        if callable(close):
            await asyncio.to_thread(close)


app = FastAPI(title="VolatilityLab Research API", version="1.0.0",
              description="Saved research views and isolated virtual paper trading. No real-order endpoints.",
              lifespan=app_lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"] + [origin.strip() for origin in os.environ.get("CORS_ORIGINS", "").split(",") if origin.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["*"])

from backend.app.services.workspaces import create_upload, list_workspaces, workspace_info, validate_mapping, MAX_UPLOAD_BYTES
from backend.app.services.chain_analysis import analyze_chain
from backend.app.services.historical_research import (
    SUPPORTED_HORIZONS, SUPPORTED_MODELS, compatibility as historical_compatibility,
    get_run as get_historical_run, list_runs as list_historical_runs, load_dataset, preview_features,
    run_research as run_historical_research,
)
from src.backtesting.historical_strategy_backtest import (
    STRATEGIES as BACKTEST_STRATEGIES, strategy_catalog as backtest_catalog,
    run_backtest as run_strategy_backtest, get_backtest as get_strategy_backtest,
)
from backend.app.services.local_backtests import (
    local_history, run_local_one, run_local_compare, read_local_run, local_run_folder,
)
from backend.app.services.strategy_robustness import run_local_robustness
from src.paper_trading.engine import PaperTradingEngine
from src.paper_trading.model_context import FreshModelContextProvider
from src.paper_trading.truedata_provider import provider_from_environment

PAPER_DATA = ROOT / "data/paper_trading"
PAPER_DB = Path(os.environ.get("VOLATILITYLAB_PAPER_DB_PATH", str(PAPER_DATA / "paper_trading.sqlite3")))
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except ImportError:
    pass
_configured_provider_error = None
try:
    _configured_market_provider = provider_from_environment()
except ValueError as exc:
    _configured_market_provider = None
    _configured_provider_error = str(exc)
app.state.paper_engine = PaperTradingEngine(
    PAPER_DB,
    provider=_configured_market_provider,
    context_provider=FreshModelContextProvider(FEATURES),
)
app.state.paper_provider_config_error = _configured_provider_error
app.state.paper_engine.provider_config_error = _configured_provider_error


def register_paper_market_provider(provider, context_provider=None):
    """Attach a licensed provider adapter in deployment wiring; none ships enabled."""
    with app.state.paper_engine._lock:
        app.state.paper_engine.provider = provider
        app.state.paper_engine.provider_config_error = None
        app.state.paper_engine._last_validated_snapshot = None
        if context_provider is not None:
            app.state.paper_engine.context_provider = context_provider


class WorkspaceValidationRequest(BaseModel):
    mapping: dict[str, str | None]
    context: dict = Field(default_factory=dict)


class PaperConfigRequest(BaseModel):
    virtual_capital: float | None = Field(default=None, gt=0)
    brokerage_per_leg_order: float | None = Field(default=None, ge=0)
    exchange_charge_per_leg_order: float | None = Field(default=None, ge=0)
    regulatory_charge_per_leg_order: float | None = Field(default=None, ge=0)
    taxes_per_leg_order: float | None = Field(default=None, ge=0)
    slippage_per_unit: float | None = Field(default=None, ge=0)
    max_market_age_seconds: float | None = Field(default=None, gt=0, le=3600)
    max_model_age_days: float | None = Field(default=None, gt=0, le=30)
    max_positions: int | None = Field(default=None, ge=1, le=100)
    max_daily_loss: float | None = Field(default=None, gt=0)
    max_drawdown_fraction: float | None = Field(default=None, gt=0, le=1)
    max_position_risk_fraction: float | None = Field(default=None, gt=0, le=1)
    max_portfolio_risk_fraction: float | None = Field(default=None, gt=0, le=1)
    max_abs_delta: float | None = Field(default=None, gt=0)
    max_abs_gamma: float | None = Field(default=None, gt=0)
    max_abs_vega_per_1pct: float | None = Field(default=None, gt=0)
    signal_threshold_vol_points: float | None = Field(default=None, ge=0)
    direction_threshold: float | None = Field(default=None, ge=0)
    stop_loss_pnl: float | None = Field(default=None, gt=0)
    profit_target_pnl: float | None = Field(default=None, gt=0)


class PaperOrderRequest(BaseModel):
    strategy: str
    contracts: int = Field(default=1, ge=1, le=10000)


class ChainAnalysisRequest(BaseModel):
    expiry: str | None = None
    price_basis: str = "market_price"


class HistoricalCompatibilityRequest(BaseModel):
    options_dataset_id: str
    underlying_dataset_id: str


class HistoricalFeatureRequest(HistoricalCompatibilityRequest):
    assumptions: dict = Field(default_factory=dict)


class HistoricalRunRequest(BaseModel):
    options_dataset_id: str
    underlying_dataset_id: str
    models: list[str] = Field(default_factory=lambda:["Rolling Historical Volatility (20d)","GARCH(1,1)","EGARCH(1,1)"])
    horizons: list[int] = Field(default_factory=lambda:[1,5,10,20])
    assumptions: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_research_choices(self):
        if not self.models or any(m not in SUPPORTED_MODELS for m in self.models):
            raise ValueError(f"models must be selected from {list(SUPPORTED_MODELS)}")
        if not self.horizons or any(h not in SUPPORTED_HORIZONS for h in self.horizons):
            raise ValueError(f"horizons must be selected from {list(SUPPORTED_HORIZONS)}")
        if len(set(self.models))!=len(self.models) or len(set(self.horizons))!=len(self.horizons):
            raise ValueError("Duplicate models or horizons are not allowed")
        return self


class StrategyBacktestRequest(BaseModel):
    options_dataset_id: str
    underlying_dataset_id: str
    strategy: str = "long_call"
    underlying: str | None = None
    entry_signal: str = "always"
    execution_mode: str = "indicative_close"
    max_holding_sessions: int = Field(default=1, ge=1, le=252)
    target_expiry_days: int = Field(default=20, ge=1, le=730)
    expiry_time: str = "15:30"
    strike_steps: int = Field(default=1, ge=1, le=20)
    quantity: int = Field(default=1, ge=1, le=10000)
    lot_size: int = Field(default=1, ge=1, le=100000)
    position_sizing: str = "fixed_quantity"
    starting_capital: float = Field(default=1_000_000, gt=0)
    risk_fraction: float = Field(default=.01, gt=0, le=1)
    max_concurrent_positions: int = Field(default=1, ge=1, le=1000)
    max_daily_loss: float = Field(default=20_000, gt=0)
    max_drawdown_limit: float = Field(default=.2, gt=0, lt=1)
    max_exposure_fraction: float | None = Field(default=None, gt=0, le=10)
    max_abs_delta: float | None = Field(default=None, gt=0)
    max_abs_gamma: float | None = Field(default=None, gt=0)
    max_abs_vega: float | None = Field(default=None, gt=0)
    signal_threshold: float = Field(default=0, ge=0)
    research_run_id: str | None = None
    forecast_model: str = "GARCH(1,1)"
    forecast_horizon_sessions: int = Field(default=5, ge=1, le=20)
    risk_free_rate: float = Field(default=.05, ge=-.1, le=1)
    dividend_yield: float = Field(default=.01, ge=-.1, le=1)
    max_option_mark_age_minutes: float = Field(default=5, gt=0, le=1440)
    profit_target_pnl: float | None = Field(default=None, gt=0)
    stop_loss_pnl: float | None = Field(default=None, gt=0)
    brokerage_per_order: float = Field(default=20, ge=0)
    exchange_charge_per_order: float = Field(default=0, ge=0)
    regulatory_charge_per_order: float = Field(default=0, ge=0)
    taxes_per_order: float = Field(default=0, ge=0)
    slippage_per_unit: float = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_choices(self):
        from src.backtesting.historical_strategy_backtest import SIGNALS, EXECUTION_MODES
        if self.strategy not in BACKTEST_STRATEGIES: raise ValueError(f"strategy must be one of {list(BACKTEST_STRATEGIES)}")
        if self.entry_signal not in SIGNALS: raise ValueError(f"entry_signal must be one of {list(SIGNALS)}")
        if self.execution_mode not in EXECUTION_MODES: raise ValueError(f"execution_mode must be one of {list(EXECUTION_MODES)}")
        if self.position_sizing not in {"fixed_quantity","risk_per_trade","fixed_capital"}:raise ValueError("Unsupported position_sizing")
        return self


class StrategyBacktestCompareRequest(StrategyBacktestRequest):
    strategies: list[str] = Field(default_factory=lambda:list(BACKTEST_STRATEGIES))

    @model_validator(mode="after")
    def validate_strategy_set(self):
        if not self.strategies or any(s not in BACKTEST_STRATEGIES for s in self.strategies):
            raise ValueError(f"strategies must be selected from {list(BACKTEST_STRATEGIES)}")
        if len(set(self.strategies))!=len(self.strategies):raise ValueError("duplicate strategies are not allowed")
        return self


class LocalStrategyBacktestRequest(StrategyBacktestRequest):
    options_dataset_id: str = "LOCAL_PROJECT_PARQUET"
    underlying_dataset_id: str = "LOCAL_PROJECT_NIFTY_SPOT"
    start_date: date | None = None
    end_date: date | None = None
    expiry_filter: str | None = None
    strike_filter_min: float | None = Field(default=None,gt=0)
    strike_filter_max: float | None = Field(default=None,gt=0)
    option_type_filter: str = "ALL"
    max_spot_age_seconds: float = Field(default=300,gt=0,le=3600)


class LocalStrategyBacktestCompareRequest(LocalStrategyBacktestRequest):
    strategies: list[str] = Field(default_factory=lambda:list(BACKTEST_STRATEGIES))

    @model_validator(mode="after")
    def validate_strategy_set(self):
        if not self.strategies or any(s not in BACKTEST_STRATEGIES for s in self.strategies):
            raise ValueError(f"strategies must be selected from {list(BACKTEST_STRATEGIES)}")
        if len(set(self.strategies))!=len(self.strategies):raise ValueError("duplicate strategies are not allowed")
        return self


class LocalRobustnessRequest(BaseModel):
    start_date: date | None = None
    end_date: date | None = None
    expiry_filter: str | None = None
    strike_filter_min: float | None = Field(default=None,gt=0)
    strike_filter_max: float | None = Field(default=None,gt=0)
    option_type_filter: str = "ALL"
    max_spot_age_seconds: float = Field(default=300,gt=0,le=3600)
    strategies: list[str] = Field(default_factory=lambda:list(BACKTEST_STRATEGIES))
    starting_capital: float = Field(default=1_000_000,gt=0)
    risk_fraction: float = Field(default=.01,gt=0,le=1)
    max_daily_loss: float = Field(default=20_000,gt=0)
    max_drawdown_limit: float = Field(default=.2,gt=0,lt=1)
    brokerage_per_order: float = Field(default=20,ge=0)
    exchange_charge_per_order: float = Field(default=0,ge=0)
    regulatory_charge_per_order: float = Field(default=0,ge=0)
    taxes_per_order: float = Field(default=0,ge=0)
    slippage_per_unit: float = Field(default=0,ge=0)

    @model_validator(mode="after")
    def validate_scope(self):
        if self.start_date and self.end_date and self.start_date>self.end_date:
            raise ValueError("start_date must be on or before end_date")
        if not self.strategies or any(s not in BACKTEST_STRATEGIES for s in self.strategies):
            raise ValueError(f"strategies must be selected from {list(BACKTEST_STRATEGIES)}")
        if len(set(self.strategies))!=len(self.strategies):raise ValueError("duplicate strategies are not allowed")
        return self


@app.post("/api/workspaces/upload")
async def workspace_upload(request: Request, dataset_kind: str = Query(...), source_id: str = "", license_tag: str = ""):
    """Stream an isolated CSV/Parquet upload (raw bytes; no multipart dependency)."""
    filename=request.headers.get("x-filename", "")
    if not filename:
        raise HTTPException(422,"Set X-Filename to the uploaded CSV or Parquet filename")
    declared=request.headers.get("content-length")
    if declared and int(declared)>MAX_UPLOAD_BYTES:
        raise HTTPException(413,f"Maximum upload size is {MAX_UPLOAD_BYTES//1024//1024} MB")
    import tempfile
    from urllib.parse import unquote
    with tempfile.SpooledTemporaryFile(max_size=8*1024*1024,mode="w+b") as spool:
        size=0
        async for chunk in request.stream():
            size+=len(chunk)
            if size>MAX_UPLOAD_BYTES:raise HTTPException(413,f"Maximum upload size is {MAX_UPLOAD_BYTES//1024//1024} MB")
            spool.write(chunk)
        spool.seek(0)
        def chunks():
            while True:
                block=spool.read(1024*1024)
                if not block:break
                yield block
        return create_upload(unquote(filename),dataset_kind,source_id,license_tag,chunks())


@app.get("/api/workspaces")
def workspaces():
    return {"workspaces":list_workspaces(),"storage":"Isolated per-upload folders; existing research outputs are not modified"}


@app.get("/api/workspaces/{dataset_id}")
def get_workspace(dataset_id: str):
    return workspace_info(dataset_id)


@app.post("/api/workspaces/{dataset_id}/validate")
def validate_workspace(dataset_id: str, req: WorkspaceValidationRequest):
    return validate_mapping(dataset_id,req.mapping,req.context)


@app.post("/api/workspaces/{dataset_id}/analyze-chain")
def workspace_chain_analysis(dataset_id: str, req: ChainAnalysisRequest):
    return analyze_chain(dataset_id,req.expiry,req.price_basis)


@app.get("/api/research/datasets")
def historical_research_datasets():
    datasets=[x for x in list_workspaces() if x.get("dataset_kind") in {"historical_options","underlying_history"}]
    try:
        from backend.app.services.hosted_datasets import list_hosted_references
        datasets.extend(list_hosted_references())
    except Exception:
        # Keep the API usable if the public dataset manifest is temporarily
        # unavailable; local user-uploaded workspaces remain discoverable.
        pass
    return {"datasets":datasets,"models":list(SUPPORTED_MODELS),"horizons":list(SUPPORTED_HORIZONS),
        "note":"Hosted references point to the public project dataset. User uploads remain isolated in instance storage. A run records selected dataset IDs and hashes."}


@app.post("/api/research/compatibility")
def check_historical_compatibility(req: HistoricalCompatibilityRequest):
    return historical_compatibility(req.options_dataset_id,req.underlying_dataset_id)


@app.post("/api/research/features")
def preview_historical_features(req: HistoricalFeatureRequest):
    return preview_features(req.options_dataset_id,req.underlying_dataset_id,req.assumptions)


@app.post("/api/research/validate")
def validate_historical_pair(req: HistoricalRunRequest):
    compatible=historical_compatibility(req.options_dataset_id,req.underlying_dataset_id)
    if not compatible["compatible"]:raise HTTPException(422,compatible["warnings"])
    options,om=load_dataset(req.options_dataset_id,"historical_options")
    spot,um=load_dataset(req.underlying_dataset_id,"underlying_history")
    chosen=str(req.assumptions.get("underlying") or "").upper()
    if chosen and chosen not in compatible["matching_symbols"]:
        raise HTTPException(422,{"underlying_not_shared":chosen,"matching_symbols":compatible["matching_symbols"]})
    if chosen:
        options=options[options.underlying.astype(str).str.upper().eq(chosen)]
        spot=spot[spot.underlying.astype(str).str.upper().eq(chosen)]
    from backend.app.services.historical_research import _prepare_options
    pair,daily=_prepare_options(options,spot,req.assumptions)
    matched=pair.sync_status.eq("MATCHED_BACKWARD_ASOF")
    return {"compatible":True,"options_rows":len(options),"underlying_rows":len(spot),"matched_rows":int(matched.sum()),
        "unmatched_rows":int((~matched).sum()),"sync_success_rate":float(matched.mean()) if len(pair) else 0,
        "daily_underlying_sessions":int(len(daily)),"symbols":compatible["matching_symbols"],
        "options_sha256":om.get("sha256"),"underlying_sha256":um.get("sha256"),
        "backward_only_matching":True,"warnings":[] if matched.any() else ["No option observation matched a prior underlying observation within the selected tolerance."]}


@app.post("/api/research/runs")
def start_historical_research(req: HistoricalRunRequest):
    return run_historical_research(req.options_dataset_id,req.underlying_dataset_id,req.models,req.horizons,req.assumptions)


@app.get("/api/research/runs")
def historical_research_history(options_dataset_id: str = Query(...)):
    return {"runs":list_historical_runs(options_dataset_id)}


@app.get("/api/research/runs/{run_id}")
def historical_research_result(run_id: str, options_dataset_id: str = Query(...), include_data: bool = True):
    return get_historical_run(options_dataset_id,run_id,include_data=include_data)


@app.get("/api/backtests/strategies")
def strategy_backtest_catalog():
    return backtest_catalog()


@app.get("/api/backtests/local-data")
def local_backtest_data_catalog():
    return local_history()


@app.post("/api/backtests/local-runs")
def start_local_strategy_backtest(req: LocalStrategyBacktestRequest):
    try:return run_local_one(req.model_dump())
    except FileNotFoundError as exc:raise HTTPException(503,str(exc)) from exc
    except (ValueError,KeyError) as exc:raise HTTPException(422,str(exc)) from exc


@app.post("/api/backtests/local-compare")
def compare_local_strategy_backtests(req: LocalStrategyBacktestCompareRequest):
    try:return run_local_compare(req.model_dump(exclude={"strategies"}),req.strategies)
    except FileNotFoundError as exc:raise HTTPException(503,str(exc)) from exc
    except (ValueError,KeyError) as exc:raise HTTPException(422,str(exc)) from exc


@app.post("/api/backtests/local-robustness")
def local_strategy_robustness(req: LocalRobustnessRequest):
    try:return run_local_robustness(req.model_dump(exclude={"strategies"}),req.strategies)
    except (ValueError,KeyError) as exc:raise HTTPException(422,str(exc)) from exc


@app.get("/api/backtests/local-robustness/{artifact}")
def local_strategy_robustness_artifact(artifact: str):
    files={"report.md":REPORTS/"options_strategy_robustness.md",
        "sensitivity.csv":FEATURES/"options_strategy_robustness_sensitivity.csv",
        "periods.csv":FEATURES/"options_strategy_robustness_periods.csv",
        "selection.csv":FEATURES/"options_strategy_robustness_selection.csv",
        "regimes.csv":FEATURES/"options_strategy_robustness_regimes.csv"}
    path=files.get(artifact)
    if path is not None and not path.is_file():
        relative=f"reports/{path.name}" if artifact.endswith(".md") else f"data/features/{path.name}"
        path=get_dataset_file(relative)
    if path is None or not path.is_file():raise HTTPException(404,"Robustness artifact not found; run the analysis first")
    media="text/markdown" if artifact.endswith(".md") else "text/csv"
    return FileResponse(path,media_type=media,filename=path.name)


@app.get("/api/backtests/local-runs/{run_id}")
def local_strategy_backtest_result(run_id: str,limit: int=Query(default=100,ge=1,le=1000),offset: int=Query(default=0,ge=0)):
    try:return read_local_run(run_id,limit=limit,offset=offset)
    except FileNotFoundError as exc:raise HTTPException(404,str(exc)) from exc


@app.get("/api/backtests/local-runs/{run_id}/trades.csv")
def local_strategy_backtest_trade_export(run_id: str):
    try:path=local_run_folder(run_id)/"trades.csv"
    except FileNotFoundError as exc:raise HTTPException(404,str(exc)) from exc
    if not path.is_file():raise HTTPException(404,"Local Parquet trade ledger not found")
    return FileResponse(path,media_type="text/csv",filename=f"{run_id}-trades.csv")


@app.get("/api/backtests/local-runs/{run_id}/report.md")
def local_strategy_backtest_report_export(run_id: str):
    try:path=local_run_folder(run_id)/"research_report.md"
    except FileNotFoundError as exc:raise HTTPException(404,str(exc)) from exc
    if not path.is_file():raise HTTPException(404,"Local Parquet report not found")
    return FileResponse(path,media_type="text/markdown",filename=f"{run_id}-report.md")


@app.get("/api/backtests/forecast-runs")
def strategy_backtest_forecast_runs(options_dataset_id: str = Query(...)):
    from uuid import UUID
    try:UUID(str(options_dataset_id))
    except ValueError as exc:raise HTTPException(404,"Unknown options workspace") from exc
    from backend.app.services.workspaces import WORKSPACE_ROOT, _dir, _metadata
    parent=_dir(options_dataset_id)/"research_runs"
    runs=[]
    if parent.is_dir():
        for folder in sorted(parent.iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
            if not folder.is_dir() or folder.name=="backtests" or not (folder/"metadata.json").exists():continue
            meta=_metadata(folder)
            if meta.get("status")=="COMPLETED" and meta.get("underlying_dataset_id"):
                runs.append({"run_id":meta.get("run_id"),"underlying_dataset_id":meta.get("underlying_dataset_id"),
                    "created_at":meta.get("completed_at"),"models":meta.get("models_requested",[]),"horizons":meta.get("horizons_requested",[])})
    return {"runs":runs,"note":"Only saved completed historical OOS research runs from this options workspace are listed."}


@app.post("/api/backtests/runs")
def start_strategy_backtest(req: StrategyBacktestRequest):
    try:
        return run_strategy_backtest(req.options_dataset_id,req.underlying_dataset_id,req.model_dump())
    except (ValueError,KeyError) as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post("/api/backtests/compare")
def compare_strategy_backtests(req: StrategyBacktestCompareRequest):
    base=req.model_dump(exclude={"strategies"})
    results=[]
    for strategy in req.strategies:
        config={**base,"strategy":strategy}
        try:
            result=run_strategy_backtest(req.options_dataset_id,req.underlying_dataset_id,config)
            results.append({"run":result["run"],"metrics":result["metrics"],"trade_count":result["trade_count"],"label":result["label"]})
        except (ValueError,KeyError) as exc:results.append({"strategy":strategy,"status":"SKIPPED","reason":str(exc)})
    return {"comparison":"Same datasets, dates and execution/risk assumptions; each run stored independently.","results":results}


@app.get("/api/backtests/runs/{run_id}")
def strategy_backtest_result(run_id: str, options_dataset_id: str = Query(...), limit: int = Query(default=100,ge=1,le=1000), offset: int = Query(default=0,ge=0)):
    try:return get_strategy_backtest(options_dataset_id,run_id,limit=limit,offset=offset)
    except FileNotFoundError as exc:raise HTTPException(404,str(exc)) from exc


@app.get("/api/backtests/runs")
def strategy_backtest_history(options_dataset_id: str = Query(...)):
    from backend.app.services.workspaces import _dir, _metadata
    parent=_dir(options_dataset_id)/"research_runs"/"backtests";runs=[]
    if parent.is_dir():
        for folder in sorted(parent.iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
            if folder.is_dir() and (folder/"metadata.json").exists():
                meta=_metadata(folder)
                if meta.get("run_type")=="options_strategy_backtest":runs.append(meta)
    return {"runs":runs}


@app.get("/api/backtests/runs/{run_id}/trades.csv")
def strategy_backtest_trade_export(run_id: str, options_dataset_id: str = Query(...)):
    from uuid import UUID
    from backend.app.services.workspaces import _dir
    try:run_id=str(UUID(str(run_id)))
    except ValueError as exc:raise HTTPException(404,"Backtest run not found") from exc
    path=_dir(options_dataset_id)/"research_runs"/"backtests"/run_id/"trades.csv"
    if not path.is_file():raise HTTPException(404,"Backtest trade ledger not found in this workspace")
    return FileResponse(path,media_type="text/csv",filename=f"{run_id}-trades.csv")


@app.get("/api/backtests/runs/{run_id}/report.md")
def strategy_backtest_report_export(run_id: str, options_dataset_id: str = Query(...)):
    from uuid import UUID
    from backend.app.services.workspaces import _dir
    try:run_id=str(UUID(str(run_id)))
    except ValueError as exc:raise HTTPException(404,"Backtest run not found") from exc
    path=_dir(options_dataset_id)/"research_runs"/"backtests"/run_id/"research_report.md"
    if not path.is_file():raise HTTPException(404,"Backtest report not found in this workspace")
    return FileResponse(path,media_type="text/markdown",filename=f"{run_id}-report.md")


def table(file_name: str) -> pd.DataFrame:
    path = get_dataset_file(f"data/features/{file_name}")
    if path is None:
        return pd.DataFrame()
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    # Do not retain whole research CSVs in a process cache. The options files
    # are tens of megabytes and a cached DataFrame can exceed Render Free RAM.
    return pd.read_csv(path)


_FEATURE_CSV_LOCK = Lock()


def _read_feature_csv(file_name: str, *, usecols: list[str], predicate=None) -> pd.DataFrame:
    """Read only requested columns and filter each chunk before retaining rows."""
    path = get_dataset_file(f"data/features/{file_name}")
    if path is None:
        return pd.DataFrame()
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=usecols)
        return predicate(frame) if predicate else frame
    with _FEATURE_CSV_LOCK:
        header = pd.read_csv(path, nrows=0).columns
        selected = [column for column in usecols if column in header]
        if not selected:
            return pd.DataFrame()
        pieces = []
        for chunk in pd.read_csv(path, usecols=selected, chunksize=4096):
            if predicate:
                chunk = predicate(chunk)
            if not chunk.empty:
                pieces.append(chunk)
        return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=selected)


def _snapshot_summary(path: Path | None) -> dict:
    """Aggregate the large chain snapshot CSV without materializing it."""
    if path is None:
        return {"rows": 0, "valid_iv": 0, "expiries": 0}
    columns = ["iv_greek_status", "expiry"]
    expiries = set()
    rows = valid_iv = 0
    if path.suffix == ".parquet":
        chunks = [pd.read_parquet(path, columns=columns)]
    else:
        with _FEATURE_CSV_LOCK:
            header = pd.read_csv(path, nrows=0).columns
            selected = [column for column in columns if column in header]
            if not selected:
                return {"rows": 0, "valid_iv": 0, "expiries": 0}
            chunks = pd.read_csv(path, usecols=selected, chunksize=4096)
            for frame in chunks:
                rows += len(frame)
                if "iv_greek_status" in frame:
                    valid_iv += int(frame.iv_greek_status.eq("VALID_IV_AND_GREEKS").sum())
                if "expiry" in frame:
                    expiries.update(frame.expiry.dropna().astype(str).unique())
        return {"rows": rows, "valid_iv": valid_iv, "expiries": len(expiries)}
    for frame in chunks:
        rows += len(frame)
        if "iv_greek_status" in frame:
            valid_iv += int(frame.iv_greek_status.eq("VALID_IV_AND_GREEKS").sum())
        if "expiry" in frame:
            expiries.update(frame.expiry.dropna().astype(str).unique())
    return {"rows": rows, "valid_iv": valid_iv, "expiries": len(expiries)}


def _distinct_feature_values(file_name: str, columns: list[str]) -> dict[str, list[str]]:
    """Collect small filter menus from a large CSV a chunk at a time."""
    path = get_dataset_file(f"data/features/{file_name}")
    values = {column: set() for column in columns}
    if path is None:
        return {column: [] for column in columns}
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path, columns=columns)
        for column in columns:
            values[column].update(frame[column].dropna().astype(str).unique())
    else:
        with _FEATURE_CSV_LOCK:
            header = pd.read_csv(path, nrows=0).columns
            selected = [column for column in columns if column in header]
            if selected:
                for frame in pd.read_csv(path, usecols=selected, chunksize=4096):
                    for column in selected:
                        values[column].update(frame[column].dropna().astype(str).unique())
    return {column: sorted(items) for column, items in values.items()}


def records(frame: pd.DataFrame):
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records", date_format="iso", double_precision=8))


def _date_filter(df, column, start=None, end=None):
    if df.empty or column not in df:
        return df
    dates = pd.to_datetime(df[column], errors="coerce").dt.date
    if start:
        df = df.loc[dates >= start]
        dates = pd.to_datetime(df[column], errors="coerce").dt.date
    if end:
        df = df.loc[dates <= end]
    return df


def _validate_range(start, end):
    if start and end and start > end:
        raise HTTPException(422, "start must be on or before end")


def _bounded(df, limit, sort_col=None):
    if sort_col and sort_col in df:
        df = df.sort_values(sort_col)
    if len(df) > limit:
        # Even deterministic downsampling; full aggregates remain server-side.
        df = df.iloc[np.linspace(0, len(df)-1, num=limit, dtype=int)]
    return df


@app.get("/api/health")
def health():
    return {"status":"ok", "project":"VolatilityLab", "trading_enabled":False,
            "historical_dataset_configured":dataset_status()["configured"]}


@app.get("/api/data-status")
def data_status():
    """Describe historical dataset wiring without exposing credentials."""
    from backend.app.services.hf_dataset_manifest import read_manifest
    manifest = read_manifest()
    state = dataset_status()
    state.update({"manifest_available":bool(manifest),
                  "partition_count":len(manifest.get("partitions", [])),
                  "manifest_license":manifest.get("license"),
                  "attribution":manifest.get("attribution")})
    return state


@app.get("/api/overview")
def overview():
    summary_path = get_dataset_file("data/features/options_cleaning_summary.json")
    summary = json.loads(summary_path.read_text()) if summary_path else {}
    coverage = table("options_session_coverage.csv")
    dates = pd.to_datetime(coverage.trading_day, errors="coerce") if not coverage.empty else pd.Series(dtype="datetime64[ns]")
    snapshots_path = get_dataset_file("data/features/options_chain_snapshots.csv")
    snapshot_stats = _snapshot_summary(snapshots_path)
    market = table("nifty_features.csv")
    market_dates = pd.to_datetime(market.Date, errors="coerce") if "Date" in market else pd.Series(dtype="datetime64[ns]")
    quote_rows = table("options_quote_quality.csv")
    genuine_quotes = int(quote_rows.loc[quote_rows.quality_reason.eq("VALID"), "rows"].sum()) if {"quality_reason","rows"}.issubset(quote_rows) else 0
    artifacts = {
        "volatility_forecast": "volatility_forecast_comparison.csv",
        "ml_forecast": "ml_volatility_oos_forecasts.csv",
        "regimes": "volatility_regimes.csv",
        "alpha": "volatility_alpha_evaluation.csv",
        "strategies": "straddle_research.csv",
        "portfolio_risk": "portfolio_scenario_results.csv",
        "allocation": "portfolio_allocation_comparison.csv",
    }
    status = {k:("AVAILABLE" if (path:=get_dataset_file(f"data/features/{v}")) and path.stat().st_size else "UNAVAILABLE") for k,v in artifacts.items()}
    return {
        "market_data":{"source":"nifty_features.csv", "start":str(market_dates.min().date()) if len(market_dates) and market_dates.notna().any() else None,
                       "end":str(market_dates.max().date()) if len(market_dates) and market_dates.notna().any() else None,
                       "observations":int(len(market))},
        "options":{"raw_rows":int(summary.get("raw_rows",0)),"clean_rows":int(summary.get("clean_rows",0)),
                   "spot_overlap_sessions":int(summary.get("options_spot_overlap_days",0)),
                   "valid_iv_observations":snapshot_stats["valid_iv"],"available_expiries":snapshot_stats["expiries"],
                   "indicative_snapshots":snapshot_stats["rows"],"quote_rows":genuine_quotes,
                   "bid_ask_available":genuine_quotes>0},
        "components":status,
        "readiness":{"research_dashboard":"IMPLEMENTED","historical_bid_ask":"UNAVAILABLE",
                      "executable_backtest":"UNAVAILABLE","strategies":"INDICATIVE_OR_THEORETICAL_ONLY"},
        "labels":{"historical":"Observed source data or saved out-of-sample result",
                  "indicative":"Option candle-close marks; not executable quotes",
                  "theoretical":"Pricing/payoff scenario; not historical performance",
                  "simulated":"Model-generated scenario, not historical performance"},
        "options_range":{"start":str(dates.min().date()) if len(dates) and dates.notna().any() else None,
                          "end":str(dates.max().date()) if len(dates) and dates.notna().any() else None},
    }


@app.get("/api/market/prices")
def market_prices(start: date|None=None, end: date|None=None, limit: int=Query(1200, ge=100, le=2000)):
    _validate_range(start,end)
    df=table("nifty_features.csv")
    df=_date_filter(df,"Date",start,end)
    df=_bounded(df,limit,"Date")
    fields=[c for c in ["Date","Open","High","Low","Close","Volume","daily_return","volatility_20d","volatility_60d"] if c in df]
    return {"data":records(df[fields]),"source":"nifty_features.csv","label":"Historical NIFTY index observations"}


@app.get("/api/options/filters")
def option_filters():
    filters=_distinct_feature_values("options_chain_snapshots.csv",["trading_day","expiry","option_type"])
    return {"dates":filters["trading_day"],
            "expiries":filters["expiry"],
            "option_types":filters["option_type"],
            "indication":"Option closes and IV are indicative; bid/ask unavailable"}


@app.get("/api/options/chain")
def option_chain(day: date|None=None, expiry: date|None=None, option_type: str|None=None,
                 strike_min: float|None=None, strike_max: float|None=None,
                 limit: int=Query(1000,ge=10,le=5000)):
    if option_type and option_type.upper() not in {"CALL","PUT"}:
        raise HTTPException(422,"option_type must be CALL or PUT")
    if strike_min is not None and strike_max is not None and strike_min > strike_max:
        raise HTTPException(422,"strike_min must be <= strike_max")
    def matches(frame):
        if day and "trading_day" in frame:frame=frame[frame.trading_day.astype(str).eq(day.isoformat())]
        if expiry and "expiry" in frame:frame=frame[pd.to_datetime(frame.expiry,errors="coerce").dt.date.eq(expiry)]
        if option_type:frame=frame[frame.option_type.astype(str).str.upper().eq(option_type.upper())]
        if strike_min is not None:frame=frame[pd.to_numeric(frame.strike,errors="coerce")>=strike_min]
        if strike_max is not None:frame=frame[pd.to_numeric(frame.strike,errors="coerce")<=strike_max]
        return frame
    fields=["trading_day","snapshot_available_at","expiry","strike","option_type","spot_close","close","volume","open_interest","implied_volatility","delta","gamma","theta_per_calendar_day","vega_per_1pct_iv","price_type","bid","ask"]
    df=_read_feature_csv("options_chain_snapshots.csv",usecols=fields,predicate=matches)
    if not df.empty:
        df=_bounded(df,limit,"strike")
    columns=[c for c in fields if c in df]
    return {"data":records(df[columns]),"label":"Indicative option candle close; not an executable quote","total_returned":len(df)}


@app.get("/api/options/iv")
def options_iv(day: date|None=None, expiry: date|None=None,
               option_type: str|None=None, strike_min:float|None=None, strike_max:float|None=None,
               limit:int=Query(2500,ge=10,le=5000)):
    if option_type and option_type.upper() not in {"CALL","PUT"}:
        raise HTTPException(422,"option_type must be CALL or PUT")
    if strike_min is not None and strike_max is not None and strike_min > strike_max:
        raise HTTPException(422,"strike_min must be <= strike_max")
    fields=["trading_day","expiry","strike","option_type","spot_close","iv_pct","atm_iv_pct","put_25d_iv_pct","call_25d_iv_pct","put_call_25d_skew_pp","time_to_expiry_days","iv_observation_type","close"]
    def matches(frame):
        if day and "trading_day" in frame:frame=frame[frame.trading_day.astype(str).eq(day.isoformat())]
        if expiry:frame=frame[pd.to_datetime(frame.expiry,errors="coerce").dt.date.eq(expiry)]
        if option_type:frame=frame[frame.option_type.astype(str).str.upper().eq(option_type.upper())]
        if strike_min is not None:frame=frame[pd.to_numeric(frame.strike,errors="coerce")>=strike_min]
        if strike_max is not None:frame=frame[pd.to_numeric(frame.strike,errors="coerce")<=strike_max]
        return frame
    df=_read_feature_csv("options_volatility_analytics.csv",usecols=fields,predicate=matches)
    if not df.empty:
        df=_bounded(df,limit,"strike")
    fields=[c for c in fields if c in df]
    return {"data":records(df[fields]),"label":"IV derived from indicative candle-close marks; unsupported points are not interpolated"}


@app.get("/api/options/term-structure")
def options_term_structure():
    df=table("nifty_iv_term_structure.csv")
    return {"data":records(df),"label":"Saved observed IV term-structure observations"}


@app.get("/api/volatility/forecasts")
def volatility_forecasts(horizon:int=Query(1,ge=1,le=20),start:date|None=None,end:date|None=None,
                         limit:int=Query(1500,ge=100,le=3000)):
    if horizon not in {1,5,10,20}:raise HTTPException(422,"horizon must be one of 1, 5, 10, 20")
    _validate_range(start,end)
    df=table("ml_volatility_oos_forecasts.csv")
    if not df.empty:
        df=df[pd.to_numeric(df.horizon_days,errors="coerce").eq(horizon)]
        df=_date_filter(df,"forecast_date",start,end)
        df=_bounded(df,limit,"forecast_date")
    return {"data":records(df),"horizon_days":horizon,"label":"Chronological out-of-sample forecasts; saved output, not refit on request"}


@app.get("/api/volatility/comparison")
def volatility_comparison(horizon:int=Query(1,ge=1,le=20)):
    if horizon not in {1,5,10,20}:raise HTTPException(422,"horizon must be one of 1, 5, 10, 20")
    df=table("ml_volatility_model_comparison.csv")
    if not df.empty:df=df[pd.to_numeric(df.horizon_days,errors="coerce").eq(horizon)]
    return {"data":records(df),"label":"Saved common-horizon forecast evaluation; model metrics are not recalculated"}


@app.get("/api/volatility/regime-models")
def regime_models(horizon:int=Query(1,ge=1,le=20)):
    if horizon not in {1,5,10,20}:raise HTTPException(422,"horizon must be one of 1, 5, 10, 20")
    df=table("volatility_regime_model_comparison.csv")
    if not df.empty:df=df[pd.to_numeric(df.horizon_days,errors="coerce").eq(horizon)]
    return {"data":records(df),"label":"Saved out-of-sample future-regime classification metrics"}


@app.get("/api/volatility/regimes")
def regimes(start:date|None=None,end:date|None=None,limit:int=Query(1800,ge=100,le=3000)):
    _validate_range(start,end)
    df=table("volatility_regimes.csv");df=_date_filter(df,"Date",start,end);df=_bounded(df,limit,"Date")
    transitions=table("volatility_regime_transitions.csv")
    stats=table("volatility_regime_statistics.csv")
    return {"data":records(df),"transitions":records(transitions),"statistics":records(stats),
            "label":"Historical classifications using the saved past-only threshold outputs"}


@app.get("/api/alpha/summary")
def alpha_summary(horizon:int=Query(1,ge=1,le=20),scope:str="PHASE5_OOS"):
    if horizon not in {1,5,10,20}:raise HTTPException(422,"horizon must be one of 1, 5, 10, 20")
    if scope not in {"PHASE5_OOS","FULL_HISTORY","PHASE5_OOS_REGIME","FULL_HISTORY_REGIME"}:
        raise HTTPException(422,"unsupported scope")
    df=table("volatility_alpha_evaluation.csv")
    if not df.empty:
        df=df[pd.to_numeric(df.horizon_days,errors="coerce").eq(horizon)&df.scope.eq(scope)]
        if not scope.endswith("_REGIME"):
            df=df[df.evaluation_period.eq("ALL")]
    redundancy=table("volatility_alpha_signal_redundancy.csv")
    if not redundancy.empty:redundancy=redundancy[pd.to_numeric(redundancy.horizon_days,errors="coerce").eq(horizon)]
    disagreements=table("volatility_alpha_signals.csv")
    if not disagreements.empty:
        disagreements=disagreements[pd.to_numeric(disagreements.horizon_days,errors="coerce").eq(horizon)]
        if scope.startswith("PHASE5_OOS") and "phase5_oos_forecast_available" in disagreements:
            disagreements=disagreements[disagreements.phase5_oos_forecast_available.astype("boolean").fillna(False)]
        disagreements=_bounded(disagreements,600,"forecast_date")
        disagreements=disagreements[[c for c in ["forecast_date","garch_egarch_disagreement_pct_points","xgboost_garch_disagreement_pct_points","phase5_oos_forecast_available"] if c in disagreements]]
    return {"data":records(df),"redundancy":records(redundancy),"disagreements":records(disagreements),"scope":scope,
            "label":"OOS rows are separate from descriptive full-history rows; nominal significance is not economic proof"}


@app.get("/api/portfolio/risk")
def portfolio_risk():
    return {"greeks":records(table("portfolio_greeks.csv")),
            "scenarios":records(table("portfolio_scenario_results.csv")),
            "var_es":records(table("portfolio_var_es.csv")),
            "summary":records(table("portfolio_risk_summary.csv")),
            "label":"Portfolio positions are illustrative; VaR rows separately label simulated versus historical availability"}


@app.get("/api/paper/status")
def paper_status():
    status = app.state.paper_engine.status()
    status["scheduler"] = getattr(app.state, "scheduler_status", {"status": "DISABLED", "interval_seconds": None})
    return status


@app.post("/api/paper/configure")
def paper_configure(request: PaperConfigRequest):
    try:
        return app.state.paper_engine.configure(request.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/paper/start")
def paper_start():
    try:
        return app.state.paper_engine.start()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/paper/stop")
def paper_stop():
    return app.state.paper_engine.stop()


@app.post("/api/paper/emergency-stop")
def paper_emergency_stop():
    return app.state.paper_engine.stop(emergency=True, reason="Emergency stop requested from dashboard")


@app.post("/api/paper/emergency-stop/reset")
def paper_emergency_stop_reset():
    return app.state.paper_engine.reset_emergency_stop()


@app.post("/api/paper/refresh")
def paper_refresh():
    return app.state.paper_engine.update_marks_and_exits()


@app.post("/api/paper/orders")
def paper_place_order(request: PaperOrderRequest):
    try:
        return app.state.paper_engine.place_order(request.strategy, request.contracts)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/paper/positions/{position_id}/close")
def paper_close_position(position_id: str):
    try:
        return app.state.paper_engine.close_position(position_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/paper/report.csv")
def paper_report(kind: str = Query("trades", pattern="^(trades|orders|positions|signals|events|forecasts)$")):
    rows = app.state.paper_engine.export_records(kind)
    frame = pd.json_normalize(rows) if rows else pd.DataFrame()
    payload = frame.to_csv(index=False)
    return StreamingResponse(iter([payload]), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="paper_{kind}.csv"'})


@app.get("/api/portfolio/allocation")
def allocation_comparison():
    allocation=table("portfolio_allocation.csv")
    if not allocation.empty:
        exposure=allocation.groupby(["allocation_method","strategy"],as_index=False).agg(
            mean_mix_share=("portfolio_mix_share","mean"),mean_equity_fraction=("equity_capital_fraction","mean"),
            mean_delta_exposure=("delta_exposure","mean"),mean_gamma_exposure=("gamma_exposure","mean"),
            mean_vega_per_1pct=("vega_exposure_per_1pct","mean"))
    else:exposure=pd.DataFrame()
    return {"comparison":records(table("portfolio_allocation_comparison.csv")),
            "correlation":records(table("portfolio_strategy_correlation.csv")),
            "exposure":records(exposure),
            "label":"Indicative close-mark allocation research; not executable performance"}


@app.get("/api/portfolio/optimization")
def portfolio_optimization():
    summary_path = get_dataset_file("data/features/phase19_summary.json")
    if not summary_path:
        return {"available": False, "label": "Phase 19 saved allocation comparison has not been generated."}
    summary = json.loads(summary_path.read_text())
    def matrix_records(filename):
        path = get_dataset_file(f"data/features/{filename}")
        if not path: return []
        frame = pd.read_csv(path)
        first = frame.columns[0]
        if first.startswith("Unnamed"):
            frame = frame.rename(columns={first: "strategy"})
        return records(frame)
    return {"available": True, "summary": summary,
            "comparison": records(table("phase19_allocation_comparison.csv")),
            "allocations": records(table("phase19_allocations.csv")),
            "cost_scenarios": records(table("phase19_cost_scenarios.csv")),
            "covariance": matrix_records("phase19_validation_covariance.csv"),
            "correlation": matrix_records("phase19_validation_correlation.csv"),
            "label": "Frozen validation-fitted weights scored on an indicative close-mark holdout; not executable performance"}


@app.get("/api/data-quality")
def data_quality(limit:int=Query(40,ge=5,le=200)):
    summary_path=get_dataset_file("data/features/options_cleaning_summary.json")
    summary=json.loads(summary_path.read_text()) if summary_path else {}
    quality=table("options_strategy_data_quality.csv")
    audit=table("options_cleaning_audit_by_expiry.csv")
    expiry_count=len(audit)
    liquidity=table("options_liquidity.csv")
    quotes=table("options_quote_quality.csv")
    quote_rows=int(quotes.loc[quotes.quality_reason.eq("VALID"),"rows"].sum()) if {"quality_reason","rows"}.issubset(quotes) else 0
    if not audit.empty:
        audit=audit[[c for c in ["source_file","rows_cleaned","price_conflict_groups","ancillary_only_conflict_groups","min_timestamp","max_timestamp","calls","puts"] if c in audit]].head(limit)
    return {"cleaning_summary":summary,"expiry_count":expiry_count,"strategy_data_quality":records(quality),"expiry_audit":records(audit),
            "liquidity_sample":records(liquidity.head(limit)),"quote_rows":quote_rows,
            "bid_ask_available":quote_rows>0,"lot_size_history_available":False,
            "execution_readiness":"BLOCKED_NO_HISTORICAL_BID_ASK_AND_CONTRACT_SPECIFICATIONS",
            "licensing_note":"Source-level attribution is in reports/options_data_quality_report.md; any vendor dataset requires preserved license metadata and commercial-use confirmation."}


class PayoffRequest(BaseModel):
    strategy:str
    spot:float=Field(gt=0)
    strike:float=Field(gt=0)
    call_premium:float=Field(default=100,ge=0)
    put_premium:float=Field(default=100,ge=0)
    quantity:int=Field(default=1,ge=1,le=1000)
    lot_size:int=Field(default=1,ge=1,le=10000)
    implied_volatility:float=Field(default=.2,gt=0,le=5)
    days_to_expiry:int=Field(default=30,ge=0,le=3650)
    risk_free_rate:float=Field(default=.05,ge=-.1,le=1)
    dividend_yield:float=Field(default=.01,ge=-.1,le=1)
    put_strike:float|None=Field(default=None,gt=0)
    call_strike:float|None=Field(default=None,gt=0)
    short_put_strike:float|None=Field(default=None,gt=0)
    short_call_strike:float|None=Field(default=None,gt=0)
    long_put_premium:float=Field(default=20,ge=0)
    short_put_premium:float=Field(default=50,ge=0)
    short_call_premium:float=Field(default=50,ge=0)
    long_call_premium:float=Field(default=20,ge=0)
    long_put_spread_premium:float=Field(default=50,ge=0)
    short_put_spread_premium:float=Field(default=20,ge=0)

    @model_validator(mode="after")
    def validate_strategy(self):
        if self.strategy not in {"long_call","long_put","bull_call_spread","bear_put_spread","long_straddle","long_strangle","iron_condor"}:
            raise ValueError("unsupported strategy")
        if self.strategy=="bull_call_spread" and (self.call_strike is None or self.strike>=self.call_strike):
            raise ValueError("bull call spread requires strike < call_strike")
        if self.strategy=="bear_put_spread" and (self.put_strike is None or self.put_strike>=self.strike):
            raise ValueError("bear put spread requires put_strike < strike")
        if self.strategy=="long_strangle" and (self.put_strike is None or self.call_strike is None or self.put_strike>=self.call_strike):
            raise ValueError("strangle requires put_strike < call_strike")
        if self.strategy=="iron_condor":
            ks=[self.put_strike,self.short_put_strike,self.short_call_strike,self.call_strike]
            if any(x is None for x in ks) or not ks[0]<ks[1]<ks[2]<ks[3]:raise ValueError("iron condor requires ordered four strikes")
        return self


@app.post("/api/strategy/payoff")
def strategy_payoff(req:PayoffRequest):
    try:
        if req.strategy=="long_call":legs=long_call(req.strike,req.call_premium)
        elif req.strategy=="long_put":legs=long_put(req.strike,req.put_premium)
        elif req.strategy=="bull_call_spread":legs=bull_call_spread(req.strike,req.call_strike,req.call_premium,req.short_call_premium)
        elif req.strategy=="bear_put_spread":legs=bear_put_spread(req.strike,req.put_strike,req.long_put_spread_premium,req.short_put_spread_premium)
        elif req.strategy=="long_straddle":legs=long_straddle(req.strike,req.call_premium,req.put_premium)
        elif req.strategy=="long_strangle":legs=long_strangle(req.put_strike,req.call_strike,req.put_premium,req.call_premium)
        else:legs=iron_condor(req.put_strike,req.short_put_strike,req.short_call_strike,req.call_strike,
                              req.long_put_premium,req.short_put_premium,req.short_call_premium,req.long_call_premium)
        profile=payoff_profile(req.strategy,legs)
        multiplier=req.quantity*req.lot_size
        x=[req.spot*(.7+i*.006) for i in range(101)]
        y=[payoff_at_expiry(legs,s,lot_size=multiplier) for s in x]
        years=req.days_to_expiry/365
        greeks=aggregate_greeks(legs,req.spot,max(years,1/365),req.risk_free_rate,req.implied_volatility,
                                req.dividend_yield,lot_size=req.lot_size,contracts=req.quantity) if req.days_to_expiry>0 else None
        return {"spot_grid":x,"expiry_pnl":y,"profile":{"max_profit":profile["max_profit"] if isinstance(profile["max_profit"],str) else profile["max_profit"]*multiplier,
                    "max_loss":profile["max_loss"]*multiplier,"breakevens":profile["breakevens"]},
                "greeks":greeks,"label":"Theoretical expiry payoff using user-entered premiums; not historical performance or executable fills"}
    except (ValueError,TypeError) as exc:
        raise HTTPException(422,str(exc)) from exc
