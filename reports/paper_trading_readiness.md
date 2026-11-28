# Paper Trading Readiness — Phase 22 Update

The account remains virtual-only, stopped by default, and has no real-order or brokerage route. An optional TrueData live-feed adapter now exists, but it is **not configured or connected**. Without credentials and entitlements, the dashboard correctly reports provider unavailable and generates no fresh market signal.

The backend can refresh existing daily features from a newer local NIFTY OHLCV file using the existing feature builder, validates the output, and replaces it atomically. The saved GARCH, EGARCH and XGBoost implementations then produce one-session forecasts from prior-only training data. Forecast rows record cutoff date, model version, feature formula and source path. No external data is downloaded. The project's current local NIFTY source ends on **2026-11-25**; it does not contain the immediately prior session for the 2026-11-27 review date, so fresh current forecasts fail closed until the local source is updated.

## Automated controls

- Optional scheduled market refresh is disabled by default (`VOLATILITYLAB_PAPER_REFRESH_INTERVAL_SECONDS=0`) and only starts when a provider is explicitly configured. It accepts intervals from 5 to 86,400 seconds and uses an OS file lock to avoid duplicate work across supported workers. On hosts without that lock, automation stays disabled.
- Provider health, reconnect count, last success/failure, quote age, forecast status and training cutoff are exposed to the paper dashboard.
- The configurable maximum drawdown limit pauses the virtual account and blocks new orders once breached. Existing daily loss, position, portfolio risk, Greek, stale-data and emergency-stop controls remain.
- Provider data and paper records stay in the separate `data/paper_trading/paper_trading.sqlite3` store. Historical source data remains untouched. `.env` is ignored by Git; credentials are read by the backend only.

## Production-readiness status: NOT READY

Required external setup and checks are still missing: an authorized provider account and feed entitlement, private credentials, a current contract master/lot size and expiry, a current local NIFTY session file, observed connection tests, and review of data-use rights. The adapter has only been validated with synthetic test callbacks. It is live-feed-only; delayed mode is not implemented. No authoritative exchange holiday calendar or structured market-status gate is integrated. Staleness and missing quotes fail closed, but these limitations preclude unattended production operation.

The existing data contains indicative OHLC marks and no genuine historical bid/ask; it cannot support executable historical performance claims. Current strategy signals and simulated fills are research-only. The system must not be described as production-ready until the outstanding checklist in [`volatilitylab_final_system_report.md`](volatilitylab_final_system_report.md) is completed.

## Run locally

```bash
cd /Users/lokeshsrirangam/Desktop/VolatilityLab
PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd /Users/lokeshsrirangam/Desktop/VolatilityLab/frontend
npm run dev
```

Testing does not need a vendor account:

```bash
cd /Users/lokeshsrirangam/Desktop/VolatilityLab
PYTHONPATH=. .venv/bin/python -m pytest -p no:cacheprovider -q
cd frontend && npm test && npm run build
```
