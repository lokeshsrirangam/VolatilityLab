# VolatilityLab UI Redesign and Frontend Audit

**Date:** 2026-11-27  
**Scope:** Phase 14–22 dashboard interface and frontend integration. Research calculations, source datasets, and saved quantitative outputs were preserved.

## Summary

The dashboard now uses a compact institutional research-terminal layout with a shared dark design system, grouped navigation, clearer data-state labels, responsive layouts, and consistent chart/table behavior. All 12 primary navigation pages were opened and visually reviewed. Empty or unavailable datasets remain explicitly empty; indicative candle marks, paper-only operation, and blocked executable readiness are identified in the interface.

The review also found and fixed a backend data-catalog error affecting Strategy Backtesting. `/api/backtests/local-data` attempted to read Parquet row-group metadata from the wrong object. It now reads through `ParquetFile.metadata`, and the local catalog responds successfully with the existing cleaned data inventory.

## Interface changes

- Reorganized the 12 main pages into Overview, Market Research, Strategy Research, Trading, and Data groups.
- Added a collapsible desktop/tablet sidebar and a drawer navigation pattern for mobile.
- Replaced the previous visual styling with a consistent dark palette, compact spacing, restrained borders, tabular financial numerals, focus states, and reduced-motion handling.
- Made the header show the selected page, forecast horizon, backend-sourced provider state, quote freshness, and a persistent `PAPER ONLY` label. No live connection is inferred when no provider is configured.
- Added a Provider Health page with provider, quote age/count, model provenance, scheduler, and setup state.
- Improved shared tables with sorting, bounded pagination, row counts, and clearer long-value display.
- Improved shared charts with lazy Plotly loading, responsive resizing, dark readable axes, accessibility labels, empty states, and visible load failures.
- Fixed the paper-trading form's blank optional stop-loss/profit-target fields to render as empty values instead of `null`.

## Page review

| Page | Review result |
|---|---|
| Overview Dashboard | Rendered with saved research coverage and model/status summaries. |
| Market & Options | Rendered with supported filters and indicative-price labels. |
| Volatility Models | Rendered saved forecast and horizon views. |
| Alpha Research | Rendered saved IC and signal research, with scope controls. |
| Historical Research | Rendered saved historical analysis and supported data-upload workflow. |
| Strategy Backtesting | Initially exposed the catalog API error described below; after the fix, the page loaded the complete backtest form and source selector. |
| Strategy Robustness | Rendered the available saved robustness data and limitations. |
| Portfolio Optimisation | Rendered saved allocation comparisons and risk-history availability. |
| Paper Trading | Rendered virtual-account controls; the unconfigured provider state remains visible and paper start stays unavailable. |
| Provider Health | Rendered `NOT_CONFIGURED` / unavailable state without inventing connection or forecast status. |
| Data Workspace | Rendered the existing upload/validation workflow. |
| Data Quality | Rendered coverage and cleaning summaries, including quote and execution readiness. |

The Strategy Backtesting page was revisited after the API repair and visually confirmed loaded. Selecting **Existing cleaned NIFTY Parquet** exposed the real 83 expiry partitions, date and expiry filters, calls/puts filter, and enabled run controls. The catalog reports 26,886,908 cleaned option rows across 436 options sessions, 425 options/spot overlap sessions from 2021-05-24 through 2026-06-03, and no genuine bid/ask rows. The workflow clearly labels those option closes as indicative. These values are sourced from the existing dataset/catalog and were not generated or modified by this UI work. A backtest was not launched during the UI audit so no new research run was added to the saved outputs.

## API integration issue fixed

`backend/app/services/local_parquet_data.py` used `spot_file.row_group(...)`, although row groups are exposed by the `ParquetFile.metadata` object. This caused `/api/backtests/local-data` to fail and prevented the strategy page from loading its existing-source option. The code now uses `spot_meta.row_group(...)` for the timestamp statistics.

Added an assertion in `tests/test_dashboard_api.py` so the dashboard API test checks that the endpoint returns HTTP 200 and reports the existing local dataset as available.

Verified live endpoint response: HTTP 200, `available: true`, `source: project_cleaned_parquet`, `expiry_count: 83`, `clean_option_rows: 26886908`, `spot_options_overlap_sessions: 425`, `overlap_start: 2021-05-24`, and `overlap_end: 2026-06-03`. In the browser, choosing the cleaned Parquet source populated the expected real filters and status summary.

## Files changed

- `frontend/src/main.jsx` — navigation shell, header/provider status, Provider Health page, reusable chart/table states, and paper form blank-value handling.
- `frontend/src/style.css` — full design system and desktop/tablet/mobile styling.
- `backend/app/services/local_parquet_data.py` — fixed metadata access in the local Parquet catalog.
- `tests/test_dashboard_api.py` — regression assertion for the local backtest catalog endpoint.
- `reports/ui_redesign_and_frontend_audit.md` — this audit.

No raw or cleaned market data, model implementation, quantitative calculation, or previous research output was changed.

## Validation

Commands run from the project root unless noted:

```bash
MPLCONFIGDIR=/private/tmp/volatilitylab-mpl \
PYTHONPYCACHEPREFIX=/private/tmp/volatilitylab-pycache \
PYTHONPATH=. .venv/bin/python -m pytest -p no:cacheprovider -q
```

Result: **94 passed**. Four existing NumPy `datetime64` deprecation warnings remain in `src/models/ml/volatility_models.py`; this UI task did not alter model code.

```bash
cd frontend
npm test
npm run build
```

Result: **1 test file, 2 tests passed**; production build completed successfully.

The build reports an advisory large-chunk warning for the existing Plotly distribution: 4,841.27 kB minified (1,457.87 kB gzip). Plotly is lazy-loaded, so the chart library is loaded only when a chart is needed; splitting Plotly into smaller bundles remains a performance follow-up.

The local API check was also run against the existing backend at `http://127.0.0.1:8000/api/backtests/local-data` and returned HTTP 200.

## Remaining limits

- Historical options contain indicative OHLC candle marks, not historical bid/ask quotes. The interface continues to block claims of executable backtest readiness.
- The provider is not configured, so there is no live or delayed feed. The UI correctly shows unavailable status.
- Strategy results and empty states still depend on existing input data, workspace uploads, and saved outputs. No placeholder observations were added.
- Plotly remains the largest frontend payload despite lazy loading; the production build warns about its chunk size.
- Browser review covered the pages and their current saved-data states. It does not establish that historical indicative marks are executable prices or that any strategy is profitable.

## Reproduction

```bash
cd /Users/lokeshsrirangam/Desktop/VolatilityLab
MPLCONFIGDIR=/private/tmp/volatilitylab-mpl PYTHONPYCACHEPREFIX=/private/tmp/volatilitylab-pycache PYTHONPATH=. .venv/bin/python -m pytest -p no:cacheprovider -q
cd frontend && npm test && npm run build
```
