# Executable Options Backtest — Phase 13

## Status: not run

No genuine historical bid/ask quote dataset or historical contract lot/margin specification was found locally. The Phase 8–12 option inputs use indicative candle marks, and Phase 9 snapshots have null bid/ask fields. Therefore no entry/exit fills, transaction-cost comparison, strategy returns, portfolio returns, or execution metrics are calculated. Empty output files identify the result as unavailable; zero trades does not mean zero P&L.

The existing execution primitives remain quote-gated: long entries buy at ask and exits sell at bid; shorts sell at bid and cover at ask. Quote time is selected as-of at or before the requested fill time, with a maximum-age check. The Phase 13 multi-leg helper additionally requires quote-size capacity and explicit historical lot size for every leg. Brokerage, exchange and regulatory charges per order and explicit slippage per unit are configurable; current historical charge schedules are absent, so defaults are zero and would be hypothetical unless replaced with dated schedules. Expiry cash settlement is supported only with a caller-supplied authoritative settlement value, contract rule and provenance; the option close is not substituted.

Indicative-close outputs from earlier phases remain separate and were not overwritten. Once licensed historical quotes, contract specifications, cost schedules, and settlement conventions are supplied, compare the five strategy families on common dates and report indicative marks, bid/ask fills, and after-cost results separately.

## Reproduction

```bash
.venv/bin/python -m src.data.historical_options_quotes
PYTHONPATH=. .venv/bin/pytest
```
