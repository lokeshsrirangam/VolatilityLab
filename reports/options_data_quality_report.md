# NIFTY Options Data Quality and Microstructure Audit

## Executive summary

The raw source files were preserved. The 83 local expiry files contain 29,292,122 option rows. Exact repeated full rows account for 2,405,214 extra copies; after those are collapsed, 0 distinct rows sharing a canonical contract/timestamp key were quarantined in full rather than choosing one price. The normalized clean output contains **26,886,908 rows**. The clean pipeline retains zero-volume and zero-open-interest rows, labeling activity separately from price validity.

The original data contains OHLCV and open interest but no bid/ask. These OHLC close marks remain indicative only; no quote was inferred. A legal, primary-source route to actual quote/order history exists through NSE Data & Analytics, and TrueData documents historical NSE F&O bid/ask options. Exact date coverage, product fields, prices, and commercial/research redistribution rights must be confirmed in writing before acquisition; no external quote data was downloaded.

## Duplicate and cleaning investigation

| Step | Rows |
|---|---:|
| Source rows | 29,292,122 |
| Rows belonging to repeated contract/time keys before cleaning | 4,807,559 |
| Exact duplicate extra rows removed (all original source columns identical) | 2,405,214 |
| After exact deduplication | 26,886,908 |
| Invalid contract/timestamp metadata quarantined | 0 |
| Distinct rows in repeated canonical keys quarantined | 0 |
| Clean normalized rows retained | 26,886,908 |
| Rows with internally valid, finite, nonnegative OHLC | 26,886,908 |

Per-expiry and conflict-type breakdowns are in `data/features/options_cleaning_audit_by_expiry.csv`. All **4,807,559** rows that belonged to repeated contract/time keys were exact copies at the full source-row level: **2,405,214** were extra copies, leaving one copy per key. There were 2,402,345 such groups. This pattern is consistent with repeated source/export ingestion; the files do not identify which upstream stage introduced them. After exact copies were removed, any remaining repeated `(timestamp, underlying, expiry, strike, option_type)` group would be quarantined as a whole. `price_conflict_groups` identifies groups with differing OHLC; `ancillary_only_conflict_groups` identifies groups whose OHLC matches but volume/OI differs. No arbitrary price or liquidity record is selected.

After exact deduplication there were **0** repeated-key groups: **0** had price differences and **0** had ancillary-only differences. No conflict rows required quarantine in this archive.

Other cleaning checks include timestamp/trading-day agreement, expiry filename/field agreement, NIFTY symbol, CE/PE normalization, positive finite strike, OHLC ordering and sign, duplicate timestamps, and source order. Invalid counts: timestamp **0**, expiry/file mismatch **0**, unknown option type **0**, invalid strike **0**, and trading-day/timestamp mismatch **0**. Observed strike-step bounds were 50 to 1000 points; no fixed grid was imposed. Raw data remains untouched. Original fields are preserved beside normalized `timestamp`, `underlying`, `expiry_date`, `strike`, `option_type`, and `contract_id`.

## Coverage and synchronization

- Option source timestamps: **2021-05-07 09:15:00+05:30 to 2026-06-03 15:30:00+05:30**; option trading sessions observed: **436**.
- Valid NIFTY spot match: backward as-of only, tolerance **0 days 00:01:00**; matched option rows: **26,592,139**.
- Spot/options overlapping sessions: **425**. Spot trading sessions inside the overall option date span with no local options record: **817**. Because only selected expiry files were downloaded, these missing sessions mean no local option file recorded a bar for that day; they are not imputed.
- Clean rows with missing or incoherent OHLC: **0/0**. Missing volume/OI: **0/0**. Zero volume/OI: **133,595/15,078,038**; negative volume/OI: **0/0**.
- Intraday snapshots use a **15:25 Asia/Kolkata availability target**. Because the source does not document whether a minute timestamp labels its start or end, the builder conservatively treats each bar close as available one minute after its label, then takes the latest bar available by the target. Maximum option-bar age is **0 days 00:05:00**; spot matching is backward and no more than **0 days 00:01:00** old. No later bar or spot row is used.
- Data has one-minute OHLCV bars; observed timestamps may be absent when no bar was supplied. No prices are interpolated.

## Liquidity analysis

Contract statistics are saved in `data/features/options_liquidity.csv`. Classification is configurable via `MIN_MEDIAN_VOLUME=1` and `MIN_MEDIAN_OPEN_INTEREST=1`: `VOLUME_AND_OI_PRESENT`, `VOLUME_PRESENT_ZERO_OR_LOW_OI`, `ZERO_OR_LOW_VOLUME_OI_PRESENT`, `ZERO_OR_LOW_VOLUME_AND_OI`, or missing fields. These describe observed one-minute activity and OI; they do not assert executable depth or reject a price. In particular, zero OI is reported separately and retained. Exact class counts: `{'VOLUME_PRESENT_ZERO_OR_LOW_OI': 11280, 'VOLUME_AND_OI_PRESENT': 4835, 'ZERO_OR_LOW_VOLUME_AND_OI': 249, 'ZERO_OR_LOW_VOLUME_OI_PRESENT': 22}`.

| Option type | Contracts | Median observations/contract | Median one-minute volume | Median OI | Median absolute distance from spot (%) |
|---|---:|---:|---:|---:|---:|
| CALL | 8,100 | 1774.5 | 1350.0 | 0.0 | 4.77 |
| PUT | 8,286 | 1924.0 | 1950.0 | 0.0 | 5.02 |


Intraday observation frequency is summarized per contract in `median_intraday_interval_min`; paired same-timestamp call/put availability is measured in `paired_call_put_timestamp_count`. OI is a contract-level snapshot field repeated across minute bars in the source; summing OI over bars is not meaningful, so the liquidity feature uses median OI and does not present a summed OI statistic.

The chain snapshot output has **93,058** candidate records with valid close, spot synchronization and positive time to expiry; **80,269** have valid IV and Greeks. Assumptions for IV are flat risk-free rate 5.0% and dividend yield 1.0%, reused from the existing feature builder. IV is computed from an indicative candle close, not a bid/ask mid or executable quote. Greeks use Black–Scholes and are populated only when IV solves successfully. Theta is per calendar day; vega is per one volatility point. `bid` and `ask` remain null.

## Bid/ask availability and legal data options

- **Current local source:** `bsakash137/india-index-options-1m`; the dataset card declares CC-BY-NC-4.0 and Parquet tabular data. The local schema has timestamp, OHLC, volume, open interest, trading day, symbol, strike, option type, and expiry. It does not expose bid, ask, or quote size. The non-commercial license does not authorize commercial use; retain attribution and review the dataset card/source provenance before redistribution. [Dataset card](https://huggingface.co/datasets/bsakash137/india-index-options-1m).
- **NSE Data & Analytics (primary source):** NSE describes paid historical order/trade products for F&O and timestamped order-book events; its current specification has order and trade files and cooling-off periods. NSE's market-data page also documents Level 1 best bid/ask and 1/5-minute snapshot products. This is the preferred provenance route, but subscription scope, date range, level, research/commercial use, derived-data rights, and redistribution terms must be quoted and confirmed directly. [NSE Historical Order & Trade specification](https://nsearchives.nseindia.com/web/mediaattachment/2026-05/NSE_Hist_Order_Trade_Data_1.18_20260518122214.pdf), [NSE data subscriptions](https://www.nse.in/static/market-data/real-time-data-subscription), [NSE historical data subscription](https://betanseapi.nseindia.com/static/market-data/eod-historical-data-subscription).
- **TrueData (vendor):** its API documentation states NSE F&O is supported and historical data can include Level 1 best bid/ask, with tick/1-minute/5-minute/15-minute streaming formats. The public documentation does not establish exact NIFTY-options historical date coverage or commercial redistribution rights; obtain a sample file and written license/coverage quote before relying on it. [TrueData API documentation](https://feedback.truedata.in/knowledge-base/article/getting-started-with-truedata-market-data-api?search=015da724b01f3622e4788b536763195c).
- **Global Datafeeds (vendor):** the vendor lists historical NFO/option data, but its posted history limits show tick history of 7 days and minute data windows measured in months (not multi-year quote history). Confirm whether archived historical best bid/ask exists for the required dates and contract universe before purchase. [Global Datafeeds historical availability](https://globaldatafeeds.in/asdf/).

These are plausible sourcing paths, not independently audited datasets. No paid subscription, provider file, commercial-use approval, or exact historical bid/ask coverage was verified in this task. The existing 1-minute OHLC series cannot be upgraded into executable quotes by using close, high/low, midpoint, or a synthetic spread.

## Outputs and reproduction

- Clean normalized data, partitioned by expiry: `data/processed/options_clean/expiry=YYYY-MM-DD/part-0.parquet`.
- Distinct/conflicting or invalid metadata rows: `data/processed/options_quarantine/expiry=YYYY-MM-DD/part-0.parquet`.
- Liquidity and synchronized chain snapshots: `data/features/options_liquidity.csv`, `data/features/options_chain_snapshots.csv`.
- Audit summary and coverage: `data/features/options_cleaning_audit_by_expiry.csv`, `data/features/options_cleaning_summary.json`, `data/features/options_session_coverage.csv`.
- Charts: `reports/options_liquidity_analysis.png`, `reports/options_coverage_analysis.png`.

Run from the project root:

```bash
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m src.data.clean_options_dataset
MPLCONFIGDIR=/private/tmp/volab-mpl MPLBACKEND=Agg .venv/bin/python -m pytest tests -q
```
