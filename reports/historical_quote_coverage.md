# Historical Options Quote Coverage — Phase 13

## Local coverage audit

- Genuine canonical historical quote files found: **0**.
- Accepted quote rows: **0**; quarantined rows: **0**.
- Existing raw options expiry bars: **83**; cleaned expiry partitions: **83**.
- Existing indicative option bars span **2021-05-07 09:15:00+05:30 to 2026-06-03 15:30:00+05:30** across expiry files **2021-05-27 00:00:00 to 2026-06-09 00:00:00**. These are OHLC bar-coverage dates, not quote coverage.
- Existing source fields are indicative OHLCV and open interest; they are not historical bid/ask depth. `options_chain_snapshots.csv` has 93,058 rows; non-null bid=0, ask=0. No data was converted into quotes.
- No date/contract quote coverage is available locally, so executable strategy coverage is zero.

## Canonical schema and adapter boundary

The file adapter accepts CSV/TSV only through an explicit `column_map`; it never guesses provider fields or connects to an undocumented API. Required identity fields are exchange, underlying, timestamp, expiry, strike, option type, contract identifier, and source identifier. Bid/ask, quantities, last, volume, OI, source timestamp, ingestion timestamp and license tag are preserved; missing optional fields remain null. The archive path is `data/processed/historical_options_quotes/`. Provider raw files and license records must be preserved with any acquired dataset.

## Vendor assessment

- **NSE Data & Analytics:** official materials describe paid historical F&O trade and order/trade datasets; NSE states Historical Order & Trade data is available from January 2008 for F&O, but an order/trade event archive is not automatically a ready-made top-of-book quote file. Historical order/trade files are offered through an online platform (EOD order/trade through SFTP); paid subscription and a signed undertaking/agreement are required. Need exact product period, fields, reconstruction rules and permitted use confirmed. No API endpoint or credential is assumed.
- **NSE quote products:** NSE describes Level 1 best bid/ask and 1-/5-minute snapshot products for F&O, but the cited public page concerns its market data products, not proof that historical snapshots for the required years are available under this account.
- **TrueData:** its documentation says NSE Level 1 includes best bid/ask and historical data may be supplied with bid/ask; tick, 1-minute, 5-minute and 15-minute delayed tick streaming formats are listed. Signup is required; API documentation and trial credentials are supplied by its API team after registration. Exact NIFTY options historical date coverage, historical download format, pricing, and commercial/redistribution terms are not established in the public documentation and require written confirmation.

No credentials, vendor contract, sample data or license terms were present locally. A provider-specific adapter is therefore not enabled; the generic explicit-map adapter is ready once a real file and its data dictionary/license are supplied.

## Source links

- NSE historical data and order/trade subscription: https://betanseapi.nseindia.com/static/market-data/eod-historical-data-subscription
- NSE data coverage/usage FAQ: https://nsearchives.nseindia.com/web/sites/default/files/inline-files/FPI%20FAQs_Brochure.pdf
- NSE real-time quote levels and snapshot products: https://betanseapi.nseindia.com/static/market-data/real-time-data-subscription
- TrueData API scope, Level 1 bid/ask and historical data notes: https://feedback.truedata.in/knowledge-base/article/getting-started-with-truedata-market-data-api

This report records a sourcing investigation, not a procurement or legal opinion. Validate current licensing and commercial-use rights directly with the provider before loading data.
