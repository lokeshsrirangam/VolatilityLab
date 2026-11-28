# Options Data Coverage Audit

Generated for VolatilityLab Phase 4.5. No options prices were fabricated, interpolated, or backfilled.

## Source inventory

The public Hugging Face dataset [`bsakash137/india-index-options-1m`](https://huggingface.co/datasets/bsakash137/india-index-options-1m) has **267 NIFTY expiry Parquet files**, with filename expiry dates from **2021-05-27 through 2026-08-04**. These are file-name/expiry bounds; they do not mean every date, contract, or quote is present. Expiry-file counts:

| Year | Files | Filename date span |
|---|---:|---|
| 2021 | 31 | 2021-05-27 to 2021-12-30 |
| 2022 | 52 | 2022-01-06 to 2022-12-29 |
| 2023 | 52 | 2023-01-05 to 2023-12-28 |
| 2024 | 52 | 2024-01-04 to 2024-12-26 |
| 2025 | 52 | 2025-01-02 to 2025-12-30 |
| 2026 | 28 | 2026-01-06 to 2026-08-04 |

The repository metadata identifies the license as **CC-BY-NC-4.0**. Keep attribution to `bsakash137/india-index-options-1m`, identify its fork relationship to `thetrademarkk/india-index-options-1m`, and honor the non-commercial restriction.

## Local coverage and forecast overlap

- Existing NIFTY intraday spot: **1262 trading dates**, 2021-05-24 through 2026-07-02.
- Model forecast origins in `volatility_forecast_comparison.csv`: 2024-11-26 through 2026-11-23; the model file continues after the local intraday spot ends.
- The project now has **83 NIFTY expiry files**: the original five plus **78 selectively downloaded files**.
- Observed option bar dates in the project files: **436 distinct dates**, 2021-05-07 through 2026-06-03.
- Observed option/spot common dates: **425**, 2021-05-24 through 2026-06-03.
- Raw option/spot/forecast-origin date intersection: **362 dates** (2024-11-26 through 2026-06-03).
- Strict IV builder output: **140 valid call/put legs**, 70 ATM pairs, 54 snapshot dates; date range 2021-05-24 through 2026-04-27.
- Exact valid IV snapshot/forecast-origin date overlap: **39 dates**.

## Expiry maturity coverage

A needed file was defined from an existing forecast origin and its exact 1/5/10/20-session maturity on the local NIFTY trading calendar. No nearest-expiry substitutions were made. Source expiry availability among forecast origin/maturity combinations:

| Forecast horizon | Distinct exact-maturity expiry files present | Missing required expiry files |
|---:|---:|---:|
| 1 | 78 | 310 |
| 5 | 27 | 51 |
| 10 | 13 | 26 |
| 20 | 6 | 13 |

The 78 distinct exact-maturity expiry files downloaded are listed below (filenames are expiry dates). They total approximately 278.4 MB. The data were downloaded from the dataset's `options/NIFTY/` directory into `data/raw/options/NIFTY/`.

`2024-11-28.parquet`, `2024-12-05.parquet`, `2024-12-12.parquet`, `2024-12-19.parquet`, `2024-12-26.parquet`, `2025-01-02.parquet`
`2025-01-09.parquet`, `2025-01-16.parquet`, `2025-01-23.parquet`, `2025-01-30.parquet`, `2025-02-06.parquet`, `2025-02-13.parquet`
`2025-02-20.parquet`, `2025-02-27.parquet`, `2025-03-06.parquet`, `2025-03-13.parquet`, `2025-03-20.parquet`, `2025-03-27.parquet`
`2025-04-03.parquet`, `2025-04-09.parquet`, `2025-04-17.parquet`, `2025-04-24.parquet`, `2025-04-30.parquet`, `2025-05-08.parquet`
`2025-05-15.parquet`, `2025-05-22.parquet`, `2025-05-29.parquet`, `2025-06-05.parquet`, `2025-06-12.parquet`, `2025-06-19.parquet`
`2025-06-26.parquet`, `2025-07-03.parquet`, `2025-07-10.parquet`, `2025-07-17.parquet`, `2025-07-24.parquet`, `2025-07-31.parquet`
`2025-08-07.parquet`, `2025-08-14.parquet`, `2025-08-21.parquet`, `2025-08-28.parquet`, `2025-09-02.parquet`, `2025-09-09.parquet`
`2025-09-16.parquet`, `2025-09-23.parquet`, `2025-09-30.parquet`, `2025-10-07.parquet`, `2025-10-14.parquet`, `2025-10-28.parquet`
`2025-11-04.parquet`, `2025-11-11.parquet`, `2025-11-18.parquet`, `2025-11-25.parquet`, `2025-12-02.parquet`, `2025-12-09.parquet`
`2025-12-16.parquet`, `2025-12-23.parquet`, `2025-12-30.parquet`, `2026-01-06.parquet`, `2026-01-13.parquet`, `2026-01-20.parquet`
`2026-01-27.parquet`, `2026-02-03.parquet`, `2026-02-10.parquet`, `2026-02-17.parquet`, `2026-02-24.parquet`, `2026-03-02.parquet`
`2026-03-10.parquet`, `2026-03-17.parquet`, `2026-03-24.parquet`, `2026-03-30.parquet`, `2026-04-07.parquet`, `2026-04-13.parquet`
`2026-04-21.parquet`, `2026-04-28.parquet`, `2026-05-05.parquet`, `2026-05-12.parquet`, `2026-05-19.parquet`, `2026-06-09.parquet`

Although source expiry files are listed into August 2026, matching intraday NIFTY spot data ends on 2026-07-02. Some forecast dates also lack a source expiry exactly at a 1/5/10/20-session maturity. Downloading later expiry files cannot create spot alignment or missing maturities.

## Rebuild results

- Historical IV: **140** valid legs, 70 paired ATM contracts.
- Exact date and maturity matched model/IV rows: **26** (13 unique snapshot/expiry/horizon contracts, each matched to GARCH and EGARCH when available).
- Matched forecast horizons: 1 session(s): 24 model rows, 5 session(s): 2 model rows.
- Signals at the existing ±2 volatility-point threshold: **IV_RICH=7, IV_CHEAP=12, NEUTRAL=7**.

Exact maturity matching keeps only 26 model rows, covering horizons 1 and 5; no valid 10- or 20-session ATM IV match survived quote and spot quality filters. The sparse pairs result from coverage/quality gaps, not synthetic data.

## Limitations

- The local intraday index file ends on 2026-07-02 although daily feature data extend further. Later options and model forecast dates cannot be matched to intraday spot.
- The source includes future expiry-named files and irregular gaps; filename bounds should not be read as continuous trading-date or executable-quote coverage.
- The source's one-minute closes are candle marks, not bid/ask quotes. The existing IV builder requires exact timestamp spot alignment, positive volume/open interest, paired same-strike calls and puts, near-ATM moneyness, and valid IV.
- Existing assumptions remain flat risk-free rate 5% and dividend yield 1%; no historical curves were added.
