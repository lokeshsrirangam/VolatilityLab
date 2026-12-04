---
license: cc-by-nc-4.0
language:
- en
task_categories:
- time-series-forecasting
pretty_name: VolatilityLab NIFTY Options Research Data
size_categories:
- 10M<n<100M
---

# VolatilityLab NIFTY Options Research Data

This repository contains cleaned, NIFTY-only historical options and spot data plus saved, project-generated research features used by the VolatilityLab research dashboard. Options observations are one-minute OHLCV and open-interest bars grouped by expiry. The option `close` values are indicative candle marks; the data does not contain historical bid/ask prices or displayed quote sizes.

## Attribution and license

The options/spot source is [India Index Options - 1 minute](https://huggingface.co/datasets/bsakash137/india-index-options-1m), published by bsakash137 under the **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** license. This archive is a cleaned NIFTY subset and contains derived research features. Attribution is retained here; review the source dataset card and the license before reuse. **Commercial use is not permitted by this license.** No warranty is provided.

## Contents

- `data/processed/options_clean/expiry=YYYY-MM-DD/part-0.parquet`: cleaned option observations partitioned by expiry, retaining source and normalized fields.
- `data/processed/options_clean/manifest.json`: schema, row counts, timestamps and object sizes for selective partition reads.
- `data/raw/index/NIFTY.parquet`: synchronized NIFTY intraday spot source.
- `data/raw/spot/nifty_50_daily.csv`: daily NIFTY history for past-only paper signal context.
- `data/features/`: saved IV, volatility, regime, alpha, strategy and portfolio research outputs used by the dashboard.
- `reports/options_strategy_robustness.md`: saved strategy robustness report.

## Data quality and limitations

This dataset preserves the project’s quality filters and backward-only spot synchronization. Missing option prices are not interpolated. A zero open-interest value is retained and should not by itself be treated as evidence of an invalid price. Feature outputs may have limited date overlap or small sample sizes; consult the methodology in the VolatilityLab reports. None of the OHLC-derived strategy results represent executable fills. Real historical bid/ask quotes are unavailable.
