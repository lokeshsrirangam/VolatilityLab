# Historical IV Alignment and VRP Report

## Coverage

- Valid ATM call/put IV observations: **140 legs** across 54 dates.
- Complete ATM call/put pairs: **70**; option maturities by model horizon: 1 session: 14 pairs, 2 sessions: 12 pairs, 3 sessions: 9 pairs, 4 sessions: 8 pairs, 5 sessions: 11 pairs, 6 sessions: 6 pairs, 7 sessions: 5 pairs, 8 sessions: 3 pairs, 10 sessions: 1 pairs, 11 sessions: 1 pairs.
- Historical IV date range: **2021-05-24 to 2026-04-27**.
- Raw options span **2021-05-07 to 2026-06-03**; raw options and spot share **425 trading dates** (2021-05-24 to 2026-06-03). The project holds 83 expiry files (filename range 2021-05-27 to 2026-06-09).
- Existing GARCH/EGARCH evaluation forecast-origin range: **2024-11-26 to 2026-11-23**.
- Raw options and forecast origins overlap on **363 dates** (2024-11-26 to 2026-06-03).
- Exact valid IV snapshot/forecast-origin dates: **39**.
- Same-date, exact-maturity model/IV matches: **26**.
- Signals: **26** total; IV_RICH=7, IV_CHEAP=12, NEUTRAL=7.

## Method

Historical options are sampled at the close timestamp only when the option bar and underlying spot bar share that exact timestamp. Option and spot marks are matched backward in time with zero staleness allowance. Only positive-volume, positive-open-interest contracts are considered. Calls and puts are paired at the same strike; the closest common strike within 1.0% of spot is retained for each date and expiry. Expiry is timestamped at 15:30 Asia/Kolkata, and IV uses actual quote-to-expiry seconds divided by 365 days per year.

The existing Black–Scholes IV implementation is reused. Flat risk-free rate=5.00% and dividend yield=1.00% are inherited from existing project feature builders because no dated curves are present. Prices are one-minute candle closes and are indicative marks, not executable quotes. IV is restricted to (0, 200%].

The forecast origin is the same close timestamp as the option/spot mark. Model maturity must exactly equal the number of NIFTY trading sessions from the forecast origin through expiry, and model forecast dates must match exactly. No nearest-horizon interpolation is performed. Model daily variance forecasts (percentage-point squared) are summed across the matched horizon and annualized over the exact calendar time-to-expiry. This puts forecast variance on the same 365-day annual basis as Black–Scholes IV. VRP is `annualized IV variance − annualized forecast variance`; total variance over the option life is also retained. The volatility difference is retained in percentage points. The configurable signal threshold is ±2.00 volatility percentage points.

## VRP

count    26.000000
mean      0.004154
std       0.022422
min      -0.016652
25%      -0.009471
50%      -0.004404
75%       0.005504
max       0.077640

The public source contains NIFTY expiry files dated through 2026-08-04, but the project spot series ends on 2026-07-02 and the downloaded files have sparse usable close-time ATM pairs. Only exact-date, exact-trading-session-maturity pairs enter VRP. Empty dates are omitted; missing data are never labeled NEUTRAL.

## Data limitations and interpretation

- The source's expiry filenames do not imply that every forecast date or maturity has usable paired options. The project downloaded only files needed for exact forecast maturities in the spot overlap; see `reports/options_data_coverage.md` for source coverage, downloaded expiries, and limitations.
- The public dataset is licensed **CC-BY-NC-4.0**. Attribute the data to `bsakash137/india-index-options-1m` (a fork of `thetrademarkk/india-index-options-1m`) and retain the non-commercial license terms.
- `nifty_options_iv.csv` has a narrower prebuilt span and uses provisional assumptions; this engine rebuilds historical ATM IV from raw option and spot bars without overwriting that file.
- Candle closes are not bid/ask quotes and do not establish executable prices.
- The flat rate and dividend assumptions can materially affect IV; no historical rates/dividend curve is included.
- VRP is a model-based variance spread proxy, not expected or guaranteed trading profit.
