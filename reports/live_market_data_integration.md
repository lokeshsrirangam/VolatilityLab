# Phase 21 — Live Market Data Integration

## Status

The paper engine now has an optional TrueData NSE/NFO Level 1 adapter. It is **disconnected by default**. No provider account, credentials, quote, or paid feed was available during implementation, so this report contains no live market observations and makes no claim that a provider connection has succeeded. The Phase 20 engine remains virtual-only and exposes no real order endpoint.

At inspection, `nifty_features.csv` ended on **2026-11-25**. On 2026-11-27 the model-context freshness guard therefore rejects a current-session forecast because the immediately prior weekday's close is absent. Refresh the existing NIFTY feature source through the prior market session before expecting current signals; the adapter does not infer the missing return.

## Provider fit and requirements

TrueData's published API material describes NSE indices and NSE Futures & Options, NIFTY option chains, Level 1 best bid/ask with displayed sizes, timestamps, and a Python streaming library. The documented option-chain fields include symbol, strike, CE/PE, LTP, last-traded time, volume, OI, bid/ask and bid/ask quantities. Its SDK is supplied through provider documentation/account onboarding; the regular project dependencies do not install it. This adapter implements only the documented live WebSocket interface. TrueData also advertises delayed and historical products, but those require separate, verified vendor interfaces and are not enabled by this adapter.

Before connecting, obtain a TrueData API account and the relevant NIFTY index and NFO option-chain entitlements. Confirm feed mode, display/use rights, redistribution and commercial-use restrictions with TrueData. The vendor describes registration and trial credentials as onboarding steps; a trial or paid entitlement is not assumed here. The current TrueData PyPI SDK declares GPLv3; that software license is separate from the market-data agreement, so review both before installing or distributing a combined application. NSE's own data policy likewise requires a subscription and agreement for access and governs intended use and handling.

The adapter requires the expiry date and applicable lot size explicitly. It will not infer lot size from quotes or hard-code one, since contract specifications change. The expiry timestamp is represented as 15:30 India time for the configured expiry day; confirm any contract-specific settlement changes against the provider's contract master.

## Runtime configuration

Copy `.env.example` to `.env`, fill the credentials, set `VOLATILITYLAB_MARKET_PROVIDER=truedata`, keep `TRUEDATA_SOURCE_KIND=LIVE`, and enter a currently listed NIFTY expiry and its applicable lot size. The optional SDK dependency declaration is in `requirements-market-data.txt`; install it only following the licensed account documentation. Restart the backend. The dashboard reports provider connection, quote age, oldest quote age, fetch duration, model status, and model timestamp. A missing SDK, credential, expiry, lot size, invalid chain, stale quote or failed connection leaves the account stopped and blocks signals/orders.

The provider adapter only supplies data. Paper fills continue to use the observed ask for buys and bid for sells, bounded by displayed size, plus the configured simulated charges and slippage. This remains a virtual simulation, not an exchange execution guarantee.

## Fresh model context

On the first accepted snapshot per market session, the engine fits the existing GARCH(1,1) and EGARCH(1,1) implementations on NIFTY returns strictly before the current India market date. It updates their one-session forecasts using the current spot's partial-session return. The existing XGBoost estimator is refit once per session using only feature rows before that date whose one-session realized-volatility target has fully matured; it then scores a current feature row. The current return and rolling volatility use the observed spot and prior NIFTY closes. Volume and intraday range are the most recent completed historical observations because this snapshot interface does not provide NIFTY index volume/range. Forecasts are one-session estimates, not multi-day forecasts. Regime thresholds are the past 252 available completed daily volatility values' 25th, 50th and 90th percentiles. The engine refuses model forecasts if existing NIFTY features do not include the immediately prior weekday session; this conservative freshness check does not know Indian exchange holidays, so a long holiday gap may also require refreshing the feature file first.

All seven Phase 20 strategies receive fresh watch signals from the existing signal rules. The paper order still needs a full valid strategy chain, displayed size, IV, account controls and risk checks. The direction feature is a simple standardized five-session return; it is a research signal, not a calibrated directional model.

## Provider/source notes

- TrueData states its API supports NSE indices and NSE F&O, with real-time, delayed and historical products; its support material documents Level 1 bid/ask and historical bid/ask availability. Product access, quote delay, API field details and permitted uses must be verified for the specific subscription.
- NSE Data & Analytics describes real-time Level 1 best bid/ask and other feed products, but distribution is under subscription/agreement and feed formats may require a separate integration.
- No historical quote files were downloaded or altered. No synthetic values are used outside tests.
- No brokerage connectivity or live order placement was added.

## Validation scope and limits

Tests use injected synthetic provider fixtures only to validate schema mapping and failure behavior; they do not test a paid connection. Without credentials and entitlements, connectivity, actual timestamp conventions, current lot-size source, vendor service health, and licensing permissions remain unverified. Model fits can take time on first refresh of each session; the provider fetch path fails closed and does not reuse stale quotes. XGBoost is an existing model trained for one session; other strategy horizons are not produced by this integration.
