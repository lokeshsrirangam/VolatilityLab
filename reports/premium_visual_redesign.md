# VolatilityLab Premium Visual Redesign

## Summary

The research dashboard now has a light-first visual system with an optional persistent dark theme, an editorial overview hero, locally stored financial artwork and an accessible five-slide research carousel. Existing research pages, API-backed values and calculations remain connected to their existing sources. Candle-close options values continue to be identified as indicative marks; the redesign does not create live quotes or executable performance.

## Brand and interface

- Brand: VolatilityLab — “Explore Markets. Model Volatility. Engineer Strategies.”
- The primary theme uses off-white surfaces, deep navy text, electric blue and violet for research, teal for analytics, and restrained gold/coral accents. The existing deep navy theme remains available and the selection is saved locally.
- Shared typography uses Manrope/Inter-first system font stacks with tabular numeric styling for financial values. No remote font dependency was introduced.
- The shared shell retains grouped navigation for all 12 existing pages, the current page title, forecast horizon control, verified provider status, theme selector, and a visible paper-only label. At narrow widths the existing responsive navigation and page breakpoints are retained and refined.
- The overview hero uses the requested tagline and description, original locally generated artwork, a gradient for text contrast, and working navigation actions. It contains no fabricated prices, performance figures or provider state.
- Plotly text, grid and research-series colors were adjusted for the light theme while remaining legible in dark mode. The analytics pages continue to use their existing API responses and chart inputs.

## Artwork and licensing

Six original generated images are stored locally in `frontend/public/images/` and delivered as WebP. No external image URL or stock photo was introduced.

| Asset | Dimensions | File size |
| --- | ---: | ---: |
| `volatility-hero.webp` | 1821 × 864 | 147,396 bytes |
| `gold-commodities.webp` | 1672 × 941 | 120,432 bytes |
| `digital-assets.webp` | 1672 × 941 | 145,216 bytes |
| `nifty-equities.webp` | 1672 × 941 | 191,164 bytes |
| `quantitative-research.webp` | 1672 × 941 | 210,634 bytes |
| `options-volatility.webp` | 1672 × 941 | 67,902 bytes |

These images are not native 4K assets; their source resolution is below 4K. They are locally generated artwork with no third-party stock license dependency. Higher-resolution source renders would be needed to meet the brief’s 4K requirement for large Retina displays.

## Carousel and motion

The overview carousel has five local image slides for commodities, digital assets, NIFTY derivatives, quantitative research and options volatility. It advances every 6.5 seconds, provides previous/next controls and indicators, supports left/right keys and touch swipes, pauses while hovered or focused, and offers a persistent user pause control. Autoplay and slide motion honor `prefers-reduced-motion`. Images below the hero are lazy-loaded.

## Page coverage and functionality

The shared shell and design tokens apply consistently across the existing 12 destinations: Dashboard, Market & Options, Volatility Models, Alpha Research, Historical Research, Strategy Backtesting, Strategy Robustness, Portfolio Optimisation, Paper Trading, Provider Health, Data Workspace and Data Quality. The Dashboard and Market & Options pages were opened in the browser during this pass; the shared navigation and data-driven page components remain in place for the other destinations. This pass refreshed shared presentation and added overview storytelling rather than replacing every research page with a bespoke new layout.

No backend, pricing formula, volatility model, strategy calculation, historical dataset or research output was changed. Provider status remains “Feed unavailable” when there is no verified snapshot. Existing options-chain text continues to explain that premiums are observed candle closes and are not executable prices.

## Validation

- Frontend: `cd frontend && npm test` — 5 tests passed across 2 files, including three carousel data/navigation tests.
- Frontend production bundle: `cd frontend && npm run build` — passed.
- Backend: `.venv/bin/python -m pytest -q` — 94 passed. Four existing NumPy timedelta deprecation warnings came from `src/models/ml/volatility_models.py`.
- Browser review: overview hero/theme and carousel interactions were reviewed earlier in the redesign pass; Market & Options was reopened and its real filters, observed-date range, chain, and indicative-mark labels were checked. A mobile-sized browser viewport and every page’s individual interactions were not exhaustively exercised in this pass.

## Remaining limitations

- The generated image set is high-resolution WebP but not 4K. A native 4K asset pass is needed for the brief’s strict resolution target.
- Plotly’s production chunk remains about 4.84 MB uncompressed (about 1.46 MB gzip); Vite reports its existing large-chunk advisory. Plotly is already dynamically imported, but further chart splitting or a lighter renderer would be needed to reduce that warning.
- Browser checks covered the overview and market analytics page, not all 12 pages at desktop and mobile sizes. Existing components and shared shell styles were preserved, but a full page-by-page interaction and responsive audit remains.
- The application still depends on its existing backend/API being available for data pages. No market-data provider was connected as part of this visual redesign.

## Reproduction

```bash
cd frontend
npm test
npm run build
```

```bash
cd /Users/lokeshsrirangam/Desktop/VolatilityLab
.venv/bin/python -m pytest -q
```
