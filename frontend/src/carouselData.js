export const HERO_SLIDES = [
  { title: 'Gold & commodities', topic: '01 / MARKETS', description: 'Explore commodity markets through a research-first lens.', image: '/images/gold-commodities.webp', tone: 'gold', page: 'markets', action: 'View market research' },
  { title: 'Digital assets', topic: '02 / DIGITAL ASSETS', description: 'A visual introduction to digital-asset market structure.', image: '/images/digital-assets.webp', tone: 'violet', page: 'markets', action: 'Explore market data' },
  { title: 'NIFTY & equity derivatives', topic: '03 / INDIA', description: 'Study NIFTY options, implied volatility and contract coverage.', image: '/images/nifty-equities.webp', tone: 'blue', page: 'markets', action: 'Open NIFTY analytics' },
  { title: 'Quantitative research', topic: '04 / METHODS', description: 'Compare models, evaluate signals and inspect regime behaviour.', image: '/images/quantitative-research.webp', tone: 'teal', page: 'volatility', action: 'Explore research' },
  { title: 'Options & volatility', topic: '05 / OPTIONS', description: 'Inspect volatility surfaces and hypothetical strategy payoffs.', image: '/images/options-volatility.webp', tone: 'violet', page: 'markets', action: 'Explore options analytics' },
];

export function wrapCarouselIndex(index, direction, length = HERO_SLIDES.length) {
  if (!Number.isInteger(length) || length <= 0) return 0;
  return ((index + direction) % length + length) % length;
}
