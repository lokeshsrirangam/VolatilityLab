import { describe, expect, it } from 'vitest';
import { researchDestination } from './dashboardRouting';

describe('researchDestination', () => {
  it.each([
    ['alpha', 'alpha'],
    ['strategies', 'backtest'],
    ['portfolio_risk', 'portfolio'],
    ['allocation', 'optimization'],
    ['volatility_forecast', 'volatility'],
    ['ml_forecast', 'volatility'],
    ['regimes', 'volatility'],
  ])('routes %s to its research page', (component, page) => {
    expect(researchDestination(component)).toBe(page);
  });
});
