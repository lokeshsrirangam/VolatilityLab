export function researchDestination(component) {
  switch (component) {
    case 'alpha': return 'alpha';
    case 'strategies': return 'backtest';
    case 'portfolio_risk': return 'portfolio';
    case 'allocation': return 'optimization';
    default: return 'volatility';
  }
}
