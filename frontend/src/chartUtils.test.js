import { describe, expect, it } from 'vitest';
import { forecastTraces, smileTraces } from './chartUtils';

describe('dashboard chart adapters',()=>{
  it('groups only dated non-null saved forecasts by model',()=>{
    const traces=forecastTraces([{model:'GARCH',forecast_date:'2025-01-01',forecast_volatility:15},
      {model:'GARCH',forecast_date:'2025-01-02',forecast_volatility:null},
      {model:'XGBoost',forecast_date:'2025-01-01',forecast_volatility:12}]);
    expect(traces).toHaveLength(2);
    expect(traces.find(x=>x.name==='GARCH').y).toEqual([15]);
  });
  it('keeps call and put IV traces separate',()=>{
    const traces=smileTraces([{option_type:'CALL',strike:100,iv_pct:20},
      {option_type:'PUT',strike:100,iv_pct:24},{option_type:'PUT',strike:105,iv_pct:null}]);
    expect(traces[0].y).toEqual([20]);
    expect(traces[1].y).toEqual([24]);
  });
});
