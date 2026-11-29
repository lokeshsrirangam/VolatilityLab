export function forecastTraces(rows=[]) {
  const grouped=new Map();
  for(const row of rows){
    if(row.forecast_date==null||row.forecast_volatility==null)continue;
    if(!grouped.has(row.model))grouped.set(row.model,[]);
    grouped.get(row.model).push(row);
  }
  return [...grouped.entries()].map(([model,items])=>({
    x:items.map(r=>r.forecast_date),y:items.map(r=>r.forecast_volatility),
    mode:'lines',name:model,line:{width:model==='XGBoost'?2:1},
  }));
}

export function smileTraces(rows=[]) {
  return ['CALL','PUT'].map(side=>{
    const points=rows.filter(r=>String(r.option_type).toUpperCase()===side&&r.strike!=null&&r.iv_pct!=null);
    return {x:points.map(r=>r.strike),y:points.map(r=>r.iv_pct),mode:'markers+lines',
      name:side==='CALL'?'Call IV':'Put IV',marker:{color:side==='CALL'?'#4263eb':'#b77810',size:5},line:{width:1}};
  });
}
