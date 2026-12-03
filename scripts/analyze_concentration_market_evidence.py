"""保存済み条件の下落負担・利益差を追加解析する。売買試算はしない。"""
from pathlib import Path
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.evaluate_whole_share_conditions import checked,curve_metrics
from scripts.review_whole_share_comparison import read_table
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest

SOURCE=REPO/'artifacts/concentration-market-risk-20261120-01'
OUTPUT=REPO/'artifacts/concentration-market-evidence-20261120-01'
NAME_SOURCE=REPO/'artifacts/trade-improvement-diagnosis-20261117-01/all_stock_contributions.csv'
SELECTED=['baseline','cap_0_ma_20','cap_20_ma_0']


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def risk_metrics(nav):
    dd=nav/nav.cummax()-1
    episodes=drawdown_periods(nav)
    risk=curve_metrics(nav,1_000_000)
    months=nav.resample('ME').last().pct_change()
    months.iloc[0]=nav.resample('ME').last().iloc[0]/1_000_000-1
    years=nav.resample('YE').last().pct_change()
    years.iloc[0]=nav.resample('YE').last().iloc[0]/1_000_000-1
    if len(episodes):
        worst=episodes.loc[episodes.max_drawdown.idxmin()]
        longest=episodes.loc[episodes.trading_sessions.idxmax()]
        recovered=episodes[episodes.recovered]
        max_recovered=int(recovered.trading_sessions.max()) if len(recovered) else 0
    else:
        worst=longest=None; max_recovered=0
    result=dict(cagr=risk['cagr'],max_drawdown=risk['max_drawdown'],calmar=risk['score'],
        average_drawdown=float(dd.mean()),ulcer_index=float(np.sqrt(np.mean(dd.to_numpy()**2))),
        underwater_days=int(dd.lt(-1e-12).sum()),underwater_fraction=float(dd.lt(-1e-12).mean()),
        days_below_5=int(dd.le(-.05).sum()),days_below_10=int(dd.le(-.1).sum()),
        episodes=len(episodes),episodes_below_5=int(episodes.max_drawdown.le(-.05).sum()),
        longest_duration=int(longest.trading_sessions) if longest is not None else 0,
        longest_peak=longest.peak_date if longest is not None else pd.NaT,
        longest_end=longest.end_date if longest is not None else pd.NaT,
        longest_recovered=bool(longest.recovered) if longest is not None else True,
        longest_recovered_duration=max_recovered,
        max_dd_duration=int(worst.trading_sessions) if worst is not None else 0,
        max_dd_peak=worst.peak_date if worst is not None else pd.NaT,
        max_dd_trough=worst.trough_date if worst is not None else pd.NaT,
        max_dd_recovery=worst.recovery_date if worst is not None else pd.NaT,
        worst_month=months.idxmin(),worst_month_return=float(months.min()),
        worst_year=years.idxmin(),worst_year_return=float(years.min()),
        losing_months=int(months.lt(0).sum()),losing_years=int(years.lt(0).sum()))
    return result,episodes,dd


def rolling_windows(nav,horizon):
    ends=nav.resample('ME').last()
    dates=pd.Series(nav.index,index=nav.index).resample('ME').last()
    result=[]
    for i in range(horizon,len(ends)):
        start,end=dates.iloc[i-horizon],dates.iloc[i]
        window=nav.loc[start:end]
        result.append(dict(horizon_months=horizon,start=start,end=end,
            total_return=ends.iloc[i]/ends.iloc[i-horizon]-1,
            window_drawdown=float((window/window.cummax()-1).min())))
    return pd.DataFrame(result)


def trade_details(result):
    e=result['events']
    trades=e[e.kind.eq('buy')][['trade_id','ticker','date','signal_date','quantity','amount']].copy()
    trades=trades.rename(columns={'date':'entry_date','quantity':'entry_quantity','amount':'entry_cash'})
    flows=e[e.kind.isin(['buy','sell','partial_sell','fraction_cash','dividend'])].groupby('trade_id').amount.sum()
    end=result['positions'].set_index('trade_id').market_value if len(result['positions']) else pd.Series(dtype=float)
    trades['economic_pnl']=trades.trade_id.map(flows.add(end,fill_value=0))
    trades['terminal_market_value']=trades.trade_id.map(end).fillna(0.)
    trades['economic_return']=trades.economic_pnl/(-trades.entry_cash)
    trades['entry_year']=pd.to_datetime(trades.entry_date).dt.year
    curve=result['curve']
    actual_tax=float(result['tax_events'].tax_change.sum())
    final=curve.nav.iloc[-1]
    checked(1_000_000+trades.economic_pnl.sum()-actual_tax-curve.sell_cost.iloc[-1]-curve.hypothetical_incremental_tax.iloc[-1],final)
    return trades


def paired_economics(base,new,base_result,new_result,gate,names):
    merged=base.merge(new,on='trade_id',how='outer',suffixes=('_base','_new'),validate='one_to_one')
    merged['group']=np.where(merged.economic_pnl_base.isna(),'new_purchase',
                            np.where(merged.economic_pnl_new.isna(),'omitted_purchase','common_purchase'))
    for key in ['ticker','entry_date','signal_date','entry_year']:
        merged[key]=merged[key+'_base'].combine_first(merged[key+'_new'])
    merged['name']=merged.ticker.map(names)
    merged['difference']=merged.economic_pnl_new.fillna(0)-merged.economic_pnl_base.fillna(0)
    merged['market_allowed']=pd.to_datetime(merged.signal_date).map(gate.allowed)
    merged['market_gap']=pd.to_datetime(merged.signal_date).map(gate.close/gate.average-1)
    merged['average_slope_20']=pd.to_datetime(merged.signal_date).map(gate.average/gate.average.shift(20)-1)
    merged['entry_phase']=np.where(merged.market_allowed,'20日線以上','20日線未満')
    merged['entry_phase']+='・'+np.where(merged.average_slope_20.ge(0),'平均線上向き','平均線下向き／準備不足')
    tax_diff=-(new_result['tax_events'].tax_change.sum()-base_result['tax_events'].tax_change.sum())
    extra=-(new_result['curve'].hypothetical_incremental_tax.iloc[-1]-base_result['curve'].hypothetical_incremental_tax.iloc[-1])
    cost=-(new_result['curve'].sell_cost.iloc[-1]-base_result['curve'].sell_cost.iloc[-1])
    bridge=[dict(component=k,change=float(g.difference.sum()),trades=len(g)) for k,g in merged.groupby('group')]
    bridge.extend([dict(component='実現譲渡税差',change=float(tax_diff),trades=0),
                   dict(component='期末仮清算追加税差',change=float(extra),trades=0),
                   dict(component='期末清算費用差',change=float(cost),trades=0)])
    checked(sum(r['change'] for r in bridge),new_result['curve'].nav.iloc[-1]-base_result['curve'].nav.iloc[-1])
    return merged,pd.DataFrame(bridge)


def initialize():
    proof=json.loads((SOURCE/'completion.json').read_text(encoding='utf-8'))
    if proof['status']!='completed_and_reviewed': raise ValueError('参照結果は未照合')
    verify_files(SOURCE,proof['hashes'])
    parent=json.loads((SOURCE/'run.json').read_text(encoding='utf-8'))
    verify_files(REPO,parent['identity']['inputs'])
    inputs=parent['identity']['inputs']|{str((SOURCE/name).relative_to(REPO)):h for name,h in proof['hashes'].items()}
    inputs[str((SOURCE/'completion.json').relative_to(REPO))]=digest(SOURCE/'completion.json')
    inputs[str(NAME_SOURCE.relative_to(REPO))]=digest(NAME_SOURCE)
    code=[Path(__file__),REPO/'scripts/review_concentration_market_evidence.py',
          REPO/'tests/test_concentration_market_evidence.py',REPO/'docs/specs/concentration-market-evidence-v1.md',
          REPO/'stock_screener/finite_capital.py',REPO/'scripts/evaluate_whole_share_conditions.py',
          REPO/'scripts/run_exit_ef_comparison.py',REPO/'scripts/review_whole_share_comparison.py']
    identity=dict(inputs=inputs,code={str(p.relative_to(REPO)):digest(p) for p in code})
    if OUTPUT.exists(): raise ValueError('保存先が存在するため上書きしません')
    OUTPUT.mkdir(parents=True)
    state=dict(status='running',identity=identity,approval='call_aa88f8f9c2a841f39ad98842237050a5',
               new_backtests=0,new_downloads=0)
    write_json(OUTPUT/'run.json',state)
    for name in identity['code']:
        target=OUTPUT/'code'/name; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(REPO/name,target)
    return state


def run():
    started=time.perf_counter(); state=initialize()
    source=pd.read_csv(SOURCE/'all_conditions.csv',float_precision='round_trip')
    source=source[source.setting_id.isin(SELECTED)]
    names=pd.read_csv(NAME_SOURCE).drop_duplicates('ticker').set_index('ticker').name.to_dict()
    gate=read_table(SOURCE/'market_gate_20.csv',index=True)
    risk_rows=[]; episodes=[]; underwater=[]; rolling=[]; all_details=[]; bridges=[]; stocks=[]; years=[]; phases=[]; summaries=[]; exposure=[]
    for period in source.period.drop_duplicates():
        loaded={}; economic={}
        for row in source[source.period.eq(period)].itertuples():
            result=load_case(REPO/row.source)
            result['curve']=read_table(SOURCE/'daily_liquidation'/f'{row.case_id}.csv',index=True)
            metrics,ddperiods,dd=risk_metrics(result['curve'].nav)
            checked([metrics['cagr'],metrics['max_drawdown']],[row.liquidation_cagr,row.liquidation_max_drawdown])
            risk_rows.append(dict(period=period,setting_id=row.setting_id,name=row.name,**metrics))
            ddperiods.insert(0,'case_id',row.case_id); episodes.append(ddperiods)
            underwater.extend(dict(period=period,setting_id=row.setting_id,date=d,drawdown=float(v)) for d,v in dd.items())
            economic[row.setting_id]=trade_details(result)
            loaded[row.setting_id]=result
            if period=='2019_2025':
                for h in [12,24]:
                    windows=rolling_windows(result['curve'].nav,h)
                    windows.insert(0,'setting_id',row.setting_id); rolling.append(windows)
            daily=result['daily']
            exposure.append(dict(period=period,setting_id=row.setting_id,
                invested_ratio=float((daily.market_value/daily.nav).mean()),
                cash_ratio=float((daily.cash/daily.nav).mean()),
                refund_ratio=float((daily.receivables/daily.nav).mean()),
                daily_return_volatility=float(result['curve'].nav.pct_change().dropna().std(ddof=1)*np.sqrt(245)),
                total_slippage=float(daily.costs.iloc[-1]),
                dividend_net=float(result['dividends'].net.sum()) if len(result['dividends']) else 0,
                realized_capital_tax=float(result['tax_events'].tax_change.sum())))
        for sid in ['cap_0_ma_20','cap_20_ma_0']:
            detail,bridge=paired_economics(economic['baseline'],economic[sid],loaded['baseline'],loaded[sid],gate,names)
            detail.insert(0,'setting_id',sid); detail.insert(0,'period',period)
            bridge.insert(0,'setting_id',sid); bridge.insert(0,'period',period)
            all_details.append(detail); bridges.append(bridge)
            for column,output in [('ticker',stocks),('entry_year',years),('entry_phase',phases)]:
                g=detail.groupby(column,dropna=False).agg(
                    baseline_pnl=('economic_pnl_base','sum'),new_pnl=('economic_pnl_new','sum'),difference=('difference','sum'),
                    omitted_purchases=('group',lambda x:int(x.eq('omitted_purchase').sum())),
                    new_purchases=('group',lambda x:int(x.eq('new_purchase').sum())))
                g=g.reset_index(); g.insert(0,'setting_id',sid); g.insert(0,'period',period)
                if column=='ticker': g['name']=g.ticker.map(names)
                checked(g.difference.sum(),detail.difference.sum()); output.append(g)
            for cohort,series in [('baseline',economic['baseline'].economic_pnl),(sid,economic[sid].economic_pnl)]:
                positive=series.clip(lower=0).sort_values(ascending=False)
                summaries.append(dict(period=period,comparison=sid,cohort=cohort,
                    trades=len(series),positive_total=positive.sum(),
                    top1_profit_share=positive.head(1).sum()/positive.sum(),
                    top5_profit_share=positive.head(5).sum()/positive.sum(),
                    top10_profit_share=positive.head(10).sum()/positive.sum()))
            (OUTPUT/'trade_economics').mkdir(exist_ok=True)
            economic[sid].to_csv(OUTPUT/'trade_economics'/f'{period}--{sid}.csv',index=False,float_format='%.17g')
        economic['baseline'].to_csv(OUTPUT/'trade_economics'/f'{period}--baseline.csv',index=False,float_format='%.17g')
        # 同額オルカンの日次は既存保存結果をそのまま参照。
        fund=read_table(SOURCE/'benchmarks'/f'{period}.csv',index=True).nav
        metrics,fund_episodes,_=risk_metrics(fund)
        risk_rows.append(dict(period=period,setting_id='all_country',name='オルカン非課税相当',**metrics))
        fund_episodes.insert(0,'case_id',period+'--all_country'); episodes.append(fund_episodes)
    risks=pd.DataFrame(risk_rows); windows=pd.concat(rolling,ignore_index=True)
    base=windows[windows.setting_id.eq('baseline')].drop(columns='setting_id')
    rolling_pairs=[]
    for sid in ['cap_0_ma_20','cap_20_ma_0']:
        paired=windows[windows.setting_id.eq(sid)].merge(base,on=['horizon_months','start','end'],suffixes=('_new','_base'),validate='one_to_one')
        paired['return_difference']=paired.total_return_new-paired.total_return_base
        paired['drawdown_difference']=paired.window_drawdown_new-paired.window_drawdown_base
        paired['return_improved']=paired.return_difference.gt(1e-10)
        paired['drawdown_improved']=paired.drawdown_difference.gt(1e-10)
        paired['both_improved']=paired.return_improved&paired.drawdown_improved
        rolling_pairs.append(paired)
    rp=pd.concat(rolling_pairs,ignore_index=True)
    rolling_summary=rp.groupby(['setting_id','horizon_months']).agg(windows=('start','size'),
        return_improved=('return_improved','sum'),drawdown_improved=('drawdown_improved','sum'),
        both_improved=('both_improved','sum'),median_return_difference=('return_difference','median'),
        worst_return_difference=('return_difference','min')).reset_index()
    for name,table in [('risk_metrics',risks),('drawdown_periods',pd.concat(episodes,ignore_index=True)),
        ('daily_drawdown',pd.DataFrame(underwater)),('rolling_windows',windows),('rolling_pairs',rp),
        ('rolling_summary',rolling_summary),('trade_differences',pd.concat(all_details,ignore_index=True)),
        ('wealth_difference_bridge',pd.concat(bridges,ignore_index=True)),('stock_differences',pd.concat(stocks,ignore_index=True)),
        ('entry_year_differences',pd.concat(years,ignore_index=True)),('entry_phase_differences',pd.concat(phases,ignore_index=True)),
        ('profit_concentration',pd.DataFrame(summaries)),('exposure_costs_tax',pd.DataFrame(exposure))]:
        table.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    state.update(status='calculated',seconds=time.perf_counter()-started)
    write_json(OUTPUT/'run.json',state)
    print(risks[risks.period.eq('2019_2025')].to_string(index=False))
    print(rolling_summary.to_string(index=False))


if __name__=='__main__': run()
