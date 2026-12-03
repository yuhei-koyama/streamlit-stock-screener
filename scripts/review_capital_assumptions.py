"""48ケースを初期資産に依存しない会計式で再生し全注文・率・集中を照合。"""
from pathlib import Path
from dataclasses import asdict
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_capital_assumptions import OUTPUT,BASELINE,CACHE,PERIODS,ANTI_310,write_json
from stock_screener.capital_assumptions import CAPITALS,methods,configuration
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.review_cash_allocation import replay,checked
from scripts.run_cash_allocation_search import audit_exits
from scripts.finalize_cash_allocation_search import admission_audit
from scripts.review_all_country_downturn import vector_drawdowns
from stock_screener.whole_share_backtest import compile_context
from stock_screener.and_swing import slice_actions
from stock_screener.exploratory_data import digest


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_review_pending':raise ValueError('計算保存待ち')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    paths=[Path(__file__),*[ROOT/'scripts'/n for n in ('review_cash_allocation.py','run_cash_allocation_search.py','finalize_cash_allocation_search.py','review_all_country_downturn.py','review_and_swing_capital.py','review_whole_share_comparison.py')]]
    snapshot={str(p.relative_to(ROOT)):digest(p) for p in paths}
    for n in snapshot:
        target=OUTPUT/'review-code'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target)
    market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle');flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    summary=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip');monthly=pd.read_csv(OUTPUT/'monthly_returns.csv',parse_dates=['month'],float_precision='round_trip')
    downs=pd.read_csv(OUTPUT/'drawdown_periods.csv',float_precision='round_trip');checks=[];recoveries=[];allocation=[];compiled={}
    for folder in ('admission_checks','purchase_audits'):(OUTPUT/folder).mkdir(exist_ok=True)
    if len(summary)!=48 or sum(summary.reused)!=12 or len(ranking)!=64:raise ArithmeticError('比較数不一致')
    methodmap={m['method']:m for m in methods()}
    for period,(lo,hi) in PERIODS.items():
        local=days[(days>=lo)&(days<=hi)];ctx=compile_context(market,flags,slice_actions(actions,days,local),local,ANTI_310)
        for cash in CAPITALS:
            fund=nav.reindex(local).to_numpy()/float(nav.loc[local[0]])*cash
            savedfund=pd.read_csv(OUTPUT/'benchmarks'/f'{period}--{cash}.csv',index_col=0,parse_dates=True,float_precision='round_trip').nav
            if not savedfund.index.equals(local):raise ArithmeticError('オルカン営業日不一致')
            checked(savedfund,fund);frow=ranking[(ranking.period==period)&(ranking.initial_cash==cash)&(ranking.method=='all_country')].iloc[0]
            years=(local[-1]-local[0]).days/365.2425
            checked([frow.liquidation_nav,frow.liquidation_gain,frow.liquidation_return,frow.liquidation_cagr,frow.liquidation_max_drawdown],
                    [fund[-1],fund[-1]-cash,fund[-1]/cash-1,(fund[-1]/cash)**(1/years)-1,np.min(fund/np.maximum.accumulate(fund)-1)])
            for frequency,data,col in [('YE',annual,'annual_return'),('ME',monthly,'monthly_return')]:
                g=data[(data.period==period)&(data.initial_cash==cash)&(data.method=='all_country')];end=savedfund.resample(frequency).last().to_numpy()
                checked(g[col],end/np.r_[cash,end[:-1]]-1);checked(g.liquidation_nav if frequency=='YE' else g.nav,end)
            for method,m in methodmap.items():
                row=summary[(summary.period==period)&(summary.initial_cash==cash)&(summary.method==method)].iloc[0];result=load_case(ROOT/row.source)
                cfg=asdict(configuration(local,cash))
                for key in ('start','end','initial_cash','purchase_budget','commission','slippage','initial_stop','tax_rate'):
                    if result['config'][key]!=cfg[key]:raise ArithmeticError('設定不一致 '+key)
                if result['config']['strategy']!=ANTI_310 or result['config']['exit_policy']!='B':raise ArithmeticError('売買ロジック不一致')
                if result['config'].get('allocation_plan')!=(asdict(m['plan']) if m['plan'] else None):raise ArithmeticError('購入方式不一致')
                curve,held,buys,audit=replay(result,ctx);audit.update(audit_exits(result,ctx,market,actions,days,flags))
                saved=pd.read_csv(OUTPUT/'daily_liquidation'/f'{row.case_id}.csv',index_col=0,parse_dates=True,float_precision='round_trip');checked(curve.nav,saved.nav)
                held_bydate={d:set(g.ticker) for d,g in held.groupby('date')} if len(held) else {}
                planned={local[k+1]:[dict(signal_date=local[k],effective_from=local[k+1],ticker=t) for t in v if t not in held_bydate.get(local[k],set())] for k,v in ctx.candidates.items() if k+1<len(local)}
                admissions=admission_audit(result,planned,market,actions,days,compiled)
                admissions.to_csv(OUTPUT/'admission_checks'/f'{row.case_id}.csv.gz',index=False,float_format='%.17g');buys.to_csv(OUTPUT/'purchase_audits'/f'{row.case_id}.csv',index=False,float_format='%.17g')
                d=result['daily'];events=result['events'];entries=events[events.kind.eq('buy')]
                checked([row.liquidation_nav,row.liquidation_gain,row.liquidation_return,row.liquidation_cagr,row.liquidation_max_drawdown,row.average_invested_ratio,row.average_receivables_ratio,row.purchases,row.excess_yen,row.excess_return],
                    [curve.nav.iloc[-1],curve.nav.iloc[-1]-cash,curve.nav.iloc[-1]/cash-1,(curve.nav.iloc[-1]/cash)**(1/years)-1,(curve.nav/curve.nav.cummax()-1).min(),(d.market_value/d.nav).mean(),(d.receivables/d.nav).mean(),len(buys),curve.nav.iloc[-1]-fund[-1],(curve.nav.iloc[-1]-fund[-1])/cash])
                checked([row.initial_s_purchase_ratio,row.average_entry_amount,row.insufficient_cash],
                        [entries.quantity.mod(100).ne(0).mean(),-entries.amount.mean(),int(admissions.result.eq('insufficient_cash').sum())])
                for frequency,data,col in [('YE',annual,'annual_return'),('ME',monthly,'monthly_return')]:
                    g=data[(data.period==period)&(data.initial_cash==cash)&(data.method==method)];end=curve.nav.resample(frequency).last().to_numpy()
                    checked(g[col],end/np.r_[cash,end[:-1]]-1);checked(g.liquidation_nav if frequency=='YE' else g.nav,end)
                    checked(cash*np.prod(1+g[col]),curve.nav.iloc[-1])
                dd=vector_drawdowns(curve.nav);saveddd=downs[downs.case_id==row.case_id]
                if len(dd)!=len(saveddd):raise ArithmeticError('DD回数不一致')
                for a,b in zip(dd,saveddd.itertuples()):
                    if (a['peak'],a['trough'],a['end'],a['recovered'])!=(pd.Timestamp(b.peak_date),pd.Timestamp(b.trough_date),pd.Timestamp(b.end_date),b.recovered):raise ArithmeticError('DD起点/回復日不一致')
                    checked([a['drawdown'],a['sessions']],[b.max_drawdown,b.trading_sessions])
                worst=min(dd,key=lambda x:x['drawdown']) if dd else None
                recoveries.append(dict(case_id=row.case_id,period=period,initial_cash=cash,method=method,max_dd_sessions=worst['sessions'] if worst else 0,
                    max_dd_calendar_days=(worst['end']-worst['peak']).days if worst else 0,recovered=worst['recovered'] if worst else True,
                    peak=worst['peak'] if worst else pd.NaT,trough=worst['trough'] if worst else pd.NaT,end=worst['end'] if worst else pd.NaT,longest_dd_sessions=max([x['sessions'] for x in dd],default=0)))
                weights=held.market_value/held.date.map(d.nav);maxw=weights.groupby(held.date).max().reindex(local,fill_value=0)
                bytrade=buys.set_index('trade_id');purchase=entries.set_index('trade_id')
                budget_use=(-purchase.amount/bytrade.budget).mean()
                allocation.append(dict(case_id=row.case_id,period=period,initial_cash=cash,method=method,average_invested_ratio=(d.market_value/d.nav).mean(),
                    mean_cash_ratio=(d.cash/d.nav).mean(),mean_receivables_ratio=(d.receivables/d.nav).mean(),maximum_position_weight=maxw.max(),mean_maximum_position_weight=maxw.mean(),
                    mean_positions=d.positions.mean(),max_positions=d.positions.max(),average_budget=buys.budget.mean(),mean_budget_use=budget_use,
                    average_entry_amount=-entries.amount.mean(),s_purchase_ratio=entries.quantity.mod(100).ne(0).mean(),volume_over_1pct=int(buys.quantity_to_daily_volume.gt(.01).sum()),
                    maximum_volume_ratio=buys.quantity_to_daily_volume.max(),insufficient_cash=int(admissions.result.eq('insufficient_cash').sum()),not_tradable=int(admissions.result.eq('not_tradable').sum()),
                    below_one_share=int(admissions.result.eq('below_one_share_budget').sum()),open_exceeds_budget=int(admissions.result.eq('open_price_exceeds_order_budget').sum())))
                checked((d.market_value/d.nav+d.cash/d.nav+d.receivables/d.nav).to_numpy(),np.ones(len(d)))
                checks.append(dict(case_id=row.case_id,**audit,admission_checks=len(admissions)))
                print('資産額の原票・注文照合',len(checks),'/48',cash,method,period,flush=True)
                del result,held,buys,admissions,curve
            group=ranking[(ranking.period==period)&(ranking.initial_cash==cash)];checked(group['rank'],group.liquidation_nav.rank(ascending=False,method='min'))
        # 同期間のオルカン損益率が資産額に左右されないことを確認。
        fundrows=ranking[(ranking.period==period)&(ranking.method=='all_country')];checked(fundrows.liquidation_return,np.repeat(fundrows.liquidation_return.iloc[0],len(CAPITALS)))
        del ctx;gc.collect()
    if len(checks)!=48:raise ArithmeticError('全ケースを照合していない')
    effects=[]
    for r in summary.itertuples():
        small=summary[(summary.period==r.period)&(summary.initial_cash==1_000_000)&(summary.method==r.method)].iloc[0]
        fixed=summary[(summary.period==r.period)&(summary.initial_cash==r.initial_cash)&(summary.method=='A')].iloc[0]
        effects.append(dict(case_id=r.case_id,period=r.period,initial_cash=r.initial_cash,method=r.method,
            return_difference_vs_1m=r.liquidation_return-small.liquidation_return,cagr_difference_vs_1m=r.liquidation_cagr-small.liquidation_cagr,
            drawdown_difference_vs_1m=r.liquidation_max_drawdown-small.liquidation_max_drawdown,
            wealth_difference_vs_A=r.liquidation_nav-fixed.liquidation_nav,return_difference_vs_A=r.liquidation_return-fixed.liquidation_return,
            deviation_from_proportional_wealth=r.liquidation_nav-small.liquidation_nav*r.initial_cash/1_000_000))
    for name,rows in [('accounting_checks',checks),('recovery_summary',recoveries),('allocation_diagnostics',allocation),('capital_effects',effects)]:pd.DataFrame(rows).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'independent-review.json',dict(status='passed',cases=48,reused=12,new_cases=36,benchmarks=16,annual_rows=len(annual),monthly_rows=len(monthly),
        daily_sessions=sum(r['daily_sessions'] for r in checks),buy_checks=sum(r['buy_checks'] for r in checks),admission_checks=sum(r['admission_checks'] for r in checks),seconds=time.perf_counter()-started,code=snapshot))
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state);print('48ケース・同額オルカン・全会計/注文・率の独立照合成功',flush=True)


if __name__=='__main__':run()
