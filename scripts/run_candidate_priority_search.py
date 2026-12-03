"""承認済み①下落候補順、完了後②無作為20系列の92比較。"""
from dataclasses import replace
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_cash_allocation_search import BASELINE,CACHE,PERIODS,PREVIOUS,PREPARED,write_json,audit_exits
from scripts.run_and_swing_capital import configuration,save_case,benchmark_rows
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from scripts.review_cash_allocation import replay,checked
from scripts.finalize_cash_allocation_search import admission_audit
from scripts.evaluate_whole_share_conditions import curve_metrics
from stock_screener.candidate_priority import priority_settings,rank_priority,return5_values
from stock_screener.cash_allocation import AllocationPlan
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.backtest_signals import RSI2
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import drawdown_periods

OUTPUT=REPO/'artifacts/candidate-priority-search-20261120-01'

def initialize():
    proof=json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'));verify_files(PREVIOUS,proof['hashes'])
    if proof['status']!='completed_and_reviewed':raise ValueError('基準未完了')
    old=json.loads((PREVIOUS/'run.json').read_text(encoding='utf-8'));verify_files(REPO,old['identity']['inputs'])
    sources=pd.read_csv(PREVIOUS/'all_conditions.csv');sources=sources[sources.setting_id.eq(ANTI_310)]
    if len(sources)!=4:raise ValueError('基準4不足')
    inputs=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',PREPARED,PREPARED.with_suffix('.json'),
        PREVIOUS/'completion.json',PREVIOUS/'all_conditions.csv',REPO/'data/screener/calendar.json']
    for strategy in [ANTI_310,RSI2]:inputs.extend(CACHE/f'baseline-2019_2025-{strategy}.{ext}' for ext in ['pickle','json'])
    for row in sources.itertuples():
        p=REPO/row.source;proof=json.loads((p/'completed.json').read_text(encoding='utf-8'));verify_files(p,proof['hashes'])
        inputs.extend([p/'completed.json',*[p/n for n in proof['hashes']]])
    code=[Path(__file__),REPO/'scripts/review_candidate_priority_search.py',
        REPO/'docs/specs/cash-maximization-roadmap-v1.md',REPO/'tests/test_candidate_priority.py',
        *REPO.joinpath('stock_screener').glob('*.py'),
        *[REPO/'scripts'/n for n in ['run_cash_allocation_search.py','run_and_swing_capital.py','run_after_tax_search.py',
            'run_exit_ef_comparison.py','run_fixed_profit_capital.py','review_cash_allocation.py','finalize_cash_allocation_search.py',
            'evaluate_whole_share_conditions.py','review_and_swing_capital.py','review_whole_share_comparison.py']]]
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(REPO)):digest(p) for p in inputs},
        code={str(p.relative_to(REPO)):digest(p) for p in code},settings=priority_settings(),periods=PERIODS,
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('変更または完了済み。別保存先が必要')
    else:
        state=dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_7303a3f80ba64bb0afc897027a64f69c',
            answers=['この3方式で比較する','無作為20系列で比較する','①②の実装・試算・照合・保存を承認する'],new_cases=88,reused_cases=4,new_downloads=0))
        for name in identity['code']:
            t=OUTPUT/'code'/name;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(REPO/name,t)
        shutil.copy2(REPO/'docs/specs/cash-maximization-roadmap-v1.md',OUTPUT/'specification.md')
    return state,sources

def run():
    started=time.perf_counter();state,sources=initialize()
    rsi_flags=read_pickle(CACHE/f'baseline-2019_2025-{RSI2}.pickle')
    data=read_pickle(PREPARED);prices=data[1];calendar=data[3]
    full_days=calendar[(calendar>='2019-01-04')&(calendar<='2025-12-30')]
    values={'return5_low':return5_values(prices,calendar,full_days),
        'rsi2_low':{t:f.rsi.where(np.isfinite(f.rsi)&f.rsi.between(0,100)).reindex(full_days).to_numpy(float) for t,f in rsi_flags.items()}}
    # 候補指標の直接再照合に必要な原本系列は固定入力へ接続。値は全日系列で保存。
    pd.to_pickle(dict(days=full_days,values=values),OUTPUT/'priority-values.pickle')
    write_json(OUTPUT/'priority-values.json',dict(sha256=digest(OUTPUT/'priority-values.pickle')))
    del data,prices,rsi_flags;gc.collect()
    market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle')
    if not days.equals(full_days) or len(market)!=3641:raise ValueError('対象・カレンダー不一致')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    rows=[];checks=[];regressions=[];annual=[];monthly=[];downs=[];funds=[];contributions=[];compiled={}
    for folder in ['daily_liquidation','holdings','purchase_audits','candidate_order','admission_checks','trade_contributions']:(OUTPUT/folder).mkdir(exist_ok=True)
    for stage in [1,2]:
        if stage==2:
            if len(rows)!=12:raise ValueError('①が未完了')
            write_json(OUTPUT/'stage1-completion.json',dict(status='accounting_and_orders_checked',cases=12,new=8,reused=4))
            pd.DataFrame(rows).to_csv(OUTPUT/'stage1_conditions.csv',index=False,float_format='%.17g')
        for period,(first,last) in PERIODS.items():
            local_days=days[(days>=first)&(days<=last)];cfg=configuration(local_days)
            ctx=compile_context(market,flags,slice_actions(actions,days,local_days),local_days,ANTI_310)
            ix=days.get_indexer(local_days)
            fund,fund_row,fund_annual=benchmark_rows(period,local_days,nav,OUTPUT)
            if stage==1:
                funds.append(fund_row);annual.extend(fund_annual)
                ends=fund.resample('ME').last();returns=ends.pct_change();returns.iloc[0]=ends.iloc[0]/1e6-1
                monthly.extend(dict(period=period,setting_id='all_country',month=d,nav=ends.loc[d],monthly_return=v) for d,v in returns.items())
                down=drawdown_periods(fund);down.insert(0,'case_id',period+'--all_country');downs.append(down)
                baseline_path=REPO/sources[sources.period.eq(period)].iloc[0].source;baseline=load_case(baseline_path)
                regression=run_whole_share_backtest(ctx,cfg,'B');regressions.append(dict(period=period,tables=assert_financial_tables_equal(regression,baseline)))
                del regression,baseline;gc.collect()
            for setting in [s for s in priority_settings() if s['stage']==stage]:
                sid=setting['setting_id'];case_id=period+'--'+sid;reused=sid=='code'
                score={t:v[ix] for t,v in values[sid].items()} if sid in values else None
                ranked,rank_rows=rank_priority(ctx.candidates,local_days,setting,score)
                local=replace(ctx,candidates=ranked)
                rank_rows.to_csv(OUTPUT/'candidate_order'/f'{case_id}.csv.gz',index=False,float_format='%.17g')
                path=(REPO/sources[sources.period.eq(period)].iloc[0].source) if reused else OUTPUT/'cases'/case_id
                marker=path/'completed.json'
                if marker.exists():
                    verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes']);result=load_case(path)
                else:
                    result=run_whole_share_backtest(local,cfg,'B',allocation_plan=AllocationPlan())
                    result['config']['candidate_priority']=setting
                    save_case(path,result);result=load_case(path)
                curve,held,buys,audit=replay(result,local);audit.update(audit_exits(result,local,market,actions,days,flags))
                held_bydate={d:set(g.ticker) for d,g in held.groupby('date')}
                if reused:
                    orders=[dict(signal_date=local_days[i],effective_from=local_days[i+1],ticker=t) for i,ts in ranked.items() if i+1<len(local_days) for t in ts if t not in held_bydate.get(local_days[i],set())]
                    planned=pd.DataFrame(orders)
                else:planned=result['planned_orders']
                planned_bydate={d:g.to_dict('records') for d,g in planned.groupby('effective_from')}
                admission=admission_audit(result,planned_bydate,market,actions,days,compiled)
                admission.to_csv(OUTPUT/'admission_checks'/f'{case_id}.csv.gz',index=False,float_format='%.17g')
                curve.to_csv(OUTPUT/'daily_liquidation'/f'{case_id}.csv',float_format='%.17g')
                held.to_csv(OUTPUT/'holdings'/f'{case_id}.csv.gz',index=False,float_format='%.17g')
                buys.to_csv(OUTPUT/'purchase_audits'/f'{case_id}.csv',index=False,float_format='%.17g')
                risk=curve_metrics(curve.nav,1e6);daily=result['daily'];metrics=result['metrics']
                weights=held.market_value/held.date.map(daily.nav);maxw=weights.groupby(held.date).max().reindex(local_days,fill_value=0)
                events=result['events'];selected=events[events.kind.eq('buy')]
                flow=events[events.kind.isin(['buy','sell','fraction_cash','dividend'])].groupby('ticker').amount.sum()
                if len(result['positions']):flow=flow.add(result['positions'].groupby('ticker').market_value.sum(),fill_value=0)
                flow=flow.sort_values(ascending=False);flow.rename('economic_pnl_before_capital_tax').to_csv(OUTPUT/'trade_contributions'/f'{case_id}.csv',float_format='%.17g')
                gross_profit=flow.clip(lower=0).sum()
                contributions.append(dict(case_id=case_id,top1_profit_share=float(flow.clip(lower=0).head(1).sum()/gross_profit) if gross_profit else np.nan,
                    top3_profit_share=float(flow.clip(lower=0).head(3).sum()/gross_profit) if gross_profit else np.nan,top_ticker=flow.index[0],top_pnl=flow.iloc[0]))
                down=drawdown_periods(curve.nav);down.insert(0,'case_id',case_id);downs.append(down)
                row=dict(**setting,period=period,case_id=case_id,source=str(path.relative_to(REPO)),reused=reused,**metrics,
                    liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],
                    average_invested_ratio=float((daily.market_value/daily.nav).mean()),max_position_weight=float(maxw.max()),
                    initial_s_purchase_ratio=float(selected.quantity.mod(100).ne(0).mean()),purchases=len(selected),
                    insufficient_cash=int(result['rejections'].reason.eq('insufficient_cash').sum()),
                    excess_yen=metrics['liquidation_nav']-fund.iloc[-1],beats_all_country=bool(metrics['liquidation_nav']>fund.iloc[-1]),quality_status='確認可能' if metrics['price_comparable'] else '参考値')
                rows.append(row);checks.append(dict(case_id=case_id,**audit,admission_checks=len(admission)))
                annual.extend(dict(**v,period=period,setting_id=sid) for v in annual_rows(case_id,curve,daily.nav,1e6))
                ends=curve.nav.resample('ME').last();returns=ends.pct_change();returns.iloc[0]=ends.iloc[0]/1e6-1
                monthly.extend(dict(period=period,setting_id=sid,month=d,nav=ends.loc[d],monthly_return=v) for d,v in returns.items())
                if not reused:write_json(marker,dict(status='completed_and_accounting_checked',hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
                print('完了',len(rows),'/92',period,setting['name'],round(row['liquidation_nav']),flush=True)
                del result,curve,held,admission,buys,rank_rows;gc.collect()
            del ctx,local;gc.collect()
    summary=pd.DataFrame(rows);ranking=pd.concat([summary,pd.DataFrame(funds)],ignore_index=True).sort_values(['period','liquidation_nav'],ascending=[True,False])
    ranking['rank']=ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    if len(summary)!=92 or len(ranking)!=96 or sum(~summary.reused)!=88:raise ArithmeticError('92件不一致')
    for name,frame in [('all_conditions',summary),('ranking_with_all_country',ranking),('accounting_checks',pd.DataFrame(checks)),
        ('annual_wealth',pd.DataFrame(annual)),('monthly_returns',pd.DataFrame(monthly)),('drawdown_periods',pd.concat(downs,ignore_index=True)),('contribution_concentration',pd.DataFrame(contributions))]:
        frame.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'regression_checks.json',regressions)
    state.update(status='calculated_and_accounting_checked',new_cases=88,reused_cases=4,seconds=time.perf_counter()-started)
    write_json(OUTPUT/'run.json',state)
    print('92比較・全会計・全注文採否の照合終了',flush=True)

if __name__=='__main__':run()
