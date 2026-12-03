"""承認済み再購入待機の新規24と基準4を比較する。"""
from dataclasses import replace,asdict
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
from stock_screener.reentry_cooldown import cooldown_settings
from scripts.review_reentry_cooldown import audit_cooldown
from scripts.run_concentration_market_risk import trade_economics
from stock_screener.cash_allocation import AllocationPlan
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.backtest_signals import RSI2
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import drawdown_periods

OUTPUT=REPO/'artifacts/reentry-cooldown-20261120-01'

def initialize():
    proof=json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'));verify_files(PREVIOUS,proof['hashes'])
    if proof['status']!='completed_and_reviewed':raise ValueError('基準未完了')
    old=json.loads((PREVIOUS/'run.json').read_text(encoding='utf-8'));verify_files(REPO,old['identity']['inputs'])
    sources=pd.read_csv(PREVIOUS/'all_conditions.csv');sources=sources[sources.setting_id.eq(ANTI_310)]
    if len(sources)!=4:raise ValueError('基準4不足')
    inputs=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',
        PREVIOUS/'completion.json',PREVIOUS/'all_conditions.csv',REPO/'data/screener/calendar.json']
    for strategy in [ANTI_310]:inputs.extend(CACHE/f'baseline-2019_2025-{strategy}.{ext}' for ext in ['pickle','json'])
    for row in sources.itertuples():
        p=REPO/row.source;proof=json.loads((p/'completed.json').read_text(encoding='utf-8'));verify_files(p,proof['hashes'])
        inputs.extend([p/'completed.json',*[p/n for n in proof['hashes']]])
    code=[Path(__file__),REPO/'scripts/review_reentry_cooldown.py',
        REPO/'docs/specs/reentry-cooldown-v1.md',REPO/'tests/test_reentry_cooldown.py',
        *REPO.joinpath('stock_screener').glob('*.py'),
        *[REPO/'scripts'/n for n in ['run_cash_allocation_search.py','run_and_swing_capital.py','run_after_tax_search.py',
            'run_exit_ef_comparison.py','run_fixed_profit_capital.py','review_cash_allocation.py','finalize_cash_allocation_search.py',
            'evaluate_whole_share_conditions.py','review_and_swing_capital.py','review_whole_share_comparison.py','run_concentration_market_risk.py']]]
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(REPO)):digest(p) for p in inputs},
        code={str(p.relative_to(REPO)):digest(p) for p in code},settings=[{**s,"cooldown":asdict(s["cooldown"]) if s["cooldown"] else None} for s in cooldown_settings()],periods=PERIODS,
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('変更または完了済み。別保存先が必要')
    else:
        state=dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_9c960e9ee5254c8fa385c31288a2600d',
            answers=['3・5・10営業日で比較する','両方の適用方式を比較する','③の実装・24ケースの試算・照合・保存を承認する'],new_cases=24,reused_cases=4,new_downloads=0))
        for name in identity['code']:
            t=OUTPUT/'code'/name;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(REPO/name,t)
        shutil.copy2(REPO/'docs/specs/reentry-cooldown-v1.md',OUTPUT/'specification.md')
    return state,sources

def run():
    started=time.perf_counter();state,sources=initialize()
    market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    if len(market)!=3641 or set(flags)!=set(market):raise ValueError('対象不一致')
    rows=[];checks=[];regressions=[];annual=[];monthly=[];downs=[];funds=[];intervals=[];pairs=[];missed=[];compiled={}
    for folder in ['daily_liquidation','holdings','purchase_audits','admission_checks','trade_comparison']:(OUTPUT/folder).mkdir(exist_ok=True)
    for period,(first,last) in PERIODS.items():
        local_days=days[(days>=first)&(days<=last)];cfg=configuration(local_days)
        ctx=compile_context(market,flags,slice_actions(actions,days,local_days),local_days,ANTI_310)
        fund,fund_row,fund_annual=benchmark_rows(period,local_days,nav,OUTPUT);funds.append(fund_row);annual.extend(fund_annual)
        ends=fund.resample('ME').last();returns=ends.pct_change();returns.iloc[0]=ends.iloc[0]/1e6-1
        monthly.extend(dict(period=period,setting_id='all_country',month=d,nav=ends.loc[d],monthly_return=v) for d,v in returns.items())
        down=drawdown_periods(fund);down.insert(0,'case_id',period+'--all_country');downs.append(down)
        baseline_path=REPO/sources[sources.period.eq(period)].iloc[0].source;baseline=load_case(baseline_path)
        regression=run_whole_share_backtest(ctx,cfg,'B');regressions.append(dict(period=period,tables=assert_financial_tables_equal(regression,baseline)))
        baseline_econ=trade_economics(baseline);del regression,baseline;gc.collect()
        for setting in cooldown_settings():
            sid=setting['setting_id'];case_id=period+'--'+sid;reused=sid=='baseline'
            path=baseline_path if reused else OUTPUT/'cases'/case_id;marker=path/'completed.json'
            if marker.exists():verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes']);result=load_case(path)
            else:
                result=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=AllocationPlan(),reentry_cooldown=setting['cooldown'])
                save_case(path,result);result=load_case(path)
            curve,held,buys,audit=replay(result,ctx);audit.update(audit_exits(result,ctx,market,actions,days,flags))
            gap_rows,cool_checks=audit_cooldown(result,ctx,held);audit.update(cool_checks)
            intervals.extend(dict(case_id=case_id,**r) for r in gap_rows)
            held_bydate={d:set(g.ticker) for d,g in held.groupby('date')}
            if reused:
                orders=[dict(signal_date=local_days[i],effective_from=local_days[i+1],ticker=t) for i,ts in ctx.candidates.items() if i+1<len(local_days) for t in ts if t not in held_bydate.get(local_days[i],set())];planned=pd.DataFrame(orders)
            else:planned=result['planned_orders']
            admission=admission_audit(result,{d:g.to_dict('records') for d,g in planned.groupby('effective_from')},market,actions,days,compiled)
            admission.to_csv(OUTPUT/'admission_checks'/f'{case_id}.csv.gz',index=False,float_format='%.17g')
            curve.to_csv(OUTPUT/'daily_liquidation'/f'{case_id}.csv',float_format='%.17g');held.to_csv(OUTPUT/'holdings'/f'{case_id}.csv.gz',index=False,float_format='%.17g');buys.to_csv(OUTPUT/'purchase_audits'/f'{case_id}.csv',index=False,float_format='%.17g')
            risk=curve_metrics(curve.nav,1e6);daily=result['daily'];metrics=result['metrics'];events=result['events']
            weights=held.market_value/held.date.map(daily.nav);maxw=weights.groupby(held.date).max().reindex(local_days,fill_value=0)
            down=drawdown_periods(curve.nav);down.insert(0,'case_id',case_id);downs.append(down)
            row=dict(setting_id=sid,name=setting['name'],wait_sessions=setting['cooldown'].wait_sessions if not reused else 0,mode=setting['cooldown'].mode if not reused else 'none',period=period,case_id=case_id,source=str(path.relative_to(REPO)),reused=reused,**metrics,
                liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],average_invested_ratio=float((daily.market_value/daily.nav).mean()),max_position_weight=float(maxw.max()),purchases=int(events.kind.eq('buy').sum()),**cool_checks,
                excess_yen=metrics['liquidation_nav']-fund.iloc[-1],beats_all_country=bool(metrics['liquidation_nav']>fund.iloc[-1]),quality_status='確認可能' if metrics['price_comparable'] else '参考値')
            rows.append(row);checks.append(dict(case_id=case_id,**audit,admission_checks=len(admission)))
            if reused:base_row=row
            else:
                pairs.append(dict(period=period,setting_id=sid,wealth_difference=row['liquidation_nav']-base_row['liquidation_nav'],drawdown_difference=row['liquidation_max_drawdown']-base_row['liquidation_max_drawdown']))
                joined=pd.concat([baseline_econ.rename('baseline_pnl'),trade_economics(result).rename('new_pnl')],axis=1);joined.index.name='trade_id'
                joined['group']=np.where(joined.baseline_pnl.isna(),'new_purchase',np.where(joined.new_pnl.isna(),'omitted_purchase','common_purchase'));joined['difference']=joined.new_pnl.fillna(0)-joined.baseline_pnl.fillna(0)
                joined.to_csv(OUTPUT/'trade_comparison'/f'{case_id}.csv',float_format='%.17g')
                omitted=joined[joined.group.eq('omitted_purchase')]
                missed.append(dict(case_id=case_id,avoided_losses=-omitted.baseline_pnl.clip(upper=0).sum(),missed_profits=omitted.baseline_pnl.clip(lower=0).sum(),omitted_purchases=len(omitted),new_purchases=int(joined.group.eq('new_purchase').sum())))
            annual.extend(dict(**v,period=period,setting_id=sid) for v in annual_rows(case_id,curve,daily.nav,1e6))
            ends=curve.nav.resample('ME').last();returns=ends.pct_change();returns.iloc[0]=ends.iloc[0]/1e6-1
            monthly.extend(dict(period=period,setting_id=sid,month=d,nav=ends.loc[d],monthly_return=v) for d,v in returns.items())
            if not reused:write_json(marker,dict(status='completed_and_accounting_checked',hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
            print('完了',len(rows),'/28',period,setting['name'],round(row['liquidation_nav']),flush=True)
            del result,curve,held,admission,buys;gc.collect()
        del ctx;gc.collect()
    summary=pd.DataFrame(rows);ranking=pd.concat([summary,pd.DataFrame(funds)],ignore_index=True).sort_values(['period','liquidation_nav'],ascending=[True,False]);ranking['rank']=ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    if len(summary)!=28 or len(ranking)!=32 or sum(~summary.reused)!=24:raise ArithmeticError('28比較件数不一致')
    for name,frame in [('all_conditions',summary),('ranking_with_all_country',ranking),('accounting_checks',pd.DataFrame(checks)),('annual_wealth',pd.DataFrame(annual)),('monthly_returns',pd.DataFrame(monthly)),('drawdown_periods',pd.concat(downs,ignore_index=True)),('reentry_intervals',pd.DataFrame(intervals)),('paired_comparisons',pd.DataFrame(pairs)),('missed_and_avoided',pd.DataFrame(missed))]:frame.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'regression_checks.json',regressions)
    state.update(status='calculated_and_accounting_checked',new_cases=24,reused_cases=4,seconds=time.perf_counter()-started);write_json(OUTPUT/'run.json',state)
    print('28比較・全会計・全待機・買付採否照合終了',flush=True)

if __name__=='__main__':run()
