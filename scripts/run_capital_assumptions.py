"""初期資産4額×3購入方式×4期間。12原票再利用、36ケースだけ新規保存。"""
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_and_swing_capital import BASELINE,CACHE,PERIODS,save_case
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from scripts.evaluate_whole_share_conditions import liquidation_curve,curve_metrics
from scripts.run_cash_allocation_search import write_json
from stock_screener.capital_assumptions import CAPITALS,methods,configuration,benchmark
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.linda_versions import ANTI_310
from stock_screener.and_swing import slice_actions
from stock_screener.finite_capital import drawdown_periods
from stock_screener.trading_calendar import validate_execution_calendar
from stock_screener.exploratory_data import digest

SOURCE=ROOT/'artifacts/cash-allocation-search-20261120-01'
OUTPUT=ROOT/'artifacts/capital-assumptions-20261125-01'


def initialize():
    completion=json.loads((SOURCE/'completion.json').read_text(encoding='utf-8'))
    if completion['status']!='completed_and_reviewed':raise ValueError('再利用元未完了')
    verify_files(SOURCE,completion['hashes']);previous=json.loads((SOURCE/'run.json').read_text(encoding='utf-8'));verify_files(ROOT,previous['identity']['inputs'])
    sources=pd.read_csv(SOURCE/'all_conditions.csv');sources=sources[sources.setting_id.isin([m['source_id'] for m in methods()])]
    if len(sources)!=12:raise ValueError('再利用12ケースが不足')
    files=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',SOURCE/'completion.json',SOURCE/'all_conditions.csv',SOURCE/'run.json',
           CACHE/f'baseline-2019_2025-{ANTI_310}.pickle',CACHE/f'baseline-2019_2025-{ANTI_310}.json',ROOT/'data/screener/calendar.json']
    for r in sources.itertuples():
        p=ROOT/r.source;c=json.loads((p/'completed.json').read_text(encoding='utf-8'));verify_files(p,c['hashes']);files.extend([p/'completed.json',*[p/n for n in c['hashes']]])
    code=[Path(__file__),ROOT/'docs/specs/capital-assumptions-v1.md',ROOT/'tests/test_capital_assumptions.py',*ROOT.joinpath('stock_screener').glob('*.py'),
          *[ROOT/'scripts'/n for n in ('run_and_swing_capital.py','run_after_tax_search.py','run_exit_ef_comparison.py','run_fixed_profit_capital.py','evaluate_whole_share_conditions.py','run_cash_allocation_search.py')]]
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},code={str(p.relative_to(ROOT)):digest(p) for p in code},
        capitals=CAPITALS,periods=PERIODS,methods=[dict(method=m['method'],source_id=m['source_id']) for m in methods()],python=sys.version,pandas=pd.__version__,numpy=np.__version__)))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('入力/コード変更または完了済み。新保存先が必要')
        return state,sources
    state=dict(status='running',identity=identity,client_date='2026-11-25',environment='local',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat());write_json(OUTPUT/'run.json',state)
    write_json(OUTPUT/'approval.json',dict(call='call_ba35670e41084ce6adeccb38461704dd',answers=['この4水準で比較する','この3方式で比較する','この範囲の検証・照合・保存を承認する'],comparisons=48,reused=12,new=36,new_downloads=0,price_corrections=0,ui_changes=0))
    for n in identity['code']:
        p=OUTPUT/'code'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,p)
    shutil.copy2(ROOT/'docs/specs/capital-assumptions-v1.md',OUTPUT/'specification.md')
    return state,sources


def run():
    started=time.perf_counter();state,sources=initialize();market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle');flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    if len(market)!=3641 or set(flags)!=set(market):raise ValueError('対象集合不一致')
    validate_execution_calendar(market,flags,days)
    rows=[];funds=[];annual=[];monthly=[];downs=[];regressions=[]
    for n in ('daily_liquidation','benchmarks'):(OUTPUT/n).mkdir(exist_ok=True)
    for period,(lo,hi) in PERIODS.items():
        local=days[(days>=lo)&(days<=hi)];ctx=compile_context(market,flags,slice_actions(actions,days,local),local,ANTI_310)
        for cash in CAPITALS:
            cfg=configuration(local,cash);fund=benchmark(nav,local,cash);fundid=f'{period}--{cash}--all_country'
            fund.to_frame('nav').to_csv(OUTPUT/'benchmarks'/f'{period}--{cash}.csv',float_format='%.17g');risk=curve_metrics(fund,cash)
            funds.append(dict(period=period,initial_cash=cash,method='all_country',name='オルカン非課税相当',case_id=fundid,
                liquidation_nav=fund.iloc[-1],liquidation_return=fund.iloc[-1]/cash-1,liquidation_cagr=risk['cagr'],liquidation_max_drawdown=risk['max_drawdown'],
                liquidation_gain=fund.iloc[-1]-cash,average_invested_ratio=1.,quality_status='基準価額比較'))
            annual.extend(dict(**v,period=period,initial_cash=cash,method='all_country') for v in annual_rows(fundid,pd.DataFrame({'nav':fund}),fund,cash))
            end=fund.resample('ME').last();ret=end/np.r_[cash,end.to_numpy()[:-1]]-1
            monthly.extend(dict(period=period,initial_cash=cash,method='all_country',month=d,nav=end.loc[d],monthly_return=v) for d,v in ret.items())
            for m in methods():
                case_id=f'{period}--{cash}--{m["method"]}';reused=cash==1_000_000
                path=ROOT/sources[(sources.period==period)&(sources.setting_id==m['source_id'])].iloc[0].source if reused else OUTPUT/'cases'/case_id
                marker=path/'completed.json'
                if reused:
                    result=load_case(path);current=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=m['plan'])
                    regressions.append(dict(case_id=case_id,source=str(path.relative_to(ROOT)),tables=assert_financial_tables_equal(current,result)))
                    np.testing.assert_allclose(current['metrics']['liquidation_nav'],result['metrics']['liquidation_nav'],rtol=1e-10,atol=1e-5);del current
                elif marker.exists():verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes']);result=load_case(path)
                else:
                    result=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=m['plan']);save_case(path,result);result=load_case(path)
                    write_json(marker,dict(status='computed_review_pending',hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
                curve=liquidation_curve(result['daily'],result['events'],result['tax_events'],result['config']);curve.to_csv(OUTPUT/'daily_liquidation'/f'{case_id}.csv',float_format='%.17g')
                risk=curve_metrics(curve.nav,cash);daily=result['daily'];buys=result['events'][result['events'].kind.eq('buy')];reject=result['rejections']
                rows.append(dict(period=period,initial_cash=cash,method=m['method'],name=m['name'],case_id=case_id,source=str(path.relative_to(ROOT)),reused=reused,**result['metrics'],
                    liquidation_gain=curve.nav.iloc[-1]-cash,liquidation_max_drawdown=risk['max_drawdown'],average_invested_ratio=(daily.market_value/daily.nav).mean(),
                    average_receivables_ratio=(daily.receivables/daily.nav).mean(),purchases=len(buys),initial_s_purchase_ratio=buys.quantity.mod(100).ne(0).mean(),average_entry_amount=-buys.amount.mean(),
                    insufficient_cash=int(reject.reason.eq('insufficient_cash').sum()) if len(reject) else 0,excess_yen=curve.nav.iloc[-1]-fund.iloc[-1],
                    excess_return=(curve.nav.iloc[-1]-fund.iloc[-1])/cash,quality_status='確認可能' if result['metrics']['price_comparable'] else '参考値'))
                annual.extend(dict(**v,period=period,initial_cash=cash,method=m['method']) for v in annual_rows(case_id,curve,daily.nav,cash))
                end=curve.nav.resample('ME').last();ret=end/np.r_[cash,end.to_numpy()[:-1]]-1
                monthly.extend(dict(period=period,initial_cash=cash,method=m['method'],month=d,nav=end.loc[d],monthly_return=v) for d,v in ret.items())
                dd=drawdown_periods(curve.nav);dd.insert(0,'case_id',case_id);downs.append(dd)
                print('資産額比較',len(rows),'/48',period,cash,m['method'],round(curve.nav.iloc[-1]),'再利用' if reused else '新規',flush=True)
            gc.collect()
        del ctx;gc.collect()
    summary=pd.DataFrame(rows);ranking=pd.concat([summary,pd.DataFrame(funds)],ignore_index=True)
    ranking['rank']=ranking.groupby(['period','initial_cash']).liquidation_nav.rank(ascending=False,method='min');ranking=ranking.sort_values(['period','initial_cash','rank'])
    if len(summary)!=48 or int(summary.reused.sum())!=12 or len(ranking)!=64:raise ArithmeticError('48/12/64比較と不一致')
    for name,f in [('all_conditions',summary),('ranking_with_all_country',ranking),('annual_wealth',pd.DataFrame(annual)),('monthly_returns',pd.DataFrame(monthly)),('drawdown_periods',pd.concat(downs,ignore_index=True))]:f.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'regression_checks.json',regressions)
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-started,new_cases=36,reused_cases=12,total_cases=48)
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'code' not in p.relative_to(OUTPUT).parts and p.name not in ('run.json','completion.json')}
    write_json(OUTPUT/'run.json',state);print('資産額4水準・48比較の計算保存完了。独立照合待ち。',flush=True)


if __name__=='__main__':run()
