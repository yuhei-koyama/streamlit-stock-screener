"""最大15入口追加条件×4期間の課税後運用。現行4原票は再現照合して参照。"""
from pathlib import Path
from dataclasses import replace
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_and_swing_capital import BASELINE,CACHE,PERIODS,configuration,save_case,benchmark_rows
from scripts.run_cash_allocation_search import PREVIOUS,PREPARED,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from scripts.evaluate_whole_share_conditions import liquidation_curve,curve_metrics
from stock_screener.anti_strength_search import FEATURES,features,single_rules,combinations_from_train,context,select_staged
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.finite_capital import drawdown_periods
from stock_screener.trading_calendar import validate_execution_calendar
from stock_screener.exploratory_data import digest

OUTPUT=ROOT/'artifacts/anti-strength-search-20261124-02'
DIAG=ROOT/'artifacts/signal-quality-diagnosis-20261121-02'
BASE_ID='baseline'


def initialize():
    proof=json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'));verify_files(PREVIOUS,proof['hashes'])
    if proof['status']!='completed_and_reviewed':raise ValueError('旧基準未完了')
    prior=json.loads((PREVIOUS/'run.json').read_text(encoding='utf-8'));verify_files(ROOT,prior['identity']['inputs'])
    sources=pd.read_csv(PREVIOUS/'all_conditions.csv');sources=sources[sources.setting_id.eq(ANTI_310)]
    if len(sources)!=4:raise ValueError('現行4原票が必要')
    files=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',PREPARED,PREPARED.with_suffix('.json'),PREVIOUS/'completion.json',PREVIOUS/'all_conditions.csv',
           CACHE/f'baseline-2019_2025-{ANTI_310}.pickle',CACHE/f'baseline-2019_2025-{ANTI_310}.json',ROOT/'data/screener/calendar.json',DIAG/'days.csv',DIAG/'tickers.csv']
    for r in sources.itertuples():
        p=ROOT/r.source;mark=json.loads((p/'completed.json').read_text(encoding='utf-8'));verify_files(p,mark['hashes']);files.extend([p/'completed.json',*[p/n for n in mark['hashes']]])
    code=[Path(__file__),ROOT/'docs/specs/anti-strength-search-v1.md',ROOT/'tests/test_anti_strength_search.py',*ROOT.joinpath('stock_screener').glob('*.py'),
          *[ROOT/'scripts'/n for n in ('run_and_swing_capital.py','run_after_tax_search.py','run_cash_allocation_search.py','run_exit_ef_comparison.py','evaluate_whole_share_conditions.py','run_fixed_profit_capital.py')]]
    identity=dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},code={str(p.relative_to(ROOT)):digest(p) for p in code},periods=PERIODS,
                  features=FEATURES,quantiles=[1/3,2/3],maximum_new_rules=15,python=sys.version,numpy=np.__version__,pandas=pd.__version__)
    identity=json.loads(json.dumps(identity));OUTPUT.mkdir(exist_ok=True,parents=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('入力/コード変更または完了済み。新保存先が必要')
        return state,sources
    state=dict(status='running',identity=identity,environment='local',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat());write_json(OUTPUT/'run.json',state)
    write_json(OUTPUT/'approval.json',dict(user_message='検証を開始して',approved_proposal='Anti3/10の反転・上昇・押し戻り強度、出口B/8%固定、入口だけ変更した課税後運用比較',
               implementation_bound='12単独と学習区間で構成する最大3AND、現行込み最大64比較',new_downloads=0,ui_changes=0,price_corrections=0))
    for n in identity['code']:
        p=OUTPUT/'code'/n;p.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(ROOT/n,p)
    shutil.copy2(ROOT/'docs/specs/anti-strength-search-v1.md',OUTPUT/'specification.md')
    return state,sources


def metadata():
    ticks=pd.read_csv(DIAG/'tickers.csv').ticker.tolist();days=pd.DatetimeIndex(pd.read_csv(DIAG/'days.csv',parse_dates=['date']).date)
    return ticks,days


def prepare(flags,tickers,days):
    marker=OUTPUT/'features.json'
    if marker.exists():
        m=json.loads(marker.read_text(encoding='utf-8'));verify_files(OUTPUT,m['hashes']);events=pd.read_parquet(OUTPUT/'feature_events.parquet');rules=json.loads((OUTPUT/'single-rules.json').read_text(encoding='utf-8'))
    else:
        execution,prices,turnover,calendar,*_=read_pickle(PREPARED);validate_execution_calendar(execution,prices,calendar)
        grid=calendar[(calendar>='2017-01-01')&(calendar<='2025-12-30')];rows=[]
        for i,t in enumerate(tickers):
            buy=flags[t].buy_signal.eq(True)&flags[t].ready.eq(True)
            vals,counts=features(prices[t].loc[grid[0]:grid[-1]],buy,days,grid)
            selected=buy.reindex(days).eq(True).to_numpy();sessions=np.flatnonzero(selected)
            frame=pd.DataFrame(dict(stock_index=i,signal_session=sessions,ticker=t,signal_date=days.to_numpy()[sessions],pullback_bars=counts[sessions]))
            frame[list(FEATURES)]=vals[sessions];rows.append(frame)
            if (i+1)%500==0:print('Anti内部特徴',i+1,'/',len(tickers),flush=True)
        events=pd.concat(rows,ignore_index=True);events.to_parquet(OUTPUT/'feature_events.parquet',index=False,compression='zstd')
        train=events.signal_date.between('2019-01-04','2021-12-30')
        rules=single_rules(events.loc[train,list(FEATURES)].to_numpy(float));write_json(OUTPUT/'single-rules.json',rules)
        write_json(marker,dict(status='frozen_before_returns',frozen_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),events=len(events),
                   training_counts={k:int(np.isfinite(events.loc[train,k]).sum()) for k in FEATURES},hashes={n:digest(OUTPUT/n) for n in ('feature_events.parquet','single-rules.json')}))
        del execution,prices,turnover;gc.collect()
    values=np.full((len(tickers),len(days),3),np.nan)
    values[events.stock_index.to_numpy(int),events.signal_session.to_numpy(int)]=events[list(FEATURES)].to_numpy(float)
    return values,rules


def run():
    started=time.perf_counter();state,sources=initialize();ticks,days=metadata();flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    values,singles=prepare(flags,ticks,days)
    market,actions,full_days,nav=read_pickle(BASELINE/'nominal.pickle')
    if len(market)!=3641 or not days.equals(full_days):raise ValueError('対象/日付不一致')
    rows=[];funds=[];annual=[];monthly=[];downs=[];regressions=[];allrules=list(singles)
    (OUTPUT/'daily_liquidation').mkdir(exist_ok=True)
    for period in ('2019_2021','2022_2023','2024_2025','2019_2025'):
        lo,hi=PERIODS[period];local=days[(days>=lo)&(days<=hi)];cfg=configuration(local)
        base=compile_context(market,flags,slice_actions(actions,days,local),local,ANTI_310)
        fund,fr,fa=benchmark_rows(period,local,nav,OUTPUT);funds.append(fr);annual.extend(fa)
        # 現行基準も既存コードで再現し、金融原票の完全一致を確認して元原票を参照。
        source=ROOT/sources[sources.period.eq(period)].iloc[0].source
        original=load_case(source);recreated=run_whole_share_backtest(base,cfg,'B')
        regressions.append(dict(period=period,tables=assert_financial_tables_equal(recreated,original)));del recreated
        todo=[dict(setting_id=BASE_ID,kind='baseline',terms=[]),*allrules];index=0
        while index<len(todo):
            r=todo[index];index+=1;sid=r['setting_id'];case_id=period+'--'+sid;ctx=base if sid==BASE_ID else context(base,values,ticks,days,r)
            path=source if sid==BASE_ID else OUTPUT/'cases'/case_id;marker=path/'completed.json'
            if sid==BASE_ID:result=original
            elif marker.exists():verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes']);result=load_case(path)
            else:
                result=run_whole_share_backtest(ctx,cfg,'B');save_case(path,result)
                write_json(path/'entry_identity.json',dict(setting=r,exit_signal=ANTI_310));result=load_case(path)
                write_json(marker,dict(status='computed_review_pending',hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
            curve=liquidation_curve(result['daily'],result['events'],result['tax_events'],result['config'])
            curve.to_csv(OUTPUT/'daily_liquidation'/f'{case_id}.csv',float_format='%.17g');risk=curve_metrics(curve.nav,1e6)
            rows.append(dict(setting_id=sid,kind=r['kind'],period=period,case_id=case_id,source=str(path.relative_to(ROOT)),reused=sid==BASE_ID,**result['metrics'],
                liquidation_max_drawdown=risk['max_drawdown'],purchases=int(result['events'].kind.eq('buy').sum()),average_invested_ratio=(result['daily'].market_value/result['daily'].nav).mean(),
                excess_yen=result['metrics']['liquidation_nav']-fund.iloc[-1],quality_status='確認可能' if result['metrics']['price_comparable'] else '参考値'))
            annual.extend(dict(**v,period=period,setting_id=sid) for v in annual_rows(case_id,curve,result['daily'].nav,1e6))
            ends=curve.nav.resample('ME').last();ret=ends/ends.shift(1)-1;ret.iloc[0]=ends.iloc[0]/1e6-1
            monthly.extend(dict(period=period,setting_id=sid,month=d,nav=ends.loc[d],monthly_return=v) for d,v in ret.items())
            dd=drawdown_periods(curve.nav);dd.insert(0,'case_id',case_id);downs.append(dd)
            print('内部強度運用',len(rows),period,sid,round(result['metrics']['liquidation_nav']),flush=True)
            if period=='2019_2021' and index==13:
                combo_path=OUTPUT/'combination-freeze.json'
                combos=combinations_from_train(singles,pd.DataFrame(rows))
                freeze=dict(rules=combos,source_period=period,frozen_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
                if combo_path.exists():
                    saved=json.loads(combo_path.read_text(encoding='utf-8'))
                    if saved['rules']!=combos:raise ValueError('組合せ選定が保存内容と不一致')
                else:write_json(combo_path,freeze)
                allrules=list(singles)+combos;todo.extend(combos);write_json(OUTPUT/'all-rules.json',allrules)
            del result,ctx,curve
        if period=='2022_2023':
            selected=select_staged(pd.DataFrame(rows),BASE_ID);selected['frozen_at']=pd.Timestamp.now(tz='Asia/Tokyo').isoformat()
            p=OUTPUT/'staged-selection.json'
            if p.exists():
                prior=json.loads(p.read_text(encoding='utf-8'))
                if prior['shortlist']!=selected['shortlist'] or prior['selected']!=selected['selected']:raise ValueError('段階別選定不一致')
            else:write_json(p,selected)
        del base,original;gc.collect()
    summary=pd.DataFrame(rows);ranking=pd.concat([summary,pd.DataFrame(funds)],ignore_index=True)
    ranking['rank']=ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min');ranking=ranking.sort_values(['period','rank'])
    for name,f in [('all_conditions',summary),('ranking_with_all_country',ranking),('annual_wealth',pd.DataFrame(annual)),('monthly_returns',pd.DataFrame(monthly)),('drawdown_periods',pd.concat(downs,ignore_index=True))]:f.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'regression_checks.json',regressions)
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-started,new_cases=len(rows)-4,reused_cases=4,total_cases=len(rows))
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'code' not in p.relative_to(OUTPUT).parts and p.name not in ('run.json','completion.json')}
    write_json(OUTPUT/'run.json',state);print('Anti内部強度の課税後計算保存完了。独立照合待ち。',flush=True)


if __name__=='__main__':run()
