"""承認済み既存7入口の1/3/5/10営業日診断。価格原本とマスクを参照再利用。"""
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import verify_files
from scripts.run_entry_horizon_diagnosis import horizon_outcomes
from stock_screener.short_horizon import HORIZONS,PERIODS,period_mask,peer_means,summarize
from stock_screener.exploratory_data import digest

SOURCE=ROOT/'artifacts/signal-quality-diagnosis-20261121-02'
PREPARED=ROOT/'artifacts/after-tax-strategy-search-20261115-01/prepared.pickle'
OUTPUT=ROOT/'artifacts/short-horizon-diagnosis-20261124-01'


def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def initialize():
    c=json.loads((SOURCE/'completion.json').read_text(encoding='utf-8'))
    if c['status']!='completed_and_reviewed':raise ValueError('元診断未完了')
    verify_files(SOURCE,c['hashes'])
    old=json.loads((SOURCE/'preparation.json').read_text(encoding='utf-8'));verify_files(ROOT,old['identity']['inputs'])
    files=[PREPARED,PREPARED.with_suffix('.json'),SOURCE/'completion.json',SOURCE/'preparation.json',*[SOURCE/n for n in c['hashes']]]
    code=[Path(__file__),ROOT/'docs/specs/short-horizon-diagnosis-v1.md',ROOT/'tests/test_short_horizon.py',
        *ROOT.joinpath('stock_screener').glob('*.py'),ROOT/'scripts/run_entry_horizon_diagnosis.py',ROOT/'scripts/run_after_tax_search.py',ROOT/'scripts/run_exit_ef_comparison.py']
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},code={str(p.relative_to(ROOT)):digest(p) for p in code},
        horizons=HORIZONS,periods=PERIODS,commission=0.,slippage=.0005,stocks=3641,
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('変更または完了済み。別の保存先が必要')
    else:
        state=dict(status='running',identity=identity,environment='local',client_date='2026-11-24',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_0e121ced61354ba689d8f75cd3e00536',
            answers=['7入口・4期限・この期間構成で比較する','この入口診断と比較方法を採用する','この範囲の実装・診断・照合・保存を承認する'],
            environment='local',comparisons=112,new_downloads=0,ui_changes=0,capital_backtests=0,new_entry_searches=0))
        for n in identity['code']:
            target=OUTPUT/'code'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target)
        shutil.copy2(ROOT/'docs/specs/short-horizon-diagnosis-v1.md',OUTPUT/'specification.md')
    return state


def inputs():
    tickers=pd.read_csv(SOURCE/'tickers.csv').ticker.tolist();days=pd.DatetimeIndex(pd.read_csv(SOURCE/'days.csv',parse_dates=['date']).date)
    arrays={n:np.load(SOURCE/'arrays'/f'{n}.npy',mmap_mode='r') for n in ['masks','feasible','quantity','eligible','outcomes','quality']}
    cells=np.load(SOURCE/'matching_cells.npy',mmap_mode='r');bench=pd.read_csv(SOURCE/'benchmarks.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    settings=pd.read_csv(SOURCE/'settings.csv').iloc[:7].to_dict('records')
    events=pd.read_parquet(SOURCE/'events.parquet');events=events[(events.membership.to_numpy()&127)!=0].copy()
    events=events[['event_id','stock_index','signal_session','membership','ticker','signal_date','entry_date']]
    stock,session=np.where(arrays['masks'][:,:7,:].any(axis=1))
    np.testing.assert_array_equal(stock,events.stock_index);np.testing.assert_array_equal(session,events.signal_session)
    if len(tickers)!=3641 or not days.equals(bench.index):raise ValueError('対象/日付不一致')
    return tickers,days,arrays,cells,bench,settings,events


def calculate_horizon(h,execution,tickers,days,arrays,cells,bench,events):
    file=OUTPUT/f'outcomes_{h}.parquet';marker=OUTPUT/f'horizon_{h}.json'
    if marker.exists():
        saved=json.loads(marker.read_text(encoding='utf-8'));verify_files(OUTPUT,saved['hashes']);return
    started=time.perf_counter();n,d=len(tickers),len(days)
    values=np.full((n,d,3),np.nan);quality=np.zeros((n,d),np.uint8);parity=0
    for i,ticker in enumerate(tickers):
        future=horizon_outcomes(execution[ticker],days,bench.all_country,int(h))
        values[i]=future[['net_return','mae','mfe']].to_numpy(float)
        quality[i]=future.return_valid.to_numpy(np.uint8)+2*future.path_valid.to_numpy(np.uint8)
        if h==1:
            old=horizon_outcomes(execution[ticker],days,bench.all_country,21)
            np.testing.assert_allclose(old[['net_return','mae','mfe']].to_numpy(),arrays['outcomes'][i,0],rtol=1e-12,atol=1e-12,equal_nan=True)
            np.testing.assert_array_equal(old.return_valid.to_numpy(np.uint8)+2*old.path_valid.to_numpy(np.uint8),arrays['quality'][i,0]);parity+=len(days)
        if (i+1)%500==0:print('短期期限計算',h,i+1,'/',n,flush=True)
    peer,available,pool=peer_means(values[:,:,0],quality,arrays['eligible'],arrays['feasible'],cells)
    stock=events.stock_index.to_numpy(int);session=events.signal_session.to_numpy(int)
    end=session+h+1;dates=np.full(len(events),np.datetime64('NaT'),dtype='datetime64[ns]');enough=end<d;dates[enough]=days.to_numpy()[end[enough]]
    out=pd.DataFrame(dict(event_id=events.event_id.to_numpy(np.uint32),horizon_date=dates,net_return=values[stock,session,0],
        mae=values[stock,session,1],mfe=values[stock,session,2],return_valid=(quality[stock,session]&1)>0,path_valid=(quality[stock,session]&2)>0,
        peer_return=peer[stock,session],peer_valid_size=available[stock,session],peer_pool_size=pool[stock,session]))
    out.to_parquet(file,index=False,compression='zstd')
    write_json(marker,dict(status='calculated',horizon=h,events=len(out),source_events_sha256=digest(SOURCE/'events.parquet'),
        regression_21_rows=parity,seconds=time.perf_counter()-started,hashes={file.name:digest(file)}))


def enrich(h,events,days,arrays,bench):
    result=pd.read_parquet(OUTPUT/f'outcomes_{h}.parquet');f=events.merge(result,on='event_id',validate='one_to_one',sort=False)
    stock=f.stock_index.to_numpy(int);session=f.signal_session.to_numpy(int)
    f['purchase_feasible']=arrays['feasible'][stock,session];f['quantity']=arrays['quantity'][stock,session]
    for key in ['all_country','topix']:
        b=bench[key];future=b.shift(-h-1)/b.shift(-1)-1
        f[key+'_return']=future.to_numpy()[session]
    f['excess_fund']=f.net_return-f.all_country_return;f['excess_topix']=f.net_return-f.topix_return
    f['horizon']=h
    return f


def run():
    started=time.perf_counter();state=initialize();tickers,days,arrays,cells,bench,settings,events=inputs()
    raw=read_pickle(PREPARED);execution=raw[0]
    if set(execution)!=set(tickers):raise ValueError('価格と買いマスクの銘柄集合不一致')
    for h in HORIZONS:calculate_horizon(h,execution,tickers,days,arrays,cells,bench,events)
    del raw,execution;gc.collect()
    primary=[];endpoints=[];annual=[];stock_rows=[];exclusions=[];daily=[];benchmark_rows=[]
    for h in HORIZONS:
        f=enrich(h,events,days,arrays,bench);members=f.membership.to_numpy()
        complete=f.return_valid&f.path_valid&f.purchase_feasible
        for i,setting in enumerate(settings):
            selected=(members&(1<<i))!=0;sid=setting['setting_id']
            for period in PERIODS:
                scope=period_mask(f,period).to_numpy();candidate=selected&scope
                counts=dict(candidates=int(candidate.sum()),purchase_infeasible=int((candidate&~f.purchase_feasible.to_numpy()).sum()),
                    invalid_endpoint=int((candidate&~f.return_valid.to_numpy()).sum()),invalid_path=int((candidate&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()))
                for sample,valid,rows in [('purchasable_complete_path',complete.to_numpy(),primary),('all_endpoint',f.return_valid.to_numpy(),endpoints)]:
                    rows.append(dict(setting_id=sid,name=setting['name'],horizon=h,period=period,sample=sample,**counts,**summarize(f,candidate&valid)))
            for year in range(2019,2026):
                m=selected&complete.to_numpy()&f.entry_date.dt.year.eq(year).to_numpy()&f.horizon_date.dt.year.eq(year).to_numpy()
                annual.append(dict(setting_id=sid,name=setting['name'],horizon=h,entry_year=year,**summarize(f,m)))
            g=f.loc[selected&complete.to_numpy()].copy()
            for ticker,group in g.groupby('ticker'):
                stock_rows.append(dict(setting_id=sid,horizon=h,ticker=ticker,count=len(group),sum_returns=group.net_return.sum(),
                    mean_return=group.net_return.mean(),positive_count=int(group.net_return.gt(0).sum()),mean_mae=group.mae.mean()))
            for date,group in g.groupby('entry_date'):
                daily.append(dict(setting_id=sid,horizon=h,entry_date=date,count=len(group),net_return=group.net_return.mean(),
                    excess_fund=group.excess_fund.mean(),excess_topix=group.excess_topix.mean(),mae=group.mae.mean()))
            exclusions.append(dict(setting_id=sid,horizon=h,signals=int(selected.sum()),future_insufficient=int((selected&f.horizon_date.isna().to_numpy()).sum()),
                purchase_infeasible=int((selected&~f.purchase_feasible.to_numpy()).sum()),invalid_endpoint=int((selected&f.horizon_date.notna().to_numpy()&~f.return_valid.to_numpy()).sum()),
                invalid_path=int((selected&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()),valid=int((selected&complete.to_numpy()).sum()),
                unmatched=int((selected&complete.to_numpy()&f.peer_return.isna().to_numpy()).sum()),
                lot_candidates=int((selected&complete.to_numpy()&f.quantity.eq(100).to_numpy()).sum()),s_candidates=int((selected&complete.to_numpy()&f.quantity.between(1,99).to_numpy()).sum())))
        for s,date in enumerate(days):
            e=s+h+1
            benchmark_rows.append(dict(horizon=h,signal_date=date,entry_date=days[s+1] if s+1<len(days) else pd.NaT,
                horizon_date=days[e] if e<len(days) else pd.NaT,all_country_return=bench.all_country.iloc[e]/bench.all_country.iloc[s+1]-1 if e<len(days) else np.nan,
                topix_return=bench.topix.iloc[e]/bench.topix.iloc[s+1]-1 if e<len(days) else np.nan))
        print('短期集計',h,'営業日',flush=True);del f,g;gc.collect()
    summary=pd.DataFrame(primary);rank=summary.sort_values(['period','horizon','day_return'],ascending=[True,True,False]).copy()
    rank['rank']=rank.groupby(['period','horizon']).day_return.rank(ascending=False,method='min').astype(int)
    stability=[]
    for sid,g in summary.groupby('setting_id'):
        for h,group in g.groupby('horizon'):
            sub=group[group.period.ne('all')]
            stability.append(dict(setting_id=sid,name=group.name.iloc[0] if 'name' in group else sid,horizon=h,
                positive_periods=int(sub.day_return.gt(0).sum()),beats_fund_periods=int(sub.day_excess_fund.gt(0).sum()),
                beats_peers_periods=int(sub.day_excess_peer.gt(0).sum()),worst_excess_fund=sub.day_excess_fund.min(),worst_excess_peer=sub.day_excess_peer.min(),
                all_supported=bool(~sub.insufficient_sample.any())))
    if len(summary)!=112 or len(endpoints)!=112 or len(annual)!=196:raise ArithmeticError('基本件数不一致')
    for name,rows in [('summary',summary),('endpoint_summary',pd.DataFrame(endpoints)),('ranking',rank),('annual',pd.DataFrame(annual)),
        ('stock_contributions',pd.DataFrame(stock_rows)),('daily_means',pd.DataFrame(daily)),('exclusions',pd.DataFrame(exclusions)),
        ('benchmarks',pd.DataFrame(benchmark_rows)),('stability',pd.DataFrame(stability))]:rows.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-started,main_comparisons=112,endpoint_comparisons=112)
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'code' not in p.relative_to(OUTPUT).parts and p.name not in ('run.json','completion.json')}
    write_json(OUTPUT/'run.json',state)
    print('112基本比較・補足・年別/銘柄別保存完了。独立照合待ち。',flush=True)

if __name__=='__main__':run()
