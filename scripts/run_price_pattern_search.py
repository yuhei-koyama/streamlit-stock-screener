"""承認済みの価格形状24設定。原本を参照し、新候補の不足期限だけ追加保存。"""
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_after_tax_search import read_pickle
from scripts.run_short_horizon_diagnosis import SOURCE,PREPARED,write_json
from scripts.run_exit_ef_comparison import verify_files
from scripts.run_entry_horizon_diagnosis import horizon_outcomes
from stock_screener.price_pattern_search import HORIZONS,PERIODS,settings,features,signal,select
from stock_screener.trading_calendar import validate_execution_calendar
from stock_screener.exploratory_data import digest

SHORT=ROOT/'artifacts/short-horizon-diagnosis-20261124-01'
OUTPUT=ROOT/'artifacts/price-pattern-search-20261124-01'


def initialize():
    for folder in (SOURCE,SHORT):
        c=json.loads((folder/'completion.json').read_text(encoding='utf-8'))
        if c['status']!='completed_and_reviewed':raise ValueError('再利用元が未完了')
        verify_files(folder,c['hashes'])
    previous=json.loads((SOURCE/'preparation.json').read_text(encoding='utf-8'))
    verify_files(ROOT,previous['identity']['inputs'])
    files=[PREPARED,PREPARED.with_suffix('.json'),ROOT/'data/screener/calendar.json',
           *[p for p in SOURCE.rglob('*') if p.is_file() and ('arrays' in p.parts or p.name in ('tickers.csv','days.csv','benchmarks.csv','events.parquet','completion.json','preparation.json'))],
           SHORT/'completion.json',SHORT/'outcomes_5.parquet',SHORT/'outcomes_10.parquet']
    code=[Path(__file__),ROOT/'stock_screener/price_pattern_search.py',ROOT/'stock_screener/volatility.py',
          ROOT/'docs/specs/price-pattern-search-v1.md',ROOT/'tests/test_price_pattern_search.py',
          ROOT/'scripts/run_entry_horizon_diagnosis.py',ROOT/'stock_screener/entry_exit_diagnosis.py',
          ROOT/'stock_screener/trading_calendar.py',ROOT/'scripts/run_after_tax_search.py',ROOT/'scripts/run_exit_ef_comparison.py']
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},code={str(p.relative_to(ROOT)):digest(p) for p in code},
                   settings=settings(),horizons=HORIZONS,periods=PERIODS,python=sys.version,numpy=np.__version__,pandas=pd.__version__)))
    OUTPUT.mkdir(exist_ok=True,parents=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('入力/コード変更または完了。新作業先が必要')
        return state
    state=dict(status='running',identity=identity,environment='local',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(OUTPUT/'run.json',state)
    for n in identity['code']:
        target=OUTPUT/'code'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target)
    shutil.copy2(ROOT/'docs/specs/price-pattern-search-v1.md',OUTPUT/'specification.md')
    write_json(OUTPUT/'approval.json',dict(call='call_2cf206b8dc0a48598cd7af2d6c3077a5',answers=['24設定を承認','全期間選択も追加','実装・診断・照合・保存を承認'],new_downloads=0,price_corrections=0,ui_changes=0,capital_backtests=0))
    pd.DataFrame(settings()).to_csv(OUTPUT/'settings.csv',index=False)
    return state


def metadata():
    tickers=pd.read_csv(SOURCE/'tickers.csv').ticker.tolist()
    days=pd.DatetimeIndex(pd.read_csv(SOURCE/'days.csv',parse_dates=['date']).date)
    bench=pd.read_csv(SOURCE/'benchmarks.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    arrays={k:np.load(SOURCE/'arrays'/f'{k}.npy',mmap_mode='r') for k in ('eligible','feasible','quantity','outcomes','quality')}
    if len(tickers)!=3641 or not days.equals(bench.index):raise ValueError('対象または日付不一致')
    return tickers,days,bench,arrays


def prepare(prices,reference,grid,tickers,days,arrays):
    marker=OUTPUT/'signals.json'
    if marker.exists():
        saved=json.loads(marker.read_text(encoding='utf-8'));verify_files(OUTPUT,saved['hashes'])
        return pd.read_parquet(OUTPUT/'events.parquet')
    masks=np.zeros((len(tickers),24,len(days)),bool);readiness=np.zeros_like(masks)
    for i,ticker in enumerate(tickers):
        f=features(prices[ticker].reindex(grid),reference)
        for j,s in enumerate(settings()):
            ready,buy=signal(f,s);readiness[i,j]=ready.reindex(days).to_numpy()&arrays['eligible'][i]
            masks[i,j]=buy.reindex(days).to_numpy()&arrays['eligible'][i]
        if (i+1)%500==0:print('24形状の判定',i+1,'/',len(tickers),flush=True)
    stock,session=np.where(masks.any(axis=1));membership=np.zeros(len(stock),np.uint32)
    for j in range(24):membership|=masks[stock,j,session].astype(np.uint32)<<j
    events=pd.DataFrame(dict(event_id=stock*len(days)+session,stock_index=stock,signal_session=session,membership=membership,
        ticker=np.asarray(tickers)[stock],signal_date=days.to_numpy()[session]))
    nextdate=np.full(len(session),np.datetime64('NaT'),dtype='datetime64[ns]');valid=session+1<len(days);nextdate[valid]=days.to_numpy()[session[valid]+1]
    events['entry_date']=nextdate;events.to_parquet(OUTPUT/'events.parquet',index=False,compression='zstd')
    np.savez_compressed(OUTPUT/'signals.npz',masks=masks,ready=readiness)
    write_json(marker,dict(status='prepared',events=len(events),hashes={n:digest(OUTPUT/n) for n in ('events.parquet','signals.npz')}))
    return events


def outcomes(h,execution,tickers,days,bench,arrays,events):
    marker=OUTPUT/f'horizon_{h}.json'
    if marker.exists():verify_files(OUTPUT,json.loads(marker.read_text(encoding='utf-8'))['hashes']);return
    stock=events.stock_index.to_numpy(int);session=events.signal_session.to_numpy(int)
    values=np.full((len(events),3),np.nan);quality=np.zeros(len(events),np.uint8);reused=np.zeros(len(events),bool)
    if h in (21,63):
        k=(21,63,126).index(h);values[:]=arrays['outcomes'][stock,k,session];quality[:]=arrays['quality'][stock,k,session];reused[:]=True
    else:
        oldevent=pd.read_parquet(SOURCE/'events.parquet',columns=['event_id','stock_index','signal_session'])
        old=pd.read_parquet(SHORT/f'outcomes_{h}.parquet').merge(oldevent,on='event_id',validate='one_to_one')
        index=pd.Index(old.stock_index.to_numpy()*len(days)+old.signal_session.to_numpy()).get_indexer(events.event_id)
        reused=index>=0;rows=old.iloc[index[reused]]
        values[reused]=rows[['net_return','mae','mfe']].to_numpy();quality[reused]=rows.return_valid.to_numpy(np.uint8)+2*rows.path_valid.to_numpy(np.uint8)
        for i in np.unique(stock[~reused]):
            target=np.flatnonzero((stock==i)&~reused)
            new=horizon_outcomes(execution[tickers[i]],days,bench.all_country,h)
            values[target]=new[['net_return','mae','mfe']].to_numpy()[session[target]]
            quality[target]=(new.return_valid.to_numpy(np.uint8)+2*new.path_valid.to_numpy(np.uint8))[session[target]]
        # 保存するのは新しい候補分だけ。旧結果は元ファイルから参照する。
        pd.DataFrame(dict(event_id=events.event_id[~reused],net_return=values[~reused,0],mae=values[~reused,1],mfe=values[~reused,2],quality=quality[~reused])).to_parquet(OUTPUT/f'new_outcomes_{h}.parquet',index=False,compression='zstd')
    pd.DataFrame(dict(event_id=events.event_id,reused=reused)).to_parquet(OUTPUT/f'outcome_links_{h}.parquet',index=False,compression='zstd')
    files=[OUTPUT/f'outcome_links_{h}.parquet']+([OUTPUT/f'new_outcomes_{h}.parquet'] if h in (5,10) else [])
    write_json(marker,dict(status='prepared',horizon=h,reused=int(reused.sum()),new=int((~reused).sum()),hashes={p.name:digest(p) for p in files}))
    print('期限の参照/不足分計算',h,'既存',int(reused.sum()),'新規',int((~reused).sum()),flush=True)


def frame(h,events,days,bench,arrays):
    stock=events.stock_index.to_numpy(int);session=events.signal_session.to_numpy(int)
    if h in (21,63):
        k=(21,63,126).index(h);v=arrays['outcomes'][stock,k,session];q=arrays['quality'][stock,k,session]
    else:
        oldevent=pd.read_parquet(SOURCE/'events.parquet',columns=['event_id','stock_index','signal_session'])
        old=pd.read_parquet(SHORT/f'outcomes_{h}.parquet').merge(oldevent,on='event_id',validate='one_to_one')
        old['quality']=old.return_valid.to_numpy(np.uint8)+2*old.path_valid.to_numpy(np.uint8)
        old['key']=old.stock_index.to_numpy()*len(days)+old.signal_session.to_numpy()
        new=pd.read_parquet(OUTPUT/f'new_outcomes_{h}.parquet').rename(columns={'event_id':'key'})
        v=pd.concat([old[['key','net_return','mae','mfe','quality']],new]).set_index('key').reindex(events.event_id)
        if v.quality.isna().any():raise ValueError('期限データ参照欠落')
        q=v.quality.to_numpy(np.uint8);v=v[['net_return','mae','mfe']].to_numpy(float)
    result=events.copy();end=session+h+1;enough=end<len(days)
    dates=np.full(len(events),np.datetime64('NaT'),dtype='datetime64[ns]');dates[enough]=days.to_numpy()[end[enough]]
    result['horizon_date']=dates;result['horizon']=h
    result[['net_return','mae','mfe']]=v;result['return_valid']=(q&1)>0;result['path_valid']=(q&2)>0
    result['purchase_feasible']=arrays['feasible'][stock,session];result['quantity']=arrays['quantity'][stock,session]
    for col in ('all_country','topix'):
        values=(bench[col].shift(-h-1)/bench[col].shift(-1)-1).to_numpy()[session]
        result[col+'_return']=values;result['excess_'+('fund' if col=='all_country' else 'topix')]=result.net_return-values
    return result


def score(f,mask):
    g=f.loc[mask];d=g.groupby('entry_date')[['net_return','excess_fund','excess_topix']].mean()
    positive=g.groupby('ticker').net_return.sum().clip(lower=0).sort_values(ascending=False)
    return dict(valid=len(g),tickers=g.ticker.nunique(),entry_dates=g.entry_date.nunique(),day_return=d.net_return.mean(),
        day_excess_fund=d.excess_fund.mean(),day_excess_topix=d.excess_topix.mean(),mean_return=g.net_return.mean(),median_return=g.net_return.median(),
        positive_rate=g.net_return.gt(0).mean() if len(g) else np.nan,mean_mae=g.mae.mean(),mae_p05=g.mae.quantile(.05),mean_mfe=g.mfe.mean(),
        lot_count=int(g.quantity.eq(100).sum()),s_count=int(g.quantity.between(1,99).sum()),top5_profit_share=positive.head(5).sum()/positive.sum() if positive.sum()>0 else np.nan)


def period_mask(f,p):
    lo,hi=PERIODS[p];return (f.entry_date.between(lo,hi)&f.horizon_date.le(hi)).to_numpy()


def aggregate(events,days,bench,arrays,periods):
    summary=[];annual=[];stocks=[];daily=[];excluded=[]
    for h in HORIZONS:
        f=frame(h,events,days,bench,arrays);valid=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy()
        for j,s in enumerate(settings()):
            mask=(f.membership.to_numpy()&(1<<j))!=0
            for p in periods:
                chosen=mask&period_mask(f,p)
                summary.append(dict(setting_id=s['setting_id'],family=s['family'],horizon=h,period=p,candidates=int(chosen.sum()),**score(f,chosen&valid)))
            if 'all' not in periods:continue
            for year in range(2019,2026):
                m=mask&valid&f.entry_date.dt.year.eq(year).to_numpy()&f.horizon_date.dt.year.eq(year).to_numpy()
                annual.append(dict(setting_id=s['setting_id'],horizon=h,year=year,**score(f,m)))
            g=f.loc[mask&valid]
            for t,v in g.groupby('ticker'):
                stocks.append(dict(setting_id=s['setting_id'],horizon=h,ticker=t,count=len(v),sum_returns=v.net_return.sum(),mean_mae=v.mae.mean()))
            for date,v in g.groupby('entry_date'):
                daily.append(dict(setting_id=s['setting_id'],horizon=h,entry_date=date,count=len(v),net_return=v.net_return.mean(),excess_fund=v.excess_fund.mean(),excess_topix=v.excess_topix.mean(),mae=v.mae.mean()))
            excluded.append(dict(setting_id=s['setting_id'],horizon=h,signals=int(mask.sum()),future_insufficient=int((mask&f.horizon_date.isna().to_numpy()).sum()),
                purchase_infeasible=int((mask&~f.purchase_feasible.to_numpy()).sum()),invalid_endpoint=int((mask&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum()),
                invalid_path=int((mask&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()),valid=int((mask&valid).sum())))
        print('価格形状の集計',list(periods),h,flush=True)
    return pd.DataFrame(summary),dict(annual=pd.DataFrame(annual),stock_contributions=pd.DataFrame(stocks),daily_means=pd.DataFrame(daily),exclusions=pd.DataFrame(excluded))


def run():
    start=time.perf_counter();state=initialize();tickers,days,bench,arrays=metadata()
    execution,prices,turnover,calendar,*_=read_pickle(PREPARED)
    validate_execution_calendar(execution,prices,calendar)
    if set(execution)!=set(tickers):raise ValueError('価格の固定対象不一致')
    grid=calendar[(calendar>='2017-01-01')&(calendar<='2025-12-30')]
    reference=prices['1306.T'].Close.reindex(grid)
    if reference.isna().any():raise ValueError('RS参照価格欠損')
    events=prepare(prices,reference,grid,tickers,days,arrays)
    del prices,turnover;gc.collect()
    for h in HORIZONS:outcomes(h,execution,tickers,days,bench,arrays,events)
    del execution;gc.collect()
    early,_=aggregate(events,days,bench,arrays,('train','validation'))
    early.to_csv(OUTPUT/'early_summary.csv',index=False,float_format='%.17g')
    staged=select(early);staged['frozen_at']=pd.Timestamp.now(tz='Asia/Tokyo').isoformat()
    write_json(OUTPUT/'staged-selection.json',staged)
    summary,extra=aggregate(events,days,bench,arrays,tuple(PERIODS))
    summary.to_csv(OUTPUT/'summary.csv',index=False,float_format='%.17g')
    full=select(summary,True);full['frozen_at']=pd.Timestamp.now(tz='Asia/Tokyo').isoformat();write_json(OUTPUT/'full-selection.json',full)
    if len(summary)!=384:raise ArithmeticError('384基本比較と不一致')
    for name,df in extra.items():df.to_csv(OUTPUT/(name+'.csv'),index=False,float_format='%.17g')
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-start,events=len(events),main_comparisons=len(summary))
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'code' not in p.relative_to(OUTPUT).parts and p.name not in ('run.json','completion.json')}
    write_json(OUTPUT/'run.json',state)
    print('24設定・384比較の計算保存完了。独立照合待ち。',flush=True)


if __name__=='__main__':run()
