"""短期期限の全原価格・自己除外相手・112主/補足・年別等を独立照合。"""
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_short_horizon_diagnosis import OUTPUT,SOURCE,PREPARED,inputs,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.short_horizon import HORIZONS,PERIODS
from stock_screener.exploratory_data import digest


def check(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True):raise ArithmeticError('短期診断の独立照合不一致 '+str((a,b)))


def read(name):return pd.read_csv(OUTPUT/(name+'.csv'),float_precision='round_trip')


def direct(raw,buy,sell,h):
    """日付位置から端点を参照し、高安/取引可能性は明示した窓配列を使う。"""
    n=len(raw);length=h+1;count=max(0,n-length);out=np.full((n,3),np.nan);q=np.zeros(n,np.uint8)
    valid=np.isfinite(raw).all(axis=1)&(raw>0).all(axis=1)
    if count:
        start=np.arange(1,count+1);end=start+h
        opening=raw[start,0]*1.0005
        out[:count,0]=raw[end,3]*.9995/opening-1
        high=np.lib.stride_tricks.sliding_window_view(raw[:,1],length)[start]
        low=np.lib.stride_tricks.sliding_window_view(raw[:,2],length)[start]
        out[:count,1]=np.minimum(low.min(axis=1)/opening-1,0)
        out[:count,2]=np.maximum(high.max(axis=1)/opening-1,0)
        endpoint=valid[start]&buy[start]&valid[end]&sell[end]
        path=np.lib.stride_tricks.sliding_window_view(valid&buy&sell,length)[start].all(axis=1)
        q[:count]=endpoint.astype(np.uint8)+2*path.astype(np.uint8)
    return out,q


def peers(returned,quality,arrays,cells,stock,session):
    d=returned.shape[1];mean=np.full(len(stock),np.nan);available=np.zeros(len(stock),int);poolsize=np.zeros(len(stock),int)
    for s in range(d):
        c=np.asarray(cells[:,s]);pool=arrays['eligible'][:,s]&(c>=0)
        valid=pool&(quality[:,s]==3)&arrays['feasible'][:,s]&np.isfinite(returned[:,s])
        count=np.bincount(c[valid],minlength=125);sums=np.bincount(c[valid],weights=returned[valid,s],minlength=125)
        total=np.bincount(c[pool],minlength=125)
        positions=np.flatnonzero(session==s);targets=stock[positions]
        for p,t in zip(positions,targets):
            if not pool[t]:continue
            cell=c[t];poolsize[p]=total[cell]-1;available[p]=count[cell]-int(valid[t])
            if valid[t] and available[p]>0:mean[p]=(sums[cell]-returned[t,s])/available[p]
    return mean,available,poolsize


def balanced(values,dates):
    if not len(values):return np.nan
    _,inverse,count=np.unique(dates,return_inverse=True,return_counts=True)
    return float(np.sum(values/count[inverse])/len(count))


def summary_fields(frame,mask):
    g=frame.loc[mask];r=g.net_return.to_numpy();dates=g.entry_date.to_numpy();path=g[g.path_valid]
    p=g[g.peer_return.notna()];pdts=p.entry_date.to_numpy()
    total=g.groupby('ticker').net_return.sum().to_numpy();positive=np.clip(total,0,None)
    return dict(valid=len(g),tickers=g.ticker.nunique(),entry_dates=g.entry_date.nunique(),mean_return=np.mean(r) if len(r) else np.nan,
        median_return=np.median(r) if len(r) else np.nan,positive_rate=np.mean(r>0) if len(r) else np.nan,
        day_return=balanced(r,dates),day_excess_fund=balanced(g.excess_fund.to_numpy(),dates),day_excess_topix=balanced(g.excess_topix.to_numpy(),dates),
        day_positive_rate=balanced((r>0).astype(float),dates),gross_return=balanced((1+r)*1.0005/.9995-1,dates),
        mean_mae=path.mae.mean(),mae_p05=path.mae.quantile(.05),mean_mfe=path.mfe.mean(),mean_excess_fund=g.excess_fund.mean(),mean_excess_topix=g.excess_topix.mean(),
        pairs=len(p),pair_dates=p.entry_date.nunique(),day_target_paired=balanced(p.net_return.to_numpy(),pdts),day_peer=balanced(p.peer_return.to_numpy(),pdts),
        day_excess_peer=balanced((p.net_return-p.peer_return).to_numpy(),pdts),unmatched=len(g)-len(p),
        mean_peer_pool_size=g.peer_pool_size.mean(),mean_peer_valid_size=g.peer_valid_size.mean(),
        top5_positive_ticker_share=np.sort(positive)[-5:].sum()/positive.sum() if positive.sum()>0 else np.nan,
        sum_positive_100k=np.clip(r,0,None).sum()*1e5,sum_negative_100k=np.clip(r,None,0).sum()*1e5,
        insufficient_sample=bool(len(g)<30 or g.entry_date.nunique()<20))


def check_fields(row,fields):
    columns=[k for k in fields if k!='insufficient_sample']
    check(np.array([row[k] for k in columns],float),np.array([fields[k] for k in columns],float))
    if row['insufficient_sample']!=fields['insufficient_sample']:raise ArithmeticError('少標本区分不一致')


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_review_pending':raise ValueError('計算保存完了が必要')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    folder=OUTPUT/'review-code/scripts';folder.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),folder/Path(__file__).name)
    tickers,days,arrays,cells,bench,settings,events=inputs();raw=read_pickle(PREPARED);execution=raw[0]
    stock=events.stock_index.to_numpy(int);session=events.signal_session.to_numpy(int)
    summary=read('summary');endpoint=read('endpoint_summary');annual=read('annual');stocks=read('stock_contributions');daily=read('daily_means')
    exclusions=read('exclusions');benchmarks=read('benchmarks');ranking=read('ranking');stability=read('stability')
    if len(summary)!=112 or len(endpoint)!=112 or len(annual)!=196:raise ArithmeticError('集計件数不一致')
    checks=[];price_rows=bridge_rows=peer_rows=stock_rows=daily_rows=0
    for h in HORIZONS:
        values=np.full((len(tickers),len(days),3),np.nan);quality=np.zeros((len(tickers),len(days)),np.uint8)
        for i,ticker in enumerate(tickers):
            frame=execution[ticker].reindex(days);a=frame[['Open','High','Low','Close','Volume']].to_numpy(float)
            buy=frame.CanBuy.eq(True).to_numpy() if 'CanBuy' in frame else np.ones(len(days),bool)
            sell=frame.CanSell.eq(True).to_numpy() if 'CanSell' in frame else np.ones(len(days),bool)
            v,q=direct(a,buy,sell,h);values[i]=v;quality[i]=q;price_rows+=len(days)
            if h==1:
                old,oq=direct(a,buy,sell,21);check(old,arrays['outcomes'][i,0]);np.testing.assert_array_equal(oq,arrays['quality'][i,0]);bridge_rows+=len(days)
            if (i+1)%1000==0:print('原価格・全期限窓照合準備',h,i+1,'/',len(tickers),flush=True)
        saved=pd.read_parquet(OUTPUT/f'outcomes_{h}.parquet')
        np.testing.assert_array_equal(saved.event_id,events.event_id)
        check(saved[['net_return','mae','mfe']].to_numpy(),values[stock,session])
        np.testing.assert_array_equal(saved.return_valid,(quality[stock,session]&1)>0);np.testing.assert_array_equal(saved.path_valid,(quality[stock,session]&2)>0)
        end=session+1+h;dates=np.full(len(session),np.datetime64('NaT','ns'),dtype='datetime64[ns]');enough=end<len(days);dates[enough]=days.to_numpy()[end[enough]]
        np.testing.assert_array_equal(saved.horizon_date.to_numpy(),dates)
        peer,available,pool=peers(values[:,:,0],quality,arrays,cells,stock,session)
        check(saved.peer_return,peer);np.testing.assert_array_equal(saved.peer_valid_size,available);np.testing.assert_array_equal(saved.peer_pool_size,pool);peer_rows+=len(saved)
        f=events.copy()
        for c in saved.columns:
            if c!='event_id':f[c]=saved[c].to_numpy()
        f['purchase_feasible']=arrays['feasible'][stock,session];f['quantity']=arrays['quantity'][stock,session]
        for name in ['all_country','topix']:
            result=np.full(len(session),np.nan);b=bench[name].to_numpy();result[enough]=b[end[enough]]/b[session[enough]+1]-1
            f[name+'_return']=result
        f['excess_fund']=f.net_return-f.all_country_return;f['excess_topix']=f.net_return-f.topix_return
        b=benchmarks[benchmarks.horizon.eq(h)]
        if len(b)!=len(days):raise ArithmeticError('比較指数日付欠落')
        for i,r in enumerate(b.itertuples()):
            start=i+1;finish=start+h
            if pd.Timestamp(r.signal_date)!=days[i]:raise ArithmeticError('比較指数の日付違い')
            if start<len(days) and pd.Timestamp(r.entry_date)!=days[start]:raise ArithmeticError('比較指数の購入日違い')
            if finish<len(days):
                if pd.Timestamp(r.horizon_date)!=days[finish]:raise ArithmeticError('比較指数の期限違い')
                check([r.all_country_return,r.topix_return],[bench.all_country.iloc[finish]/bench.all_country.iloc[start]-1,bench.topix.iloc[finish]/bench.topix.iloc[start]-1])
            elif not pd.isna(r.horizon_date):raise ArithmeticError('比較指数の未来日を生成した')
        complete=f.return_valid&f.path_valid&f.purchase_feasible;members=f.membership.to_numpy()
        for j,setting in enumerate(settings):
            selected=(members&(1<<j))!=0;sid=setting['setting_id']
            for period,(lo,hi) in PERIODS.items():
                scope=(f.entry_date.ge(lo)&f.entry_date.le(hi)&f.horizon_date.le(hi)).to_numpy();candidate=selected&scope
                for sample,frame,valid in [('purchasable_complete_path',summary,complete.to_numpy()),('all_endpoint',endpoint,f.return_valid.to_numpy())]:
                    r=frame[frame.setting_id.eq(sid)&frame.horizon.eq(h)&frame.period.eq(period)]
                    if len(r)!=1:raise ArithmeticError('主/補足行の重複欠落')
                    r=r.iloc[0];check_fields(r,summary_fields(f,candidate&valid))
                    check(r[['candidates','purchase_infeasible','invalid_endpoint','invalid_path']].to_numpy(float),
                        [candidate.sum(),(candidate&~f.purchase_feasible.to_numpy()).sum(),(candidate&~f.return_valid.to_numpy()).sum(),(candidate&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()])
                    checks.append(dict(setting_id=sid,horizon=h,period=period,sample=sample,valid=int((candidate&valid).sum()),status='passed'))
            for year in range(2019,2026):
                mask=selected&complete.to_numpy()&f.entry_date.dt.year.eq(year).to_numpy()&f.horizon_date.dt.year.eq(year).to_numpy()
                r=annual[annual.setting_id.eq(sid)&annual.horizon.eq(h)&annual.entry_year.eq(year)]
                if len(r)!=1:raise ArithmeticError('年別の重複欠落')
                check_fields(r.iloc[0],summary_fields(f,mask))
            g=f.loc[selected&complete.to_numpy()]
            saved_stocks=stocks[stocks.setting_id.eq(sid)&stocks.horizon.eq(h)].set_index('ticker')
            if len(saved_stocks)!=g.ticker.nunique():raise ArithmeticError('銘柄別の欠落')
            for ticker,group in g.groupby('ticker'):
                r=saved_stocks.loc[ticker];check(r[['count','sum_returns','mean_return','positive_count','mean_mae']].to_numpy(float),
                    [len(group),group.net_return.sum(),group.net_return.mean(),group.net_return.gt(0).sum(),group.mae.mean()]);stock_rows+=1
            saved_daily=daily[daily.setting_id.eq(sid)&daily.horizon.eq(h)].copy();saved_daily['entry_date']=pd.to_datetime(saved_daily.entry_date);saved_daily=saved_daily.set_index('entry_date')
            if len(saved_daily)!=g.entry_date.nunique():raise ArithmeticError('日次平均の欠落')
            for date,group in g.groupby('entry_date'):
                r=saved_daily.loc[date];check(r[['count','net_return','excess_fund','excess_topix','mae']].to_numpy(float),
                    [len(group),group.net_return.mean(),group.excess_fund.mean(),group.excess_topix.mean(),group.mae.mean()]);daily_rows+=1
            r=exclusions[exclusions.setting_id.eq(sid)&exclusions.horizon.eq(h)].iloc[0]
            check(r[['signals','future_insufficient','purchase_infeasible','invalid_endpoint','invalid_path','valid','unmatched','lot_candidates','s_candidates']].to_numpy(float),
                [selected.sum(),(selected&f.horizon_date.isna().to_numpy()).sum(),(selected&~f.purchase_feasible.to_numpy()).sum(),
                (selected&f.horizon_date.notna().to_numpy()&~f.return_valid.to_numpy()).sum(),(selected&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum(),
                len(g),g.peer_return.isna().sum(),g.quantity.eq(100).sum(),g.quantity.between(1,99).sum()])
        print('全原価格・相手・主/補足・年次/銘柄の照合',h,flush=True)
        del f,values,quality,peer;gc.collect()
    for (period,h),g in ranking.groupby(['period','horizon']):
        check(g['rank'],g.day_return.rank(ascending=False,method='min'))
    for r in stability.itertuples():
        sub=summary[summary.setting_id.eq(r.setting_id)&summary.horizon.eq(r.horizon)&summary.period.ne('all')]
        check([r.positive_periods,r.beats_fund_periods,r.beats_peers_periods,r.worst_excess_fund,r.worst_excess_peer],
            [sub.day_return.gt(0).sum(),sub.day_excess_fund.gt(0).sum(),sub.day_excess_peer.gt(0).sum(),sub.day_excess_fund.min(),sub.day_excess_peer.min()])
        if r.all_supported!=bool(not sub.insufficient_sample.any()):raise ArithmeticError('安定性の支持件数不一致')
    pd.DataFrame(checks).to_csv(OUTPUT/'independent_checks.csv',index=False)
    write_json(OUTPUT/'independent-review.json',dict(status='passed',new_horizon_price_rows=price_rows,bridge_21_price_rows=bridge_rows,
        peer_event_rows=peer_rows,summary_rows=len(checks),annual_rows=len(annual),stock_rows=stock_rows,daily_rows=daily_rows,
        seconds=time.perf_counter()-started,code_sha256=digest(Path(__file__))))
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state)
    print('短期4期限の全価格・自己除外・全集計の独立照合成功',flush=True)

if __name__=='__main__':run()
