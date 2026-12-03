"""保存シグナル・全候補価格経路・選定を別式で独立照合する。"""
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_price_pattern_search import OUTPUT,SOURCE,PREPARED,SHORT,metadata,frame,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.price_pattern_search import HORIZONS,PERIODS,settings
from stock_screener.exploratory_data import digest


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True)


def shift(x,n):
    out=np.full(len(x),np.nan);out[n:]=x[:-n];return out


def rolling(x,n,op):
    out=np.full(len(x),np.nan)
    if len(x)>=n:
        windows=np.lib.stride_tricks.sliding_window_view(x,n)
        with np.errstate(invalid='ignore'):
            values={'mean':np.mean,'max':np.max,'min':np.min,'median':np.median}[op](windows,axis=1)
        out[n-1:]=values
    return out


def direct_features(prices,reference):
    raw=prices[['Open','High','Low','Close','Volume']].to_numpy(float).copy()
    valid=np.isfinite(raw).all(axis=1)&(raw>0).all(axis=1);raw[~valid]=np.nan
    _,hi,lo,c,v=raw.T;prev=shift(c,1);n=len(c)
    tr=np.fmax(hi-lo,np.fmax(abs(hi-prev),abs(lo-prev)))
    atr=np.full(n,np.nan);seed=[];last=None
    for k in range(n):
        if not np.isfinite(c[k]):seed=[];last=None
        elif last is None:
            seed.append(tr[k])
            if len(seed)==14:last=sum(seed)/14;atr[k]=last
        else:last=(13*last+tr[k])/14;atr[k]=last
    sma20=rolling(c,20,'mean');sma200=rolling(c,200,'mean')
    r=reference.to_numpy(float).copy();r[~np.isfinite(r)|(r<=0)]=np.nan
    good5=rolling(np.isfinite(c).astype(float),6,'min')==1
    good20=(rolling(np.isfinite(c).astype(float),21,'min')==1)&(rolling(np.isfinite(r).astype(float),21,'min')==1)
    with np.errstate(divide='ignore',invalid='ignore'):
        ret=np.where(good5,c/shift(c,5)-1,np.nan)
        relative=np.where(good20,c/shift(c,20)-r/shift(r,20),np.nan)
        pos=np.where(hi>lo,(c-lo)/(hi-lo),np.nan)
        vol=v/rolling(shift(v,1),20,'mean')
        median=rolling(shift(atr,1),20,'median');atr_ratio=np.where(median>0,atr/median,np.nan)
    touch=np.where(np.isfinite(sma20)&np.isfinite(c),((lo<=sma20)&(hi>=sma20)).astype(float),np.nan)
    return dict(valid=valid,close=c,low=lo,previous_close=prev,previous_high=shift(hi,1),
                high20=rolling(shift(hi,1),20,'max'),high60=rolling(shift(hi,1),60,'max'),low20=rolling(shift(lo,1),20,'min'),
                return5=ret,relative20=relative,position=pos,volume_ratio=vol,atr_ratio_median=atr_ratio,
                sma200=sma200,sma200_previous20=shift(sma200,20),touch3=rolling(shift(touch,1),3,'max'),touch5=rolling(shift(touch,1),5,'max'))


def direct_signal(f,s):
    if s['family']=='A':
        keys=['close','high'+str(s['lookback']),'atr_ratio_median','volume_ratio','relative20']
        buy=(f['close']>f[keys[1]])&(f['atr_ratio_median']<=s['contraction'])&(f['volume_ratio']>=s['volume'])&(f['relative20']>0)
    elif s['family']=='B':
        keys=['close','low','low20','return5','position','previous_'+s['recovery']]
        buy=(f['return5']<=-s['drop'])&(f['low']<f['low20'])&(f['position']>=s['position'])&(f['close']>f[keys[-1]])
    else:
        keys=['close','sma200','sma200_previous20','touch'+str(s['touch']),'previous_high','volume_ratio']
        buy=(f['close']>f['sma200'])&(f['sma200']>f['sma200_previous20'])&(f[keys[3]]==1)&(f['close']>f['previous_high'])&(f['volume_ratio']>=s['volume'])
        if s['relative']:keys+=['relative20'];buy&=f['relative20']>0
    ready=f['valid']&np.isfinite(np.column_stack([f[k] for k in keys])).all(axis=1)
    return ready,ready&buy


def direct_outcomes(prices,h):
    raw=prices[['Open','High','Low','Close','Volume']].to_numpy(float)
    valid=np.isfinite(raw).all(axis=1)&(raw>0).all(axis=1)
    buy=valid&(prices.CanBuy.fillna(False).to_numpy(bool) if 'CanBuy' in prices else True)
    sell=valid&(prices.CanSell.fillna(False).to_numpy(bool) if 'CanSell' in prices else True)
    n=len(raw);count=max(0,n-h-1);v=np.full((n,3),np.nan);q=np.zeros(n,np.uint8)
    if count:
        start=np.arange(1,count+1);end=start+h;cost=raw[start,0]*1.0005
        v[:count,0]=raw[end,3]*.9995/cost-1
        lows=np.lib.stride_tricks.sliding_window_view(raw[:,2],h+1)[start]
        highs=np.lib.stride_tricks.sliding_window_view(raw[:,1],h+1)[start]
        v[:count,1]=np.minimum(lows.min(axis=1)/cost-1,0);v[:count,2]=np.maximum(highs.max(axis=1)/cost-1,0)
        window=np.lib.stride_tricks.sliding_window_view(valid,h+1)[start].all(axis=1)
        q[:count]=(buy[start]&sell[end]).astype(np.uint8)+2*window.astype(np.uint8)
    return v,q


def manual_score(g):
    dates,index=np.unique(g.entry_date.to_numpy(),return_inverse=True)
    counts=np.bincount(index,minlength=len(dates))
    means=[(np.bincount(index,weights=g[c].to_numpy(),minlength=len(dates))/counts).mean() for c in ('net_return','excess_fund','excess_topix')] if len(dates) else [np.nan]*3
    positive=g.groupby('ticker').net_return.sum().clip(lower=0).sort_values(ascending=False)
    return dict(valid=len(g),tickers=g.ticker.nunique(),entry_dates=len(dates),day_return=means[0],day_excess_fund=means[1],day_excess_topix=means[2],
        mean_return=g.net_return.mean(),median_return=g.net_return.median(),positive_rate=g.net_return.gt(0).mean() if len(g) else np.nan,
        mean_mae=g.mae.mean(),mae_p05=g.mae.quantile(.05),mean_mfe=g.mfe.mean(),lot_count=int(g.quantity.eq(100).sum()),s_count=int(g.quantity.between(1,99).sum()),
        top5_profit_share=positive.iloc[:5].sum()/positive.sum() if positive.sum()>0 else np.nan)


def check_score(row,g):
    m=manual_score(g);check([row[k] for k in m],list(m.values()))


def manual_selection(df,full):
    phase='all' if full else 'train';short=[]
    def good(r):return r['valid']>=500 and r['entry_dates']>=50 and r['day_return']>0 and r['day_excess_fund']>0
    def order(r):return (-r['day_excess_fund'],-r['mean_mae'],r['setting_id'],r['horizon'])
    for family in 'ABC':
        for h in (5,10,21,63):
            pool=[r for r in df.to_dict('records') if r['period']==phase and r['family']==family and r['horizon']==h and good(r)]
            if pool:short.append(min(pool,key=order))
    ids={(r['setting_id'],r['horizon']) for r in short}
    pool=short if full else [r for r in df.to_dict('records') if r['period']=='validation' and (r['setting_id'],r['horizon']) in ids and good(r)]
    selected=[];seen=set()
    for r in sorted(pool,key=order):
        if r['setting_id'] in seen:continue
        seen.add(r['setting_id']);selected.append({k:r[k] for k in ('setting_id','family','horizon')})
        if len(selected)==3:break
    return [{k:r[k] for k in ('setting_id','family','horizon')} for r in short],selected


def run():
    start=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_review_pending':raise ValueError('計算完了待ち')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    dest=OUTPUT/'review-code'/Path(__file__).name;dest.parent.mkdir(exist_ok=True);shutil.copy2(__file__,dest)
    tickers,days,bench,arrays=metadata();events=pd.read_parquet(OUTPUT/'events.parquet')
    execution,prices,turnover,calendar,*_=read_pickle(PREPARED)
    grid=calendar[(calendar>='2017-01-01')&(calendar<='2025-12-30')];reference=prices['1306.T'].Close.reindex(grid)
    positions=grid.get_indexer(days)
    if (positions<0).any():raise ValueError('指標と評価営業日が非整合')
    with np.load(OUTPUT/'signals.npz') as z:masks=z['masks'];ready=z['ready']
    rows=0
    for i,ticker in enumerate(tickers):
        f=direct_features(prices[ticker].reindex(grid),reference)
        for j,s in enumerate(settings()):
            r,b=direct_signal(f,s)
            np.testing.assert_array_equal(ready[i,j],r[positions]&arrays['eligible'][i]);np.testing.assert_array_equal(masks[i,j],b[positions]&arrays['eligible'][i]);rows+=len(days)
        if (i+1)%500==0:print('独立式でシグナル全件照合',i+1,'/',len(tickers),flush=True)
    stock,session=np.where(masks.any(axis=1));np.testing.assert_array_equal(stock,events.stock_index);np.testing.assert_array_equal(session,events.signal_session)
    membership=np.zeros(len(stock),np.uint32)
    for j in range(24):membership|=masks[stock,j,session].astype(np.uint32)<<j
    np.testing.assert_array_equal(membership,events.membership);np.testing.assert_array_equal(events.event_id,stock*len(days)+session)
    np.testing.assert_array_equal(events.signal_date.to_numpy(),days.to_numpy()[session])
    enough=session+1<len(days);expected=np.full(len(events),np.datetime64('NaT'),dtype='datetime64[ns]');expected[enough]=days.to_numpy()[session[enough]+1]
    np.testing.assert_array_equal(expected,events.entry_date.to_numpy())
    del prices,turnover,ready,masks;gc.collect()
    summary=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip');annual=pd.read_csv(OUTPUT/'annual.csv',float_precision='round_trip')
    stocks=pd.read_csv(OUTPUT/'stock_contributions.csv',float_precision='round_trip');daily=pd.read_csv(OUTPUT/'daily_means.csv',parse_dates=['entry_date'],float_precision='round_trip')
    exclusions=pd.read_csv(OUTPUT/'exclusions.csv',float_precision='round_trip');checks=[];price_rows=annual_rows=stock_rows=daily_rows=0
    for h in HORIZONS:
        f=frame(h,events,days,bench,arrays);complete=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy()
        for i,idx in events.groupby('stock_index',sort=False).groups.items():
            idx=np.asarray(idx);p=execution[tickers[i]].reindex(days);v,q=direct_outcomes(p,h);sess=session[idx]
            check(f.loc[idx,['net_return','mae','mfe']].to_numpy(),v[sess]);np.testing.assert_array_equal(f.return_valid.to_numpy()[idx],(q[sess]&1)>0);np.testing.assert_array_equal(f.path_valid.to_numpy()[idx],(q[sess]&2)>0)
            price_rows+=len(idx)
        end=session+h+1;enough=end<len(days);expected=np.full(len(events),np.datetime64('NaT'),dtype='datetime64[ns]');expected[enough]=days.to_numpy()[end[enough]]
        np.testing.assert_array_equal(f.horizon_date.to_numpy(),expected)
        for col,key in [('all_country','excess_fund'),('topix','excess_topix')]:
            ret=np.full(len(events),np.nan);vals=bench[col].to_numpy();ret[enough]=vals[end[enough]]/vals[session[enough]+1]-1
            check(f[col+'_return'],ret);check(f[key],f.net_return.to_numpy()-ret)
        np.testing.assert_array_equal(f.purchase_feasible,arrays['feasible'][stock,session]);np.testing.assert_array_equal(f.quantity,arrays['quantity'][stock,session])
        for j,s in enumerate(settings()):
            mask=(membership&(1<<j))!=0
            for period,(lo,hi) in PERIODS.items():
                selection=mask&complete&f.entry_date.between(lo,hi).to_numpy()&f.horizon_date.le(hi).to_numpy()
                row=summary[(summary.setting_id==s['setting_id'])&(summary.horizon==h)&(summary.period==period)]
                if len(row)!=1:raise ArithmeticError('基本比較欠落/重複')
                check(row.iloc[0]['candidates'],(mask&f.entry_date.between(lo,hi).to_numpy()&f.horizon_date.le(hi).to_numpy()).sum())
                check_score(row.iloc[0],f.loc[selection]);checks.append(dict(setting_id=s['setting_id'],horizon=h,period=period,passed=True))
            for year in range(2019,2026):
                chosen=mask&complete&f.entry_date.dt.year.eq(year).to_numpy()&f.horizon_date.dt.year.eq(year).to_numpy()
                row=annual[(annual.setting_id==s['setting_id'])&(annual.horizon==h)&(annual.year==year)]
                if len(row)!=1:raise ArithmeticError('年別欠落')
                check_score(row.iloc[0],f.loc[chosen]);annual_rows+=1
            g=f.loc[mask&complete];saved=stocks[(stocks.setting_id==s['setting_id'])&(stocks.horizon==h)].set_index('ticker')
            if len(saved)!=g.ticker.nunique():raise ArithmeticError('銘柄別件数不一致')
            for ticker,v in g.groupby('ticker'):
                check(saved.loc[ticker,['count','sum_returns','mean_mae']].to_numpy(float),[len(v),v.net_return.sum(),v.mae.mean()]);stock_rows+=1
            saved=daily[(daily.setting_id==s['setting_id'])&(daily.horizon==h)].set_index('entry_date')
            if len(saved)!=g.entry_date.nunique():raise ArithmeticError('日次件数不一致')
            for date,v in g.groupby('entry_date'):
                check(saved.loc[date,['count','net_return','excess_fund','excess_topix','mae']].to_numpy(float),[len(v),v.net_return.mean(),v.excess_fund.mean(),v.excess_topix.mean(),v.mae.mean()]);daily_rows+=1
            row=exclusions[(exclusions.setting_id==s['setting_id'])&(exclusions.horizon==h)].iloc[0]
            check(row[['signals','future_insufficient','purchase_infeasible','invalid_endpoint','invalid_path','valid']].to_numpy(float),
                  [mask.sum(),(mask&f.horizon_date.isna().to_numpy()).sum(),(mask&~f.purchase_feasible.to_numpy()).sum(),
                   (mask&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum(),(mask&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum(),len(g)])
        print('新入口の全候補価格・集計照合',h,flush=True)
    for full in (False,True):
        saved=json.loads((OUTPUT/('full-selection.json' if full else 'staged-selection.json')).read_text(encoding='utf-8'))
        short,selected=manual_selection(summary,full)
        if short!=saved['shortlist'] or selected!=saved['selected']:raise ArithmeticError('候補選定が不一致')
    staged=json.loads((OUTPUT/'staged-selection.json').read_text(encoding='utf-8'));full=json.loads((OUTPUT/'full-selection.json').read_text(encoding='utf-8'))
    if pd.Timestamp(staged['frozen_at'])>=pd.Timestamp(full['frozen_at']):raise ArithmeticError('段階別の固定順不一致')
    early=pd.read_csv(OUTPUT/'early_summary.csv',float_precision='round_trip')
    a=early.sort_values(['setting_id','horizon','period']).reset_index(drop=True)
    b=summary[summary.period.isin(['train','validation'])].sort_values(['setting_id','horizon','period']).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b)
    pd.DataFrame(checks).to_csv(OUTPUT/'independent_checks.csv',index=False)
    proof=dict(status='passed',signal_comparisons=rows,event_price_rows=price_rows,summary_rows=len(checks),annual_rows=annual_rows,stock_rows=stock_rows,daily_rows=daily_rows,
               early_matches=len(early),selections=2,purchase_checks='承認済み全件照合済み購入可否・数量配列をSHA固定して再利用、全候補で参照一致',
               seconds=time.perf_counter()-start,code={str(Path(__file__).relative_to(ROOT)):digest(Path(__file__))})
    write_json(OUTPUT/'independent-review.json',proof);state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state)
    print('全384比較・シグナル・価格・選定の独立照合成功',flush=True)


if __name__=='__main__':run()
