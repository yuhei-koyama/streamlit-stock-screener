"""同日層・全相手選択・日付均等集計と元7入口を独立照合する。"""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_signal_quality_diagnosis import OUTPUT,PREVIOUS,BLOCKS,phase,write_json
from scripts.analyze_signal_quality import matrices
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.signal_quality_diagnosis import settings,HORIZONS
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest


def check(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True):
        raise ArithmeticError('診断集計の独立照合不一致 '+str((a,b)))


def balanced(values,sessions):
    if len(values)==0:return np.nan
    _,inverse,counts=np.unique(sessions,return_inverse=True,return_counts=True)
    return float(np.sum(np.asarray(values)/counts[inverse])/len(counts))


def scope(frame,period):
    if period=='all':return np.ones(len(frame),bool)
    lo,hi=BLOCKS[period]
    return (frame.entry_date.ge(lo)&frame.entry_date.le(hi)&frame.horizon_date.le(hi)).to_numpy()


def review():
    started=time.perf_counter()
    analysis=json.loads((OUTPUT/'analysis.json').read_text(encoding='utf-8'))
    if analysis['status']!='completed':raise ValueError('診断集計未完了')
    verify_files(OUTPUT,analysis['hashes']);verify_files(ROOT,analysis['identity']['code'])
    arrays,tickers,days=matrices()
    state=phase('review',[OUTPUT/'preparation.json',OUTPUT/'analysis.json',OUTPUT/'control-selection.json'],
                [Path(__file__),ROOT/'scripts/analyze_signal_quality.py',ROOT/'scripts/run_signal_quality_diagnosis.py'],
                dict(stocks=3641,settings=13,horizons=list(HORIZONS),seeds=20))
    if state['status']=='passed':
        verify_files(OUTPUT,state['hashes']);print('独立照合済み',flush=True);return
    old_directory=ROOT/'artifacts/signal-quality-diagnosis-20261121-01/shards'
    prior_shards=0
    for old in sorted(old_directory.glob('*.npz')):
        new=OUTPUT/'shards'/old.name
        with np.load(old) as before,np.load(new) as after:
            for key in before.files:np.testing.assert_array_equal(before[key],after[key])
        prior_shards+=1
    events=pd.read_parquet(OUTPUT/'events.parquet')
    stock=events.stock_index.to_numpy(int);session=events.signal_session.to_numpy(int)
    expected_stock,expected_session=np.nonzero(arrays['masks'].any(axis=1))
    np.testing.assert_array_equal(stock,expected_stock);np.testing.assert_array_equal(session,expected_session)
    members=np.zeros(len(events),np.uint16)
    for j in range(13):members+=arrays['masks'][stock,j,session].astype(np.uint16)*(2**j)
    np.testing.assert_array_equal(members,events.membership)
    saved_cells=np.load(OUTPUT/'matching_cells.npy',mmap_mode='r')
    choices=np.load(OUTPUT/'control_indices.npy',mmap_mode='r')
    selection_count=0
    for i,date in enumerate(days):
        x=arrays['features'][:,i]
        eligible=arrays['eligible'][:,i]&np.isfinite(x).all(axis=1)&(x>0).all(axis=1)
        cells=np.full(len(tickers),-1,np.int16)
        if eligible.any():
            bins=[]
            for col in range(3):
                sorted_values=np.sort(x[eligible,col])
                lo=np.searchsorted(sorted_values,x[eligible,col],side='left')
                hi=np.searchsorted(sorted_values,x[eligible,col],side='right')
                pct=(lo+hi+1)/(2*len(sorted_values))
                bins.append(np.clip(np.ceil(pct*5).astype(int)-1,0,4))
            cells[eligible]=25*bins[0]+5*bins[1]+bins[2]
        np.testing.assert_array_equal(cells,saved_cells[:,i])
        pools={c:np.flatnonzero(cells==c) for c in np.unique(cells) if c>=0}
        for event in np.flatnonzero(session==i):
            t=stock[event];cell=cells[t]
            pool=pools.get(cell,np.array([],int));pool=pool[pool!=t]
            if len(pool)!=events.comparison_pool_size.iloc[event]:raise ArithmeticError('相手候補数不一致')
            expected=np.full(20,-1,np.int16)
            if len(pool):
                for seed in range(20):
                    value=hashlib.sha256(f'{seed}|{date.date()}|{tickers[t]}'.encode()).hexdigest()
                    expected[seed]=pool[int(value[:16],16)%len(pool)]
            np.testing.assert_array_equal(expected,choices[event]);selection_count+=20
        if i%400==0:print('相手選択の独立照合',i,'/',len(days),flush=True)
    summary=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip')
    series=pd.read_csv(OUTPUT/'matched_series.csv',float_precision='round_trip')
    matched=pd.read_csv(OUTPUT/'matched_summary.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual.csv',float_precision='round_trip')
    parents=pd.read_csv(OUTPUT/'parent_comparisons.csv',float_precision='round_trip')
    checks=[];baseline_checks=[];series_checks=0
    previous=pd.read_csv(PREVIOUS/'summary.csv',float_precision='round_trip')
    for hi,h in enumerate(HORIZONS):
        frame=pd.read_parquet(OUTPUT/f'event_outcomes_{h}.parquet')
        values=arrays['outcomes'][stock,hi,session]
        check(frame[['net_return','mae','mfe']].to_numpy(),values)
        np.testing.assert_array_equal(frame.return_valid,(arrays['quality'][stock,hi,session]&1)>0)
        np.testing.assert_array_equal(frame.path_valid,(arrays['quality'][stock,hi,session]&2)>0)
        np.testing.assert_array_equal(frame.purchase_feasible,arrays['feasible'][stock,session])
        master=frame.return_valid.to_numpy()&frame.path_valid.to_numpy()&frame.purchase_feasible.to_numpy()
        safe=np.maximum(choices,0)
        q=arrays['quality'][safe,hi,session[:,None]]
        control_valid=(choices>=0)&(q==3)&arrays['feasible'][safe,session[:,None]]
        returns=arrays['outcomes'][safe,hi,session[:,None],0]
        maes=arrays['outcomes'][safe,hi,session[:,None],1]
        mfes=arrays['outcomes'][safe,hi,session[:,None],2]
        for j,setting in enumerate(settings()):
            sid=setting['setting_id'];selected=(members&(1<<j))>0
            for period in ['all',*BLOCKS]:
                period_scope=scope(frame,period)
                for sample,valid in [('all_endpoint',frame.return_valid.to_numpy()),('purchasable_complete_path',master)]:
                    chosen=frame.loc[selected&period_scope&valid]
                    saved=summary[(summary.setting_id==sid)&(summary.horizon==h)&(summary.period==period)&(summary['sample']==sample)].iloc[0]
                    check([len(chosen),chosen.ticker.nunique(),chosen.entry_date.nunique(),chosen.net_return.mean(),
                           balanced(chosen.net_return,chosen.signal_session),balanced(chosen.excess_all_country,chosen.signal_session),
                           balanced(chosen.excess_topix,chosen.signal_session),chosen.net_return.gt(0).mean()],
                          [saved.valid,saved.tickers,saved.entry_dates,saved.mean_return,saved.day_balanced_return,
                           saved.day_balanced_excess,saved.day_balanced_excess_topix,saved.positive_rate])
                    checks.append(dict(setting_id=sid,horizon=h,period=period,sample=sample,passed=True))
                any_pair=selected&period_scope&master&control_valid.any(axis=1)
                saved=matched[(matched.setting_id==sid)&(matched.horizon==h)&(matched.period==period)].iloc[0]
                check([saved.paired_candidates,saved.entry_dates],[any_pair.sum(),np.unique(session[any_pair]).size])
                expected_excess=[]
                for seed in range(20):
                    mask=selected&period_scope&master&control_valid[:,seed]
                    target=frame.net_return.to_numpy()[mask];control=returns[mask,seed];dates=session[mask]
                    row=series[(series.setting_id==sid)&(series.horizon==h)&(series.period==period)&(series.seed==seed)].iloc[0]
                    expected=[mask.sum(),np.unique(dates).size,balanced(target,dates),balanced(control,dates),balanced(target-control,dates),
                              balanced(frame.mae.to_numpy()[mask],dates),balanced(maes[mask,seed],dates),
                              balanced(frame.mfe.to_numpy()[mask],dates),balanced(mfes[mask,seed],dates),
                              balanced((target>0).astype(float),dates),balanced((control>0).astype(float),dates)]
                    actual=[row.pairs,row.entry_dates,row.target_return,row.control_return,row.excess_control,
                            row.target_mae,row.control_mae,row.target_mfe,row.control_mfe,row.target_positive_rate,row.control_positive_rate]
                    check(actual,expected);expected_excess.append(expected[4]);series_checks+=1
                if np.isfinite(expected_excess).any():check(saved.mean_seed_excess,np.nanmean(expected_excess))
            for year in range(2019,2026):
                take=selected&master&frame.entry_date.dt.year.eq(year).to_numpy()
                saved=annual[(annual.setting_id==sid)&(annual.horizon==h)&(annual.entry_year==year)].iloc[0]
                check([saved.valid,saved.mean_return,saved.day_balanced_return],
                      [take.sum(),frame.loc[take,'net_return'].mean(),balanced(frame.net_return.to_numpy()[take],session[take])])
            if j>=7:
                base_index=[s['setting_id'] for s in settings()].index(ANTI_310)
                parent=(members&(1<<base_index))>0
                for period in ['all',*BLOCKS]:
                    keep=scope(frame,period)&master
                    for role,mask in [('common',selected&parent),('new',selected&~parent),('omitted',parent&~selected)]:
                        take=keep&mask;v=frame.net_return.to_numpy()[take]
                        saved=parents[(parents.setting_id==sid)&(parents.horizon==h)&(parents.period==period)&(parents.role==role)].iloc[0]
                        check([saved['count'],saved.positive_pnl_100k,saved.negative_pnl_100k],
                              [take.sum(),np.maximum(v,0).sum()*1e5,np.minimum(v,0).sum()*1e5])
            if j<7:
                a=summary[(summary.setting_id==sid)&(summary.horizon==h)&(summary.period=='all')&(summary['sample']=='purchasable_complete_path')].iloc[0]
                b=previous[(previous.family==sid)&(previous.variant=='base')&(previous.horizon==h)&(previous.cohort=='available')&(previous['sample']=='purchasable_complete_path')].iloc[0]
                columns=['valid','tickers','entry_dates','mean_return','day_balanced_return','day_balanced_excess','day_balanced_excess_topix','mean_mae','mean_mfe']
                check(a[columns].to_numpy(float),b[columns].to_numpy(float));baseline_checks.append(dict(setting_id=sid,horizon=h,passed=True))
        print('期限・集計・20系列照合',h,flush=True)
        del frame,safe,q,control_valid,returns,maes,mfes
    pd.DataFrame(checks).to_csv(OUTPUT/'aggregation_checks.csv',index=False)
    ranking=pd.read_csv(OUTPUT/'ranking_63.csv',float_precision='round_trip')
    expected_rank=[]
    for setting in settings():
        sid=setting['setting_id'];block=matched[(matched.setting_id==sid)&(matched.horizon==63)&(matched.period!='all')]
        overall=matched[(matched.setting_id==sid)&(matched.horizon==63)&(matched.period=='all')].iloc[0]
        eligible=len(block)==3 and bool((block.paired_candidates.ge(30)&block.entry_dates.ge(20)&block.valid_seeds.eq(20)).all())
        saved=ranking[ranking.setting_id.eq(sid)].iloc[0]
        if bool(saved.eligible)!=eligible:raise ArithmeticError('順位対象の件数判定不一致')
        if eligible:
            check(saved.worst_period_excess,block.mean_seed_excess.min())
            expected_rank.append((sid,float(block.mean_seed_excess.min()),float(overall.mean_seed_excess)))
    expected_rank.sort(key=lambda r:(-r[1],-r[2]))
    for rank,(sid,_,_) in enumerate(expected_rank,1):
        check(ranking[ranking.setting_id.eq(sid)].iloc[0]['rank'],rank)
    pd.DataFrame(baseline_checks).to_csv(OUTPUT/'baseline_regression_checks.csv',index=False)
    details=dict(status='passed',daily_cells=len(days)*len(tickers),control_selections=selection_count,
                 aggregation_rows=len(checks),matched_series=series_checks,baseline_regressions=len(baseline_checks),
                 earlier_attempt_shards_unchanged=prior_shards,
                 seconds=time.perf_counter()-started)
    write_json(OUTPUT/'independent-review.json',details)
    state.update(status='passed',seconds=details['seconds'],hashes={p.name:digest(p) for p in [OUTPUT/'aggregation_checks.csv',OUTPUT/'baseline_regression_checks.csv',OUTPUT/'independent-review.json']})
    write_json(OUTPUT/'review.json',state)
    print('全相手選択・13設定・20系列の独立照合完了',flush=True)


if __name__=='__main__':review()
