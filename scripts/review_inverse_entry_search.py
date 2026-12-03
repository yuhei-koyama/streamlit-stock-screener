"""入口逆算の全特徴・固定分位点・候補作成・選定・最終集計を別方式で照合。"""
from pathlib import Path
import gc,hashlib,itertools,json,shutil,sys,time
from types import SimpleNamespace
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_inverse_entry_search import OUTPUT,SOURCE,PREPARED,inputs,load_features,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.exploratory_data import digest
from stock_screener.inverse_entry import FEATURES,PERIODS


def check(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True):raise ArithmeticError('逆算診断の独立照合不一致 '+str((a,b)))


def read(name,folder=OUTPUT):return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def manual_features(frame,ref):
    a=frame[['Open','High','Low','Close','Volume']].to_numpy(float).copy()
    valid=np.isfinite(a).all(axis=1)&(a>0).all(axis=1);a[~valid]=np.nan
    c=a[:,3];n=len(c);expected=np.full((n,7),np.nan)
    def windows(values,width):return np.lib.stride_tricks.sliding_window_view(values,width)
    for col,width in [(0,20),(1,200)]:
        means=windows(c,width).mean(axis=1);expected[width-1:,col]=c[width-1:]/means-1
    for col,lag in [(2,5),(3,20)]:
        w=windows(c,lag+1);good=np.isfinite(w).all(axis=1)
        values=w[:,-1]/w[:,0]-1;values[~good]=np.nan;expected[lag:,col]=values
    high=windows(a[:-1,1],20).max(axis=1);expected[20:,4]=c[20:]/high-1
    volume=windows(a[:-1,4],20).mean(axis=1);expected[20:,5]=a[20:,4]/volume
    rw=windows(ref.to_numpy(float),21);rgood=np.isfinite(rw).all(axis=1)
    relative=expected[20:,3]-(rw[:,-1]/rw[:,0]-1);relative[~rgood]=np.nan;expected[20:,6]=relative
    return expected


def manual_outcomes(arrays,cells,bench,hi,h):
    r=np.asarray(arrays['outcomes'][:,hi,:,0]);mae=np.asarray(arrays['outcomes'][:,hi,:,1]);mfe=np.asarray(arrays['outcomes'][:,hi,:,2])
    n,d=r.shape;fund=np.full(d,np.nan);topix=np.full(d,np.nan)
    for s in range(d):
        start=s+1;end=start+h
        if end<d:
            fund[s]=bench.all_country.iloc[end]/bench.all_country.iloc[start]-1
            topix[s]=bench.topix.iloc[end]/bench.topix.iloc[start]-1
    good=(arrays['quality'][:,hi,:]==3)&arrays['feasible']&np.isfinite(r)&np.isfinite(mae)&np.isfinite(mfe)
    success=(r>0)&(r>fund[None,:])&(mae>=-.08)&np.isfinite(r)&np.isfinite(mae)&np.isfinite(fund[None,:])
    peer=np.full_like(r,np.nan);ps=np.full_like(r,np.nan);pc=np.zeros((n,d),int)
    for s in range(d):
        c=np.asarray(cells[:,s]);pool=arrays['eligible'][:,s]&(c>=0);available=pool&good[:,s]
        counts=np.bincount(c[available],minlength=125)
        sums=np.bincount(c[available],weights=r[available,s],minlength=125)
        wins=np.bincount(c[available],weights=success[available,s].astype(float),minlength=125)
        target=np.flatnonzero(available)
        remaining=counts[c[target]]-1;paired=target[remaining>0]
        peer[paired,s]=(sums[c[paired]]-r[paired,s])/(counts[c[paired]]-1)
        ps[paired,s]=(wins[c[paired]]-success[paired,s])/(counts[c[paired]]-1)
        pc[pool,s]=counts[c[pool]]-available[pool]
    return SimpleNamespace(r=r,mae=mae,mfe=mfe,fund=fund,topix=topix,valid=good,success=success,peer=peer,peer_success=ps,peer_count=pc)


def period_sessions(days,h,period):
    start=np.arange(len(days))+1;end=start+h;enough=end<len(days)
    safe=np.minimum(end,len(days)-1);ss=np.minimum(start,len(days)-1);lo,hi=map(pd.Timestamp,PERIODS[period])
    return enough&(days[ss]>=lo)&(days[ss]<=hi)&(days[safe]<=hi)


def balanced(values,mask):
    stock,session=np.nonzero(mask)
    if not len(stock):return np.nan
    raw=values[stock,session] if np.ndim(values)==2 else values[session]
    count=np.bincount(session,minlength=mask.shape[1]);total=np.bincount(session,weights=raw,minlength=mask.shape[1]);good=count>0
    return float(np.mean(total[good]/count[good]))


def mask_rule(features,rule):
    out=np.ones(features.shape[:2],bool)
    for term in rule['terms']:
        x=features[:,:,term['feature']]
        if term['side']=='le':selected=x<=term['value']
        elif term['side']=='ge':selected=x>=term['value']
        else:raise ArithmeticError('未知の条件方向')
        out&=np.isfinite(x)&selected
    return out


def fingerprint(mask):return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def score(mask,known,days,out,h,period):
    selected=mask&known&period_sessions(days,h,period)[None,:];valid=selected&out.valid;pair=valid&np.isfinite(out.peer)
    x=out.r[valid];m=out.mae[valid];success=balanced(out.success,valid)
    fields=dict(candidates=selected.sum(),valid=valid.sum(),invalid_purchase_or_path=(selected&~out.valid).sum(),entry_dates=valid.any(axis=0).sum(),
        mean_return=np.mean(x) if len(x) else np.nan,median_return=np.median(x) if len(x) else np.nan,
        day_return=balanced(out.r,valid),day_excess_fund=balanced(out.r-out.fund[None,:],valid),day_excess_topix=balanced(out.r-out.topix[None,:],valid),
        success_rate=success,nonpositive_rate=balanced(out.r<=0,valid),profitable_lag_rate=balanced((out.r>0)&(out.r<=out.fund[None,:]),valid),
        outperform_deep_dip_rate=balanced((out.r>0)&(out.r>out.fund[None,:])&(out.mae<-.08),valid),mean_mae=np.mean(m) if len(m) else np.nan,
        mae_p05=np.quantile(m,.05) if len(m) else np.nan,pairs=pair.sum(),pair_dates=pair.any(axis=0).sum(),
        paired_success=balanced(out.success,pair),peer_success=balanced(out.peer_success,pair),paired_excess_return=balanced(out.r-out.peer,pair),unmatched=(valid&~pair).sum())
    fields['success_uplift']=fields['paired_success']-fields['peer_success']
    fields['eligible']=bool(fields['valid']>=500 and fields['entry_dates']>=50 and fields['pairs']>=500 and fields['pair_dates']>=50)
    return fields


def check_row(row,expected):
    keys=[k for k in expected if k!='eligible']
    check(np.array([row[k] for k in keys],float),np.array([expected[k] for k in keys],float))
    if bool(row['eligible'])!=expected['eligible']:raise ArithmeticError('支持件数による候補可否不一致')


def ranked(frame):
    return frame[frame.eligible&frame.success_uplift.notna()].sort_values(['success_uplift','paired_excess_return','valid','rule_id'],ascending=[False,False,False,True])


def review_modes(features,known,days,out):
    result={};counts=dict(threshold_values=0,fit_score_rows=0,selection_score_rows=0,and_trials=0)
    for mode,fit,selection in [('staged','train','validation'),('full','all','all')]:
        folder=OUTPUT/mode;freeze=json.loads((folder/'candidate-freeze.json').read_text(encoding='utf-8'));chosen=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
        verify_files(folder,chosen['hashes']);rules=freeze['rules'];q=pd.read_csv(folder/'thresholds.csv',index_col=0,float_precision='round_trip').to_numpy()
        lo,hi=PERIODS[fit];use=known&((days>=lo)&(days<=hi))[None,:]
        expected=np.full((8,4),np.nan)
        for j in range(8):
            x=np.sort(features[:,:,j][use]);position=(len(x)-1)*np.array([.2,.4,.6,.8]);left=np.floor(position).astype(int);right=np.ceil(position).astype(int)
            expected[j]=x[left]+(x[right]-x[left])*(position-left)
        check(q,expected);counts['threshold_values']+=32
        if len(rules)<64 or len(rules)>72 or sum(r['kind']=='single' for r in rules)!=64:raise ArithmeticError('候補数上限違反')
        fit_scores=read('fit_scores',folder);validation=read('selection_scores',folder)
        if len(fit_scores)!=len(rules) or len(validation)!=len(rules):raise ArithmeticError('候補集計不足')
        records={}
        for rule in rules:
            for term in rule['terms']:
                j=term['feature'];qi=[.2,.4,.6,.8].index(term['quantile']);check(term['value'],expected[j,qi])
            mask=mask_rule(features,rule)
            for period,frame,key in [(fit,fit_scores,'fit_score_rows'),(selection,validation,'selection_score_rows')]:
                row=frame[frame.rule_id.eq(rule['rule_id'])]
                if len(row)!=1:raise ArithmeticError('条件IDの重複欠落')
                row=row.iloc[0];fields=score(mask,known,days,out,63,period);check_row(row,fields)
                lo,hi=PERIODS[period];fp=fingerprint(mask&known&((days>=lo)&(days<=hi))[None,:])
                if row.signal_fingerprint!=fp:raise ArithmeticError('判定集合の指紋不一致')
                counts[key]+=1
            records[rule['rule_id']]=rule
        singles=fit_scores[fit_scores.rule_id.isin([r['rule_id'] for r in rules[:64]])]
        r=ranked(singles);positive=r[r.success_uplift.gt(0)].head(16);order={v:i for i,v in enumerate(r.rule_id)}
        pairs=sorted(itertools.combinations(positive.rule_id,2),key=lambda ab:(order[ab[0]]+order[ab[1]],ab[0],ab[1]))
        expected_pairs=[ab for ab in pairs if records[ab[0]]['terms'][0]['feature']!=records[ab[1]]['terms'][0]['feature']][:8]
        path=folder/'and_admissions.csv';attempts=read('and_admissions',folder) if path.stat().st_size>3 else pd.DataFrame()
        if len(attempts)!=len(expected_pairs):raise ArithmeticError('AND試行数/順序不一致')
        seen=set(singles.signal_fingerprint);accepted=[]
        for (a,b),trial in zip(expected_pairs,attempts.to_dict('records')):
            rid=a+'__AND__'+b
            if trial['rule_id']!=rid:raise ArithmeticError('AND優先順不一致')
            rule=dict(rule_id=rid,terms=records[a]['terms']+records[b]['terms'])
            trial_mask=mask_rule(features,rule);fields=score(trial_mask,known,days,out,63,fit);check_row(trial,fields)
            lo,hi=PERIODS[fit]
            if trial['signal_fingerprint']!=fingerprint(trial_mask&known&((days>=lo)&(days<=hi))[None,:]):raise ArithmeticError('AND判定集合不一致')
            wanted=fields['eligible'] and trial['signal_fingerprint'] not in seen
            if trial['accepted']!=wanted:raise ArithmeticError('AND採否不一致')
            if wanted:accepted.append(rid);seen.add(trial['signal_fingerprint'])
            counts['and_trials']+=1
        if [r['rule_id'] for r in rules[64:]]!=accepted:raise ArithmeticError('未承認の追加AND探索')
        wanted=[];seen=set()
        for row in ranked(validation).itertuples():
            if row.signal_fingerprint in seen:continue
            wanted.append(row.rule_id);seen.add(row.signal_fingerprint)
            if len(wanted)==3:break
        if [r['rule_id'] for r in chosen['selected']]!=wanted:raise ArithmeticError('最終候補の選び直し/順位違反')
        if chosen['fit_period']!=fit or chosen['selection_period']!=selection:raise ArithmeticError('期間混入')
        result[mode]=chosen
        print('分位点・候補・選定を独立照合',mode,len(rules),flush=True)
    if pd.Timestamp(result['staged']['selected_at'])>pd.Timestamp(result['full']['selected_at']):raise ArithmeticError('全期間探索より後に段階別を再選択した')
    return result,counts


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_review_pending':raise ValueError('計算保存の完了が必要')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    folder=OUTPUT/'review-code/scripts';folder.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),folder/Path(__file__).name)
    tickers,days,arrays,cells,bench=inputs();features,known=load_features(tickers,days,arrays)
    raw=read_pickle(PREPARED);grid=raw[3];grid=grid[(grid>='2017-01-01')&(grid<='2025-12-30')];ref=raw[1]['1306.T'].Close.reindex(grid);positions=grid.get_indexer(days)
    points=0
    for i,ticker in enumerate(tickers):
        expected=manual_features(raw[1][ticker].reindex(grid),ref)[positions]
        check(features[i][:,[0,1,2,3,4,6,7]],expected);points+=expected.size
        check(features[i,:,5],arrays['features'][i,:,2])
        if (i+1)%500==0:print('全特徴の別算式照合',i+1,'/',len(tickers),flush=True)
    del raw;gc.collect()
    coverage=read('daily_coverage');check(coverage.known_candidates,known.sum(axis=0));check(coverage.original_eligible,arrays['eligible'].sum(axis=0))
    primary=manual_outcomes(arrays,cells,bench,1,63);modes,selection_checks=review_modes(features,known,days,primary);del primary;gc.collect()
    summary=read('summary');annual=read('annual');stocks=read('stock_contributions');exclusions=read('exclusions')
    old=read('summary',SOURCE);checks=[];parity=0;stock_checks=0
    selected=sum(len(modes[m]['selected']) for m in modes)+3
    if len(summary)!=selected*3*4 or len(annual)!=selected*3*7:raise ArithmeticError('最終集計の不足')
    for hi,h in enumerate((21,63,126)):
        out=manual_outcomes(arrays,cells,bench,hi,h)
        masks=[('baseline','universe',np.ones_like(known),known),('baseline','anti_common',arrays['masks'][:,1,:],known),
               ('baseline','anti_original',arrays['masks'][:,1,:],np.ones_like(known))]
        for mode in modes:masks.extend((mode,r['rule_id'],mask_rule(features,r),known) for r in modes[mode]['selected'])
        for mode,rid,mask,common in masks:
            for period in PERIODS:
                row=summary[summary['mode'].eq(mode)&summary.rule_id.eq(rid)&summary.horizon.eq(h)&summary.period.eq(period)]
                if len(row)!=1:raise ArithmeticError('最終行の重複欠落')
                fields=score(mask,common,days,out,h,period);check_row(row.iloc[0],fields)
                checks.append(dict(mode=mode,rule_id=rid,horizon=h,period=period,valid=fields['valid'],status='passed'))
                if rid=='anti_original':
                    alias={'train':'2019_2021','validation':'2022_2023','assessment':'2024_2025','all':'all'}[period]
                    prev=old[old.setting_id.eq('lbr_anti_310_adaptation_v1')&old.horizon.eq(h)&old.period.eq(alias)&old['sample'].eq('purchasable_complete_path')].iloc[0]
                    check([fields['valid'],fields['mean_return'],fields['median_return'],fields['day_return'],fields['day_excess_fund'],fields['day_excess_topix'],fields['mean_mae'],fields['mae_p05']],
                        prev[['valid','mean_return','median_return','day_balanced_return','day_balanced_excess','day_balanced_excess_topix','mean_mae','mae_p05']].to_numpy(float));parity+=1
            for year in range(2019,2026):
                within=np.zeros(len(days),bool)
                for i in range(len(days)):
                    if i+1+h<len(days):within[i]=days[i+1].year==year and days[i+1+h].year==year
                row=annual[annual['mode'].eq(mode)&annual.rule_id.eq(rid)&annual.horizon.eq(h)&annual.year.eq(year)]
                if len(row)!=1:raise ArithmeticError('年別行の重複欠落')
                check_row(row.iloc[0],score(mask&within[None,:],common,days,out,h,'all'))
            valid=mask&common&out.valid;g=stocks[stocks['mode'].eq(mode)&stocks.rule_id.eq(rid)&stocks.horizon.eq(h)].set_index('ticker')
            for i in np.flatnonzero(valid.any(axis=1)):
                r=g.loc[tickers[i]];check([r['count'],r.sum_returns,r.successes],[valid[i].sum(),out.r[i,valid[i]].sum(),out.success[i,valid[i]].sum()]);stock_checks+=1
            chosen=mask&common;enough=np.arange(len(days))+1+h<len(days);q=arrays['quality'][:,hi,:]
            e=exclusions[exclusions['mode'].eq(mode)&exclusions.rule_id.eq(rid)&exclusions.horizon.eq(h)].iloc[0]
            check(e[['signals','future_insufficient','purchase_infeasible','endpoint_invalid','path_invalid','valid','no_comparison']].to_numpy(float),
                [chosen.sum(),(chosen&~enough[None,:]).sum(),(chosen&~arrays['feasible']).sum(),(chosen&enough[None,:]&((q&1)==0)).sum(),
                 (chosen&((q&1)>0)&((q&2)==0)).sum(),valid.sum(),(valid&~np.isfinite(out.peer)).sum()])
        print('最終候補・年別・銘柄別照合',h,flush=True)
        del out,masks;gc.collect()
    pd.DataFrame(checks).to_csv(OUTPUT/'independent_checks.csv',index=False)
    write_json(OUTPUT/'independent-review.json',dict(status='passed',new_feature_values=points,reused_atr_values=len(tickers)*len(days),
        selection_checks=selection_checks,summary_rows=len(checks),annual_rows=len(annual),stock_rows=stock_checks,baseline_parity=parity,
        seconds=time.perf_counter()-started,code_sha256=digest(Path(__file__))))
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state)
    print('全特徴・逆算候補・期間分離・最終集計の独立照合成功',flush=True)

if __name__=='__main__':run()
