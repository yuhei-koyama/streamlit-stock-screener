"""再利用元からRSI2抽出・全4期限・候補作成・3役割選定を別式で照合。"""
from pathlib import Path
import gc,hashlib,itertools,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_rsi_short_inverse import OUTPUT,BASE,FEATURE_CACHE,SHORT,inputs,write_json
from scripts.run_exit_ef_comparison import verify_files
from scripts.review_short_horizon_diagnosis import summary_fields,balanced
from stock_screener.inverse_entry import FEATURES,PERIODS
from stock_screener.exploratory_data import digest

HS=(1,3,5,10)


def check(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-11,equal_nan=True):raise ArithmeticError('RSI短期逆算の独立照合不一致 '+str((a,b)))


def read(name,folder=OUTPUT):return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def fp(mask):return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def condition(features,rule):
    selected=np.ones(len(features),bool)
    for term in rule['terms']:
        x=features[:,term['feature']]
        selected&=np.isfinite(x)&(x<=term['value'] if term['side']=='le' else x>=term['value'])
    return selected


def manual_score(f,mask,known,period):
    lo,hi=PERIODS[period];scope=(f.entry_date.ge(lo)&f.entry_date.le(hi)&f.horizon_date.le(hi)).to_numpy()
    candidate=mask&known&scope;valid=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy();chosen=candidate&valid
    values=summary_fields(f,chosen);g=f.loc[chosen];p=g[g.parent_return.notna()]
    dates=p.entry_date.to_numpy()
    return dict(**values,candidates=int(candidate.sum()),invalid_purchase_or_path=int((candidate&~valid).sum()),
        parent_pairs=len(p),parent_dates=p.entry_date.nunique(),day_parent=balanced(p.parent_return.to_numpy(),dates),
        day_target_parent=balanced(p.net_return.to_numpy(),dates),day_excess_parent=balanced((p.net_return-p.parent_return).to_numpy(),dates),
        no_parent=len(g)-len(p),eligible=bool(len(g)>=500 and g.entry_date.nunique()>=50 and len(p)>=500 and p.entry_date.nunique()>=50))


def check_row(row,values):
    keys=[k for k in values if k not in ('eligible','insufficient_sample')]
    check(np.array([row[k] for k in keys],float),np.array([values[k] for k in keys],float))
    for key in ['eligible','insufficient_sample']:
        if row[key]!=values[key]:raise ArithmeticError('支持件数区分違い '+key)


def rank_scores(scores,h):
    return scores[scores.horizon.eq(h)&scores.eligible&scores.day_excess_parent.notna()].sort_values(
        ['day_excess_parent','day_return','valid','rule_id'],ascending=[False,False,False,True])


def manual_roles(scores,fingerprints):
    profiles={}
    for h in HS:
        ranking=rank_scores(scores,h)
        for i,r in enumerate(ranking.to_dict('records')):
            profiles.setdefault(r['rule_id'],{})[h]=dict(r,pct=1-i/max(1,len(ranking)-1))
    chosen=[];seen=set()
    def add(rid,role,h):
        if rid in [r['rule_id'] for r in chosen] or fingerprints[rid] in seen:return False
        chosen.append(dict(rule_id=rid,role=role,selection_horizon=h));seen.add(fingerprints[rid]);return True
    for rid in rank_scores(scores,5).rule_id:
        if add(rid,'primary_5',5):break
    rows=[]
    for rid,p in profiles.items():
        if set(p)==set(HS):
            pct=np.array([p[h]['pct'] for h in HS]);rows.append((rid,sum(p[h]['day_excess_parent']>0 for h in HS),pct.min(),pct.mean(),p[5]['day_excess_parent']))
    for rid,*_ in sorted(rows,key=lambda r:(-r[1],-r[2],-r[3],-r[4],r[0])):
        if add(rid,'balanced_4',0):break
    rows=[]
    for rid,p in profiles.items():
        for h in (1,3,10):
            if h in p:
                q=p[h]['pct'];rows.append((rid,h,q,q-p.get(5,{}).get('pct',0.),p[h]['day_excess_parent']))
    for rid,h,*_ in sorted(rows,key=lambda r:(-r[2],-r[3],-r[4],r[0],r[1])):
        if add(rid,'alternative_horizon',h):break
    return chosen,profiles


def review_sources(events,features,known,frames):
    base=pd.read_parquet(BASE/'events.parquet');idx=pd.read_csv(BASE/'settings.csv').setting_id.tolist().index('rsi2_screen_v1')
    original=base[(base.membership.to_numpy()&(1<<idx))!=0]
    for col in ['event_id','stock_index','signal_session','ticker','signal_date','entry_date']:
        np.testing.assert_array_equal(events[col].to_numpy(),original[col].to_numpy())
    stock=events.stock_index.to_numpy(int);session=events.signal_session.to_numpy(int)
    days=len(pd.read_csv(BASE/'days.csv'));expected=np.full_like(features,np.nan);columns=[0,1,2,3,4,6,7]
    for path in sorted((FEATURE_CACHE/'feature-shards').glob('*.npz')):
        metadata=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'));lo=metadata['start'];n=metadata['count']
        rows=np.flatnonzero((stock>=lo)&(stock<lo+n));positions=(stock[rows]-lo)*days+session[rows]
        with np.load(path) as p:values=p['features'].reshape(-1,7)[positions]
        for k,col in enumerate(columns):expected[rows,col]=values[:,k]
    old=np.load(BASE/'arrays/features.npy',mmap_mode='r').reshape(-1,3)
    expected[:,5]=old[stock*days+session,2];check(features,expected)
    eligible=np.load(BASE/'arrays/eligible.npy',mmap_mode='r').reshape(-1)
    np.testing.assert_array_equal(known,np.isfinite(expected).all(axis=1)&eligible[stock*days+session])
    parent_checks=0
    for h in HS:
        f=frames[h];source=pd.read_parquet(SHORT/f'outcomes_{h}.parquet').set_index('event_id').loc[events.event_id]
        for col in source.columns:
            if col=='horizon_date':np.testing.assert_array_equal(f[col],source[col])
            else:check(f[col].to_numpy(float),source[col].to_numpy(float))
        parent=np.full(len(events),np.nan);counts=np.zeros(len(events),int)
        good=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy();returned=f.net_return.to_numpy()
        for date,g in f.groupby('entry_date'):
            rows=g.index.to_numpy();valid=rows[good[rows]];count=len(valid);total=np.sum(returned[valid])
            counts[rows]=count-good[rows]
            if count>1:parent[valid]=(total-returned[valid])/(count-1)
        check(parent,f.parent_return);np.testing.assert_array_equal(counts,f.parent_count);parent_checks+=len(events)
    extraction=json.loads((OUTPUT/'source-extraction.json').read_text(encoding='utf-8'))
    if extraction['feature_values_sha256']!=hashlib.sha256(np.ascontiguousarray(expected).tobytes()).hexdigest():raise ArithmeticError('特徴抽出の指紋不一致')
    return dict(events=len(events),feature_values=features.size,parent_rows=parent_checks,feature_ready=int(known.sum()))


def review_modes(events,features,known,frames):
    proofs={};counts=dict(threshold_values=0,fit_score_rows=0,selection_score_rows=0,and_trial_score_rows=0,and_trials=0)
    for mode,fit,selection in [('staged','train','validation'),('full','all','all')]:
        folder=OUTPUT/mode;proof=json.loads((folder/'selection.json').read_text(encoding='utf-8'));verify_files(folder,proof['hashes'])
        frozen=json.loads((folder/'candidate-freeze.json').read_text(encoding='utf-8'));rules=frozen['rules'];records={r['rule_id']:r for r in rules}
        q=pd.read_csv(folder/'thresholds.csv',index_col=0,float_precision='round_trip').to_numpy();lo,hi=PERIODS[fit]
        source=features[known&events.signal_date.between(lo,hi).to_numpy()];expected=np.empty((8,4))
        for j in range(8):
            x=np.sort(source[:,j]);position=(len(x)-1)*np.array([.2,.4,.6,.8]);left=np.floor(position).astype(int);right=np.ceil(position).astype(int)
            expected[j]=x[left]+(x[right]-x[left])*(position-left)
        check(q,expected);counts['threshold_values']+=32
        fit_scores=read('fit_scores',folder);validation=read('selection_scores',folder);trial=read('and_scores',folder) if (folder/'and_scores.csv').stat().st_size>3 else pd.DataFrame()
        if len(rules)<64 or len(rules)>72 or len(fit_scores)!=4*len(rules) or len(validation)!=4*len(rules):raise ArithmeticError('探索件数違反')
        for rule in rules:
            for t in rule['terms']:check(t['value'],expected[t['feature'],[.2,.4,.6,.8].index(t['quantile'])])
            mask=condition(features,rule)
            for period,table,key in [(fit,fit_scores,'fit_score_rows'),(selection,validation,'selection_score_rows')]:
                lo,hi=PERIODS[period];fingerprint=fp(mask&known&events.signal_date.between(lo,hi).to_numpy())
                for h in HS:
                    row=table[table.rule_id.eq(rule['rule_id'])&table.horizon.eq(h)]
                    if len(row)!=1:raise ArithmeticError('候補/期限行の重複欠落')
                    row=row.iloc[0];check_row(row,manual_score(frames[h],mask,known,period))
                    if row.signal_fingerprint!=fingerprint:raise ArithmeticError('候補の判定集合不一致')
                    counts[key]+=1
        single_scores=fit_scores[fit_scores.rule_id.isin([r['rule_id'] for r in rules[:64]])]
        expected_pairs=[];tried=set()
        for target in (5,1,3,10):
            rank=rank_scores(single_scores,target);positive=rank[rank.day_excess_parent.gt(0)].head(16)
            order={key:i for i,key in enumerate(rank.rule_id)};pairs=sorted(itertools.combinations(positive.rule_id,2),key=lambda ab:(order[ab[0]]+order[ab[1]],*sorted(ab)));used=0
            for a,b in pairs:
                if used>=2:break
                a,b=sorted([a,b]);rid=a+'__AND__'+b
                if rid in tried or records[a]['terms'][0]['feature']==records[b]['terms'][0]['feature']:continue
                tried.add(rid);used+=1;expected_pairs.append((target,rid,a,b))
        attempts=frozen['and_attempts']
        if len(attempts)!=len(expected_pairs) or len(attempts)>8 or frozen['trial_count']!=64+len(attempts):raise ArithmeticError('AND試行数上限/配分違反')
        seen=set(single_scores.signal_fingerprint);accepted=[]
        for attempt,(target,rid,a,b) in zip(attempts,expected_pairs):
            rule=attempt['rule']
            if (attempt['target_horizon'],rule['rule_id'])!=(target,rid) or rule['terms']!=records[a]['terms']+records[b]['terms']:raise ArithmeticError('AND作成順序違反')
            mask=condition(features,rule);lo,hi=PERIODS[fit];fingerprint=fp(mask&known&events.signal_date.between(lo,hi).to_numpy())
            expected_rows={h:manual_score(frames[h],mask,known,fit) for h in HS}
            wanted=expected_rows[target]['eligible'] and fingerprint not in seen
            if attempt['accepted']!=wanted or attempt['signal_fingerprint']!=fingerprint:raise ArithmeticError('AND採否違反')
            for h in HS:
                row=trial[trial.rule_id.eq(rid)&trial.horizon.eq(h)]
                if len(row)!=1:raise ArithmeticError('AND試行の期限評価欠落')
                check_row(row.iloc[0],expected_rows[h]);counts['and_trial_score_rows']+=1
            if wanted:accepted.append(rid);seen.add(fingerprint)
            counts['and_trials']+=1
        if [r['rule_id'] for r in rules[64:]]!=accepted:raise ArithmeticError('未評価AND候補を追加した')
        fingerprints=validation.groupby('rule_id').signal_fingerprint.first().to_dict();wanted,profiles=manual_roles(validation,fingerprints)
        actual=[{k:r[k] for k in ['rule_id','role','selection_horizon']} for r in proof['selected']]
        if actual!=wanted:raise ArithmeticError('3役割候補の順位/5日以外の扱い違反')
        saved_profile=read('selection_profiles',folder).set_index('rule_id')
        for rid,p in profiles.items():
            values=np.array([r['pct'] for r in p.values()]);row=saved_profile.loc[rid]
            check(row[['supported_horizons','positive_horizons','worst_percentile','mean_percentile']].to_numpy(float),[len(p),sum(r['day_excess_parent']>0 for r in p.values()),values.min(),values.mean()])
            for h in HS:check(row[f'rank_percentile_{h}'],p[h]['pct'] if h in p else np.nan)
        proofs[mode]=proof
        print('RSI2全候補・4期限・3役割選定照合',mode,len(rules),flush=True)
    if sum(p['trial_count'] for p in proofs.values())>144:raise ArithmeticError('合計探索上限超過')
    if pd.Timestamp(proofs['staged']['selected_at'])>pd.Timestamp(proofs['full']['selected_at']):raise ArithmeticError('全期間から段階別への逆流')
    return proofs,counts


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_review_pending':raise ValueError('計算保存が未完了')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    code={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'scripts/review_short_horizon_diagnosis.py']}
    for name in code:
        t=OUTPUT/'review-code'/name;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,t)
    events,features,known,frames=inputs();sources=review_sources(events,features,known,frames)
    proofs,selection=review_modes(events,features,known,frames)
    summary=read('summary');annual=read('annual');stocks=read('stock_contributions');missed=read('missed_and_avoided');exclusions=read('exclusions')
    old=pd.read_csv(SHORT/'summary.csv',float_precision='round_trip');targets=[('baseline','rsi_original',np.ones(len(events),bool),np.ones(len(events),bool)),('baseline','rsi_common',np.ones(len(events),bool),known)]
    for mode,proof in proofs.items():
        for r in proof['selected']:
            mask=condition(features,r);targets.append((mode,r['rule_id'],mask,known))
            saved=pd.read_parquet(OUTPUT/'selected_ids'/f'{mode}--{r["rule_id"]}.parquet')
            np.testing.assert_array_equal(saved.event_id,events.loc[mask&known,'event_id'])
    if len(summary)!=len(targets)*16 or len(annual)!=len(targets)*28:raise ArithmeticError('最終集計の件数違い')
    checks=[];stock_checks=parity=0
    for h in HS:
        f=frames[h];complete=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy()
        for mode,rid,mask,common in targets:
            for period in PERIODS:
                row=summary[summary['mode'].eq(mode)&summary.rule_id.eq(rid)&summary.horizon.eq(h)&summary.period.eq(period)]
                if len(row)!=1:raise ArithmeticError('最終行の重複欠落')
                values=manual_score(f,mask,common,period);check_row(row.iloc[0],values);checks.append(dict(mode=mode,rule_id=rid,horizon=h,period=period,status='passed'))
                if rid=='rsi_original':
                    alias={'train':'2019_2021','validation':'2022_2023','assessment':'2024_2025','all':'all'}[period]
                    previous=old[old.setting_id.eq('rsi2_screen_v1')&old.horizon.eq(h)&old.period.eq(alias)].iloc[0]
                    keys=['valid','mean_return','median_return','day_return','day_excess_fund','day_excess_topix','day_excess_peer','mean_mae','mae_p05']
                    check([values[k] for k in keys],previous[keys].to_numpy(float));parity+=1
                if mode!='baseline':
                    lo,hi=PERIODS[period];scope=(f.entry_date.between(lo,hi)&f.horizon_date.le(hi)).to_numpy()
                    base=known&complete&scope;keep=base&mask;omit=base&~mask;r=f.net_return.to_numpy()
                    m=missed[missed['mode'].eq(mode)&missed.rule_id.eq(rid)&missed.horizon.eq(h)&missed.period.eq(period)].iloc[0]
                    check(m[['parent_common_count','kept','omitted','retained_fraction','kept_return_sum','omitted_return_sum','missed_profit_100k','avoided_loss_100k']].to_numpy(float),
                        [base.sum(),keep.sum(),omit.sum(),keep.sum()/base.sum() if base.any() else np.nan,r[keep].sum(),r[omit].sum(),np.clip(r[omit],0,None).sum()*1e5,-np.clip(r[omit],None,0).sum()*1e5])
                    check(r[keep].sum()+r[omit].sum(),r[base].sum())
            for year in range(2019,2026):
                scope=(f.entry_date.dt.year.eq(year)&f.horizon_date.dt.year.eq(year)).to_numpy()
                row=annual[annual['mode'].eq(mode)&annual.rule_id.eq(rid)&annual.horizon.eq(h)&annual.year.eq(year)]
                if len(row)!=1:raise ArithmeticError('年別の重複欠落')
                check_row(row.iloc[0],manual_score(f,mask&scope,common,'all'))
            valid=mask&common&complete;g=f.loc[valid];saved=stocks[stocks['mode'].eq(mode)&stocks.rule_id.eq(rid)&stocks.horizon.eq(h)].set_index('ticker')
            if len(saved)!=g.ticker.nunique():raise ArithmeticError('銘柄別欠落')
            for ticker,group in g.groupby('ticker'):
                row=saved.loc[ticker];check(row[['count','sum_returns','positive_count','mean_mae']].to_numpy(float),[len(group),group.net_return.sum(),group.net_return.gt(0).sum(),group.mae.mean()]);stock_checks+=1
            e=exclusions[exclusions['mode'].eq(mode)&exclusions.rule_id.eq(rid)&exclusions.horizon.eq(h)].iloc[0]
            check(e[['feature_signals','future_insufficient','purchase_infeasible','invalid_endpoint','invalid_path','valid','parent_unmatched','peer_unmatched']].to_numpy(float),
                [(mask&common).sum(),(mask&common&f.horizon_date.isna().to_numpy()).sum(),(mask&common&~f.purchase_feasible.to_numpy()).sum(),
                (mask&common&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum(),(mask&common&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum(),len(g),g.parent_return.isna().sum(),g.peer_return.isna().sum()])
        print('RSI2最終集計・年次/銘柄/機会損失照合',h,flush=True)
    pd.DataFrame(checks).to_csv(OUTPUT/'independent_checks.csv',index=False)
    write_json(OUTPUT/'independent-review.json',dict(status='passed',sources=sources,selection=selection,summary_rows=len(summary),annual_rows=len(annual),
        stock_rows=stock_checks,missed_rows=len(missed),baseline_parity=parity,seconds=time.perf_counter()-started,code=code))
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state)
    print('RSI2の抽出・全期限逆算・候補選定・全最終集計の独立照合成功',flush=True)

if __name__=='__main__':run()
