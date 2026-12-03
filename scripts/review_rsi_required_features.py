"""必要特徴だけの準備を、旧固定比較と新逆算の別系統で独立照合。"""
from pathlib import Path
import hashlib,itertools,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_rsi_required_features import OUTPUT,PREVIOUS,BASE,data,write_json
from scripts.run_exit_ef_comparison import verify_files
from scripts.review_rsi_short_inverse import manual_score,check_row,condition,manual_roles,review_sources,check
from stock_screener.inverse_entry import PERIODS
from stock_screener.exploratory_data import digest

HS=(1,3,5,10)


def read(name,folder=OUTPUT):return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def prepared(features,eligible,rule):
    output=eligible.copy()
    for feature in set(t['feature'] for t in rule['terms']):output&=np.isfinite(features[:,feature])
    return output


def fp(mask):return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def ranked(scores,h):
    return scores[scores.horizon.eq(h)&scores.eligible&scores.day_excess_parent.notna()].sort_values(
        ['day_excess_parent','day_return','valid','rule_id'],ascending=[False,False,False,True])


def check_fixed(events,features,old_ready,eligible,frames):
    fixed=read('fixed_summary');recovery=read('fixed_recovery');source=read('summary',PREVIOUS)
    rules=json.loads((OUTPUT/'fixed-rules.json').read_text(encoding='utf-8'));checks=0
    if len(rules)!=6 or len(fixed)!=192 or len(recovery)!=96:raise ArithmeticError('固定6比較件数違反')
    for rule in rules:
        mode=rule['source_mode'];original=json.loads((PREVIOUS/mode/'selection.json').read_text(encoding='utf-8'))['selected']
        stored=next(r for r in original if r['rule_id']==rule['rule_id'])
        if {k:v for k,v in rule.items() if k!='source_mode'}!=stored:raise ArithmeticError('固定候補の閾値/役割変更')
        mask=condition(features,rule);ready=prepared(features,eligible,rule)
        for h,f in frames.items():
            valid=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy();r=f.net_return.to_numpy()
            for period,(lo,hi) in PERIODS.items():
                scores={}
                for label,availability in [('all8',old_ready),('required',ready)]:
                    row=fixed[fixed.source_mode.eq(mode)&fixed.rule_id.eq(rule['rule_id'])&fixed.horizon.eq(h)&fixed.period.eq(period)&fixed.readiness.eq(label)]
                    if len(row)!=1:raise ArithmeticError('固定比較行の重複欠落')
                    expected=manual_score(f,mask,availability,period);check_row(row.iloc[0],expected);scores[label]=expected
                    if label=='all8':
                        old=source[source['mode'].eq(mode)&source.rule_id.eq(rule['rule_id'])&source.horizon.eq(h)&source.period.eq(period)].iloc[0]
                        check_row(old,expected);checks+=1
                scope=(f.entry_date.between(lo,hi)&f.horizon_date.le(hi)).to_numpy();before=mask&old_ready&valid&scope;after=mask&ready&valid&scope;added=after&~before
                if (before&~after).any():raise ArithmeticError('新方式で旧候補を削除した')
                saved=recovery[recovery.source_mode.eq(mode)&recovery.rule_id.eq(rule['rule_id'])&recovery.horizon.eq(h)&recovery.period.eq(period)].iloc[0]
                fields=['old_count','new_count','recovered_count','old_return_sum','recovered_return_sum','new_return_sum','recovered_profit_100k','recovered_loss_100k','old_day_return','new_day_return','day_return_difference']
                check(saved[fields].to_numpy(float),[before.sum(),after.sum(),added.sum(),r[before].sum(),r[added].sum(),r[after].sum(),
                    np.clip(r[added],0,None).sum()*1e5,np.clip(r[added],None,0).sum()*1e5,scores['all8']['day_return'],scores['required']['day_return'],scores['required']['day_return']-scores['all8']['day_return']])
                check(r[before].sum()+r[added].sum(),r[after].sum())
    return checks


def check_modes(events,features,eligible,frames):
    counts=dict(threshold_values=0,threshold_populations=0,fit_rows=0,selection_rows=0,and_trial_rows=0,and_trials=0);proofs={}
    fixed_end=pd.Timestamp(json.loads((OUTPUT/'fixed-phase.json').read_text(encoding='utf-8'))['completed_at'])
    for mode,fit,selection in [('staged','train','validation'),('full','all','all')]:
        folder=OUTPUT/mode;proof=json.loads((folder/'selection.json').read_text(encoding='utf-8'));verify_files(folder,proof['hashes'])
        frozen=json.loads((folder/'candidate-freeze.json').read_text(encoding='utf-8'));rules=frozen['rules'];records={r['rule_id']:r for r in rules}
        if fixed_end>pd.Timestamp(frozen['created_at']):raise ArithmeticError('固定比較より先に再探索した')
        q=pd.read_csv(folder/'thresholds.csv',index_col=0,float_precision='round_trip').to_numpy();observations=read('threshold_counts',folder)
        lo,hi=PERIODS[fit];scope=events.signal_date.between(lo,hi).to_numpy()&eligible;expected=np.empty((8,4))
        for j in range(8):
            x=np.sort(features[scope&np.isfinite(features[:,j]),j]);position=(len(x)-1)*np.array([.2,.4,.6,.8]);left=np.floor(position).astype(int);right=np.ceil(position).astype(int)
            expected[j]=x[left]+(x[right]-x[left])*(position-left)
            if observations.observations.iloc[j]!=len(x):raise ArithmeticError('特徴ごとの分位点母数不一致')
        check(q,expected);counts['threshold_values']+=32;counts['threshold_populations']+=8
        fit_scores=read('fit_scores',folder);validation=read('selection_scores',folder);trial=read('and_scores',folder) if (folder/'and_scores.csv').stat().st_size>3 else pd.DataFrame()
        if len(rules)<64 or len(rules)>72 or len(fit_scores)!=4*len(rules) or len(validation)!=4*len(rules):raise ArithmeticError('再探索件数違反')
        for rule in rules:
            for t in rule['terms']:check(t['value'],expected[t['feature'],[.2,.4,.6,.8].index(t['quantile'])])
            mask=condition(features,rule);ready=prepared(features,eligible,rule)
            for period,table,key in [(fit,fit_scores,'fit_rows'),(selection,validation,'selection_rows')]:
                lo,hi=PERIODS[period];fingerprint=fp(mask&ready&events.signal_date.between(lo,hi).to_numpy())
                for h in HS:
                    row=table[table.rule_id.eq(rule['rule_id'])&table.horizon.eq(h)]
                    if len(row)!=1:raise ArithmeticError('候補/期限行の欠落')
                    check_row(row.iloc[0],manual_score(frames[h],mask,ready,period))
                    if row.iloc[0].signal_fingerprint!=fingerprint:raise ArithmeticError('必要特徴判定集合不一致')
                    counts[key]+=1
        single=fit_scores[fit_scores.rule_id.isin([r['rule_id'] for r in rules[:64]])]
        expected_pairs=[];tried=set()
        for target in (5,1,3,10):
            rank=ranked(single,target);positive=rank[rank.day_excess_parent.gt(0)].head(16);order={key:i for i,key in enumerate(rank.rule_id)}
            pairs=sorted(itertools.combinations(positive.rule_id,2),key=lambda ab:(order[ab[0]]+order[ab[1]],*sorted(ab)));used=0
            for a,b in pairs:
                if used>=2:break
                a,b=sorted([a,b]);rid=a+'__AND__'+b
                if rid in tried or records[a]['terms'][0]['feature']==records[b]['terms'][0]['feature']:continue
                tried.add(rid);used+=1;expected_pairs.append((target,rid,a,b))
        if len(expected_pairs)!=len(frozen['and_attempts']) or len(expected_pairs)>8 or frozen['trial_count']!=64+len(expected_pairs):raise ArithmeticError('AND予算/順序違反')
        seen=set(single.signal_fingerprint);accepted=[]
        for attempt,(target,rid,a,b) in zip(frozen['and_attempts'],expected_pairs):
            rule=attempt['rule']
            if (attempt['target_horizon'],rule['rule_id'])!=(target,rid) or rule['terms']!=records[a]['terms']+records[b]['terms']:raise ArithmeticError('AND構成変更')
            mask=condition(features,rule);ready=prepared(features,eligible,rule);lo,hi=PERIODS[fit]
            fingerprint=fp(mask&ready&events.signal_date.between(lo,hi).to_numpy());fields={h:manual_score(frames[h],mask,ready,fit) for h in HS}
            wanted=fields[target]['eligible'] and fingerprint not in seen
            if attempt['accepted']!=wanted or attempt['signal_fingerprint']!=fingerprint:raise ArithmeticError('AND採否違反')
            for h in HS:
                row=trial[trial.rule_id.eq(rid)&trial.horizon.eq(h)]
                if len(row)!=1:raise ArithmeticError('試行期限の欠落')
                check_row(row.iloc[0],fields[h]);counts['and_trial_rows']+=1
            if wanted:accepted.append(rid);seen.add(fingerprint)
            counts['and_trials']+=1
        if [r['rule_id'] for r in rules[64:]]!=accepted:raise ArithmeticError('未計算ルールの追加')
        fingerprints=validation.groupby('rule_id').signal_fingerprint.first().to_dict();wanted,profiles=manual_roles(validation,fingerprints)
        actual=[{k:r[k] for k in ['rule_id','role','selection_horizon']} for r in proof['selected']]
        if actual!=wanted:raise ArithmeticError('3役割選定違反')
        profile=read('selection_profiles',folder).set_index('rule_id')
        for rid,p in profiles.items():
            values=np.array([r['pct'] for r in p.values()]);row=profile.loc[rid]
            check(row[['supported_horizons','positive_horizons','worst_percentile','mean_percentile']].to_numpy(float),[len(p),sum(r['day_excess_parent']>0 for r in p.values()),values.min(),values.mean()])
            for h in HS:check(row[f'rank_percentile_{h}'],p[h]['pct'] if h in p else np.nan)
        proofs[mode]=proof;print('新準備・特徴別分位点・全4期限・選定照合',mode,len(rules),flush=True)
    if sum(p['trial_count'] for p in proofs.values())>144 or pd.Timestamp(proofs['staged']['selected_at'])>pd.Timestamp(proofs['full']['selected_at']):raise ArithmeticError('予算または期間逆流')
    return proofs,counts


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_review_pending':raise ValueError('計算保存が必要')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    code={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'scripts/review_rsi_short_inverse.py',ROOT/'scripts/review_short_horizon_diagnosis.py']}
    for name in code:
        target=OUTPUT/'review-code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    events,features,old_ready,eligible,frames=data();sources=review_sources(events,features,old_ready,frames)
    expected_eligible=np.load(BASE/'arrays/eligible.npy',mmap_mode='r')[events.stock_index.to_numpy(int),events.signal_session.to_numpy(int)]
    np.testing.assert_array_equal(eligible,expected_eligible)
    old_matches=check_fixed(events,features,old_ready,eligible,frames);proofs,selection=check_modes(events,features,eligible,frames)
    summary=read('summary');annual=read('annual');stocks=read('stock_contributions');missed=read('missed_and_avoided');excluded=read('exclusions');previous=read('summary',PREVIOUS)
    targets=[('baseline','rsi_original',np.ones(len(events),bool),np.ones(len(events),bool)),('baseline','rsi_eligible',np.ones(len(events),bool),eligible),('baseline','rsi_all8',np.ones(len(events),bool),old_ready)]
    for mode,proof in proofs.items():
        for rule in proof['selected']:
            mask=condition(features,rule);ready=prepared(features,eligible,rule);targets.append((mode,rule['rule_id'],mask,ready))
            ids=pd.read_parquet(OUTPUT/'selected_ids'/f'{mode}--{rule["rule_id"]}.parquet')
            np.testing.assert_array_equal(ids.event_id,events.loc[mask&ready,'event_id'])
    if len(summary)!=len(targets)*16 or len(annual)!=len(targets)*28:raise ArithmeticError('最終集計件数違反')
    checks=[];stock_checks=baseline_matches=0
    for h,f in frames.items():
        valid=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy();returned=f.net_return.to_numpy()
        for mode,rid,mask,ready in targets:
            for period,(lo,hi) in PERIODS.items():
                row=summary[summary['mode'].eq(mode)&summary.rule_id.eq(rid)&summary.horizon.eq(h)&summary.period.eq(period)]
                if len(row)!=1:raise ArithmeticError('最終行の重複欠落')
                expected=manual_score(f,mask,ready,period);check_row(row.iloc[0],expected);checks.append(dict(mode=mode,rule_id=rid,horizon=h,period=period,status='passed'))
                if mode=='baseline' and rid in ('rsi_original','rsi_all8'):
                    alias='rsi_original' if rid=='rsi_original' else 'rsi_common';old=previous[previous['mode'].eq('baseline')&previous.rule_id.eq(alias)&previous.horizon.eq(h)&previous.period.eq(period)].iloc[0]
                    check_row(old,expected);baseline_matches+=1
                if mode!='baseline':
                    scope=(f.entry_date.between(lo,hi)&f.horizon_date.le(hi)).to_numpy();base=eligible&valid&scope;prep=base&ready;kept=prep&mask;failed=prep&~mask;missing=base&~ready
                    row=missed[missed['mode'].eq(mode)&missed.rule_id.eq(rid)&missed.horizon.eq(h)&missed.period.eq(period)].iloc[0]
                    cols=['base_count','prepared_count','unprepared_count','kept_count','failed_count','retained_fraction','kept_return_sum','failed_return_sum','unprepared_return_sum','missed_profit_100k','avoided_loss_100k']
                    check(row[cols].to_numpy(float),[base.sum(),prep.sum(),missing.sum(),kept.sum(),failed.sum(),kept.sum()/base.sum() if base.any() else np.nan,
                        returned[kept].sum(),returned[failed].sum(),returned[missing].sum(),np.clip(returned[failed],0,None).sum()*1e5,-np.clip(returned[failed],None,0).sum()*1e5])
                    check(returned[kept].sum()+returned[failed].sum()+returned[missing].sum(),returned[base].sum())
            for year in range(2019,2026):
                scope=(f.entry_date.dt.year.eq(year)&f.horizon_date.dt.year.eq(year)).to_numpy();row=annual[annual['mode'].eq(mode)&annual.rule_id.eq(rid)&annual.horizon.eq(h)&annual.year.eq(year)]
                if len(row)!=1:raise ArithmeticError('年別欠落')
                check_row(row.iloc[0],manual_score(f,mask&scope,ready,'all'))
            g=f.loc[mask&ready&valid];saved=stocks[stocks['mode'].eq(mode)&stocks.rule_id.eq(rid)&stocks.horizon.eq(h)].set_index('ticker')
            if len(saved)!=g.ticker.nunique():raise ArithmeticError('銘柄別欠落')
            for ticker,group in g.groupby('ticker'):
                check(saved.loc[ticker,['count','sum_returns','positive_count','mean_mae']].to_numpy(float),[len(group),group.net_return.sum(),group.net_return.gt(0).sum(),group.mae.mean()]);stock_checks+=1
            row=excluded[excluded['mode'].eq(mode)&excluded.rule_id.eq(rid)&excluded.horizon.eq(h)].iloc[0]
            check(row[['prepared_signals','passing_signals','future_insufficient','purchase_infeasible','invalid_endpoint','invalid_path','valid','parent_unmatched','peer_unmatched']].to_numpy(float),
                [ready.sum(),(ready&mask).sum(),(ready&mask&f.horizon_date.isna().to_numpy()).sum(),(ready&mask&~f.purchase_feasible.to_numpy()).sum(),
                (ready&mask&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum(),(ready&mask&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum(),len(g),g.parent_return.isna().sum(),g.peer_return.isna().sum()])
        print('新方式最終・年次/銘柄/機会接続照合',h,flush=True)
    pd.DataFrame(checks).to_csv(OUTPUT/'independent_checks.csv',index=False)
    write_json(OUTPUT/'independent-review.json',dict(status='passed',sources=sources,fixed_old_matches=old_matches,fixed_comparison_rows=192,fixed_recovery_rows=96,
        selection=selection,summary_rows=len(summary),annual_rows=len(annual),stock_rows=stock_checks,missed_rows=len(missed),baseline_matches=baseline_matches,
        seconds=time.perf_counter()-started,code=code))
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state);print('必要特徴だけの固定比較と再逆算の独立照合成功',flush=True)

if __name__=='__main__':run()
