"""前回固定6候補の準備条件比較と、特徴ごとの母集団で再逆算する。"""
from pathlib import Path
import itertools,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_rsi_short_inverse import BASE,FEATURE_CACHE,SHORT,inputs,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.exploratory_data import digest
from stock_screener.inverse_entry import FEATURES,PERIODS,single_rules
from stock_screener.rsi_short_search import HORIZONS,PAIR_ORDER,mask_rule,fingerprint,measure,ranked,rank_profile,choose_three
from stock_screener.rsi_required_features import ready_mask,per_feature_quantiles,required_features

PREVIOUS=ROOT/'artifacts/rsi-short-inverse-20261124-01'
OUTPUT=ROOT/'artifacts/rsi-required-features-20261124-01'


def initialize():
    files=[]
    for parent in [PREVIOUS,BASE,FEATURE_CACHE,SHORT]:
        proof=json.loads((parent/'completion.json').read_text(encoding='utf-8'))
        if proof['status']!='completed_and_reviewed':raise ValueError('参照元未完了')
        verify_files(parent,proof['hashes']);files.extend([parent/'completion.json',*[parent/n for n in proof['hashes']]])
    previous=json.loads((PREVIOUS/'run.json').read_text(encoding='utf-8'));verify_files(ROOT,previous['identity']['code'])
    code=[Path(__file__),ROOT/'stock_screener/rsi_required_features.py',ROOT/'stock_screener/rsi_short_search.py',ROOT/'stock_screener/inverse_entry.py',
        ROOT/'stock_screener/short_horizon.py',ROOT/'scripts/run_rsi_short_inverse.py',ROOT/'scripts/run_exit_ef_comparison.py',ROOT/'stock_screener/exploratory_data.py',
        ROOT/'docs/specs/rsi-required-features-v1.md',ROOT/'tests/test_rsi_required_features.py',ROOT/'tests/test_rsi_short_search.py',ROOT/'tests/test_short_horizon.py',ROOT/'tests/test_inverse_entry.py']
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},code={str(p.relative_to(ROOT)):digest(p) for p in code},
        horizons=HORIZONS,periods=PERIODS,features=FEATURES,pair_order=PAIR_ORDER,max_new_trials=144,
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('入力/コード変更または完了済み。別保存先が必要')
    else:
        state=dict(status='running',identity=identity,environment='local',client_date='2026-11-24',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_175332b5a98943a1ba9bea99074cd8d3',answers=[
            '必要な特徴だけで再評価する','固定候補比較の後、逆算も実施する','この範囲の実装・再診断・照合・保存を承認する'],
            environment='local',new_downloads=0,cache_copies=0,ui_changes=0,capital_backtests=0))
        for n in identity['code']:
            t=OUTPUT/'code'/n;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,t)
        shutil.copy2(ROOT/'docs/specs/rsi-required-features-v1.md',OUTPUT/'specification.md')
    return state


def data():
    events,features,all_ready,frames=inputs()
    eligible=np.load(BASE/'arrays/eligible.npy',mmap_mode='r')[events.stock_index.to_numpy(int),events.signal_session.to_numpy(int)]
    if not np.array_equal(all_ready,eligible&np.isfinite(features).all(axis=1)):raise ArithmeticError('旧準備条件の抽出違反')
    return events,features,all_ready,eligible,frames


def fixed_phase(events,features,old_ready,eligible,frames):
    marker=OUTPUT/'fixed-phase.json'
    if marker.exists():
        saved=json.loads(marker.read_text(encoding='utf-8'));verify_files(OUTPUT,saved['hashes']);return
    previous=pd.read_csv(PREVIOUS/'summary.csv',float_precision='round_trip');fixed=[];recovery=[];rules=[];checks=[]
    for mode in ['staged','full']:
        proof=json.loads((PREVIOUS/mode/'selection.json').read_text(encoding='utf-8'))
        for rule in proof['selected']:
            rules.append(dict(source_mode=mode,**rule));mask=mask_rule(features,rule);ready=ready_mask(features,eligible,rule)
            if (mask&old_ready&~ready).any():raise ArithmeticError('固定旧候補が新集合から消えた')
            for h,f in frames.items():
                valid=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy()
                for period,(lo,hi) in PERIODS.items():
                    old=measure(f,mask,old_ready,period,rule['rule_id']);new=measure(f,mask,ready,period,rule['rule_id'])
                    source=previous[previous['mode'].eq(mode)&previous.rule_id.eq(rule['rule_id'])&previous.horizon.eq(h)&previous.period.eq(period)].iloc[0]
                    fields=[k for k,v in old.items() if k not in ('rule_id','period') and isinstance(v,(int,float,np.integer,np.floating))]
                    np.testing.assert_allclose([old[k] for k in fields],source[fields].to_numpy(float),rtol=1e-10,atol=1e-11,equal_nan=True)
                    checks.append(dict(source_mode=mode,rule_id=rule['rule_id'],horizon=h,period=period,status='matched_previous'))
                    fixed.extend([dict(source_mode=mode,readiness='all8',**old),dict(source_mode=mode,readiness='required',**new)])
                    scope=(f.entry_date.between(lo,hi)&f.horizon_date.le(hi)).to_numpy();before=mask&old_ready&valid&scope;after=mask&ready&valid&scope;added=after&~before;r=f.net_return.to_numpy()
                    if (before&~after).any():raise ArithmeticError('旧有効候補の喪失')
                    np.testing.assert_allclose(r[before].sum()+r[added].sum(),r[after].sum(),rtol=1e-10,atol=1e-9)
                    recovery.append(dict(source_mode=mode,rule_id=rule['rule_id'],horizon=h,period=period,old_count=int(before.sum()),new_count=int(after.sum()),recovered_count=int(added.sum()),
                        old_return_sum=r[before].sum(),recovered_return_sum=r[added].sum(),new_return_sum=r[after].sum(),
                        recovered_profit_100k=np.clip(r[added],0,None).sum()*1e5,recovered_loss_100k=np.clip(r[added],None,0).sum()*1e5,
                        old_day_return=old['day_return'],new_day_return=new['day_return'],day_return_difference=new['day_return']-old['day_return']))
    write_json(OUTPUT/'fixed-rules.json',rules)
    for name,values in [('fixed_summary',fixed),('fixed_recovery',recovery),('fixed_regression_checks',checks)]:pd.DataFrame(values).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(marker,dict(status='completed_and_matched',completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),old_comparisons=len(checks),
        hashes={n:digest(OUTPUT/n) for n in ['fixed-rules.json','fixed_summary.csv','fixed_recovery.csv','fixed_regression_checks.csv']}))
    print('固定6候補の旧96比較一致・新準備条件と復帰96比較保存',flush=True)


def evaluate(rule,features,eligible,events,frames,period):
    ready=ready_mask(features,eligible,rule);mask=mask_rule(features,rule);lo,hi=PERIODS[period]
    fp=fingerprint(mask&ready&events.signal_date.between(lo,hi).to_numpy())
    return [dict(**measure(frames[h],mask,ready,period,rule['rule_id']),signal_fingerprint=fp) for h in HORIZONS]


def choose_mode(mode,fit,selection,events,features,eligible,frames):
    folder=OUTPUT/mode;folder.mkdir(exist_ok=True);marker=folder/'selection.json'
    if marker.exists():
        saved=json.loads(marker.read_text(encoding='utf-8'));verify_files(folder,saved['hashes']);return saved
    q,counts=per_feature_quantiles(features,eligible,events,fit)
    pd.DataFrame(q,index=FEATURES,columns=['q20','q40','q60','q80']).to_csv(folder/'thresholds.csv',float_format='%.17g')
    pd.DataFrame(dict(feature=FEATURES,observations=counts)).to_csv(folder/'threshold_counts.csv',index=False)
    rules=single_rules(q);scores=[]
    for rule in rules:scores.extend(evaluate(rule,features,eligible,events,frames,fit))
    singles=list(scores);records={r['rule_id']:r for r in rules};seen={r['signal_fingerprint'] for r in scores};tried=set();attempts=[];trial_scores=[]
    for target in PAIR_ORDER:
        rank=ranked(singles,target);positive=rank[rank.day_excess_parent.gt(0)].head(16);order={key:i for i,key in enumerate(rank.rule_id)}
        pairs=sorted(itertools.combinations(positive.rule_id,2),key=lambda ab:(order[ab[0]]+order[ab[1]],*sorted(ab)));used=0
        for a,b in pairs:
            if used>=2:break
            a,b=sorted([a,b]);rid=a+'__AND__'+b
            if rid in tried or records[a]['terms'][0]['feature']==records[b]['terms'][0]['feature']:continue
            tried.add(rid);used+=1;rule=dict(rule_id=rid,terms=records[a]['terms']+records[b]['terms'],kind='and',parents=[a,b],origin_horizon=target)
            rows=evaluate(rule,features,eligible,events,frames,fit);origin=next(r for r in rows if r['horizon']==target)
            accepted=origin['eligible'] and origin['signal_fingerprint'] not in seen
            attempts.append(dict(rule=rule,target_horizon=target,accepted=bool(accepted),signal_fingerprint=origin['signal_fingerprint']))
            trial_scores.extend(dict(**r,origin_horizon=target,accepted=bool(accepted)) for r in rows)
            if accepted:rules.append(rule);scores.extend(rows);seen.add(origin['signal_fingerprint'])
    write_json(folder/'candidate-freeze.json',dict(mode=mode,fit_period=fit,selection_period=selection,rules=rules,and_attempts=attempts,
        created_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),candidate_count=len(rules),trial_count=64+len(attempts),readiness='required_only'))
    pd.DataFrame(scores).to_csv(folder/'fit_scores.csv',index=False,float_format='%.17g');pd.DataFrame(trial_scores).to_csv(folder/'and_scores.csv',index=False,float_format='%.17g')
    validation=scores if fit==selection else [r for rule in rules for r in evaluate(rule,features,eligible,events,frames,selection)]
    pd.DataFrame(validation).to_csv(folder/'selection_scores.csv',index=False,float_format='%.17g')
    fingerprints={r['rule_id']:r['signal_fingerprint'] for r in validation};selected_roles=choose_three(validation,fingerprints)
    selected=[dict(**next(r for r in rules if r['rule_id']==s['rule_id']),role=s['role'],selection_horizon=s['selection_horizon']) for s in selected_roles]
    profile=rank_profile(validation);profiles=[]
    for key,p in profile.items():
        pct=[r['rank_percentile'] for r in p.values()];profiles.append(dict(rule_id=key,supported_horizons=len(p),positive_horizons=sum(r['day_excess_parent']>0 for r in p.values()),
            worst_percentile=min(pct),mean_percentile=np.mean(pct),**{f'rank_percentile_{h}':p[h]['rank_percentile'] if h in p else np.nan for h in HORIZONS}))
    pd.DataFrame(profiles).to_csv(folder/'selection_profiles.csv',index=False,float_format='%.17g')
    proof=dict(status='selected_and_frozen',mode=mode,fit_period=fit,selection_period=selection,selected=selected,candidate_count=len(rules),trial_count=64+len(attempts),
        selected_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),hashes={p.name:digest(p) for p in folder.iterdir() if p.is_file() and p.name!='selection.json'})
    write_json(marker,proof);print('必要特徴逆算の候補固定',mode,len(rules),[(s['role'],s['rule_id'],s['selection_horizon']) for s in selected],flush=True)
    return proof


def run():
    started=time.perf_counter();state=initialize();events,features,old_ready,eligible,frames=data()
    fixed_phase(events,features,old_ready,eligible,frames)
    staged=choose_mode('staged','train','validation',events,features,eligible,frames)
    full=choose_mode('full','all','all',events,features,eligible,frames)
    if staged['trial_count']+full['trial_count']>144:raise ArithmeticError('新探索上限超過')
    targets=[('baseline','rsi_original',np.ones(len(events),bool),np.ones(len(events),bool)),('baseline','rsi_eligible',np.ones(len(events),bool),eligible),
        ('baseline','rsi_all8',np.ones(len(events),bool),old_ready)]
    selected_rules=[]
    (OUTPUT/'selected_ids').mkdir(exist_ok=True)
    for mode,p in [('staged',staged),('full',full)]:
        for r in p['selected']:
            mask=mask_rule(features,r);ready=ready_mask(features,eligible,r);targets.append((mode,r['rule_id'],mask,ready));selected_rules.append(dict(mode=mode,**r,required_features=required_features(r)))
            pd.DataFrame(dict(event_id=events.loc[mask&ready,'event_id'].to_numpy())).to_parquet(OUTPUT/'selected_ids'/f'{mode}--{r["rule_id"]}.parquet',index=False,compression='zstd')
    write_json(OUTPUT/'selected-rules.json',selected_rules)
    summary=[];annual=[];stocks=[];missed=[];exclusions=[]
    for h,f in frames.items():
        valid=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy();returned=f.net_return.to_numpy()
        for mode,rid,mask,ready in targets:
            for period,(lo,hi) in PERIODS.items():
                summary.append(dict(mode=mode,**measure(f,mask,ready,period,rid)))
                if mode!='baseline':
                    scope=(f.entry_date.between(lo,hi)&f.horizon_date.le(hi)).to_numpy();base=eligible&valid&scope;prepared=base&ready;passed=prepared&mask;failed=prepared&~mask;unprepared=base&~ready
                    missed.append(dict(mode=mode,rule_id=rid,horizon=h,period=period,base_count=int(base.sum()),prepared_count=int(prepared.sum()),
                        unprepared_count=int(unprepared.sum()),kept_count=int(passed.sum()),failed_count=int(failed.sum()),retained_fraction=passed.sum()/base.sum() if base.any() else np.nan,
                        kept_return_sum=returned[passed].sum(),failed_return_sum=returned[failed].sum(),unprepared_return_sum=returned[unprepared].sum(),
                        missed_profit_100k=np.clip(returned[failed],0,None).sum()*1e5,avoided_loss_100k=-np.clip(returned[failed],None,0).sum()*1e5))
            for year in range(2019,2026):
                scope=(f.entry_date.dt.year.eq(year)&f.horizon_date.dt.year.eq(year)).to_numpy()
                annual.append(dict(mode=mode,year=year,**measure(f,mask&scope,ready,'all',rid)))
            g=f.loc[mask&ready&valid]
            for ticker,group in g.groupby('ticker'):
                stocks.append(dict(mode=mode,rule_id=rid,horizon=h,ticker=ticker,count=len(group),sum_returns=group.net_return.sum(),positive_count=int(group.net_return.gt(0).sum()),mean_mae=group.mae.mean()))
            exclusions.append(dict(mode=mode,rule_id=rid,horizon=h,prepared_signals=int(ready.sum()),passing_signals=int((ready&mask).sum()),
                future_insufficient=int((ready&mask&f.horizon_date.isna().to_numpy()).sum()),purchase_infeasible=int((ready&mask&~f.purchase_feasible.to_numpy()).sum()),
                invalid_endpoint=int((ready&mask&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum()),invalid_path=int((ready&mask&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()),
                valid=len(g),parent_unmatched=int(g.parent_return.isna().sum()),peer_unmatched=int(g.peer_return.isna().sum())))
        print('新方式の最終集計',h,'日',flush=True)
    for name,values in [('summary',summary),('annual',annual),('stock_contributions',stocks),('missed_and_avoided',missed),('exclusions',exclusions)]:
        pd.DataFrame(values).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-started,total_new_trials=staged['trial_count']+full['trial_count'])
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'code' not in p.relative_to(OUTPUT).parts and p.name not in ('run.json','completion.json')}
    write_json(OUTPUT/'run.json',state);print('固定6候補比較と新144上限探索の計算保存完了。独立照合待ち。',flush=True)

if __name__=='__main__':run()
