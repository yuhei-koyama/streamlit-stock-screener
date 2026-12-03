"""RSI2の8特徴を全4期限で逆算。既存キャッシュ参照のみ、最大144条件/試行。"""
from pathlib import Path
import gc,itertools,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.exploratory_data import digest
from stock_screener.inverse_entry import FEATURES,single_rules,rule_text,PERIODS
from stock_screener.rsi_short_search import (HORIZONS,PAIR_ORDER,parent_reference,mask_rule,fingerprint,fit_thresholds,
    measure,ranked,rank_profile,choose_three)

BASE=ROOT/'artifacts/signal-quality-diagnosis-20261121-02'
FEATURE_CACHE=ROOT/'artifacts/inverse-entry-search-20261124-01'
SHORT=ROOT/'artifacts/short-horizon-diagnosis-20261124-01'
OUTPUT=ROOT/'artifacts/rsi-short-inverse-20261124-01'
NEW_COLUMNS=[0,1,2,3,4,6,7]


def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def initialize():
    files=[]
    for parent in [BASE,FEATURE_CACHE,SHORT]:
        proof=json.loads((parent/'completion.json').read_text(encoding='utf-8'))
        if proof['status']!='completed_and_reviewed':raise ValueError('再利用元が未完了 '+str(parent))
        verify_files(parent,proof['hashes'])
        manifest=parent/'run.json' if (parent/'run.json').exists() else parent/'preparation.json'
        files.extend([parent/'completion.json',manifest,*[parent/n for n in proof['hashes']]])
    feature_state=json.loads((FEATURE_CACHE/'run.json').read_text(encoding='utf-8'))['identity']['inputs']
    short_state=json.loads((SHORT/'run.json').read_text(encoding='utf-8'))['identity']['inputs']
    for name in set(feature_state)&set(short_state):
        if feature_state[name]!=short_state[name]:raise ValueError('再利用元の共通入力が異なる '+name)
    code=[Path(__file__),ROOT/'stock_screener/rsi_short_search.py',ROOT/'stock_screener/inverse_entry.py',ROOT/'stock_screener/short_horizon.py',
        ROOT/'docs/specs/rsi-short-inverse-v1.md',ROOT/'tests/test_rsi_short_search.py',ROOT/'tests/test_short_horizon.py',ROOT/'tests/test_inverse_entry.py',
        ROOT/'scripts/run_exit_ef_comparison.py',ROOT/'stock_screener/exploratory_data.py']
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},code={str(p.relative_to(ROOT)):digest(p) for p in code},
        horizons=HORIZONS,primary=5,pair_order=PAIR_ORDER,features=FEATURES,periods=PERIODS,max_trials=144,
        roles=['primary_5','balanced_4','alternative_horizon'],runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('入力/コード変更または完了済み。別保存先が必要')
    else:
        state=dict(status='running',identity=identity,environment='local',client_date='2026-11-24',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_071abeb52861480aaf672b474d83e19a',answers=[
            '主評価にはしつつも、それにとらわれない幅広い逆算をしてほしい','この探索範囲と2方式を採用する','この範囲の実装・診断・照合・保存を承認する'],
            interpretation='5日主表示、全4期限からAND候補と3役割を選ぶ。RSI2/8特徴/最大144/各方式最大3は維持。',
            environment='local',new_downloads=0,feature_copies=0,ui_changes=0,capital_backtests=0))
        for name in identity['code']:
            t=OUTPUT/'code'/name;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,t)
        shutil.copy2(ROOT/'docs/specs/rsi-short-inverse-v1.md',OUTPUT/'specification.md')
    return state


def inputs():
    settings=pd.read_csv(BASE/'settings.csv');ids=settings.setting_id.tolist();rsi=ids.index('rsi2_screen_v1')
    events=pd.read_parquet(BASE/'events.parquet');events=events[(events.membership.to_numpy()&(1<<rsi))!=0].copy().reset_index(drop=True)
    cols=['event_id','stock_index','signal_session','ticker','signal_date','entry_date'];events=events[cols]
    stock=events.stock_index.to_numpy(int);session=events.signal_session.to_numpy(int)
    arrays={n:np.load(BASE/'arrays'/f'{n}.npy',mmap_mode='r') for n in ['features','eligible','feasible','quantity','masks']}
    if not arrays['masks'][stock,rsi,session].all():raise ValueError('RSI2イベント抽出不一致')
    features=np.full((len(events),8),np.nan)
    for path in sorted((FEATURE_CACHE/'feature-shards').glob('*.npz')):
        metadata=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'));lo=metadata['start'];n=metadata['count']
        if digest(path)!=metadata['sha256']:raise ValueError('特徴の元データが変更された')
        positions=np.flatnonzero((stock>=lo)&(stock<lo+n))
        with np.load(path) as part:values=part['features'][stock[positions]-lo,session[positions],:]
        features[np.ix_(positions,NEW_COLUMNS)]=values
    features[:,5]=arrays['features'][stock,session,2]
    known=np.isfinite(features).all(axis=1)&arrays['eligible'][stock,session]
    benchmark=pd.read_csv(SHORT/'benchmarks.csv',parse_dates=['signal_date','entry_date','horizon_date'],float_precision='round_trip')
    frames={}
    for h in HORIZONS:
        data=pd.read_parquet(SHORT/f'outcomes_{h}.parquet').set_index('event_id').reindex(events.event_id)
        if data.index.duplicated().any() or len(data)!=len(events):raise ValueError('短期評価のイベントID違反')
        f=events.copy()
        for name in data.columns:f[name]=data[name].to_numpy()
        f['purchase_feasible']=arrays['feasible'][stock,session];f['quantity']=arrays['quantity'][stock,session]
        b=benchmark[benchmark.horizon.eq(h)].set_index('signal_date').reindex(events.signal_date)
        f['all_country_return']=b.all_country_return.to_numpy();f['topix_return']=b.topix_return.to_numpy()
        f['excess_fund']=f.net_return-f.all_country_return;f['excess_topix']=f.net_return-f.topix_return;f['horizon']=h
        f['parent_return'],f['parent_count']=parent_reference(f)
        frames[h]=f
    return events,features,known,frames


def evaluate(rule,features,known,events,frames,period):
    mask=mask_rule(features,rule);lo,hi=PERIODS[period]
    fp=fingerprint(mask&known&events.signal_date.between(lo,hi).to_numpy())
    return [dict(**measure(frames[h],mask,known,period,rule['rule_id']),signal_fingerprint=fp) for h in HORIZONS]


def choose_mode(mode,fit,selection,events,features,known,frames):
    folder=OUTPUT/mode;folder.mkdir(exist_ok=True);marker=folder/'selection.json'
    if marker.exists():
        saved=json.loads(marker.read_text(encoding='utf-8'));verify_files(folder,saved['hashes']);return saved
    q=fit_thresholds(features,known,events,fit)
    pd.DataFrame(q,index=FEATURES,columns=['q20','q40','q60','q80']).to_csv(folder/'thresholds.csv',float_format='%.17g')
    rules=single_rules(q);fit_rows=[]
    for rule in rules:fit_rows.extend(evaluate(rule,features,known,events,frames,fit))
    single_rows=list(fit_rows);by_id={r['rule_id']:r for r in rules};seen={r['signal_fingerprint'] for r in fit_rows};attempts=[];trial_scores=[];tried=set()
    for target in PAIR_ORDER:
        rank=ranked(single_rows,target);positive=rank[rank.day_excess_parent.gt(0)].head(16);order={key:i for i,key in enumerate(rank.rule_id)}
        pairs=sorted(itertools.combinations(positive.rule_id,2),key=lambda ab:(order[ab[0]]+order[ab[1]],*sorted(ab)))
        used=0
        for a,b in pairs:
            if used>=2:break
            a,b=sorted([a,b]);rid=a+'__AND__'+b
            if rid in tried or by_id[a]['terms'][0]['feature']==by_id[b]['terms'][0]['feature']:continue
            tried.add(rid);used+=1
            rule=dict(rule_id=rid,terms=by_id[a]['terms']+by_id[b]['terms'],kind='and',parents=[a,b],origin_horizon=target)
            rows=evaluate(rule,features,known,events,frames,fit);selected=next(r for r in rows if r['horizon']==target)
            accepted=selected['eligible'] and selected['signal_fingerprint'] not in seen
            attempts.append(dict(rule=rule,target_horizon=target,accepted=bool(accepted),signal_fingerprint=selected['signal_fingerprint']))
            trial_scores.extend(dict(**r,origin_horizon=target,accepted=bool(accepted)) for r in rows)
            if accepted:rules.append(rule);fit_rows.extend(rows);seen.add(selected['signal_fingerprint'])
    write_json(folder/'candidate-freeze.json',dict(mode=mode,fit_period=fit,selection_period=selection,rules=rules,
        created_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),and_attempts=attempts,single_rules=64,candidate_count=len(rules),trial_count=64+len(attempts)))
    pd.DataFrame(fit_rows).to_csv(folder/'fit_scores.csv',index=False,float_format='%.17g')
    pd.DataFrame(trial_scores).to_csv(folder/'and_scores.csv',index=False,float_format='%.17g')
    validation=fit_rows if fit==selection else [r for rule in rules for r in evaluate(rule,features,known,events,frames,selection)]
    pd.DataFrame(validation).to_csv(folder/'selection_scores.csv',index=False,float_format='%.17g')
    fingerprints={r['rule_id']:r['signal_fingerprint'] for r in validation};selection_rows=choose_three(validation,fingerprints)
    selected=[dict(**next(r for r in rules if r['rule_id']==s['rule_id']),role=s['role'],selection_horizon=s['selection_horizon']) for s in selection_rows]
    profile=rank_profile(validation);profiles=[]
    for key,p in profile.items():
        pct=[r['rank_percentile'] for r in p.values()]
        profiles.append(dict(rule_id=key,supported_horizons=len(p),positive_horizons=sum(r['day_excess_parent']>0 for r in p.values()),
            worst_percentile=min(pct),mean_percentile=np.mean(pct),**{f'rank_percentile_{h}':p[h]['rank_percentile'] if h in p else np.nan for h in HORIZONS}))
    pd.DataFrame(profiles).to_csv(folder/'selection_profiles.csv',index=False,float_format='%.17g')
    proof=dict(status='selected_and_frozen',mode=mode,fit_period=fit,selection_period=selection,candidate_count=len(rules),
        trial_count=64+len(attempts),selected=selected,selected_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),
        hashes={p.name:digest(p) for p in folder.iterdir() if p.is_file() and p.name!='selection.json'})
    write_json(marker,proof)
    print('RSI2条件固定',mode,len(rules),'候補',[(s['role'],s['rule_id'],s['selection_horizon']) for s in selected],flush=True)
    return proof


def run():
    started=time.perf_counter();state=initialize();events,features,known,frames=inputs()
    write_json(OUTPUT/'source-extraction.json',dict(events=len(events),common_feature_events=int(known.sum()),
        feature_values_sha256=digest_bytes(features),event_ids_sha256=digest_bytes(events.event_id.to_numpy()),
        source_event_file=str((BASE/'events.parquet').relative_to(ROOT)),feature_copies=0,outcome_copies=0))
    staged=choose_mode('staged','train','validation',events,features,known,frames)
    full=choose_mode('full','all','all',events,features,known,frames)
    if staged['trial_count']+full['trial_count']>144:raise ArithmeticError('試行上限超過')
    rows=[];annual=[];stocks=[];missed=[];admission=[];rules_index=[]
    for mode,p in [('staged',staged),('full',full)]:rules_index.extend(dict(mode=mode,**r,text=rule_text(r)) for r in p['selected'])
    write_json(OUTPUT/'selected-rules.json',rules_index)
    (OUTPUT/'selected_ids').mkdir(exist_ok=True)
    targets=[('baseline','rsi_original',np.ones(len(events),bool),np.ones(len(events),bool)),('baseline','rsi_common',np.ones(len(events),bool),known)]
    for mode,p in [('staged',staged),('full',full)]:
        for r in p['selected']:
            mask=mask_rule(features,r);targets.append((mode,r['rule_id'],mask,known))
            pd.DataFrame(dict(event_id=events.loc[mask&known,'event_id'].to_numpy())).to_parquet(OUTPUT/'selected_ids'/f'{mode}--{r["rule_id"]}.parquet',index=False,compression='zstd')
    for h in HORIZONS:
        f=frames[h];valid=f.return_valid&f.path_valid&f.purchase_feasible
        for mode,rid,mask,common in targets:
            for period in PERIODS:
                rows.append(dict(mode=mode,**measure(f,mask,common,period,rid)))
                if mode!='baseline':
                    lo,hi=PERIODS[period];scope=f.entry_date.between(lo,hi)&f.horizon_date.le(hi)
                    base=known&valid.to_numpy()&scope.to_numpy();kept=base&mask;omitted=base&~mask
                    gains=f.net_return.to_numpy()
                    missed.append(dict(mode=mode,rule_id=rid,horizon=h,period=period,parent_common_count=int(base.sum()),
                        kept=int(kept.sum()),omitted=int(omitted.sum()),retained_fraction=kept.sum()/base.sum() if base.any() else np.nan,
                        kept_return_sum=gains[kept].sum(),omitted_return_sum=gains[omitted].sum(),
                        missed_profit_100k=np.clip(gains[omitted],0,None).sum()*1e5,avoided_loss_100k=-np.clip(gains[omitted],None,0).sum()*1e5))
            for year in range(2019,2026):
                scope=f.entry_date.dt.year.eq(year)&f.horizon_date.dt.year.eq(year)
                annual.append(dict(mode=mode,year=year,**measure(f,mask&scope.to_numpy(),common,'all',rid)))
            selected=mask&common&valid.to_numpy();g=f.loc[selected]
            for ticker,group in g.groupby('ticker'):
                stocks.append(dict(mode=mode,rule_id=rid,horizon=h,ticker=ticker,count=len(group),sum_returns=group.net_return.sum(),
                    positive_count=int(group.net_return.gt(0).sum()),mean_mae=group.mae.mean()))
            admission.append(dict(mode=mode,rule_id=rid,horizon=h,feature_signals=int((mask&common).sum()),
                future_insufficient=int((mask&common&f.horizon_date.isna().to_numpy()).sum()),
                purchase_infeasible=int((mask&common&~f.purchase_feasible.to_numpy()).sum()),invalid_endpoint=int((mask&common&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum()),
                invalid_path=int((mask&common&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()),valid=len(g),parent_unmatched=int(g.parent_return.isna().sum()),peer_unmatched=int(g.peer_return.isna().sum())))
        print('RSI2最終候補評価',h,'日',flush=True)
    for name,values in [('summary',rows),('annual',annual),('stock_contributions',stocks),('missed_and_avoided',missed),('exclusions',admission)]:
        pd.DataFrame(values).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-started,total_trials=staged['trial_count']+full['trial_count'],
        selected=dict(staged=len(staged['selected']),full=len(full['selected'])))
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'code' not in p.relative_to(OUTPUT).parts and p.name not in ('run.json','completion.json')}
    write_json(OUTPUT/'run.json',state)
    print('RSI2全期限逆算の計算・保存完了。独立照合待ち。',flush=True)


def digest_bytes(values):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()

if __name__=='__main__':run()
