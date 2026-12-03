"""承認済み8特徴・段階別と全期間の入口逆算診断。原価格と将来値を再利用。"""
from pathlib import Path
import gc,itertools,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.exploratory_data import digest
from stock_screener.inverse_entry import (FEATURES,FEATURE_NAMES,QUANTILES,PERIODS,entry_features,fit_thresholds,
    single_rules,rule_mask,fingerprint,rule_text,rank_rows,make_outcomes,measure)

SOURCE=ROOT/'artifacts/signal-quality-diagnosis-20261121-02'
PREPARED=ROOT/'artifacts/after-tax-strategy-search-20261115-01/prepared.pickle'
OUTPUT=ROOT/'artifacts/inverse-entry-search-20261124-01'
NEW_COLUMNS=[0,1,2,3,4,6,7]


def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def initialize():
    complete=json.loads((SOURCE/'completion.json').read_text(encoding='utf-8'))
    if complete['status']!='completed_and_reviewed':raise ValueError('元診断が未完了')
    verify_files(SOURCE,complete['hashes'])
    preparation=json.loads((SOURCE/'preparation.json').read_text(encoding='utf-8'))
    verify_files(ROOT,preparation['identity']['inputs'])
    files=[PREPARED,PREPARED.with_suffix('.json'),SOURCE/'completion.json',SOURCE/'preparation.json',
        *[SOURCE/n for n in complete['hashes']]]
    code=[Path(__file__),ROOT/'stock_screener/inverse_entry.py',ROOT/'tests/test_inverse_entry.py',
        ROOT/'docs/specs/inverse-entry-search-v1.md',*ROOT.joinpath('stock_screener').glob('*.py'),
        ROOT/'scripts/run_after_tax_search.py',ROOT/'scripts/run_exit_ef_comparison.py']
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},
        code={str(p.relative_to(ROOT)):digest(p) for p in code},features=FEATURES,quantiles=QUANTILES,periods=PERIODS,
        modes=dict(staged=dict(fit='train',select='validation'),full=dict(fit='all',select='all')),
        rank=['日付均等の同日同層相手に対する成功割合差','対応リターン差','件数','ID'],
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity:raise ValueError('入力/条件/コード変更。別保存先が必要')
        if (OUTPUT/'completion.json').exists():raise ValueError('完了済み。保存結果を参照')
    else:
        state=dict(status='running',identity=identity,environment='local',client_date='2026-11-24',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(primary_call='call_fb8521d7f7934f969ab52073ee3c5342',
            primary_answers=['この成功基準を採用する','8特徴・最大72条件の探索を採用する','この範囲の実装・診断・照合・保存を承認する'],
            additional_call='call_51001f49910f41659320fef96d67341d',additional_answer='全期間探索も比較用に追加する',
            stocks=3641,modes=['staged','full'],new_downloads=0,ui_changes=0,capital_backtests=0,environment='local'))
        for name in identity['code']:
            target=OUTPUT/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
        shutil.copy2(ROOT/'docs/specs/inverse-entry-search-v1.md',OUTPUT/'specification.md')
    return state


def inputs():
    tickers=pd.read_csv(SOURCE/'tickers.csv').ticker.tolist();days=pd.DatetimeIndex(pd.read_csv(SOURCE/'days.csv',parse_dates=['date']).date)
    arrays={n:np.load(SOURCE/'arrays'/f'{n}.npy',mmap_mode='r') for n in ['features','outcomes','quality','feasible','eligible','masks']}
    cells=np.load(SOURCE/'matching_cells.npy',mmap_mode='r');bench=pd.read_csv(SOURCE/'benchmarks.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    if len(tickers)!=3641 or not days.equals(bench.index):raise ValueError('元の日付/対象不一致')
    return tickers,days,arrays,cells,bench


def prepare(tickers,days,arrays):
    marker=OUTPUT/'features-completed.json'
    if marker.exists():
        proof=json.loads(marker.read_text(encoding='utf-8'));verify_files(OUTPUT,proof['hashes']);return
    started=time.perf_counter();raw=read_pickle(PREPARED);prices=raw[1];grid=raw[3];grid=grid[(grid>='2017-01-01')&(grid<='2025-12-30')]
    reference=prices['1306.T'].Close.reindex(grid)
    (OUTPUT/'feature-shards').mkdir(exist_ok=True)
    for lo in range(0,len(tickers),100):
        names=tickers[lo:lo+100];file=OUTPUT/'feature-shards'/f'{lo//100:03d}.npz';proof=file.with_suffix('.json')
        if proof.exists():
            saved=json.loads(proof.read_text(encoding='utf-8'))
            if saved['start']!=lo or digest(file)!=saved['sha256']:raise ValueError('特徴の途中再開不一致')
            continue
        values=np.full((len(names),len(days),7),np.nan)
        for local,ticker in enumerate(names):
            atr=pd.Series(arrays['features'][lo+local,:,2],index=days)
            features=entry_features(prices[ticker].reindex(grid),reference,atr).reindex(days)
            values[local]=features.iloc[:,NEW_COLUMNS].to_numpy(float)
        np.savez_compressed(file,features=values)
        write_json(proof,dict(start=lo,count=len(names),columns=[FEATURES[i] for i in NEW_COLUMNS],sha256=digest(file)))
        print('新7特徴',lo+len(names),'/',len(tickers),flush=True)
    write_json(marker,dict(status='completed',stocks=len(tickers),sessions=len(days),new_features=7,reused_features=['atr_ratio'],seconds=time.perf_counter()-started,
        hashes={str(p.relative_to(OUTPUT)):digest(p) for p in (OUTPUT/'feature-shards').iterdir() if p.is_file()}))
    del raw,prices;gc.collect()


def load_features(tickers,days,arrays):
    features=np.full((len(tickers),len(days),8),np.nan)
    for p in sorted((OUTPUT/'feature-shards').glob('*.npz')):
        saved=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'));lo=saved['start'];count=saved['count']
        if digest(p)!=saved['sha256']:raise ValueError('特徴ハッシュ不一致')
        with np.load(p) as part:
            values=part['features']
            for k,j in enumerate(NEW_COLUMNS):features[lo:lo+count,:,j]=values[:,:,k]
    features[:,:,5]=arrays['features'][:,:,2]
    known=np.isfinite(features).all(axis=2)&arrays['eligible']
    return features,known


def evaluate_rule(features,known,days,out,rule,period):
    mask=rule_mask(features,rule)
    row=measure(mask,known,days,out,63,period,rule['rule_id'])
    # 指標/期間だけの判定集合を指紋化し、利益の類似で重複判定しない。
    lo,hi=PERIODS[period];scope=(days>=lo)&(days<=hi)
    row['signal_fingerprint']=fingerprint(mask&known&scope[None,:])
    return row


def choose_mode(mode,fit,selection,features,known,days,out):
    directory=OUTPUT/mode;directory.mkdir(exist_ok=True);marker=directory/'selection.json'
    if marker.exists():
        saved=json.loads(marker.read_text(encoding='utf-8'));verify_files(directory,saved['hashes']);return saved
    q=fit_thresholds(features,known,days,fit)
    pd.DataFrame(q,index=FEATURES,columns=['q20','q40','q60','q80']).to_csv(directory/'thresholds.csv',float_format='%.17g')
    rules=single_rules(q);train=[]
    for rule in rules:
        train.append(evaluate_rule(features,known,days,out,rule,fit))
    ranked=rank_rows(train);positive=[r for r in ranked if r['success_uplift']>0][:16]
    index={r['rule_id']:r for r in rules};order={r['rule_id']:i for i,r in enumerate(ranked)}
    pairs=sorted(itertools.combinations(positive,2),key=lambda pair:(order[pair[0]['rule_id']]+order[pair[1]['rule_id']],pair[0]['rule_id'],pair[1]['rule_id']))
    seen={r['signal_fingerprint'] for r in train};attempts=[]
    for a,b in pairs:
        if len(attempts)>=8:break
        first=index[a['rule_id']];second=index[b['rule_id']]
        if first['terms'][0]['feature']==second['terms'][0]['feature']:continue
        rule=dict(rule_id=first['rule_id']+'__AND__'+second['rule_id'],terms=first['terms']+second['terms'],kind='and',parents=[first['rule_id'],second['rule_id']])
        row=evaluate_rule(features,known,days,out,rule,fit)
        accepted=row['eligible'] and row['signal_fingerprint'] not in seen
        attempts.append(dict(**row,accepted=accepted))
        if accepted:rules.append(rule);train.append(row);seen.add(row['signal_fingerprint'])
    # 支持不足/重複も含め最大8試行。落ちた案の代わりを追加探索しない。
    pd.DataFrame(train).to_csv(directory/'fit_scores.csv',index=False,float_format='%.17g')
    pd.DataFrame(attempts).to_csv(directory/'and_admissions.csv',index=False,float_format='%.17g')
    write_json(directory/'candidate-freeze.json',dict(mode=mode,fit_period=fit,selection_period=selection,rules=rules,
        created_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),rule_count=len(rules),
        criterion='success_uplift then paired_excess_return then count then ID',single_rules=64,and_rules=len(rules)-64))
    validation=train if fit==selection else [evaluate_rule(features,known,days,out,r,selection) for r in rules]
    pd.DataFrame(validation).to_csv(directory/'selection_scores.csv',index=False,float_format='%.17g')
    chosen=[];fingerprints=set()
    for row in rank_rows(validation):
        if row['signal_fingerprint'] in fingerprints:continue
        chosen.append(row['rule_id']);fingerprints.add(row['signal_fingerprint'])
        if len(chosen)==3:break
    selected=[r for key in chosen for r in rules if r['rule_id']==key]
    proof=dict(status='selected_and_frozen',mode=mode,fit_period=fit,selection_period=selection,selected=selected,
        selected_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),candidate_count=len(rules),
        hashes={p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.name!='selection.json'})
    write_json(marker,proof)
    print('候補固定',mode,len(rules),'条件から',chosen,flush=True)
    return proof


def run():
    started=time.perf_counter();state=initialize();tickers,days,arrays,cells,bench=inputs()
    prepare(tickers,days,arrays);features,known=load_features(tickers,days,arrays)
    pd.DataFrame(dict(date=days,known_candidates=known.sum(axis=0),original_eligible=arrays['eligible'].sum(axis=0))).to_csv(OUTPUT/'daily_coverage.csv',index=False)
    out=make_outcomes(arrays['outcomes'],arrays['quality'],arrays['feasible'],arrays['eligible'],cells,bench,1,63)
    staged=choose_mode('staged','train','validation',features,known,days,out)
    # 段階別を固定してから、独立した全期間方式を作る。
    full=choose_mode('full','all','all',features,known,days,out)
    del out;gc.collect()
    rows=[];annual=[];stock_rows=[];lookup=[];exclusions=[]
    for mode,proof in [('staged',staged),('full',full)]:
        lookup.extend(dict(mode=mode,**r,text=rule_text(r)) for r in proof['selected'])
    write_json(OUTPUT/'selected-rules.json',lookup)
    anti=np.asarray(arrays['masks'][:,1,:],bool);allmask=np.ones_like(anti)
    for hi,h in enumerate((21,63,126)):
        out=make_outcomes(arrays['outcomes'],arrays['quality'],arrays['feasible'],arrays['eligible'],cells,bench,hi,h)
        masks=[('baseline','universe',allmask,known),('baseline','anti_common',anti,known),('baseline','anti_original',anti,np.ones_like(known))]
        for mode,proof in [('staged',staged),('full',full)]:
            masks.extend((mode,r['rule_id'],rule_mask(features,r),known) for r in proof['selected'])
        for mode,rid,mask,common in masks:
            for period in PERIODS:
                rows.append(dict(mode=mode,**measure(mask,common,days,out,h,period,rid)))
            # 年別は期限まで同じ年に入るものだけ。期間定義を一時変更せず明示マスク。
            for year in range(2019,2026):
                within=np.zeros(len(days),bool)
                for i in range(max(0,len(days)-h-1)):within[i]=days[i+1].year==year and days[i+1+h].year==year
                annual.append(dict(mode=mode,year=year,**measure(mask&within[None,:],common,days,out,h,'all',rid)))
            # 購入不可/将来不足/途中不良等の排他的ではない監査件数を残す。
            selected=mask&common;valid=selected&out.valid
            count=valid.sum(axis=1);pnl=np.where(valid,out.returned,0).sum(axis=1)
            win=np.where(valid,out.success,0).sum(axis=1)
            stock_rows.extend(dict(mode=mode,rule_id=rid,horizon=h,ticker=tickers[i],count=int(count[i]),sum_returns=float(pnl[i]),successes=int(win[i])) for i in np.flatnonzero(count))
            enough=np.zeros(len(days),bool);enough[:max(0,len(days)-h-1)]=True
            q=arrays['quality'][:,hi,:]
            exclusions.append(dict(mode=mode,rule_id=rid,horizon=h,signals=int(selected.sum()),
                future_insufficient=int((selected&~enough[None,:]).sum()),purchase_infeasible=int((selected&~arrays['feasible']).sum()),
                endpoint_invalid=int((selected&enough[None,:]&((q&1)==0)).sum()),
                path_invalid=int((selected&((q&1)>0)&((q&2)==0)).sum()),valid=int(valid.sum()),no_comparison=int((valid&~np.isfinite(out.peer_return)).sum())))
        print('最終候補と基準の診断',h,flush=True);del out,masks;gc.collect()
    for name,records in [('summary',rows),('annual',annual),('stock_contributions',stock_rows),('exclusions',exclusions)]:
        pd.DataFrame(records).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-started,selected=dict(staged=len(staged['selected']),full=len(full['selected'])))
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and 'code' not in p.relative_to(OUTPUT).parts and p.name not in ('run.json','completion.json')}
    write_json(OUTPUT/'run.json',state)
    print('逆算2方式の計算・保存完了。独立照合待ち。',flush=True)

if __name__=='__main__':run()
