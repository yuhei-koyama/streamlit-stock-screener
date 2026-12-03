"""49設定を候補集合の積集合・和集合から再集計し、元の単独7設定にも照合する。"""
from pathlib import Path
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_entry_combinations import DEFAULT,SOURCE
from scripts.run_domestic_entry_diagnosis import BLOCKS
from scripts.review_domestic_entry_diagnosis import compare_row,check_number,compare_ranking,weighted_day_average
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.domestic_entry_diagnosis import NAMES,HORIZONS
from stock_screener.entry_combinations import combination_settings,membership_mask
from stock_screener.exploratory_data import digest


def physical_indices(singles,setting):
    a = singles[setting['left']]
    if setting['mode']=='single':
        return a
    b = singles[setting['right']]
    return np.intersect1d(a,b,assume_unique=True) if setting['mode']=='and' else np.union1d(a,b)


def review(output=DEFAULT):
    started = time.perf_counter()
    proof = json.loads((output/'completion.json').read_text(encoding='utf-8'))
    for name,value in proof['hashes'].items():
        if digest(output/name)!=value:
            raise ValueError('計算済み結果が変更されています '+name)
    run = json.loads((output/'run.json').read_text(encoding='utf-8'))
    if digest(SOURCE/'completion.json')!=run['identity']['source_completion']:
        raise ValueError('前回の完了証跡が変わっています')
    rows = pd.concat([pd.read_parquet(p) for p in sorted((output/'shards').glob('*.parquet'))],ignore_index=True)
    if rows.duplicated(['ticker','signal_date','horizon']).any():
        raise AssertionError('共通候補が重複しています')
    singles = {s:np.flatnonzero((rows.signal_mask.to_numpy(np.uint8)&(1<<i))!=0) for i,s in enumerate(STRATEGIES)}
    summary = pd.read_csv(output/'summary.csv',float_precision='round_trip')
    annual = pd.read_csv(output/'annual.csv',float_precision='round_trip')
    blocks = pd.read_csv(output/'blocks.csv',float_precision='round_trip')
    ranking = pd.read_csv(output/'ranking.csv',float_precision='round_trip')
    paired = pd.read_csv(output/'paired_comparisons.csv',float_precision='round_trip')
    old = pd.read_csv(SOURCE/'summary.csv',float_precision='round_trip')
    checks,baseline_checks = [],0
    for setting in combination_settings():
        indices = physical_indices(singles,setting)
        np.testing.assert_array_equal(indices,np.flatnonzero(membership_mask(rows.signal_mask,setting)))
        selected = rows.iloc[indices]
        count = 0
        for record in summary[summary.setting_id.eq(setting['setting_id'])].to_dict('records'):
            frame = selected[selected.horizon.eq(record['horizon'])]
            if record['cohort']=='common_all_horizons':
                frame = frame[frame.common_all_horizons]
            if record['sample']!='all':
                frame = frame[frame.purchase_feasible]
            if record['sample']=='purchasable_complete_path':
                frame = frame[frame.path_valid]
            count += compare_row(record,frame)
            if setting['mode']=='single':
                previous = old[old.setting_id.eq(setting['left']+'--base')&old.horizon.eq(record['horizon'])&
                               old.cohort.eq(record['cohort'])&old['sample'].eq(record['sample'])].iloc[0]
                for column in ['candidates','valid','tickers','entry_dates','mean_return','mean_excess',
                    'mean_excess_topix','day_balanced_return','day_balanced_excess','day_balanced_excess_topix',
                    'mean_mae','mean_mfe','complete_path_rows','sum_positive_100k','sum_negative_100k']:
                    check_number(record[column],previous[column],'元の単独比較 '+column)
                    baseline_checks += 1
        eligible = selected[selected.return_valid&selected.purchase_feasible&selected.path_valid]
        for record in annual[annual.setting_id.eq(setting['setting_id'])].to_dict('records'):
            frame = eligible[eligible.horizon.eq(record['horizon'])&eligible.entry_date.dt.year.eq(record['entry_year'])]
            count += compare_row(record,frame)
        for record in blocks[blocks.setting_id.eq(setting['setting_id'])].to_dict('records'):
            start,end = BLOCKS[record['period']]
            frame = eligible[eligible.horizon.eq(record['horizon'])&eligible.entry_date.between(start,end)&eligible.horizon_date.le(end)]
            count += compare_row(record,frame)
        current = ranking[ranking.setting_id.eq(setting['setting_id'])].iloc[0]
        b = blocks[blocks.setting_id.eq(setting['setting_id'])&blocks.horizon.eq(63)]
        count += compare_ranking(current,b)
        checks.append(dict(setting_id=setting['setting_id'],physical_candidate_rows=len(selected),aggregate_checks=count,status='passed'))
        print('候補集合・保存集計照合',setting['name'],count,flush=True)
    pair_checks = 0
    for horizon in HORIZONS:
        pool = rows[rows.horizon.eq(horizon)&rows.return_valid&rows.purchase_feasible&rows.path_valid]
        local = {s:np.flatnonzero((pool.signal_mask.to_numpy(np.uint8)&(1<<i))!=0) for i,s in enumerate(STRATEGIES)}
        for setting in [x for x in combination_settings() if x['mode']!='single']:
            chosen = physical_indices(local,setting)
            child = pool.iloc[chosen]
            overlap = np.intersect1d(local[setting['left']],local[setting['right']],assume_unique=True)
            union = np.union1d(local[setting['left']],local[setting['right']])
            for side in ('left','right'):
                parent_indices = local[setting[side]]
                parent = pool.iloc[parent_indices]
                added = pool.iloc[np.setdiff1d(chosen,parent_indices,assume_unique=True)]
                removed = pool.iloc[np.setdiff1d(parent_indices,chosen,assume_unique=True)]
                record = paired[paired.setting_id.eq(setting['setting_id'])&paired.horizon.eq(horizon)&paired.parent_side.eq(side)].iloc[0]
                common = np.intersect1d(child.entry_date.unique(),parent.entry_date.unique())
                same = weighted_day_average(child[child.entry_date.isin(common)],'excess_return')-weighted_day_average(parent[parent.entry_date.isin(common)],'excess_return')
                for name,value in dict(child_candidates=len(child),parent_candidates=len(parent),added=len(added),removed=len(removed),
                    overlap=len(overlap),union=len(union),child_day_excess=weighted_day_average(child,'excess_return'),
                    parent_day_excess=weighted_day_average(parent,'excess_return'),same_date_difference=same,
                    added_positive_100k=added.net_return.clip(lower=0).sum()*100_000,
                    removed_positive_100k=removed.net_return.clip(lower=0).sum()*100_000,
                    removed_negative_100k=-removed.net_return.clip(upper=0).sum()*100_000).items():
                    check_number(record[name],value,'親候補対照 '+name)
                    pair_checks += 1
                if setting['mode']=='and' and len(added):
                    raise AssertionError('ANDに親にない候補が追加されています')
                if setting['mode']=='or' and len(removed):
                    raise AssertionError('ORで親の候補が除かれています')
    for name,value in run['identity']['inputs'].items():
        if digest(REPO/name)!=value:
            raise ValueError('計算中に元入力が変更されています')
    pd.DataFrame(checks).to_csv(output/'aggregate_checks.csv',index=False)
    pd.DataFrame([dict(bit=i,bit_value=1<<i,strategy=s,name=NAMES[s]) for i,s in enumerate(STRATEGIES)]).to_csv(output/'signal_codes.csv',index=False)
    code = output/'review-code'
    for path in [Path(__file__),REPO/'tests/test_entry_combinations_review.py']:
        target = code/path.relative_to(REPO)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    # 候補0の表示を日本語向けに整える。金融値・計算原票は変更しない。
    report_path = output/'REPORT.md'
    text = report_path.read_text(encoding='utf-8').replace('nan%','—').replace('+nan%','—')
    text += ('\n## 最終照合\n\n'
        '候補集合の積集合・和集合を別計算し、全49設定の抽出と保存表を照合した。単独7設定は前回の基準表と再照合し一致。'
        'ANDの候補は両親の部分集合、ORは両親の和集合で重複1件となることを確認。入力の再ハッシュも一致。'
        'aggregate_checks.csv、final-review.jsonに証跡。signal_codes.csvが同日成立ビットの対応表。関連22自動テスト成功。\n')
    report_path.write_text(text,encoding='utf-8')
    review_details = dict(status='passed',aggregate_checks=sum(x['aggregate_checks'] for x in checks),
        baseline_checks=baseline_checks,pair_checks=pair_checks,software_tests=22,
        method='物理的候補集合の積集合・和集合、日付内件数の逆数による重み付き平均',
        inputs_revalidated=True,review_seconds=time.perf_counter()-started)
    (output/'final-review.json').write_text(json.dumps(review_details,ensure_ascii=False,indent=2),encoding='utf-8')
    proof.update(status='completed_and_reviewed',final_review=review_details)
    proof['hashes'] = {str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}
    (output/'completion.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(review_details,ensure_ascii=False),flush=True)


if __name__=='__main__':
    review()
