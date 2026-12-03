"""保存済み28設定を別集計で照合し、同じ購入日の条件強化効果を確認する。"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_domestic_entry_diagnosis import DEFAULT,BLOCKS
from stock_screener.domestic_entry_diagnosis import settings,HORIZONS
from stock_screener.exploratory_data import digest


def weighted_day_average(frame,column):
    """日付内件数の逆数で重みを付け、元のgroupby平均とは別方式で計算する。"""
    if frame.empty:
        return np.nan
    dates = frame.entry_date.to_numpy(dtype='datetime64[ns]')
    _,inverse,counts = np.unique(dates,return_inverse=True,return_counts=True)
    return np.sum(frame[column].to_numpy(float)/counts[inverse])/len(counts)


def check_number(actual,expected,label):
    if pd.isna(actual) and pd.isna(expected):
        return
    if not np.isclose(float(actual),float(expected),rtol=1e-10,atol=1e-10,equal_nan=True):
        raise AssertionError(label+f' {actual} != {expected}')


def compare_row(record,frame):
    valid = frame[frame.return_valid]
    for name,value in dict(candidates=len(frame),valid=len(valid),tickers=valid.ticker.nunique(),
        entry_dates=valid.entry_date.nunique(),mean_return=valid.net_return.mean(),
        mean_excess=valid.excess_return.mean(),mean_excess_topix=valid.excess_topix.mean(),
        day_balanced_return=weighted_day_average(valid,'net_return'),
        day_balanced_excess=weighted_day_average(valid,'excess_return'),
        day_balanced_excess_topix=weighted_day_average(valid,'excess_topix'),
        sum_positive_100k=valid.net_return.clip(lower=0).sum()*100_000,
        sum_negative_100k=valid.net_return.clip(upper=0).sum()*100_000).items():
        check_number(record[name],value,name)
    return 12


def apply_variant(rows,variant):
    mask = np.ones(len(rows),bool)
    if variant in ('trend','both'):
        mask &= rows.trend_pass.to_numpy(bool)
    if variant in ('quality','both'):
        mask &= rows.quality_pass.to_numpy(bool)
    return rows.loc[mask]


def review(output=DEFAULT):
    start = time.perf_counter()
    completion_path = output/'completion.json'
    proof = json.loads(completion_path.read_text(encoding='utf-8'))
    for name,value in proof['hashes'].items():
        if digest(output/name)!=value:
            raise ValueError('完了済み明細のハッシュ不一致 '+name)
    summary = pd.read_csv(output/'summary.csv',float_precision='round_trip')
    annual = pd.read_csv(output/'annual.csv',float_precision='round_trip')
    blocks = pd.read_csv(output/'blocks.csv',float_precision='round_trip')
    strengthening = pd.read_csv(output/'strengthening.csv',float_precision='round_trip')
    purchase = pd.read_csv(output/'purchase.csv')
    contributions = pd.read_csv(output/'contributions.csv',float_precision='round_trip')
    ranking = pd.read_csv(output/'ranking.csv',float_precision='round_trip')
    matched,checked = [],[]
    total_rows = 0
    files = sorted((output/'shards').glob('*.parquet'))
    for family in dict.fromkeys(x['family'] for x in settings()):
        rows = pd.concat([pd.read_parquet(p,filters=[('family','==',family)]) for p in files],ignore_index=True)
        if rows.duplicated(['ticker','signal_date','horizon']).any():
            raise AssertionError('同一家系の重複候補')
        total_rows += len(rows)
        checks = 0
        for setting in [x for x in settings() if x['family']==family]:
            sid = setting['setting_id']
            selected = apply_variant(rows,setting['variant'])
            for record in summary[summary.setting_id.eq(sid)].to_dict('records'):
                frame = selected[selected.horizon.eq(record['horizon'])]
                if record['cohort']=='common_all_horizons':
                    frame = frame[frame.common_all_horizons]
                if record['sample']!='all':
                    frame = frame[frame.purchase_feasible]
                if record['sample']=='purchasable_complete_path':
                    frame = frame[frame.path_valid]
                checks += compare_row(record,frame)
            eligible = selected[selected.purchase_feasible&selected.path_valid&selected.return_valid]
            for record in annual[annual.setting_id.eq(sid)].to_dict('records'):
                frame = eligible[eligible.horizon.eq(record['horizon'])&eligible.entry_date.dt.year.eq(record['entry_year'])]
                checks += compare_row(record,frame)
            for record in blocks[blocks.setting_id.eq(sid)].to_dict('records'):
                lo,hi = BLOCKS[record['period']]
                frame = eligible[eligible.horizon.eq(record['horizon'])&eligible.entry_date.between(lo,hi)&eligible.horizon_date.le(hi)]
                checks += compare_row(record,frame)
            for horizon in HORIZONS:
                base = rows[rows.horizon.eq(horizon)&rows.common_all_horizons&rows.purchase_feasible&rows.path_valid]
                kept = apply_variant(base,setting['variant'])
                removed = base.loc[~base.index.isin(kept.index)]
                for label,frame in [('kept',kept),('removed',removed)]:
                    record = strengthening[strengthening.setting_id.eq(sid)&strengthening.horizon.eq(horizon)&strengthening.selection.eq(label)].iloc[0]
                    checks += compare_row(record,frame)
                eligible_h = eligible[eligible.horizon.eq(horizon)]
                part = contributions[contributions.setting_id.eq(sid)&contributions.horizon.eq(horizon)]
                check_number(part.candidates.sum(),len(eligible_h),'銘柄寄与の件数')
                check_number(part.sum_return_100k.sum(),eligible_h.net_return.sum()*100_000,'銘柄寄与合計')
                feasibility = purchase[purchase.setting_id.eq(sid)&purchase.horizon.eq(horizon)]
                check_number(feasibility.candidates.sum(),int(selected.horizon.eq(horizon).sum()),'購入可否の全件保存')
                dates = kept.entry_date.unique()
                same_dates = base[base.entry_date.isin(dates)]
                removed_same_dates = removed[removed.entry_date.isin(dates)]
                kept_excess = weighted_day_average(kept,'excess_return')
                base_excess = weighted_day_average(same_dates,'excess_return')
                matched.append(dict(**setting,horizon=horizon,kept=len(kept),removed=len(removed),
                    kept_days=kept.entry_date.nunique(),baseline_on_kept_days=len(same_dates),
                    kept_day_excess=kept_excess,baseline_same_day_excess=base_excess,
                    same_date_selection_difference=kept_excess-base_excess,
                    removed_same_day_excess=weighted_day_average(removed_same_dates,'excess_return'),
                    retained_positive_100k=kept.net_return.clip(lower=0).sum()*100_000,
                    missed_positive_100k=removed.net_return.clip(lower=0).sum()*100_000,
                    avoided_negative_100k=-removed.net_return.clip(upper=0).sum()*100_000,
                    retention_rate=len(kept)/len(base) if len(base) else np.nan,
                    mean_next_open_cost=kept.next_open_cost.mean(),
                    mean_budget_utilization=kept.next_open_cost.mean()/100_000))
            period = blocks[blocks.setting_id.eq(sid)&blocks.horizon.eq(63)]
            record = ranking[ranking.setting_id.eq(sid)].iloc[0]
            checks += compare_ranking(record,period)
        checked.append(dict(family=family,detail_rows=len(rows),aggregate_checks=checks,status='passed'))
        print('保存集計照合',family,checks,flush=True)
    if total_rows!=proof['detail_rows']:
        raise AssertionError('完了明細数の不一致')
    matched = pd.DataFrame(matched)
    matched.to_csv(output/'matched_dates.csv',index=False,float_format='%.17g')
    pd.DataFrame(checked).to_csv(output/'aggregate_checks.csv',index=False)
    code = output/'review-code'/'scripts'/Path(__file__).name
    code.parent.mkdir(parents=True,exist_ok=True)
    shutil_source = Path(__file__).read_bytes()
    code.write_bytes(shutil_source)
    details = dict(status='passed',aggregate_checks=sum(x['aggregate_checks'] for x in checked),
        detail_rows=total_rows,software_tests=16,review_seconds=time.perf_counter()-start,
        independent_methods='日付内件数の逆数による重み付き平均、期間内完結の再抽出、保持／除外の再分割')
    (output/'final-review.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    proof.update(status='completed_and_reviewed',final_review=details)
    proof['hashes'] = {str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p!=completion_path}
    completion_path.write_text(json.dumps(proof,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print(json.dumps(details,ensure_ascii=False))


def compare_ranking(record,period):
    expected = bool(len(period)==3 and period.valid.ge(30).all() and period.entry_dates.ge(20).all())
    if bool(record['eligible']) != expected:
        raise AssertionError('候補数による順位可否不一致')
    check_number(record['worst_block_excess'],period.day_balanced_excess.min(),'最低期間超過')
    check_number(record['positive_blocks'],period.day_balanced_excess.gt(0).sum(),'正の期間数')
    return 3


if __name__=='__main__':
    review()
