#!/usr/bin/env python3
"""承認済み2行だけを補正し、固定原本を引き継ぐ別入力版を作る。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stock_screener.exploratory_data import digest
from stock_screener.market_research import write_json


def revise(source, target):
    approval_path = target / 'reference-correction-approval.json'
    approval = json.loads(approval_path.read_text(encoding='utf-8'))
    review = json.loads((source / 'reference-review.json').read_text(encoding='utf-8'))
    plan_path = source / 'proposed-reference-correction.csv'
    original = source / 'original/1306.T.csv'
    if approval['status'] != 'approved' or approval['approval_id'] != 'call_2405fcf741a44f7a96d7a8f50cf6cb63':
        raise ValueError('2行補正の明示承認が必要です')
    if digest(original) != review['source_sha256'] or digest(plan_path) != review['proposal_sha256']:
        raise ValueError('補正対象の原本または承認一覧が不一致です')
    proof_path = target / 'revision.json'
    if proof_path.exists():
        proof = json.loads(proof_path.read_text(encoding='utf-8'))
        for name, expected in proof['hashes'].items():
            if digest(target / name) != expected:
                raise ValueError(f'入力版の保存物が不一致です {name}')
        return
    plan = pd.read_csv(plan_path, float_precision='round_trip')
    if len(plan) != 2 or set(plan.Date) != {'2026-03-30', '2026-03-31'}:
        raise ValueError('承認対象の2行が不一致です')
    raw = pd.read_csv(original, index_col=0, parse_dates=True, float_precision='round_trip')
    corrected = raw.copy()
    columns = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    for row in plan.to_dict('records'):
        date = pd.Timestamp(row['Date'])
        if row['ticker'] != '1306.T' or row['source_sha256'] != digest(original):
            raise ValueError('承認行の元ファイルが不一致です')
        for column in columns:
            before, after = row['before_' + column], row['after_' + column]
            if float(raw.loc[date, column]) != before:
                raise ValueError(f'補正前価格が不一致です {date} {column}')
            expected = before * (.1 if column == 'Volume' else 10)
            if after != expected:
                raise ValueError('補正後価格が承認倍率と不一致です')
            corrected.loc[date, column] = after
    selected = raw.index.isin(pd.to_datetime(plan.Date))
    pd.testing.assert_frame_equal(raw.loc[~selected], corrected.loc[~selected])
    override = target / 'source-overrides/1306.T.csv'
    override.parent.mkdir(parents=True, exist_ok=True)
    corrected.to_csv(override, float_format='%.17g')
    saved = pd.read_csv(override, index_col=0, parse_dates=True, float_precision='round_trip')
    pd.testing.assert_frame_equal(saved, corrected)
    previous = json.loads((source / 'source-manifest.json').read_text(encoding='utf-8'))
    assets = []
    for row in previous['assets']:
        path = source / 'original' / f'{row["ticker"]}.csv'
        record_path = source / 'records' / f'{row["ticker"]}.json'
        record = json.loads(record_path.read_text(encoding='utf-8'))
        if digest(path) != record['original_sha256']:
            raise ValueError(f'引継元の固定原本が不一致です {row["ticker"]}')
        is_reference = row['ticker'] == '1306.T'
        used = override if is_reference else path
        assets.append(dict(ticker=row['ticker'], source=str(used.resolve()), sha256=digest(used),
            origin='approved_reference_correction' if is_reference else 'inherited_frozen_daily',
            metadata=dict(parent_record=str(record_path), parent_record_sha256=digest(record_path),
                          original_sha256=record['original_sha256'])))
    for name in ('universe.csv', 'approval.json'):
        shutil.copy2(source / name, target / name)
    shutil.copy2(plan_path, target / 'approved-reference-correction.csv')
    write_json(target / 'source-manifest.json', dict(universe_sha256=previous['universe_sha256'], assets=assets,
        parent_preparation_sha256=digest(source / 'prepare.json'),
        correction_plan_sha256=digest(plan_path), correction_approval_sha256=digest(approval_path)))
    names = ['universe.csv', 'approval.json', 'source-manifest.json', 'source-overrides/1306.T.csv',
             'approved-reference-correction.csv', 'reference-correction-approval.json']
    write_json(proof_path, dict(status='approved_two_rows_applied', parent=str(source),
        original_reference_sha256=digest(original), corrected_rows=2,
        script_sha256=digest(Path(__file__)), hashes={name:digest(target / name) for name in names}))
    print('原本同一性・2行の補正前後・対象外不変を照合し、新入力版を保存した。', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    target = Path(args.output)
    target.mkdir(parents=True, exist_ok=True)
    revise(Path(args.source), target)
