#!/usr/bin/env python3
"""承認済み1.5・2・3%の336条件を固定入力で実行して保存する。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_intraday_universe import WINDOWS, fingerprint, finished_case
from scripts.run_intraday_universe_parallel import execute_case, initialize_context
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.exploratory_data import digest
from stock_screener.market_research import write_json
from stock_screener.screening_workspace import acquire_price_lock, release_price_lock

WIDE_STOPS = (.015, .02, .03)
CASE_COUNT = len(STRATEGIES) * 4 * len(WIDE_STOPS) * 2 * 2


def verify_source(root, baseline):
    base = fingerprint(root)
    source = json.loads((baseline / 'run.json').read_text(encoding='utf-8'))
    if source['status'] != 'completed' or source['completed_cases'] != 560 or source['identity']['base'] != base:
        raise ValueError('基準試算の入力・共有コード・設定・ランタイムが不一致です')
    for name, expected in source['code_hashes'].items():
        if digest(REPO / name) != expected or digest(baseline / 'code' / name) != expected:
            raise ValueError(f'共有コードが不一致です {name}')
    manifest = json.loads((root / 'prepared-proposed-03/manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['file_hashes'].items():
        if digest(root / name) != expected:
            raise ValueError(f'入力一覧が不一致です {name}')
    assets = pd.read_csv(root / 'prepared-proposed-03/assets.csv')
    assets = assets.loc[assets.proposed_status.eq('include')]
    if len(assets) != 4127:
        raise ValueError('承認対象数が不一致です')
    for row in assets.itertuples():
        for field in ('minute', 'daily'):
            if digest(root / getattr(row, field + '_file')) != getattr(row, field + '_sha256'):
                raise ValueError(f'価格入力が不一致です {row.ticker} {field}')
    contexts = {}
    for asset in ('stock', 'etf'):
        for strategy in STRATEGIES:
            path = baseline / 'contexts' / f'{asset}-{strategy}.pickle'
            expected = path.with_suffix('.sha256').read_text(encoding='utf-8')
            if digest(path) != expected:
                raise ValueError(f'固定指標・約定入力が不一致です {path}')
            contexts[path.relative_to(baseline).as_posix()] = expected
    return base, source, contexts


def run(root, baseline, output):
    approval_path = output / 'approval.json'
    approval = json.loads(approval_path.read_text(encoding='utf-8'))
    if approval['status'] != 'approved' or approval['stops'] != list(WIDE_STOPS) or approval['cases'] != CASE_COUNT:
        raise ValueError('追加336条件の開始承認記録が必要です')
    base, previous, contexts = verify_source(root, baseline)
    code = previous['code_hashes'].copy()
    for name in ('scripts/run_intraday_wide_stops.py', 'scripts/summarize_intraday_universe.py',
                 'scripts/compare_intraday_stops.py'):
        code[name] = digest(REPO / name)
    identity = dict(base=base, baseline_run_sha256=digest(baseline / 'run.json'),
        baseline_summary_sha256=digest(baseline / 'summary.csv'), contexts=contexts,
        coverage_sha256=digest(baseline / 'signal_coverage.csv'), approval_sha256=digest(approval_path),
        code=code, stops=list(WIDE_STOPS), cases=CASE_COUNT, workers=8)
    state_path = output / 'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('再開時の入力・コード・カレンダー・条件が不一致です')
    else:
        state = dict(status='running', identity=identity, code_hashes=code, completed_cases=0,
                     runner_script='scripts/run_intraday_wide_stops.py')
        for name in code:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((REPO / name).read_bytes())
        write_json(state_path, state)
    records = []
    for strategy in STRATEGIES:
        for asset in ('stock', 'etf'):
            name = f'contexts/{asset}-{strategy}.pickle'
            context_path = baseline / name
            with ProcessPoolExecutor(max_workers=8, initializer=initialize_context,
                                     initargs=(str(context_path), contexts[name])) as executor:
                pending = {}
                for window in WINDOWS:
                    for policy in 'ABCD':
                        for stop in WIDE_STOPS:
                            key = dict(asset_class=asset, window=window, strategy_id=strategy,
                                       exit_policy=policy, initial_stop=stop)
                            target = output / asset / window / strategy / f'{policy}_stop_{stop:.3f}'
                            for path in (target, target.with_name(target.name + '.partial')):
                                if not path.resolve().is_relative_to(output.resolve()):
                                    raise ValueError('出力先が指定フォルダの外を参照しています')
                            record = finished_case(target)
                            if record is None:
                                pending[executor.submit(execute_case, key, str(target))] = key
                            else:
                                records.append(record)
                for future in as_completed(pending):
                    records.append(future.result())
                    state.update(status='running', completed_cases=len(records), current_case=pending[future])
                    write_json(state_path, state)
                    print(f'保存 {len(records)}/{CASE_COUNT} {pending[future]}', flush=True)
    summary = pd.DataFrame(records)
    summary.to_csv(output / 'summary.csv', index=False, float_format='%.17g')
    summary[['asset_class', 'window', 'strategy_id', 'exit_policy', 'initial_stop',
             'accounting_passed', 'evaluated_sessions', 'evaluation_complete']].to_csv(output / 'accounting_checks.csv', index=False)
    shutil.copy2(baseline / 'signal_coverage.csv', output / 'signal_coverage.csv')
    state.update(status='completed', completed_cases=len(records), accounting_passed=True)
    write_json(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    guard = acquire_price_lock(output / 'runner.lock')
    try:
        run(Path(args.data), Path(args.baseline), output)
    finally:
        release_price_lock(guard)
