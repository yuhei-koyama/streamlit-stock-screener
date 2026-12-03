#!/usr/bin/env python3
"""固定済み共有処理で、指標と独立した売買条件を並列実行する。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle
import shutil
import sys
from time import perf_counter

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_intraday_universe import (
    WINDOWS, calculate_signals, checked_cache, fingerprint, finished_case,
    load_inputs, report, save_cache, save_case)
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.exploratory_data import digest
from stock_screener.intraday import IntradayConfig, STOPS, run_intraday_backtest
from stock_screener.market_research import write_json
from stock_screener.screening_workspace import acquire_price_lock, release_price_lock

CONTEXT = None


def initialize_context(path, expected):
    global CONTEXT
    if digest(path) != expected:
        raise ValueError('並列処理用の固定入力が不一致です')
    CONTEXT = pickle.loads(Path(path).read_bytes())


def execute_case(key, target):
    prices, flags, daily, auxiliary, days, evaluation, nav, reference, tickers = CONTEXT
    config = IntradayConfig(start=str(evaluation[0].date()), end=str(evaluation[-1].date()),
        window=key['window'], commission=0, slippage=.0005, initial_stop=key['initial_stop'])
    started = perf_counter()
    result = run_intraday_backtest(prices, flags, key['strategy_id'], key['exit_policy'],
        days, daily, config, auxiliary)
    result.metrics['execution_seconds'] = perf_counter() - started
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    return save_case(target, result, config, key, nav, reference, tickers)


def inherit_verified_phase(root, source, output, base_identity):
    previous = json.loads((source / 'run.json').read_text(encoding='utf-8'))
    if previous['identity'] != base_identity:
        raise ValueError('引継元の入力・共有コード・設定・ランタイムが不一致です')
    for name, expected in base_identity['code'].items():
        if digest(source / 'code' / name) != expected:
            raise ValueError(f'引継元の固定コードが不一致です {name}')
    hashes = {}
    for path in (source / 'signals').rglob('*.pickle'):
        checked_cache(path)
        target = output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        shutil.copy2(path.with_suffix('.sha256'), target.with_suffix('.sha256'))
        hashes[target.relative_to(output).as_posix()] = digest(target)
    for asset in ('stock', 'etf'):
        for path in (source / asset).rglob('completed.json'):
            finished_case(path.parent)
            target = output / path.parent.relative_to(source)
            shutil.copytree(path.parent, target, dirs_exist_ok=True)
            hashes[(target / 'completed.json').relative_to(output).as_posix()] = digest(target / 'completed.json')
    write_json(output / 'inherited-phases.json', dict(source=str(source),
        source_run_sha256=digest(source / 'run.json'), base_identity=base_identity,
        verified_phase='共有コードと入力が完全一致する完了済み指標・売買条件', hashes=hashes))


def run(root, output, inherit=None):
    base_identity = fingerprint(root)
    identity = dict(base=base_identity, executor_sha256=digest(Path(__file__)), workers=8)
    state_path = output / 'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('再開時の入力・コード・設定が不一致です')
    else:
        state = dict(status='loading', identity=identity, completed_cases=0,
                     code_hashes=base_identity['code'] | {Path(__file__).relative_to(REPO).as_posix(): digest(Path(__file__))})
        for name in state['code_hashes']:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((REPO / name).read_bytes())
        if inherit is not None:
            inherit_verified_phase(root, inherit, output, base_identity)
        write_json(state_path, state)
    assets, prices, daily, auxiliary, splits, days, evaluation, nav = load_inputs(root)
    print(f'入力同一性照合完了 {len(assets)}銘柄', flush=True)
    records, coverage = [], []
    for strategy in STRATEGIES:
        flags = calculate_signals(output, prices, splits, days, strategy)
        for asset_class in ('stock', 'etf'):
            tickers = sorted(assets.loc[assets.asset_class.eq(asset_class), 'ticker'])
            active = []
            for ticker in tickers:
                frame = flags[ticker]
                frame = frame.loc[frame.index.tz_localize(None).normalize().isin(evaluation)]
                buys = frame.ready & frame.buy_signal
                coverage.append(dict(asset_class=asset_class, ticker=ticker, strategy_id=strategy,
                    evaluation_bars=len(frame), ready_bars=int(frame.ready.sum()), buy_signal_bars=int(buys.sum())))
                if buys.any():
                    active.append(ticker)
            active = active or tickers[:1]
            context = ({t: prices[t] for t in active}, {t: flags[t] for t in active},
                       {t: daily[t] for t in active}, {t: auxiliary[t] for t in active},
                       days, evaluation, nav, daily['1306.T']['Adj Close'], tickers)
            context_path = output / 'contexts' / f'{asset_class}-{strategy}.pickle'
            save_cache(context_path, context)
            with ProcessPoolExecutor(max_workers=8, initializer=initialize_context,
                                     initargs=(str(context_path), digest(context_path))) as executor:
                pending = {}
                for window in WINDOWS:
                    for policy in 'ABCD':
                        for stop in STOPS:
                            key = dict(asset_class=asset_class, window=window, strategy_id=strategy,
                                       exit_policy=policy, initial_stop=stop)
                            target = output / asset_class / window / strategy / f'{policy}_stop_{stop:.3f}'
                            record = finished_case(target)
                            if record is None:
                                pending[executor.submit(execute_case, key, str(target))] = key
                            else:
                                records.append(record)
                for future in as_completed(pending):
                    record = future.result()
                    records.append(record)
                    state.update(status='running', completed_cases=len(records), current_case=pending[future])
                    write_json(state_path, state)
                    print(f'保存 {len(records)}/560 {asset_class} {strategy} {record["window"]} {record["exit_policy"]} {record["initial_stop"]:.1%}', flush=True)
            del context
        del flags
    report(output, records, coverage)
    state.update(status='completed', completed_cases=len(records), accounting_passed=True)
    write_json(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--inherit')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    guard = acquire_price_lock(output / 'runner.lock')
    try:
        run(Path(args.data), output, Path(args.inherit) if args.inherit else None)
    finally:
        release_price_lock(guard)
