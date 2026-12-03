#!/usr/bin/env python3
"""保存済み整数株140条件を再読込し、資金会計と前版一致を照合する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_search import read_pickle
from scripts.run_finite_capital_backtest import write_json
from scripts.run_whole_share_comparison import SOURCE, STOPS, verify_result
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.exploratory_data import digest
from stock_screener.whole_share_backtest import compile_context


def read_table(path, index=False):
    if path.stat().st_size <= 3:
        return pd.DataFrame()
    frame = pd.read_csv(path, index_col=0 if index else None, parse_dates=index,
                        float_precision='round_trip')
    for name in ('date', 'signal_date', 'trade_date', 'settlement_date', 'trigger_date',
                 'entry_date', 'exit_date', 'effective_from'):
        if name in frame:
            frame[name] = pd.to_datetime(frame[name])
    return frame


def review(output, previous=None):
    started = time.perf_counter()
    completion = json.loads((output / 'completion.json').read_text(encoding='utf-8'))
    for name, expected in completion['hashes'].items():
        if digest(output / name) != expected:
            raise ValueError(f'最終出力のハッシュ不一致 {name}')
    state = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    for name, expected in state['identity']['code'].items():
        if digest(REPO / name) != expected or digest(output / 'code' / name) != expected:
            raise ValueError(f'固定コードの不一致 {name}')
    market, actions, days, _ = read_pickle(output / 'nominal.pickle')
    rows, parity, gap_rows = [], [], []
    for strategy in STRATEGIES:
        flags = read_pickle(SOURCE / 'cache' / f'baseline-2019_2025-{strategy}.pickle')
        context = compile_context(market, flags, actions, days, strategy)
        for policy in 'ABCD':
            for stop in STOPS:
                relative = Path('cases') / strategy / f'{policy}_stop_{stop:.2f}'
                case = output / relative
                proof = json.loads((case / 'completed.json').read_text(encoding='utf-8'))
                for name, expected in proof['hashes'].items():
                    if digest(case / name) != expected:
                        raise ValueError(f'原票のハッシュ不一致 {case / name}')
                result = dict(config=json.loads((case / 'config.json').read_text(encoding='utf-8')),
                              metrics=json.loads((case / 'metrics.json').read_text(encoding='utf-8')))
                for name in ('daily', 'events', 'tax_events', 'terminal_sales'):
                    result[name] = read_table(case / f'{name}.csv', index=name == 'daily')
                checks = verify_result(result, context)
                rows.append(dict(strategy=strategy, exit_policy=policy, initial_stop=stop, **checks))
                if previous:
                    old = previous / relative
                    # 初期注文の有効日以外の計算原票は全て同一であることを確認。
                    financial_files = [name for name in proof['hashes']
                                       if name.endswith('.csv') and name != 'order_updates.csv']
                    for name in financial_files:
                        if digest(old / name) != digest(case / name):
                            raise ArithmeticError(f'前版と金融原票が異なります {case / name}')
                    new_orders = read_table(case / 'order_updates.csv')
                    old_orders = read_table(old / 'order_updates.csv')
                    pd.testing.assert_frame_equal(new_orders.drop(columns='effective_from'),
                                                  old_orders.drop(columns='effective_from'))
                    entry = new_orders.event.eq('entry')
                    if not new_orders.loc[entry, 'date'].eq(new_orders.loc[entry, 'effective_from']).all():
                        raise ArithmeticError('初期注文の有効日が購入日と異なります')
                    pd.testing.assert_series_equal(new_orders.loc[~entry, 'effective_from'],
                                                   old_orders.loc[~entry, 'effective_from'])
                    parity.append(dict(strategy=strategy, exit_policy=policy, initial_stop=stop,
                        financial_tables_identical=True, corrected_entry_effective_date=True))
                impacts = read_table(case / 'quality_impacts.csv')
                missing = 0
                zero_volume = 0
                for row in impacts[impacts.reason.eq('held_price_or_volume_gap')].itertuples():
                    session = days.get_loc(row.date)
                    values = context.prices[row.ticker][session]
                    missing += int(not np.isfinite(values).all())
                    zero_volume += int(np.isfinite(values).all() and values[4] <= 0)
                gap_rows.append(dict(strategy=strategy, exit_policy=policy, initial_stop=stop,
                    missing_price_or_volume_rows=missing, zero_volume_rows=zero_volume))
        print(f'保存原票の再照合 {strategy} 20条件', flush=True)
    target = output / 'review'
    target.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    pd.DataFrame(rows).to_csv(target / 'saved_accounting_checks.csv', index=False)
    pd.DataFrame(gap_rows).to_csv(target / 'held_gap_breakdown.csv', index=False)
    if previous:
        pd.DataFrame(parity).to_csv(target / 'previous_parity.csv', index=False)
    software = json.loads((output / 'software-verification.json').read_text(encoding='utf-8'))
    if not software['success']:
        raise ArithmeticError('関連ソフトウェアテストが未成功です')
    if len(rows) != 140:
        raise ArithmeticError('再照合件数が不一致です')
    report = output / 'REPORT.md'
    extra = ('\n## 最終再照合\n\n'
             '保存済みCSVを再読込し、140条件すべての日次現金・株数・取得原価・時価・配当・税額・清算額を再照合した。'
             f'関連するソフトウェアテスト{software["tests"]}件が成功した。画面を含む全体テストは結果が返らず中断しており、全件成功とは扱っていない。\n\n'
             'review/saved_accounting_checks.csvに全条件の再照合、held_gap_breakdown.csvに価格欠損と出来高0の内訳を保存した。'
             'v02からの訂正は初期注文の有効日記録で、全140条件の金融原票は前版と同一だった。\n')
    content = report.read_text(encoding='utf-8')
    if '## 最終再照合' not in content:
        report.write_text(content + extra, encoding='utf-8')
    proof = dict(cases=140, saved_accounting_verified=True, previous_cases_identical=len(parity),
        software_tests=software['tests'], seconds=time.perf_counter() - started,
        hashes={str(p.relative_to(output)): digest(p) for p in target.iterdir() if p.is_file()})
    write_json(output / 'final-review.json', proof)
    completion['hashes']['REPORT.md'] = digest(report)
    for name in ('final-review.json', 'software-verification.json', 'software-verification.log'):
        completion['hashes'][name] = digest(output / name)
    completion['final_review_completed'] = True
    write_json(output / 'completion.json', completion)
    print(json.dumps({k: v for k, v in proof.items() if k != 'hashes'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    review(args.output.resolve(), args.previous.resolve() if args.previous else None)
