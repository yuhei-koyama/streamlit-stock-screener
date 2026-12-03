"""承認済み13設定の入力・全株全日期限評価を固定し、100銘柄単位で保存する。"""
from pathlib import Path
import argparse
import gc
import json
import shutil
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_after_tax_search import read_pickle
from scripts.run_entry_horizon_diagnosis import horizon_outcomes
from scripts.run_domestic_entry_diagnosis import check_purchase_rows
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.domestic_entry_diagnosis import features, purchase_feasibility, direct_verify
from stock_screener.signal_quality_diagnosis import HORIZONS, settings, extra_masks
from stock_screener.backtest_signals import STRATEGIES, screening_signals
from stock_screener.linda_versions import ANTI_310
from stock_screener.trading_calendar import validate_execution_calendar, calendar_metadata
from stock_screener.exploratory_data import digest

SOURCE = ROOT / 'artifacts/after-tax-strategy-search-20261115-01'
NOMINAL = ROOT / 'artifacts/whole-share-million-20261117-03'
PREVIOUS = ROOT / 'artifacts/domestic-entry-diagnosis-20261119-02'
OUTPUT = ROOT / 'artifacts/signal-quality-diagnosis-20261121-02'
BLOCKS = {'2019_2021': ('2019-01-04', '2021-12-31'),
          '2022_2023': ('2022-01-01', '2023-12-31'),
          '2024_2025': ('2024-01-01', '2025-12-30')}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def phase(name, inputs, code, plan):
    identity = dict(inputs={str(p.relative_to(ROOT)): digest(p) for p in inputs},
                    code={str(p.relative_to(ROOT)): digest(p) for p in code}, plan=plan,
                    runtime=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__))
    identity = json.loads(json.dumps(identity))
    path = OUTPUT / (name + '.json')
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('入力・コード・条件が変化。別の作業先で再計算が必要: ' + name)
        return state
    state = dict(status='running', identity=identity, started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(path, state)
    for relative in identity['code']:
        target = OUTPUT / (name + '-code') / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return state


def initialize():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous = json.loads((PREVIOUS / 'completion.json').read_text(encoding='utf-8'))
    if previous['status'] != 'completed_and_reviewed':
        raise ValueError('既存診断の完了未確認')
    verify_files(ROOT, previous['input_hashes'])
    original = json.loads((SOURCE / 'run.json').read_text(encoding='utf-8'))['identity']['code']
    for name in ['backtest_signals.py', 'linda_versions.py', 'search.py', 'anti.py', 'indicators.py', 'validation.py']:
        if digest(ROOT / 'stock_screener' / name) != original['stock_screener/' + name]:
            raise ValueError('既存指標のコードが変化 ' + name)
    inputs = [SOURCE / 'prepared.pickle', SOURCE / 'prepared.json', SOURCE / 'run.json',
              NOMINAL / 'nominal.pickle', NOMINAL / 'nominal.json', PREVIOUS / 'completion.json',
              ROOT / 'data/screener/calendar.json']
    for strategy in STRATEGIES:
        inputs += [SOURCE / 'cache' / f'baseline-2019_2025-{strategy}.{ext}' for ext in ['pickle', 'json']]
    code = [Path(__file__), ROOT / 'tests/test_signal_quality_diagnosis.py',
            ROOT / 'docs/specs/signal-quality-diagnosis-v1.md',
            *ROOT.joinpath('stock_screener').glob('*.py'),
            *[ROOT / 'scripts' / n for n in ['run_after_tax_search.py', 'run_domestic_entry_diagnosis.py',
                'run_entry_horizon_diagnosis.py', 'run_exit_ef_comparison.py', 'review_whole_share_comparison.py']]]
    state = phase('preparation', inputs, code, dict(settings=settings(), horizons=HORIZONS, blocks=BLOCKS, calendar=calendar_metadata()))
    approval = dict(call='call_d72dc76c96f6422ebe044c0338955907',
                    answers=['13設定から検証する（推奨）', 'この方法で検索精度を評価する（推奨）',
                             'この範囲の実装・診断・照合・保存を承認する（推奨）'],
                    stocks=3641, period=['2019-01-04', '2025-12-30'], cases=13, seeds=20,
                    new_downloads=0, scope='診断・独立取引・譲渡税前。有限資金運用と画面変更は含めない。')
    ap = OUTPUT / 'approval.json'
    if ap.exists() and json.loads(ap.read_text(encoding='utf-8')) != approval:
        raise ValueError('承認記録の変更')
    write_json(ap, approval)
    pd.DataFrame(settings()).to_csv(OUTPUT / 'settings.csv', index=False)
    return state


def run(limit=None):
    started = time.perf_counter()
    state = initialize()
    if state['status'] == 'completed_and_checked':
        verify_files(OUTPUT, state['hashes'])
        print('入力は準備済み。同一性確認完了', flush=True)
        return
    execution, prices, turnover, calendar, _, _ = read_pickle(SOURCE / 'prepared.pickle')
    native, actions, days, fund = read_pickle(NOMINAL / 'nominal.pickle')
    if len(execution) != 3641 or set(execution) != set(native):
        raise ValueError('固定対象の不一致')
    validate_execution_calendar(execution, prices, calendar)
    grid = calendar[(calendar >= '2017-01-01') & (calendar <= '2025-12-30')]
    if not days.equals(grid[grid >= '2019-01-04']):
        raise ValueError('日付の不一致')
    reference = prices['1306.T'].Close.reindex(grid)
    if reference.isna().any() or fund.reindex(days).isna().any():
        raise ValueError('基準価格欠損')
    tickers = sorted(execution)
    pd.DataFrame(dict(ticker=tickers)).to_csv(OUTPUT / 'tickers.csv', index=False)
    days.to_series().to_csv(OUTPUT / 'days.csv', index=False, header=['date'])
    pd.DataFrame(dict(all_country=fund.reindex(days), topix=reference.reindex(days))).to_csv(OUTPUT / 'benchmarks.csv', index_label='date', float_format='%.17g')
    base = np.zeros((len(tickers), 7, len(days)), bool)
    for j, strategy in enumerate(STRATEGIES):
        flags = read_pickle(SOURCE / 'cache' / f'baseline-2019_2025-{strategy}.pickle')
        if set(flags) != set(tickers):
            raise ValueError('基準入口の対象不一致')
        for i, ticker in enumerate(tickers):
            aligned = flags[ticker].reindex(days)
            base[i, j] = (aligned.ready.eq(True) & aligned.buy_signal.eq(True)).to_numpy()
        del flags
        gc.collect()
    directory = OUTPUT / 'shards'
    directory.mkdir(exist_ok=True)
    anti_index = STRATEGIES.index(ANTI_310)
    for batch, start in enumerate(range(0, len(tickers), 100)):
        if limit is not None and batch >= limit:
            print('指定バッチまで準備。成績集計は未開始', flush=True)
            return
        path = directory / f'{batch:03d}.npz'
        marker = path.with_suffix('.json')
        if marker.exists():
            proof = json.loads(marker.read_text(encoding='utf-8'))
            if digest(path) != proof['sha256']:
                raise ValueError('保存済み配列が変化')
            continue
        names = tickers[start:start + 100]
        size, length = len(names), len(days)
        masks = np.zeros((size, 13, length), bool)
        feature_values = np.full((size, length, 3), np.nan)
        outcomes = np.full((size, 3, length, 3), np.nan)
        quality = np.zeros((size, 3, length), np.uint8)
        feasible = np.zeros((size, length), bool)
        quantity = np.zeros((size, length), np.uint8)
        eligible = np.zeros((size, length), bool)
        checks = []
        for local, ticker in enumerate(names):
            i = start + local
            frame = prices[ticker].loc['2017-01-01':'2025-12-30']
            base_signal = pd.Series(base[i, anti_index], index=days)
            masks[local, :7] = base[i]
            masks[local, 7:] = extra_masks(frame, base_signal)
            feature = features(prices[ticker].reindex(grid), turnover[ticker], reference).reindex(days)
            nf = native[ticker].reindex(days)
            feature_values[local] = np.column_stack([nf.Close, feature.turnover20, feature.atr_ratio])
            vals = nf[['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(float)
            eligible[local] = (np.isfinite(vals).all(axis=1) & (vals > 0).all(axis=1)
                               & nf.CanBuy.eq(True).to_numpy() & nf.Close.mul(1.0005).le(100_000).to_numpy())
            feasibility = purchase_feasibility(native[ticker], actions[ticker], days)
            feasible[local] = feasibility.purchase_feasible
            quantity[local] = feasibility.quantity
            check_count = 0
            for j, horizon in enumerate(HORIZONS):
                future = horizon_outcomes(execution[ticker], days, fund, horizon)
                future['topix_return'] = reference.reindex(days).shift(-horizon - 1) / reference.reindex(days).shift(-1) - 1
                future['excess_topix'] = future.net_return - future.topix_return
                outcomes[local, j] = future[['net_return', 'mae', 'mfe']].to_numpy()
                quality[local, j] = future.return_valid.to_numpy(np.uint8) + 2 * future.path_valid.to_numpy(np.uint8)
                check_count += direct_verify(future, execution[ticker], days, fund, reference)
            purchase_rows = check_purchase_rows(pd.DataFrame(dict(signal_date=days, **{c: feasibility[c].to_numpy() for c in feasibility})), native[ticker], actions[ticker], days)
            prefix_checks = 0
            if i % 100 == 0:
                actual = screening_signals(frame, ANTI_310).reindex(days)
                np.testing.assert_array_equal(base_signal, actual.ready.eq(True) & actual.buy_signal.eq(True))
                cutoff = pd.Timestamp('2022-06-30')
                prefix_days = days[days <= cutoff]
                expected = extra_masks(frame.loc[:cutoff], base_signal.reindex(prefix_days))
                np.testing.assert_array_equal(masks[local, 7:, :len(prefix_days)], expected)
                prefix_checks = expected.size
            checks.append(dict(ticker=ticker,endpoint_and_path_rows=check_count,purchase_rows=purchase_rows,prefix_checks=prefix_checks))
        np.savez_compressed(path, masks=masks, features=feature_values, outcomes=outcomes,
                            quality=quality, feasible=feasible, quantity=quantity, eligible=eligible)
        with np.load(path) as saved:
            for name, value in dict(masks=masks, features=feature_values, outcomes=outcomes,
                                    quality=quality, feasible=feasible, quantity=quantity, eligible=eligible).items():
                np.testing.assert_array_equal(saved[name], value)
        write_json(marker, dict(sha256=digest(path), start=start, count=size, tickers=names, checks=checks))
        state.update(last_completed_batch=batch, updated_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT / 'preparation.json', state)
        print(f'入力・期限照合 {start+size}/3641 経過{time.perf_counter()-started:.1f}秒', flush=True)
    verification = pd.DataFrame([c for p in sorted(directory.glob('*.json')) for c in json.loads(p.read_text(encoding='utf-8'))['checks']])
    verification.to_csv(OUTPUT / 'preparation-checks.csv', index=False)
    state.update(status='completed_and_checked', stocks=len(tickers), sessions=len(days),
                 seconds=time.perf_counter() - started,
                 hashes={str(p.relative_to(OUTPUT)): digest(p) for p in [*directory.iterdir(), OUTPUT/'tickers.csv', OUTPUT/'days.csv', OUTPUT/'benchmarks.csv', OUTPUT/'settings.csv', OUTPUT/'preparation-checks.csv']})
    write_json(OUTPUT / 'preparation.json', state)
    print('全入力・13設定・期限評価の準備完了', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit-batches', type=int)
    args = parser.parse_args()
    run(args.limit_batches)
