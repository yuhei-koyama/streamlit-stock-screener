#!/usr/bin/env python3
"""承認済み最大360ケースの戦略探索・原票照合・保存を実行する。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_preparation import (DATA, BASELINE, CASES, indicators,
    verify_accounting, liquidation, checked_equal)
from scripts.run_finite_capital_backtest import write_json
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.benchmark_comparison import load_all_country_nav_content, compare_portfolio_nav
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import FiniteCapitalConfig, run_finite_capital_backtest, excluded_row_exposure
from stock_screener.strategy_search import (SearchSetting, basic_settings, nearby_settings,
                                           features, search_flags)
from stock_screener.trading_calendar import (calendar_metadata, trading_day_mask,
                                            validate_execution_calendar)

RAW = REPO / 'artifacts/finite-capital-universe-v4-20261107-01/universe'
PREVIOUS = REPO / 'artifacts/after-tax-search-preparation-20261115-02'
PERIODS = {'2019_2020': ('2017-01-01', '2019-01-04', '2020-12-30'),
           '2021_2022': ('2019-01-01', '2021-01-04', '2022-12-30'),
           '2023_2025': ('2021-01-01', '2023-01-04', '2025-12-30'),
           '2019_2025': ('2017-01-01', '2019-01-04', '2025-12-30')}
CONTEXT = None


def save_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    temporary.replace(path)
    write_json(path.with_suffix('.json'), dict(sha256=digest(path)))


def read_pickle(path):
    proof = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if digest(path) != proof['sha256']:
        raise ValueError(f'固定キャッシュが不一致です {path}')
    return pickle.loads(path.read_bytes())


def initialize(path):
    global CONTEXT
    CONTEXT = read_pickle(Path(path))


def raw_turnover(ticker, prepared, record):
    path = RAW / 'cache' / f'{ticker}.json'
    expected = record.get('hashes', {}).get(path.name)
    if expected is None or digest(path) != expected:
        raise ValueError(f'取得原本のハッシュが不一致です {ticker}')
    payload = json.loads(path.read_text(encoding='utf-8'))['chart']['result'][0]
    dates = pd.to_datetime(payload['timestamp'], unit='s', utc=True).tz_convert('Asia/Tokyo').tz_localize(None).normalize()
    native = pd.DataFrame(payload['indicators']['quote'][0], index=dates)
    native['adjusted'] = payload['indicators']['adjclose'][0]['adjclose']
    if not dates.is_unique:
        raise ValueError('取得原本の価格日付が重複しています')
    native = native.reindex(prepared.index)
    valid = (np.isclose(native.adjusted, prepared.Close, rtol=1e-10, atol=1e-8)
             & np.isclose(native.volume, prepared.Volume, rtol=0, atol=0)
             & native.close.gt(0) & native.volume.ge(0))
    invalid = pd.DataFrame(dict(ticker=ticker, date=prepared.index[~valid],
        reason='原本と採用価格・出来高の接続不一致または非正値'))
    return (native.close * native.volume).where(valid), invalid, expected


def prepare(output):
    cache = output / 'prepared.pickle'
    if cache.exists() and cache.with_suffix('.json').exists() and (output / 'input-verification.json').exists():
        proof = json.loads((output / 'input-verification.json').read_text(encoding='utf-8'))
        for name, expected in proof['prepared_hashes'].items():
            if digest(DATA / name) != expected:
                raise ValueError('再開時の採用入力が不一致です')
        for ticker, expected in proof['raw_response_hashes'].items():
            if digest(RAW / 'cache' / f'{ticker}.json') != expected:
                raise ValueError('再開時の取得原本が不一致です')
        return read_pickle(cache)
    started = time.perf_counter()
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['trading_calendar'] != calendar_metadata():
        raise ValueError('入力カレンダーが不一致です')
    if manifest['execution_price_basis'] != 'adjusted_ohlc_virtual_shares':
        raise ValueError('約定価格基準が不一致です')
    assets = pd.DataFrame(manifest['prepared_assets'])
    tickers = sorted(assets.loc[assets.asset_class.eq('stock'), 'ticker'])
    if len(tickers) != 3641:
        raise ValueError('承認対象数が不一致です')
    collection = json.loads((RAW / 'collection.json').read_text(encoding='utf-8'))
    execution, prices, turnover = {}, {}, {}
    verified, raw_hashes, issues = {}, {}, []

    def read(name):
        path = DATA / name
        if digest(path) != manifest['file_hashes'][name]:
            raise ValueError(f'準備済み入力が不一致です {name}')
        verified[name] = manifest['file_hashes'][name]
        return pd.read_csv(path, index_col='Date', parse_dates=True, float_precision='round_trip')

    for number, ticker in enumerate([*tickers, '1306.T'], 1):
        prices[ticker] = read(f'signals_{ticker}.csv')
        if ticker in tickers:
            execution[ticker] = read(f'execution_{ticker}.csv')
            if not execution[ticker][prices[ticker].columns].equals(prices[ticker]):
                raise ValueError('指標価格と約定価格が不一致です')
            turnover[ticker], invalid, raw_hashes[ticker] = raw_turnover(
                ticker, prices[ticker], collection['assets'].get(ticker, {}))
            issues.append(invalid)
        if number % 500 == 0:
            print(f'原本・採用入力照合 {number}/3642', flush=True)
    calendar = pd.DatetimeIndex(read('calendar.csv').index)
    validate_execution_calendar(execution, prices, calendar)
    expected = pd.date_range('2014-01-01', '2025-12-31')
    expected = expected[trading_day_mask(expected)]
    observed = pd.DatetimeIndex(sorted(set().union(*(set(f.index) for f in prices.values()))))
    if len(expected.difference(observed)) or len(expected.difference(prices['1306.T'].index)):
        raise ValueError('全市場またはRS参照に共通取得欠損があります')
    excluded_path = DATA / 'excluded_invalid_price_rows.csv'
    if digest(excluded_path) != manifest['file_hashes'][excluded_path.name]:
        raise ValueError('除外台帳が不一致です')
    excluded = pd.read_csv(excluded_path, parse_dates=['Date'])[['ticker', 'Date']]
    nav_source = json.loads((BASELINE / 'benchmark_source.json').read_text(encoding='utf-8'))
    if nav_source['sha256'] != digest(BASELINE / 'benchmark_original.csv'):
        raise ValueError('オルカン原本が不一致です')
    nav = load_all_country_nav_content((BASELINE / 'benchmark_original.csv').read_bytes())
    data = (execution, prices, turnover, calendar, nav, excluded)
    save_pickle(cache, data)
    pd.concat(issues, ignore_index=True).to_csv(output / 'liquidity_input_issues.csv', index=False)
    write_json(output / 'input-verification.json', dict(prepared_hashes=verified,
        raw_response_hashes=raw_hashes, collection_sha256=digest(RAW / 'collection.json'),
        preparation_seconds=time.perf_counter() - started, stocks=len(tickers),
        liquidity_issue_rows=sum(len(i) for i in issues)))
    assets[assets.asset_class.eq('stock')].to_csv(output / 'universe.csv', index=False)
    shutil.copy2(BASELINE / 'benchmark_original.csv', output / 'all_country_original.csv')
    shutil.copy2(BASELINE / 'benchmark_source.json', output / 'all_country_source.json')
    return data


def feature_batch(payload):
    prices, turnovers, calendar = payload
    return {ticker: features(frame.reindex(calendar), turnovers[ticker].reindex(calendar))
            for ticker, frame in prices.items()}


def grid_execution(frame, calendar):
    output = frame.reindex(calendar).copy()
    output['LotSize'] = 1.
    output['Split'] = 1.
    output['Dividend'] = 0.
    output['DividendPayDate'] = pd.NaT
    return output


def execute(payload):
    setting_dict, baseline_case, period, target = payload
    execution, feature, market_pass, calendar, nav, start, end, excluded = CONTEXT
    begun = time.perf_counter()
    if baseline_case is None:
        setting = SearchSetting(**setting_dict)
        strategy = setting.strategy_id
        flags = {ticker: search_flags(frame, setting,
                    market_pass if setting.market_filter else pd.Series(True, index=frame.index))
                 for ticker, frame in feature.items()}
        active = [t for t, f in flags.items() if (f.loc[start:end].ready & f.loc[start:end].buy_signal).any()]
        active = active or list(execution)[:1]
        cfg = FiniteCapitalConfig(start=start, end=end, commission=0, slippage=setting.slippage,
            tax_rate=.20315, allocation=1 / setting.slots, max_positions=setting.slots,
            atr_multiple=setting.atr_multiple, rebalance_monthly=setting.entry.startswith('momentum'))
        name = setting.id
        policy = 'A'
    else:
        strategy, policy, stop = baseline_case
        flags = feature
        active = list(execution)
        cfg = FiniteCapitalConfig(start=start, end=end, commission=0, slippage=.0005,
                                  tax_rate=.20315, initial_stop=stop)
        name = f'baseline-{strategy}-{policy}-{stop:.2f}'
    selected = {t: execution[t] for t in active}
    result = run_finite_capital_backtest(selected, {t: flags[t] for t in active},
        strategy, policy, calendar, dict.fromkeys(active, 'stock'), cfg)
    simulated = time.perf_counter() - begun
    checks = verify_accounting(result, selected, cfg.tax_rate)
    liquidated, tax_events = liquidation(result, selected, cfg.tax_rate)
    comparison, benchmark = compare_portfolio_nav(result.daily, nav, cfg.initial_cash,
                                                  result.metrics['valuation_status'])
    effects, quality = excluded_row_exposure(result, excluded)
    fund = float(comparison.all_country_nav.iloc[-1])
    years = (result.daily.index[-1] - result.daily.index[0]).days / 365.2425
    cagr = (liquidated['liquidation_nav'] / cfg.initial_cash) ** (1 / years) - 1
    record = dict(setting_id=name, period=period, baseline=baseline_case is not None,
        setting=setting_dict, simulation_seconds=simulated, **result.metrics, **liquidated,
        all_country_final_nav=fund, after_tax_excess=liquidated['liquidation_nav'] - fund,
        liquidation_cagr=cagr, benchmark_cagr=benchmark['benchmark_cagr'],
        liquidation_excess_cagr=cagr - benchmark['benchmark_cagr'], **quality)
    if baseline_case is not None and period == '2019_2020':
        old = PREVIOUS / 'cases' / period / strategy / f'{policy}-{stop:.2f}-tax-0.20315'
        previous = pd.read_csv(old / 'daily.csv', index_col=0, parse_dates=True, float_precision='round_trip')
        checked_equal(result.daily[previous.columns].to_numpy(float), previous.to_numpy(float))
        old_trades = pd.read_csv(old / 'trades.csv', float_precision='round_trip')
        if result.trades.trade_id.tolist() != old_trades.trade_id.tolist():
            raise ArithmeticError('既存の決済取引IDが不一致です')
        checked_equal(result.trades.net_pnl, old_trades.net_pnl)
        record['baseline_parity'] = True
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for field in ('daily', 'trades', 'positions', 'rejections', 'order_updates',
                  'contributions', 'drawdown_periods', 'tax_events'):
        getattr(result, field).to_csv(target / f'{field}.csv', index=field == 'daily', float_format='%.17g')
    result.annual_returns.to_csv(target / 'annual_returns.csv')
    result.monthly_returns.to_csv(target / 'monthly_returns.csv')
    effects.to_csv(target / 'excluded_row_exposure.csv', index=False)
    tax_events.to_csv(target / 'liquidation_tax_events.csv', index=False, float_format='%.17g')
    comparison.to_csv(target / 'benchmark.csv', float_format='%.17g')
    write_json(target / 'config.json', asdict(cfg))
    write_json(target / 'verification.json', checks)
    write_json(target / 'metrics.json', record)
    write_json(target / 'completed.json', dict(record=record,
        hashes={p.name: digest(p) for p in target.iterdir() if p.name != 'completed.json'}))
    return record


def source_identity(output):
    code = [*REPO.joinpath('stock_screener').glob('*.py'), Path(__file__),
            REPO / 'scripts/run_after_tax_preparation.py', REPO / 'scripts/run_finite_capital_backtest.py',
            REPO / 'tests/test_strategy_search.py']
    return dict(code={p.relative_to(REPO).as_posix(): digest(p) for p in code},
        approval=digest(output / 'approval.json'), proposal=digest(REPO / 'docs/specs/after-tax-strategy-candidates-v1.md'),
        prepared_manifest=digest(DATA / 'manifest.json'), raw_collection=digest(RAW / 'collection.json'),
        fund=digest(BASELINE / 'benchmark_original.csv'), fund_source=digest(BASELINE / 'benchmark_source.json'),
        previous_run=digest(PREVIOUS / 'run.json'), calendar=calendar_metadata(),
        settlement_calendar=digest(REPO / 'data/screener/calendar.json'),
        periods=PERIODS, settings=[asdict(s) for s in basic_settings()],
        runtime=dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__))


def finished(target):
    path = target / 'completed.json'
    if not path.exists():
        return None
    state = json.loads(path.read_text(encoding='utf-8'))
    for name, expected in state['hashes'].items():
        if digest(target / name) != expected:
            raise ValueError('保存済み原票が不一致です')
    return state['record']


def batches(output, context_path, jobs, records, state, workers):
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(str(context_path),)) as pool:
        pending = []
        for job in jobs:
            completed = finished(Path(job[-1]))
            if completed is not None:
                records.append(completed)
            else:
                pending.append(pool.submit(execute, job))
        for future in as_completed(pending):
            record = future.result()
            records.append(record)
            state.update(completed_cases=len(records), current=record['setting_id'], current_period=record['period'])
            write_json(output / 'run.json', state)
            pd.DataFrame(records).to_csv(output / 'summary.csv', index=False, float_format='%.17g')
            print(f"保存 {len(records)}/最大360 {record['period']} {record['setting_id']}", flush=True)


def baseline_flags(output, period, prices, reference, workers):
    flags_by_strategy = {}
    source_period = {'2019_2020': '2019_2020', '2021_2022': '2021_2025'}.get(period)
    for strategy in STRATEGIES:
        path = output / 'cache' / f'baseline-{period}-{strategy}.pickle'
        if path.exists() and path.with_suffix('.json').exists():
            flags = read_pickle(path)
        elif source_period is not None:
            previous_run = json.loads((PREVIOUS / 'run.json').read_text(encoding='utf-8'))
            runtime = dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__)
            if previous_run['identity']['runtime'] != runtime:
                raise ValueError('指標再利用時のランタイムが不一致です')
            for name in ('backtest_signals.py', 'search.py', 'linda_versions.py', 'anti.py', 'validation.py'):
                key = 'stock_screener/' + name
                if digest(REPO / key) != previous_run['identity']['code'][key]:
                    raise ValueError('既存指標の依存コードが変更されています')
            if digest(DATA / 'manifest.json') != previous_run['identity']['manifest']:
                raise ValueError('既存指標の元入力が不一致です')
            old = PREVIOUS / 'cache' / f'{source_period}-{strategy}.pickle'
            proof = json.loads(old.with_suffix('.json').read_text(encoding='utf-8'))
            if digest(old) != proof['sha256']:
                raise ValueError('既存指標のハッシュが不一致です')
            original = pickle.loads(old.read_bytes())
            flags = {t: original[t].reindex(f.index) for t, f in prices.items()}
            save_pickle(path, flags)
            write_json(path.with_suffix('.reuse.json'), dict(source=str(old), source_hash=digest(old),
                dependencies_unchanged=True, input_manifest_unchanged=True))
        else:
            flags = {}
            tickers = sorted(prices)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(indicators, ({t: prices[t] for t in tickers[i:i + 150]}, reference, strategy))
                           for i in range(0, len(tickers), 150)]
                for future in futures:
                    flags.update(future.result())
            save_pickle(path, flags)
        flags_by_strategy[strategy] = flags
    return flags_by_strategy


def run(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    approval = json.loads((output / 'approval.json').read_text(encoding='utf-8'))
    if approval['status'] != 'approved' or approval['maximum_cases'] != 360:
        raise ValueError('最大360ケースの開始承認が必要です')
    identity = json.loads(json.dumps(source_identity(output)))
    state_path = output / 'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('入力・コード・承認・カレンダーが不一致です。新しい作業先が必要です')
    else:
        state = dict(status='running', identity=identity, workers=workers, completed_cases=0,
                     started_at=pd.Timestamp.now(tz='UTC').isoformat())
        write_json(state_path, state)
        for name in identity['code']:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, target)
    execution, prices, turnover, calendar, nav, excluded = prepare(output)
    records, coverage = [], []
    contexts = {}
    for period, (warmup, start, end) in PERIODS.items():
        grid = calendar[(calendar >= warmup) & (calendar <= end)]
        path = output / 'cache' / f'context-{period}.pickle'
        if not path.exists() or not path.with_suffix('.json').exists():
            active = [t for t in execution if turnover[t].reindex(grid).rolling(20).mean().loc[start:end].ge(1e9).any()]
            feature = {}
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(feature_batch, ({t: prices[t] for t in active[i:i + 100]},
                    {t: turnover[t] for t in active[i:i + 100]}, grid)) for i in range(0, len(active), 100)]
                for future in futures:
                    feature.update(future.result())
            frames = {t: grid_execution(execution[t], grid) for t in active}
            reference = prices['1306.T'].Close.reindex(grid)
            market_pass = reference.gt(reference.rolling(200).mean())
            save_pickle(path, (frames, feature, market_pass, calendar, nav, start, end, excluded))
        contexts[period] = path
        jobs = [(asdict(setting), None, period, str(output / 'cases' / period / setting.id)) for setting in basic_settings()]
        batches(output, path, jobs, records, state, workers)
        # 原指標の初期化区間を期間ごとに固定し、旧設定を同じ税モデルで比較する。
        current_prices = {t: f.loc[warmup:end] for t, f in prices.items() if t in execution}
        reference = prices['1306.T'].Close.loc[warmup:end]
        baseline = baseline_flags(output, period, current_prices, reference, workers)
        for strategy in STRATEGIES:
            flags = baseline[strategy]
            active = [t for t, f in flags.items() if (f.loc[start:end].ready & f.loc[start:end].buy_signal).any()]
            active = active or list(execution)[:1]
            baseline_path = output / 'cache' / f'baseline-context-{period}-{strategy}.pickle'
            save_pickle(baseline_path, ({t: execution[t].loc[warmup:end] for t in active},
                {t: flags[t] for t in active}, None, calendar, nav, start, end, excluded))
            jobs = [(None, case, period, str(output / 'cases' / period /
                    f'baseline-{case[0]}-{case[1]}-{case[2]:.2f}')) for case in CASES if case[0] == strategy]
            batches(output, baseline_path, jobs, records, state, workers)
        coverage.append(dict(period=period, source_stocks=len(execution),
                             liquidity_potential_stocks=len(read_pickle(path)[0])))
        pd.DataFrame(coverage).to_csv(output / 'coverage.csv', index=False)
    initial = pd.DataFrame(records)
    new = initial[~initial.baseline].copy()
    grouped = new.groupby('setting_id')
    score_rows = []
    for name, group in grouped:
        splits = group[group.period.ne('2019_2025')]
        full = group[group.period.eq('2019_2025')].iloc[0]
        score_rows.append(dict(setting_id=name, comparable=bool(group.comparable.all()),
            excess_periods=int(splits.after_tax_excess.gt(0).sum()),
            worst_excess_cagr=float(splits.liquidation_excess_cagr.min()),
            full_liquidation_nav=float(full.liquidation_nav)))
    scores = pd.DataFrame(score_rows).sort_values(
        ['excess_periods', 'worst_excess_cagr', 'full_liquidation_nav', 'setting_id'],
        ascending=[False, False, False, True])
    scores.to_csv(output / 'selection_scores.csv', index=False, float_format='%.17g')
    chosen = scores[scores.comparable].head(8).setting_id.tolist()
    selected = [s for s in basic_settings() if s.id in chosen]
    write_json(output / 'selection.json', dict(selected=chosen, maximum_cases=232 + len(selected) * 16,
        rule='超過期間数、最小CAGR差、連続運用課税後清算額、設定ID。比較保留の設定は採用順位から除く。'))
    for period, path in contexts.items():
        jobs = [(asdict(variant), None, period, str(output / 'cases' / period / variant.id))
                for setting in selected for variant in nearby_settings(setting)]
        batches(output, path, jobs, records, state, workers)
    if len(records) != 232 + len(selected) * 16 or len(records) > 360:
        raise ArithmeticError('本探索の条件数が不一致です')
    pd.DataFrame(records).to_csv(output / 'summary.csv', index=False, float_format='%.17g')
    state.update(status='completed', completed_cases=len(records),
                 finished_at=pd.Timestamp.now(tz='UTC').isoformat())
    write_json(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    run(args.output, args.workers)
