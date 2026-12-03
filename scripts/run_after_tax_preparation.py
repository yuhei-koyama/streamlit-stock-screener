#!/usr/bin/env python3
"""承認済み40ケースで税金会計・既存条件の再現・実行時間を確認する。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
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
from scripts.run_finite_capital_backtest import write_json
from stock_screener.backtest_signals import STRATEGIES, screening_signals
from stock_screener.benchmark_comparison import load_all_country_nav_content, compare_portfolio_nav
from stock_screener.capital_tax import CapitalTaxLedger, TAX_MODEL, settlement_sessions
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import FiniteCapitalConfig, run_finite_capital_backtest
from stock_screener.trading_calendar import calendar_metadata, trading_day_mask, validate_execution_calendar

DATA = REPO / 'artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01'
BASELINE = REPO / 'artifacts/finite-capital-zero-fee-20261112-01/primary-run-01'
PERIODS = {'2019_2020': ('2017-01-01', '2019-01-04', '2020-12-30'),
           '2021_2025': ('2019-01-01', '2021-01-04', '2025-12-30')}
CASES = [(strategy, 'A', .10) for strategy in STRATEGIES] + [
    ('tv_ema_stoch_v1', 'A', .08),
    ('lbr_anti_stochastic_v1', 'B', .10),
    ('lbr_anti_stochastic_v1', 'B', .12)]
CONTEXT = None


def checked_equal(actual, expected):
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-5, equal_nan=True):
        raise ArithmeticError('独立会計または既存結果との照合が一致しません')


def initialize_context(path, expected):
    global CONTEXT
    if digest(path) != expected:
        raise ValueError('固定入力キャッシュが不一致です')
    CONTEXT = pickle.loads(Path(path).read_bytes())


def indicators(payload):
    frames, reference, strategy = payload
    result = {}
    for ticker, frame in frames.items():
        if frame.empty:
            result[ticker] = pd.DataFrame(dict(
                buy_signal=pd.Series(False, index=frame.index, dtype=bool),
                sell_signal=pd.Series(False, index=frame.index, dtype=bool),
                ready=pd.Series(False, index=frame.index, dtype=bool),
                strategy_id=pd.Series(strategy, index=frame.index, dtype=str),
                rsi=pd.Series(np.nan, index=frame.index, dtype=float)))
            continue
        flags = screening_signals(frame, strategy, reference)
        columns = ['buy_signal', 'sell_signal', 'ready', 'strategy_id']
        if 'rsi' in flags:
            columns.append('rsi')
        result[ticker] = flags[columns].copy()
    return result


def verify_accounting(result, execution, rate):
    """保存対象の約定・保有から日次現金、時価、年次税額を独立に復元する。"""
    days = result.daily.index
    entries = pd.concat([result.trades[['trade_id', 'ticker', 'entry_date', 'quantity', 'entry_cost']],
                         result.positions[['trade_id', 'ticker', 'entry_date', 'quantity', 'entry_cost']]],
                        ignore_index=True)
    if entries.trade_id.duplicated().any():
        raise ArithmeticError('取引IDが重複しています')
    cash_flow = pd.Series(0., index=days)
    market_value = pd.Series(0., index=days)
    for date, amount in entries.groupby('entry_date').entry_cost.sum().items():
        cash_flow.loc[date] -= amount
    exit_dates = result.trades.set_index('trade_id').exit_date.to_dict()
    for trade in result.trades.itertuples():
        cash_flow.loc[trade.exit_date] += trade.entry_cost + trade.net_pnl
    for entry in entries.itertuples():
        active = days >= entry.entry_date
        if entry.trade_id in exit_dates:
            active &= days < exit_dates[entry.trade_id]
        marks = execution[entry.ticker].Close.reindex(days).ffill()
        market_value.loc[active] += marks.loc[active] * entry.quantity
    refunds = pd.Series(0., index=days)
    liability = pd.Series(0., index=days)
    ledger_rows = result.tax_events
    if rate:
        years = {}
        previous_tax = {}
        ledger_sessions = settlement_sessions()
        for trade, event in zip(result.trades.itertuples(), ledger_rows.itertuples(), strict=True):
            lag = 3 if trade.exit_date < pd.Timestamp('2019-07-16') else 2
            due = ledger_sessions[ledger_sessions.get_loc(trade.exit_date) + lag]
            year = due.year
            years[year] = years.get(year, 0.) + trade.net_pnl
            target = max(years[year], 0.) * rate
            change = target - previous_tax.get(year, 0.)
            previous_tax[year] = target
            checked_equal(event.tax_change, change)
            if event.settlement_date != due or event.tax_year != year:
                raise ArithmeticError('受渡日の税計算年が不一致です')
            liability.loc[days >= trade.exit_date] += change
            cash_flow.loc[trade.exit_date] -= max(change, 0.)
            if change < 0:
                refunds.loc[(days >= trade.exit_date) & (days < due)] += -change
                release = days[days >= due]
                if len(release):
                    cash_flow.loc[release[0]] += -change
        checked_equal(result.daily.tax_liability, liability)
        checked_equal(result.daily.receivables, refunds)
    cash = result.config['initial_cash'] + cash_flow.cumsum()
    checked_equal(result.daily.cash, cash)
    checked_equal(result.daily.market_value, market_value)
    checked_equal(result.daily.nav, cash + market_value + refunds)
    checked_equal(result.contributions.total_pnl.sum(),
                  result.daily.nav.iloc[-1] - result.config['initial_cash'] + liability.iloc[-1])
    return dict(daily_cash=True, daily_mark=True, daily_nav=True, annual_tax=True,
                trade_count=len(result.trades), open_positions=len(result.positions))


def liquidation(result, execution, rate):
    end = result.daily.index[-1]
    ledger = CapitalTaxLedger(rate, settlement_sessions())
    for trade in result.trades.itertuples():
        ledger.sell(trade.exit_date, trade.net_pnl, trade.trade_id)
    initial_liability = ledger.liability
    costs = 0.
    unavailable = []
    for position in result.positions.itertuples():
        frame = execution[position.ticker]
        if end not in frame.index or not frame.loc[end, 'Volume'] > 0 or position.stale_mark:
            unavailable.append(position.ticker)
        cost = position.market_value * result.config['slippage']
        costs += cost
        pnl = position.market_value - cost - position.entry_cost
        ledger.sell(end, pnl, position.trade_id + ':terminal')
    extra_tax = ledger.liability - initial_liability
    final = float(result.daily.nav.iloc[-1]) - costs - extra_tax
    rows = pd.DataFrame(ledger.events)
    # 清算後の年別純利益から再計算して、取引順序による誤差を検査する。
    independent = sum(max(v, 0.) * rate for v in rows.groupby('tax_year').realized_pnl.sum()) if len(rows) else 0.
    checked_equal(ledger.liability, independent)
    return dict(liquidation_nav=final, liquidation_return=final / result.config['initial_cash'] - 1,
                terminal_cost=costs, terminal_incremental_tax=extra_tax,
                total_liquidation_tax=ledger.liability, unavailable_terminal_tickers=unavailable,
                comparable=not unavailable), rows


def execute_case(payload):
    period, strategy, policy, stop, rate, target = payload
    execution, flags, calendar, nav, start, end = CONTEXT
    started = time.perf_counter()
    cfg = FiniteCapitalConfig(start=start, end=end, commission=0., slippage=.0005,
                              initial_stop=stop, tax_rate=rate)
    result = run_finite_capital_backtest(execution, flags, strategy, policy, calendar,
                                        dict.fromkeys(execution, 'stock'), cfg)
    elapsed = time.perf_counter() - started
    checks = verify_accounting(result, execution, rate)
    liquidation_values, liquidation_events = liquidation(result, execution, rate)
    comparison, benchmark = compare_portfolio_nav(result.daily, nav, cfg.initial_cash,
                                                 result.metrics['valuation_status'])
    baseline_passed = None
    if period == '2021_2025' and rate == 0:
        source = BASELINE / period / 'stock' / strategy / f'{policy}_stop_{stop:.2f}'
        previous = pd.read_csv(source / 'daily.csv', index_col=0, parse_dates=True,
                               float_precision='round_trip')
        if not result.daily.index.equals(previous.index):
            raise ArithmeticError('既存条件の日付が不一致です')
        checked_equal(result.daily[previous.columns].to_numpy(float), previous.to_numpy(float))
        old_trades = pd.read_csv(source / 'trades.csv', float_precision='round_trip')
        if result.trades.trade_id.tolist() != old_trades.trade_id.tolist():
            raise ArithmeticError('既存条件の約定が不一致です')
        checked_equal(result.trades.net_pnl, old_trades.net_pnl)
        baseline_passed = True
    fund = float(comparison.all_country_nav.iloc[-1])
    metrics = dict(period=period, strategy_id=strategy, exit_policy=policy, initial_stop=stop,
                   tax_rate=rate, simulation_seconds=elapsed, **result.metrics,
                   **liquidation_values, all_country_final_nav=fund,
                   after_tax_excess=liquidation_values['liquidation_nav'] - fund,
                   benchmark_cagr=benchmark['benchmark_cagr'], baseline_parity=baseline_passed)
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for name in ('daily', 'trades', 'positions', 'rejections', 'order_updates',
                 'contributions', 'drawdown_periods', 'tax_events'):
        getattr(result, name).to_csv(target / f'{name}.csv', index=name == 'daily', float_format='%.17g')
    liquidation_events.to_csv(target / 'liquidation_tax_events.csv', index=False, float_format='%.17g')
    comparison.to_csv(target / 'benchmark.csv', float_format='%.17g')
    write_json(target / 'config.json', asdict(cfg))
    write_json(target / 'metrics.json', metrics)
    write_json(target / 'verification.json', checks)
    write_json(target / 'completed.json', dict(metrics=metrics,
        hashes={p.name: digest(p) for p in target.iterdir() if p.is_file() and p.name != 'completed.json'}))
    return metrics


def source_identity(output):
    code = [*REPO.joinpath('stock_screener').glob('*.py'), Path(__file__),
            REPO / 'scripts/run_finite_capital_backtest.py', REPO / 'tests/test_capital_tax.py']
    baseline_hashes = {}
    for strategy, policy, stop in CASES:
        for name in ('daily.csv', 'trades.csv'):
            path = BASELINE / '2021_2025/stock' / strategy / f'{policy}_stop_{stop:.2f}' / name
            baseline_hashes[path.relative_to(BASELINE).as_posix()] = digest(path)
    return dict(code={p.relative_to(REPO).as_posix(): digest(p) for p in code},
                approval=digest(output / 'approval.json'), manifest=digest(DATA / 'manifest.json'),
                fund=digest(BASELINE / 'benchmark_original.csv'),
                fund_source=digest(BASELINE / 'benchmark_source.json'), baselines=baseline_hashes,
                calendar=calendar_metadata(), settlement_calendar_sha256=sha256(
                    settlement_sessions().asi8.tobytes()).hexdigest(),
                cases=CASES, periods=PERIODS,
                runtime=dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__))


def run(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    approval = json.loads((output / 'approval.json').read_text(encoding='utf-8'))
    if approval['status'] != 'approved' or approval['maximum_cases'] != 40:
        raise ValueError('限定40ケースの開始承認が必要です')
    identity = source_identity(output)
    # JSONの往復でタプルとリストの差を正規化する。
    identity = json.loads(json.dumps(identity))
    state_path = output / 'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('コード・入力・承認・カレンダーが変更されています。新しい作業先が必要です')
    else:
        state = dict(status='running', identity=identity, completed_cases=0,
                     started_at=pd.Timestamp.now(tz='UTC').isoformat(), workers=workers)
        write_json(state_path, state)
        for name in identity['code']:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, target)
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['trading_calendar'] != calendar_metadata():
        raise ValueError('入力カレンダーが不一致です')
    if manifest['execution_price_basis'] != 'adjusted_ohlc_virtual_shares':
        raise ValueError('約定入力の価格基準が不一致です')
    assets = pd.DataFrame(manifest['prepared_assets'])
    tickers = sorted(assets.loc[assets.asset_class.eq('stock'), 'ticker'])
    if len(tickers) != 3641:
        raise ValueError('個別株対象数が不一致です')
    hashes = manifest['file_hashes']
    verified = {}

    def read(name):
        path = DATA / name
        if digest(path) != hashes[name]:
            raise ValueError(f'入力ファイルが不一致です {name}')
        verified[name] = hashes[name]
        return pd.read_csv(path, index_col='Date', parse_dates=['Date'], float_precision='round_trip')

    prices, execution = {}, {}
    for ticker in [*tickers, '1306.T']:
        prices[ticker] = read(f'signals_{ticker}.csv')
        if ticker in tickers:
            execution[ticker] = read(f'execution_{ticker}.csv')
            if not execution[ticker][prices[ticker].columns].equals(prices[ticker]):
                raise ValueError(f'約定・指標価格が不一致です {ticker}')
    calendar = pd.DatetimeIndex(read('calendar.csv').index)
    validate_execution_calendar(execution, prices, calendar)
    expected = pd.date_range('2014-01-01', '2025-12-31')
    expected = expected[trading_day_mask(expected)]
    observed = pd.DatetimeIndex(sorted(set().union(*(set(f.index) for f in prices.values()))))
    if len(expected.difference(observed)) or len(expected.difference(prices['1306.T'].index)):
        raise ValueError('全市場またはRS参照の共通日付が欠損しています')
    write_json(output / 'input-verification.json', dict(files=verified, count=len(tickers),
        dividend_mode=manifest['dividend_mode'], status=manifest['status']))
    nav = load_all_country_nav_content((BASELINE / 'benchmark_original.csv').read_bytes())
    fund_source = json.loads((BASELINE / 'benchmark_source.json').read_text(encoding='utf-8'))
    if fund_source['sha256'] != digest(BASELINE / 'benchmark_original.csv'):
        raise ValueError('オルカン原本と取得元の記録が不一致です')
    shutil.copy2(BASELINE / 'benchmark_original.csv', output / 'all_country_original.csv')
    shutil.copy2(BASELINE / 'benchmark_source.json', output / 'all_country_source.json')
    records = []
    timings = []
    for period, (warmup, start, end) in PERIODS.items():
        current = {t: f.loc[warmup:end] for t, f in prices.items()}
        for strategy in STRATEGIES:
            indicator_started = time.perf_counter()
            cache_path = output / 'cache' / f'{period}-{strategy}.pickle'
            proof_path = cache_path.with_suffix('.json')
            if cache_path.exists() and proof_path.exists():
                proof = json.loads(proof_path.read_text(encoding='utf-8'))
                if digest(cache_path) != proof['sha256']:
                    raise ValueError('指標キャッシュが不一致です')
                flags = pickle.loads(cache_path.read_bytes())
                indicator_seconds = proof['seconds']
            else:
                flags = {}
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures = []
                    for offset in range(0, len(tickers), 150):
                        selected = tickers[offset:offset + 150]
                        frames = {t: current[t] for t in selected}
                        futures.append(pool.submit(indicators, (frames, current['1306.T'].Close, strategy)))
                    for future in futures:
                        flags.update(future.result())
                indicator_seconds = time.perf_counter() - indicator_started
                cache_path.parent.mkdir(exist_ok=True)
                cache_path.write_bytes(pickle.dumps(flags, protocol=pickle.HIGHEST_PROTOCOL))
                write_json(proof_path, dict(sha256=digest(cache_path), seconds=indicator_seconds))
            active = [t for t in tickers if (flags[t].loc[start:end].ready
                      & flags[t].loc[start:end].buy_signal).any()] or tickers[:1]
            timings.append(dict(period=period, strategy_id=strategy,
                                indicator_seconds=indicator_seconds, active_tickers=len(active)))
            context = ({t: execution[t].loc[warmup:end] for t in active},
                       {t: flags[t] for t in active}, calendar, nav, start, end)
            context_path = output / 'cache' / f'{period}-{strategy}-context.pickle'
            context_path.write_bytes(pickle.dumps(context, protocol=pickle.HIGHEST_PROTOCOL))
            with ProcessPoolExecutor(max_workers=workers, initializer=initialize_context,
                    initargs=(str(context_path), digest(context_path))) as pool:
                futures = []
                for chosen, policy, stop in CASES:
                    if chosen != strategy:
                        continue
                    for rate in (0., .20315):
                        target = output / 'cases' / period / strategy / f'{policy}-{stop:.2f}-tax-{rate:.5f}'
                        completion = target / 'completed.json'
                        if completion.exists():
                            saved = json.loads(completion.read_text(encoding='utf-8'))
                            for name, expected_hash in saved['hashes'].items():
                                if digest(target / name) != expected_hash:
                                    raise ValueError('保存済み結果のハッシュが不一致です')
                            records.append(saved['metrics'])
                        else:
                            futures.append(pool.submit(execute_case,
                                (period, strategy, policy, stop, rate, str(target))))
                for future in as_completed(futures):
                    record = future.result()
                    records.append(record)
                    state.update(completed_cases=len(records), current_period=period,
                                 current_strategy=strategy)
                    write_json(state_path, state)
                    print(f"保存 {len(records)}/40 {period} {strategy} 税率{record['tax_rate']}", flush=True)
            pd.DataFrame(records).to_csv(output / 'summary.csv', index=False, float_format='%.17g')
            pd.DataFrame(timings).to_csv(output / 'timings.csv', index=False)
    if len(records) != 40:
        raise ArithmeticError('限定試算の条件数が不一致です')
    state.update(status='completed', completed_cases=len(records),
                 finished_at=pd.Timestamp.now(tz='UTC').isoformat())
    write_json(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    run(args.output, args.workers)
