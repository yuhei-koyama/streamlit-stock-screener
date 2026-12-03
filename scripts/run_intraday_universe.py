#!/usr/bin/env python3
"""承認済み全市場5分足を再開可能な560条件として計算・独立照合する。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import platform
import shutil
import sys
from time import perf_counter

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stock_screener.backtest_signals import MINERVINI, STRATEGIES
from stock_screener.benchmark_comparison import compare_portfolio_nav, load_all_country_nav_content
from stock_screener.exploratory_data import digest
from stock_screener.intraday import IntradayConfig, STOPS, intraday_signals, regular_bar_index, run_intraday_backtest
from stock_screener.market_research import write_json
from stock_screener.screening_workspace import acquire_price_lock, release_price_lock

WINDOWS = ('full_session', 'morning_0900_0930')
TABLES = ('bars', 'daily', 'trades', 'positions', 'rejections', 'order_updates',
          'quality_events', 'contributions', 'drawdown_periods')


def close(actual, expected):
    if not np.allclose(actual, expected, rtol=1e-10, atol=.01):
        raise ArithmeticError('独立資金会計照合が不一致です')


def load_inputs(root):
    adoption = json.loads((root / 'input-adoption-final.json').read_text(encoding='utf-8'))
    if adoption['status'] != 'approved' or adoption['excluded_reference_bars'] != 13:
        raise ValueError('確定済み入力の承認記録が必要です')
    manifest = json.loads((root / 'prepared-proposed-03/manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['file_hashes'].items():
        if digest(root / name) != expected:
            raise ValueError(f'入力一覧のハッシュが不一致です {name}')
    assets = pd.read_csv(root / 'prepared-proposed-03/assets.csv')
    assets = assets.loc[assets.proposed_status.eq('include')].copy()
    if assets.asset_class.value_counts().to_dict() != {'stock': 3685, 'etf': 442}:
        raise ValueError('承認済み対象数が不一致です')
    days = pd.DatetimeIndex(pd.read_csv(root / 'sessions.csv', parse_dates=['Date']).Date)
    evaluation = days[5:]
    if len(evaluation) != 32 or str(evaluation[0].date()) != '2026-09-25' or str(evaluation[-1].date()) != '2026-11-11':
        raise ValueError('承認済み評価期間が不一致です')
    grid = regular_bar_index(days)
    boundaries = pd.read_csv(root / 'prepared-proposed-03/corporate_boundaries.csv')
    splits = {ticker: group.date.tolist() for ticker, group in boundaries.groupby('ticker')}
    prices, daily, auxiliary = {}, {}, {}
    for row in assets.itertuples():
        for field in ('minute', 'daily'):
            if digest(root / getattr(row, field + '_file')) != getattr(row, field + '_sha256'):
                raise ValueError(f'価格のハッシュが不一致です {row.ticker} {field}')
        frame = pd.read_csv(root / row.minute_file, index_col=0, parse_dates=True, float_precision='round_trip')
        prices[row.ticker] = frame.loc[frame.index.isin(grid)].copy()
        auxiliary[row.ticker] = frame.loc[frame.index.strftime('%H:%M') == '11:30'].copy()
        daily[row.ticker] = pd.read_csv(root / row.daily_file, index_col=0, parse_dates=True, float_precision='round_trip')
    nav = load_all_country_nav_content((root / 'all_country_original.csv').read_bytes())
    if len(evaluation.difference(nav.index)):
        raise ValueError('オルカン基準価額の不足があります')
    return assets, prices, daily, auxiliary, splits, days, evaluation, nav


def fingerprint(root):
    names = ['input-adoption-final.json', 'prepared-proposed-03/manifest.json', 'sessions.csv',
             'calendar.json', 'all_country_original.csv', 'main-run-conditional-approval.json']
    return dict(inputs={name: digest(root / name) for name in names},
                code={p.relative_to(REPO).as_posix(): digest(p)
                      for p in [*REPO.joinpath('stock_screener').glob('*.py'), Path(__file__)]},
                settings=dict(cases=560, commission=0, slippage=.0005, initial_cash=10000000,
                              purchase_budget=100000, stops=list(STOPS)),
                runtime=dict(python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__))


def checked_cache(path):
    proof = path.with_suffix('.sha256')
    if not path.exists() or not proof.exists():
        return None
    if digest(path) != proof.read_text(encoding='utf-8'):
        raise ValueError(f'保存計算のハッシュが不一致です {path}')
    return pickle.loads(path.read_bytes())


def save_cache(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    temporary.replace(path)
    path.with_suffix('.sha256').write_text(digest(path), encoding='utf-8')


def signal_batch(payload):
    prices, splits, days, strategy, tickers = payload
    batch = {}
    for ticker in tickers:
        selected = {ticker: prices[ticker]}
        if strategy == MINERVINI:
            selected['1306.T'] = prices['1306.T']
        batch[ticker] = intraday_signals(selected, strategy, days, splits)[ticker]
    return batch


def calculate_signals(output, prices, splits, days, strategy, workers=8):
    flags = {}
    tickers = sorted(prices)
    started = perf_counter()
    offsets = list(range(0, len(tickers), 100))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(offsets), workers):
            pending = []
            for offset in offsets[start:start + workers]:
                path = output / 'signals' / strategy / f'{offset:04d}.pickle'
                batch = checked_cache(path)
                if batch is not None:
                    flags.update(batch)
                    continue
                selected = tickers[offset:offset + 100]
                needed = set(selected) | ({'1306.T'} if strategy == MINERVINI else set())
                payload = ({t: prices[t] for t in needed}, splits, days, strategy, selected)
                pending.append((path, executor.submit(signal_batch, payload)))
            for path, future in pending:
                batch = future.result()
                save_cache(path, batch)
                flags.update(batch)
                print(f'指標 {strategy} {len(flags)}/{len(tickers)} 経過{perf_counter()-started:.1f}秒', flush=True)
    return flags


def verify_result(result, config):
    close(result.bars.nav, result.bars.cash + result.bars.market_value)
    close(result.daily.nav, result.daily.cash + result.daily.market_value)
    close(result.metrics['final_nav'], config.initial_cash + result.trades.net_pnl.sum() + result.positions.unrealized_pnl.sum())
    close(result.contributions.total_pnl.sum(), result.metrics['final_nav'] - config.initial_cash)
    close(result.daily.nav.iloc[-1], result.metrics['final_nav'])
    if result.bars.cash.lt(-1e-6).any():
        raise ArithmeticError('現金が負になっています')
    if len(result.trades):
        trades = result.trades
        close(trades.net_pnl, trades.quantity * trades.exit_price * (1-config.commission) - trades.entry_cost)
        close(trades.net_return, trades.net_pnl / trades.entry_cost)
        close(trades.entry_cost, config.purchase_budget)
        if not trades.entry_time.eq(trades.signal_bar_start + pd.Timedelta(5, unit='min')).all():
            raise ArithmeticError('次足始値の時刻が不一致です')
        if not trades.entry_time.dt.date.eq(trades.exit_time.dt.date).all():
            raise ArithmeticError('決済済み取引に持越しがあります')
    if result.daily.positions.eq(0).all():
        pnl = result.trades.net_pnl.groupby(result.trades.exit_time.dt.tz_localize(None).dt.normalize()).sum() if len(result.trades) else pd.Series(dtype=float)
        close(result.daily.nav, config.initial_cash + pnl.reindex(result.daily.index, fill_value=0).cumsum())
    entry_costs = result.trades.costs.sum() + result.positions.entry_costs.sum()
    close(entry_costs, result.metrics['total_costs'])
    return dict(accounting_passed=True, all_sessions_flat=bool(result.daily.positions.eq(0).all()),
                evaluated_sessions=len(result.daily), evaluation_complete=len(result.daily) == 32)


def save_case(target, result, config, key, nav, reference, tickers):
    temporary = target.with_name(target.name + '.partial')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    # シグナルが一度もない銘柄の寄与は厳密にゼロ。全対象の行を保存する。
    contribution = result.contributions.set_index('ticker').reindex(tickers, fill_value=0).reset_index()
    result.contributions = contribution
    checks = verify_result(result, config)
    eligible = bool(result.metrics['rank_eligible'] and checks['evaluation_complete'])
    for name in TABLES:
        getattr(result, name).to_csv(temporary / f'{name}.csv', index=name in ('bars', 'daily'), float_format='%.17g')
    for label, source in [('all_country', nav), ('topix_etf', reference)]:
        if len(result.daily) >= 2:
            comparison, metrics = compare_portfolio_nav(result.daily, source, config.initial_cash,
                'current_prices' if eligible else 'reference_intraday_path')
        else:
            comparison = pd.DataFrame(dict(strategy_nav=result.daily.nav,
                all_country_nav=config.initial_cash))
            metrics = dict(benchmark_status='one_session_only', benchmark_total_return=None,
                benchmark_cagr=None, outperformed_on_total_return=None)
        comparison.to_csv(temporary / f'{label}_comparison.csv', float_format='%.17g')
        if not eligible:
            metrics['outperformed_on_total_return'] = None
            metrics['benchmark_status'] = 'reference_intraday_path_or_incomplete'
        result.metrics.update({f'{label}_{k}': v for k, v in metrics.items()})
    result.metrics['rank_eligible'] = eligible
    write_json(temporary / 'config.json', asdict(config))
    write_json(temporary / 'metrics.json', result.metrics)
    record = dict(**key, **result.metrics, **checks)
    files = {p.name: digest(p) for p in temporary.iterdir() if p.is_file()}
    write_json(temporary / 'completed.json', dict(record=record, hashes=files))
    temporary.replace(target)
    return record


def finished_case(target):
    if not target.exists():
        return None
    proof = json.loads((target / 'completed.json').read_text(encoding='utf-8'))
    for name, expected in proof['hashes'].items():
        if digest(target / name) != expected:
            raise ValueError(f'保存条件のハッシュが不一致です {target / name}')
    return proof['record']


def report(output, records, coverage):
    summary = pd.DataFrame(records)
    summary.to_csv(output / 'summary.csv', index=False, float_format='%.17g')
    summary[['asset_class', 'window', 'strategy_id', 'exit_policy', 'initial_stop',
             'accounting_passed', 'all_sessions_flat', 'evaluated_sessions', 'evaluation_complete']].to_csv(output / 'accounting_checks.csv', index=False)
    pd.DataFrame(coverage).to_csv(output / 'signal_coverage.csv', index=False)
    lines = ['# 全市場5分足デイトレ参考試算', '',
        '東証普通株3,685銘柄・ETF442銘柄。2026年9月25日〜11月11日の32営業日。各資産区分の初期資金1,000万円、費用込み10万円固定枠、手数料0%、成行スリッページ片道0.05%。税引前。', '',
        f'560条件の計算・保存と独立資金会計照合を完了した。全期間を完走した条件は{int(summary.evaluation_complete.sum())}件、品質上の順位比較が可能な条件は{int(summary.rank_eligible.sum())}件。', '',
        '終端価格がない保有が生じた条件は、その営業日の評価で停止している。停止後の日付へ成績を延長していない。保有中の欠損がある条件は参考値として保存した。', '',
        '固定上場一覧による生存者・選択バイアス、無料短期データの欠損、足内順序の近似を含む。ミネルヴィニはRS参照の連続履歴不足により判定機会がない。3足の無出来高参考価格は保持・注記し、13足の旧単位等は承認一覧に限定して欠損化した。企業行動境界で指標を再準備した。', '',
        '日足終値による大引け手仕舞いと9時25分足終値による9時30分手仕舞いは近似。損切り・利確の先行成立を時間手仕舞いより先に処理する。保有中欠損・未決済条件の優劣判定は保留する。', '']
    for (asset, window), group in summary.groupby(['asset_class', 'window']):
        lines += [f'## {asset} / {window}', '',
                  '| 入口 | 出口 | 損切り | 期末資産 | 損益率 | 取引数 | 評価日数 | 比較対象 |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |']
        eligible = group.loc[group.rank_eligible & group.trade_count.gt(0)].sort_values('final_nav', ascending=False).head(10)
        if eligible.empty:
            lines += ['| 比較可能な取引あり条件は0件 | | | | | | | |']
        for row in eligible.itertuples():
            lines += [f'| {row.strategy_id} | {row.exit_policy} | {row.initial_stop:.1%} | {row.final_nav:,.0f}円 | {row.total_return:.3%} | {row.trade_count} | {row.evaluated_sessions} | 品質条件を充足 |']
        lines += ['', f'未完走{int((~group.evaluation_complete).sum())}件、品質上の参考条件{int((~group.rank_eligible).sum())}件。全数値と比較系列はsummary.csvと各条件フォルダへ保存した。', '']
    lines += ['## 保存内容', '', 'summary.csvに全560条件、accounting_checks.csvに独立会計照合、signal_coverage.csvに入口の判定可能本数を保存した。各条件フォルダには取引・注文・保有・日次純資産・5分足純資産・欠損影響・銘柄寄与・オルカンと1306.Tの比較系列を保存した。run.jsonとcodeに固定入力・コードのハッシュを保持する。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def run(root, output):
    root, output = Path(root), Path(output)
    identity = fingerprint(root)
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / 'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('再開時の入力・コード・設定が不一致です。別の出力先で再計算してください')
    else:
        state = dict(status='loading', identity=identity, completed_cases=0)
        write_json(state_path, state)
        for name in identity['code']:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((REPO / name).read_bytes())
    assets, prices, daily, auxiliary, splits, days, evaluation, nav = load_inputs(root)
    print(f'入力同一性照合完了 {len(assets)}銘柄', flush=True)
    records, coverage = [], []
    for strategy in STRATEGIES:
        flags = calculate_signals(output, prices, splits, days, strategy)
        for asset_class in ('stock', 'etf'):
            tickers = sorted(assets.loc[assets.asset_class.eq(asset_class), 'ticker'])
            selected = []
            for ticker in tickers:
                frame = flags[ticker]
                mask = frame.index.tz_localize(None).normalize().isin(evaluation)
                evaluated = frame.loc[mask]
                buys = evaluated.ready & evaluated.buy_signal
                coverage.append(dict(asset_class=asset_class, ticker=ticker, strategy_id=strategy,
                                     evaluation_bars=len(evaluated), ready_bars=int(evaluated.ready.sum()), buy_signal_bars=int(buys.sum())))
                if buys.any():
                    selected.append(ticker)
            # 買い候補ゼロ銘柄は会計へ影響しない。全ゼロ時にも既存処理を呼び出す。
            active = selected or tickers[:1]
            execution = {t: prices[t] for t in active}
            decisions = {t: flags[t] for t in active}
            print(f'売買候補 {asset_class} {strategy} {len(selected)}/{len(tickers)}銘柄', flush=True)
            for window in WINDOWS:
                for policy in 'ABCD':
                    for stop in STOPS:
                        key = dict(asset_class=asset_class, window=window, strategy_id=strategy, exit_policy=policy, initial_stop=stop)
                        target = output / asset_class / window / strategy / f'{policy}_stop_{stop:.3f}'
                        record = finished_case(target)
                        if record is None:
                            config = IntradayConfig(start=str(evaluation[0].date()), end=str(evaluation[-1].date()),
                                window=window, commission=0, slippage=.0005, initial_stop=stop)
                            started = perf_counter()
                            result = run_intraday_backtest(execution, decisions, strategy, policy, days,
                                {t: daily[t] for t in active}, config, {t: auxiliary[t] for t in active})
                            target.parent.mkdir(parents=True, exist_ok=True)
                            record = save_case(target, result, config, key, nav, daily['1306.T']['Adj Close'], tickers)
                            record['execution_seconds'] = perf_counter() - started
                        records.append(record)
                        state.update(status='running', completed_cases=len(records), current_case=key)
                        write_json(state_path, state)
                        print(f'保存 {len(records)}/560 {asset_class} {window} {strategy} {policy} {stop:.1%}', flush=True)
        del flags
    report(output, records, coverage)
    state.update(status='completed', completed_cases=len(records), accounting_passed=True)
    write_json(state_path, state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    guard = acquire_price_lock(output / 'runner.lock')
    try:
        run(args.data, output)
    finally:
        release_price_lock(guard)
