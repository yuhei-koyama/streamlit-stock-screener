"""現行Anti 3/10と検索画面の流動性3条件を課税後で比較する。"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_whole_share_conditions import curve_metrics, liquidation_curve
from scripts.review_cash_allocation import checked
from scripts.run_after_tax_search import read_pickle
from scripts.run_and_swing_capital import BASELINE, CACHE, PERIODS, benchmark_rows, configuration, save_case
from scripts.run_anti_entry_variants import audit_case, from_mask, monthly_rows, read_json
from scripts.run_cash_allocation_search import PREVIOUS, write_json
from scripts.run_exit_ef_comparison import annual_rows, load_case, verify_files
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from stock_screener.and_swing import slice_actions
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import drawdown_periods
from stock_screener.linda_versions import ANTI_310
from stock_screener.liquidity_screen_validation import load_liquidity_screen
from stock_screener.trading_calendar import validate_execution_calendar
from stock_screener.whole_share_backtest import compile_context, run_whole_share_backtest


METHODS = {'off': '絞り込みOFF', 'threshold': '平均10億円以上',
           'top100': '平均10億円以上・上位100'}
INITIAL = 1_000_000
FLAGS = CACHE / f'baseline-2019_2025-{ANTI_310}.pickle'
NOMINAL = BASELINE / 'nominal.pickle'


def baseline_paths():
    verified = read_json(PREVIOUS / 'completion.json')
    if verified['status'] != 'completed_and_reviewed':
        raise ValueError('再利用する現行結果に独立照合の完了記録がありません')
    name = 'all_conditions.csv'
    verify_files(PREVIOUS, {name: verified['hashes'][name]})
    entries = pd.read_csv(PREVIOUS / name).loc[lambda data: data['setting_id'].eq(ANTI_310)]
    if len(entries) != len(PERIODS) or set(entries['period']) != set(PERIODS):
        raise ValueError('現行の4期間が揃っていません')
    paths = {r.period: ROOT / r.source for r in entries.itertuples()}
    for path in paths.values():
        verify_files(path, read_json(path / 'completed.json')['hashes'])
    return paths


def save_frame(output, name, data):
    data.to_csv(output / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.17g')


def save_selection(output, screen, flags, dates, tickers):
    original = np.stack([
        (flags[ticker]['ready'].eq(True) & flags[ticker]['buy_signal'].eq(True))
        .reindex(dates, fill_value=False).to_numpy(bool)
        for ticker in tickers
    ])
    for frame in (screen.average_turnover, screen.eligible, screen.threshold, screen.top100):
        if not frame.index.equals(dates) or list(frame.columns) != tickers:
            raise ValueError('流動性判定の銘柄順・日付が保存済みシグナルと不一致')
    threshold = screen.threshold.to_numpy(bool).T
    top100 = screen.top100.to_numpy(bool).T
    eligible = screen.eligible.to_numpy(bool).T
    if (top100 & ~threshold).any() or (threshold & ~eligible).any():
        raise ValueError('流動性条件の適用順が不正です')
    turnover = np.where(threshold, screen.average_turnover.to_numpy(float).T, np.nan)
    np.savez_compressed(output / 'selection.npz', turnover=turnover, eligible=eligible,
                        threshold=threshold, top100=top100, buy=original)
    save_frame(output, 'tickers', pd.DataFrame({'ticker': tickers}))
    save_frame(output, 'days', pd.DataFrame({'date': dates}))
    coverage = pd.DataFrame({
        'date': dates, 'eligible': eligible.sum(axis=0), 'universe_threshold': threshold.sum(axis=0),
        'universe_top100': top100.sum(axis=0), 'signals_off': original.sum(axis=0),
        'signals_threshold': (original & threshold).sum(axis=0), 'signals_top100': (original & top100).sum(axis=0)
    })
    save_frame(output, 'daily_screening', coverage)
    return {'off': original, 'threshold': original & threshold, 'top100': original & top100}


def summary_row(result, curve, method, period, case_id, source, candidates, fund, days):
    metrics = result['metrics']
    risk = curve_metrics(curve.nav, INITIAL)
    checked(curve.nav.iloc[-1], metrics['liquidation_nav'])
    checked(risk['max_drawdown'], (curve.nav / curve.nav.cummax() - 1).min())
    rejection = result['rejections']
    missing = 0 if rejection.empty else int(rejection['reason'].eq('not_tradable').sum())
    cash_skips = 0 if rejection.empty else int(rejection['reason'].eq('insufficient_cash').sum())
    purchases = metrics['lot_purchases'] + metrics['s_purchases']
    return dict(method=method, name=METHODS[method], period=period, case_id=case_id,
                source=source.relative_to(ROOT).as_posix(), reused=method == 'off',
                candidates=candidates, purchases=purchases, cash_skips=cash_skips, not_tradable=missing,
                candidate_days=None, sessions=len(days), **metrics,
                avg_invested_ratio=(result['daily'].market_value / result['daily'].nav).mean(),
                liquidation_max_drawdown=risk['max_drawdown'], excess_yen=metrics['liquidation_nav'] - fund.iloc[-1],
                excess_return=(metrics['liquidation_nav'] - fund.iloc[-1]) / INITIAL,
                quality='確認可能' if metrics['price_comparable'] else '参考値')


def run(output):
    start = time.perf_counter()
    output = output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    paths = baseline_paths()
    market, actions, dates, nav = read_pickle(NOMINAL)
    flags = read_pickle(FLAGS)
    validate_execution_calendar(market, flags, dates)
    tickers = sorted(market)
    if len(tickers) != 3641 or len(dates) != 1706 or set(tickers) != set(flags):
        raise ValueError('普通株3,641銘柄・1,706営業日の現行入力と不一致')
    write_json(output / 'approval.json', dict(request='では１の検証を開始して。',
        environment='local Windows', comparisons=12, settings=METHODS, periods=PERIODS,
        new_price_downloads=0, ui_changes=0))
    print('現行4原票と保存済み株価を照合済み。流動性の候補集合を計算します。', flush=True)
    screen = load_liquidity_screen(ROOT, dates)
    masks = save_selection(output, screen, flags, dates, tickers)
    for folder in ('daily_liquidation', 'admission_checks', 'purchase_audits'):
        (output / folder).mkdir()
    write_json(output / 'selection_ready.json', dict(days=len(dates), stocks=len(tickers),
        turnover_saved='10億円以上の条件を通過した銘柄日のみ',
        input_source=getattr(screen, 'source', {}), seconds=time.perf_counter() - start))
    print('日別の候補集合を保存。4期間の課税後ポートフォリオを比較します。', flush=True)
    del screen

    summaries, accounting, regressions, benchmark, annual, monthly, drawdowns = [], [], [], [], [], [], []
    admission_cache = {}
    for period, (lo, hi) in PERIODS.items():
        days = dates[(dates >= lo) & (dates <= hi)]
        pos = dates.get_indexer(days)
        config = configuration(days)
        base = compile_context(market, flags, slice_actions(actions, dates, days), days, ANTI_310)
        fund, fund_row, fund_annual = benchmark_rows(period, days, nav, output)
        benchmark.append(fund_row)
        annual.extend(fund_annual)
        monthly.extend(monthly_rows(fund, period, 'all_country'))
        if from_mask(base, masks['off'][:, pos], tickers).candidates != base.candidates:
            raise ValueError('OFFの現行シグナルが一致しません')
        for method in METHODS:
            case_id = f'{period}--{method}'
            ctx = base if method == 'off' else from_mask(base, masks[method][:, pos], tickers)
            source = paths[period] if method == 'off' else output / 'cases' / case_id
            current = run_whole_share_backtest(ctx, config, 'B')
            if method == 'off':
                result = load_case(source)
                regressions.append(dict(period=period, tables=assert_financial_tables_equal(current, result)))
                del current
                curve = liquidation_curve(result['daily'], result['events'], result['tax_events'], result['config'])
                curve.to_csv(output / 'daily_liquidation' / f'{case_id}.csv', float_format='%.17g')
            else:
                save_case(source, current)
                del current
                result = load_case(source)
                curve, checks = audit_case(output, case_id, result, ctx, config, flags,
                                           market, actions, dates, admission_cache)
                accounting.append(dict(case_id=case_id, **checks))
                write_json(source / 'completed.json', dict(status='computed_and_reconciled',
                    hashes={p.name: digest(p) for p in source.iterdir() if p.is_file()}))
            row = summary_row(result, curve, method, period, case_id, source,
                              sum(map(len, ctx.candidates.values())), fund, days)
            row['candidate_days'] = len(ctx.candidates)
            summaries.append(row)
            annual.extend(dict(**x, period=period, setting_id=method)
                          for x in annual_rows(case_id, curve, result['daily'].nav, INITIAL))
            monthly.extend(monthly_rows(curve.nav, period, method))
            down = drawdown_periods(curve.nav)
            down.insert(0, 'case_id', case_id)
            drawdowns.append(down)
            print(f'{len(summaries)}/12 {period} {METHODS[method]} {row["liquidation_nav"]:,.0f}円', flush=True)
    results = pd.DataFrame(summaries)
    ranking = pd.concat([results, pd.DataFrame(benchmark)], ignore_index=True)
    ranking['rank'] = ranking.groupby('period')['liquidation_nav'].rank(method='min', ascending=False).astype(int)
    comparisons = []
    for period, group in results.groupby('period', sort=False):
        off = group[group.method.eq('off')].iloc[0]
        for row in group[group.method.ne('off')].itertuples():
            comparisons.append(dict(period=period, method=row.method,
                wealth_difference=row.liquidation_nav - off.liquidation_nav,
                drawdown_difference=row.liquidation_max_drawdown - off.liquidation_max_drawdown,
                candidates_ratio=row.candidates / off.candidates, purchases_difference=row.purchases - off.purchases))
    for name, frame in {
        'all_conditions': results, 'ranking_with_all_country': ranking.sort_values(['period', 'rank']),
        'paired_comparisons': pd.DataFrame(comparisons), 'annual_wealth': pd.DataFrame(annual),
        'monthly_returns': pd.DataFrame(monthly), 'drawdown_periods': pd.concat(drawdowns, ignore_index=True),
        'accounting_checks': pd.DataFrame(accounting),
    }.items():
        save_frame(output, name, frame)
    write_json(output / 'regression_checks.json', regressions)
    write_json(output / 'run.json', dict(status='computed', seconds=time.perf_counter() - start,
        comparisons=len(results), reused=len(regressions), independently_reconciled=len(accounting),
        sources={'nominal': dict(path=str(NOMINAL), sha256=read_json(NOMINAL.with_suffix('.json'))['sha256']),
                 'flags': dict(path=str(FLAGS), sha256=read_json(FLAGS.with_suffix('.json'))['sha256'])},
        settings=dict(initial_cash=INITIAL, purchase_budget=100000, liquidity_window=20,
                      minimum_turnover=1000000000, limit=100, strategy=ANTI_310, exit='B', stop=.08,
                      commission=0, slippage=.0005, allocation='code_order_max_100_shares')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == '__main__':
    main()
