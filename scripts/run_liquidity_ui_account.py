"""欠損・出来高の扱いを検索画面に揃えた流動性3条件の追加会計照合。"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_liquidity_screen_validation import (
    ANTI_310, FLAGS, INITIAL, METHODS, NOMINAL, PERIODS, annual_rows, audit_case, benchmark_rows,
    compile_context, configuration, digest, drawdown_periods, from_mask, liquidation_curve, load_case,
    monthly_rows, read_json, read_pickle, run_whole_share_backtest, save_case, save_frame, slice_actions,
    summary_row, verify_files, write_json,
)


def run(original):
    started = time.perf_counter()
    output = original / 'screen_equivalent'
    data = read_json(original / 'run.json')
    if data['status'] != 'computed':
        raise ValueError('保存済みシグナルによる比較が未完了です')
    proof = read_json(original / 'ui_signal_audit.json')
    verify_files(original, {'ui_buy_mask.npz': proof['mask_sha256']})
    with np.load(original / 'selection.npz', allow_pickle=False) as saved, np.load(
        original / 'ui_buy_mask.npz', allow_pickle=False
    ) as exact:
        buy = exact['buy']
        off = saved['buy']
        if buy.shape != off.shape or (buy & ~off).any() or np.any((buy ^ off) & saved['top100']):
            raise ValueError('検索画面の候補差と上位100の再利用条件を照合できません')
        masks = dict(off=buy, threshold=buy & saved['threshold'], top100=buy & saved['top100'])
    original_results = pd.read_csv(original / 'all_conditions.csv')
    market, actions, dates, nav = read_pickle(NOMINAL)
    flags = read_pickle(FLAGS)
    if not pd.DatetimeIndex(pd.read_csv(original / 'days.csv')['date']).equals(dates):
        raise ValueError('候補の営業日が異なります')
    tickers = sorted(market)
    if tickers != pd.read_csv(original / 'tickers.csv')['ticker'].tolist():
        raise ValueError('候補の銘柄順が異なります')
    output.mkdir(exist_ok=False)
    for folder in ('daily_liquidation', 'admission_checks', 'purchase_audits'):
        (output / folder).mkdir()

    summaries, accounting, benchmark, annual, monthly, drawdowns = [], [], [], [], [], []
    admission_cache = {}
    for period, (lo, hi) in PERIODS.items():
        days = dates[(dates >= lo) & (dates <= hi)]
        days_at = dates.get_indexer(days)
        cfg = configuration(days)
        base = compile_context(market, flags, slice_actions(actions, dates, days), days, ANTI_310)
        fund, benchmark_row, fund_annual = benchmark_rows(period, days, nav, output)
        benchmark.append(benchmark_row)
        annual.extend(fund_annual)
        monthly.extend(monthly_rows(fund, period, 'all_country'))
        for method in METHODS:
            ctx = from_mask(base, masks[method][:, days_at], tickers)
            case_id = f'{period}--{method}'
            archived = original_results.loc[original_results['case_id'].eq(case_id)].iloc[0]
            reused = method == 'top100'
            source = ROOT / archived.source if reused else output / 'cases' / case_id
            if reused:
                verify_files(source, read_json(source / 'completed.json')['hashes'])
                result = load_case(source)
                curve = liquidation_curve(result['daily'], result['events'], result['tax_events'], result['config'])
                if sum(map(len, ctx.candidates.values())) != archived.candidates:
                    raise ValueError('再利用した上位100の候補数が合いません')
                curve.to_csv(output / 'daily_liquidation' / f'{case_id}.csv', float_format='%.17g')
            else:
                save_case(source, run_whole_share_backtest(ctx, cfg, 'B'))
                result = load_case(source)
                curve, checks = audit_case(output, case_id, result, ctx, cfg, flags, market,
                                           actions, dates, admission_cache)
                accounting.append(dict(case_id=case_id, **checks))
                write_json(source / 'completed.json', dict(status='computed_and_reconciled',
                    hashes={p.name: digest(p) for p in source.iterdir() if p.is_file()}))
            row = summary_row(result, curve, method, period, case_id, source,
                              sum(map(len, ctx.candidates.values())), fund, days)
            row['candidate_days'] = len(ctx.candidates)
            row['reused'] = reused
            row['archived_difference_yen'] = row['liquidation_nav'] - archived.liquidation_nav
            summaries.append(row)
            annual.extend(dict(**x, period=period, setting_id=method)
                          for x in annual_rows(case_id, curve, result['daily'].nav, INITIAL))
            monthly.extend(monthly_rows(curve.nav, period, method))
            down = drawdown_periods(curve.nav)
            down.insert(0, 'case_id', case_id)
            drawdowns.append(down)
            print(f'画面準拠 {len(summaries)}/12 {period} {METHODS[method]} {row["liquidation_nav"]:,.0f}円', flush=True)
    results = pd.DataFrame(summaries)
    ranking = pd.concat([results, pd.DataFrame(benchmark)], ignore_index=True)
    ranking['rank'] = ranking.groupby('period')['liquidation_nav'].rank(method='min', ascending=False).astype(int)
    for name, frame in {
        'all_conditions': results, 'ranking_with_all_country': ranking.sort_values(['period', 'rank']),
        'annual_wealth': pd.DataFrame(annual), 'monthly_returns': pd.DataFrame(monthly),
        'drawdown_periods': pd.concat(drawdowns, ignore_index=True), 'accounting_checks': pd.DataFrame(accounting),
    }.items():
        save_frame(output, name, frame)
    write_json(output / 'run.json', dict(status='computed_and_reconciled', seconds=time.perf_counter() - started,
        settings=data['settings'], buy_mask_sha256=proof['mask_sha256'], comparisons=len(results),
        accounts_reconciled=len(accounting), top100_reused=int(results['reused'].sum())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    run(parser.parse_args().original.resolve())
