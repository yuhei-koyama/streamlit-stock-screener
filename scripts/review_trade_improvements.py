#!/usr/bin/env python3
"""全購入の会計・候補評価範囲・価格経路標本・注文切上げ・対応比較を確認する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.review_whole_share_comparison import read_table
from scripts.run_after_tax_search import read_pickle
from scripts.run_finite_capital_backtest import write_json
from stock_screener.exploratory_data import digest
from stock_screener.trade_diagnostics import checked

ACTUAL = REPO / 'artifacts/whole-share-million-20261117-03'


def review(output):
    complete = json.loads((output / 'completion.json').read_text(encoding='utf-8'))
    for name, expected in complete['hashes'].items():
        if digest(output / name) != expected:
            raise ValueError(f'診断出力の同一性不一致 {name}')
    state = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    for section in ('sources', 'code'):
        for name, expected in state['identity'][section].items():
            if digest(REPO / name) != expected:
                raise ValueError(f'診断の参照元が変化しています {name}')
    nominal, actions, days, fund = read_pickle(ACTUAL / 'nominal.pickle')
    reference_file = REPO / 'artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01/signals_1306.T.csv'
    source_hashes = json.loads((ACTUAL / 'input-verification.json').read_text(encoding='utf-8'))['source_hashes']
    if digest(reference_file) != source_hashes[str(reference_file.relative_to(REPO))]:
        raise ValueError('追加比較の1306参照原本が不一致です')
    reference = pd.read_csv(reference_file, index_col=0, parse_dates=True, float_precision='round_trip').Close.reindex(days)
    tickers = tuple(sorted(nominal))
    lookup = {ticker: i for i, ticker in enumerate(tickers)}
    valid = np.zeros((len(tickers), len(days)), bool)
    scale = np.ones(valid.shape)
    for i, ticker in enumerate(tickers):
        quotes = nominal[ticker].reindex(days)
        values = quotes[['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(float)
        valid[i] = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1) & quotes.CanSell.eq(True).to_numpy()
        steps = np.ones(len(days))
        for session, (ratio, _) in actions[ticker].items():
            steps[session] = ratio
        scale[i] = np.cumprod(steps)
    invalid = np.cumsum(~valid, axis=1)
    summary = pd.read_csv(output / 'case_summary.csv', float_precision='round_trip')
    coverage = []
    orders_rows = []
    checks = []
    samples = []
    feature_rows = []
    post_rows = []
    post_summary = []
    exit_summary = []
    threshold_rows = []
    execution_rows = []
    details_by_case = {}
    for number, case in enumerate(summary.itertuples(), 1):
        target = output / 'cases' / case.case_id
        source = ACTUAL / 'cases' / case.strategy / f'{case.exit_policy}_stop_{case.stop_percent / 100:.2f}'
        events = read_table(source / 'events.csv')
        terminal = read_table(source / 'terminal_sales.csv')
        details = pd.read_csv(target / 'trade_details.csv.gz', float_precision='round_trip',
                              parse_dates=['signal_date', 'entry_date', 'end_date', 'trigger_date'])
        details['entry_price_band'] = pd.cut(details.entry_cost / details.entry_quantity,
            [-np.inf, 1000, 3000, np.inf], labels=['取得単価1000円未満', '1000〜3000円', '3000円以上'], right=False)
        details['purchase_amount_band'] = pd.cut(details.entry_cost, [-np.inf, 50_000, 90_000, np.inf],
            labels=['5万円未満', '5〜9万円', '9万円以上'], right=False)
        details_by_case[case.case_id] = details[['trade_id', 'pnl', 'net_return', 'complete_path']].set_index('trade_id')
        expected_pnl = events.loc[events.kind.isin(['buy', 'sell', 'dividend', 'fraction_cash']), 'amount'].sum()
        expected_pnl += terminal.proceeds.sum() if len(terminal) else 0.
        checked(details.pnl.sum(), expected_pnl)
        checked(expected_pnl - case.capital_tax, case.liquidation_nav - 1_000_000)
        checked(details.positive_profit_given_back, (details.peak_close_pnl - details.pnl.clip(lower=0)).clip(lower=0))
        if len(details) != int(events.kind.eq('buy').sum()):
            raise ArithmeticError('全購入数が一致しません')
        filters = pd.read_csv(target / 'filters.csv', float_precision='round_trip')
        checked(filters.standalone_reference_effect, filters.removed_losers_loss - filters.removed_winners_profit)
        checked(filters.passed_count + filters.removed_count + filters.unknown_count, filters.total_count)
        for quality in ('all_reference', 'complete_path_only'):
            current = details if quality == 'all_reference' else details[details.complete_path]
            for threshold in (.02, .04, .08, .12):
                reached = current[current.max_close_return.ge(threshold)]
                losers = reached[reached.pnl.lt(0)]
                winners = reached[reached.pnl.gt(0)]
                threshold_rows.append(dict(case_id=case.case_id, quality=quality,
                    threshold=threshold, reached_count=len(reached), later_losses=len(losers),
                    later_loss_amount=float(-losers.pnl.sum()), later_winners=len(winners),
                    later_winner_profit=float(winners.pnl.sum()),
                    threshold_basis='売買費用・配当源泉税後、譲渡税配賦前の保有評価損益率'))
        for field in ('liquidity_band', 'stock_trend', 'market_trend', 'gap_band', 'atr_band',
                      'rsi_band', 'relative_band', 'order_type', 'holding_band', 'complete_path',
                      'entry_price_band', 'purchase_amount_band'):
            timing = ('約定時判明' if field in ('gap_band', 'entry_price_band', 'purchase_amount_band') else '取引後に確定' if field in
                      ('holding_band', 'complete_path') else 'シグナル日時点で判定可能')
            for value, group in details.groupby(field, dropna=False, observed=True):
                feature_rows.append(dict(case_id=case.case_id, feature=field, value=str(value),
                    known_timing=timing, entries=len(group), closed=int(group.closed.sum()),
                    profit=float(group.loc[group.pnl > 0, 'pnl'].sum()),
                    loss=float(-group.loc[group.pnl < 0, 'pnl'].sum()), pnl=float(group.pnl.sum()),
                    mean_return=float(group.net_return.mean()), complete_paths=int(group.complete_path.sum())))
        sold = events[events.kind.eq('sell')].set_index('trade_id')
        components = [('S株ストップ水準との差', details.s_price_exit & details.exit_reason.str.contains('stop'),
                       details.stop_fill_reference_delta),
                      ('通常株のギャップストップ水準との差', ~details.s_price_exit & details.exit_reason.eq('gap_stop'),
                       details.stop_fill_reference_delta),
                      ('通常株の日中ストップ水準との差', ~details.s_price_exit & details.exit_reason.eq('stop'),
                       details.stop_fill_reference_delta),
                      ('S株のトリガー終値から売却までの差', details.s_price_exit, details.delay_close_reference_delta)]
        take_profit = details.s_price_exit & details.exit_reason.str.contains('take_profit')
        fill_price = details.trade_id.map(sold.price)
        fill_quantity = details.trade_id.map(sold.quantity)
        tp_difference = (fill_price - details.target_at_reference) * fill_quantity
        components.append(('S株利確水準との差', take_profit, tp_difference))
        for name, selected, values in components:
            current = values[selected].dropna()
            execution_rows.append(dict(case_id=case.case_id, component=name, count=len(current),
                favorable=float(current.clip(lower=0).sum()), adverse=float(-current.clip(upper=0).sum()),
                net_difference=float(current.sum())))
        after = details[details.closed].copy()
        start_index = days.get_indexer(after.end_date)
        post = after[['trade_id', 'ticker', 'end_date', 'post_exit_1', 'post_exit_5', 'post_exit_20']].copy()
        post.insert(0, 'case_id', case.case_id)
        post['exit_reason'] = after.exit_reason
        post['original_pnl'] = after.pnl
        weights = after.trade_id.map(sold.amount).fillna(0.).to_numpy()
        for horizon in (1, 5, 20):
            endpoint = start_index + horizon
            safe = np.minimum(endpoint, len(days) - 1)
            observable = (endpoint < len(days)) & after[f'post_exit_{horizon}'].notna().to_numpy()
            fund_return = fund.iloc[safe].to_numpy() / fund.iloc[start_index].to_numpy() - 1
            topix_return = reference.iloc[safe].to_numpy() / reference.iloc[start_index].to_numpy() - 1
            post[f'fund_{horizon}'] = np.where(observable, fund_return, np.nan)
            post[f'topix_{horizon}'] = np.where(observable, topix_return, np.nan)
            post[f'excess_fund_{horizon}'] = post[f'post_exit_{horizon}'] - post[f'fund_{horizon}']
            post[f'excess_topix_{horizon}'] = post[f'post_exit_{horizon}'] - post[f'topix_{horizon}']
            post[f'extended_pnl_reference_{horizon}'] = after.pnl.to_numpy() + weights * after[f'post_exit_{horizon}'].to_numpy()
            stock_values = after[f'post_exit_{horizon}'].to_numpy()
            usable_weight = weights[observable]
            post_summary.append(dict(case_id=case.case_id, horizon=horizon, closed_count=len(after),
                comparable_count=int(observable.sum()), mean_stock=float(np.nanmean(stock_values)) if observable.any() else np.nan,
                mean_fund=float(np.mean(fund_return[observable])) if observable.any() else np.nan,
                mean_topix=float(np.mean(topix_return[observable])) if observable.any() else np.nan,
                mean_excess_fund=float(np.mean(stock_values[observable] - fund_return[observable])) if observable.any() else np.nan,
                proceeds_weighted_excess_fund=float(np.average(stock_values[observable] - fund_return[observable],
                    weights=usable_weight)) if usable_weight.sum() > 0 else np.nan))
        for reason, group in post.groupby('exit_reason'):
            observed = group.post_exit_20.notna()
            exit_summary.append(dict(case_id=case.case_id, exit_reason=reason, closed=len(group),
                comparable20=int(observed.sum()), original_losses=int((observed & group.original_pnl.lt(0)).sum()),
                recovered_loss20=int((observed & group.original_pnl.lt(0) & group.extended_pnl_reference_20.ge(0)).sum()),
                worsened20=int((observed & group.post_exit_20.lt(0)).sum()),
                mean_post_exit20=float(group.post_exit_20.mean()),
                mean_excess_fund20=float(group.excess_fund_20.mean()),
                extended_pnl_difference_reference=float((group.extended_pnl_reference_20 - group.original_pnl).sum())))
        post_rows.append(post)
        c = pd.read_csv(target / 'candidate_details.csv.gz', usecols=['date', 'ticker', 'executed',
            'valid_1', 'valid_5', 'valid_20', 'valid_60'], parse_dates=['date'])
        ti = np.array([lookup[ticker] for ticker in c.ticker])
        start = days.get_indexer(c.date)
        for horizon in (1, 5, 20, 60):
            end = start + horizon
            outside = end >= len(days)
            safe = np.minimum(end, len(days) - 1)
            entry_bad = ~valid[ti, start]
            endpoint_bad = ~valid[ti, safe]
            middle_bad = invalid[ti, safe] - invalid[ti, start] > 0
            status = np.select([outside, entry_bad, endpoint_bad, middle_bad],
                ['期間末不足', '購入日取引不可', '期限日取引不可', '期間中取引不可・欠損'], default='診断可能')
            if not np.array_equal(c[f'valid_{horizon}'], status == '診断可能'):
                raise ArithmeticError('先行診断の評価可否が元価格と一致しません')
            grouped = pd.DataFrame(dict(status=status, executed=c.executed)).groupby(['status', 'executed']).size()
            for (name, executed), count in grouped.items():
                coverage.append(dict(case_id=case.case_id, horizon=horizon, executed=executed,
                                     reason=name, count=int(count)))
        source_orders = read_table(source / 'order_updates.csv')
        meta = details.set_index('trade_id')
        for trade_id, group in source_orders.groupby('trade_id', sort=False):
            row = meta.loc[trade_id]
            tii = lookup[row.ticker]
            entry_session = days.get_loc(row.entry_date)
            order_sessions = days.get_indexer(group.date)
            entry_price = row.entry_cost / row.entry_quantity
            normalized = group.stop.to_numpy() * scale[tii, order_sessions] / scale[tii, entry_session]
            planned_floor = normalized * .9995 / entry_price - 1
            orders_rows.append(dict(case_id=case.case_id, trade_id=trade_id, closed=row.closed,
                pnl=row.pnl, complete_path=row.complete_path, profitable_then_loss=row.profitable_then_loss,
                max_close_return=row.max_close_return, max_planned_stop_return=float(np.max(planned_floor)),
                planned_breakeven=bool((planned_floor >= 0).any()),
                max_ratchet_step=float(group.ratchet_step.max()) if group.ratchet_step.notna().any() else np.nan,
                update_count=int(group.event.eq('update').sum()),
                s_price_exit=row.s_price_exit, fraction=row.fractional_action))
        # 固定間隔の最大10購入を元の名目価格へ直接戻して確認。
        sample_indices = np.unique(np.linspace(0, len(details) - 1, min(10, len(details))).astype(int))
        for j in sample_indices:
            row = details.iloc[j]
            flows = events[events.trade_id.eq(row.trade_id)]
            start_session = days.get_loc(row.entry_date)
            end_session = days.get_loc(row.end_date)
            held = days[start_session:end_session + (0 if row.closed else 1)]
            q = np.full(len(held), row.entry_quantity)
            income = np.zeros(len(held))
            for split in flows[flows.kind.eq('split')].itertuples():
                q[held >= split.date] = split.quantity_after
            for flow in flows[flows.kind.isin(['dividend', 'fraction_cash'])].itertuples():
                income[held >= flow.date] += flow.amount
            prices = nominal[row.ticker].reindex(held)
            is_valid = (prices[['Open', 'High', 'Low', 'Close', 'Volume']].notna().all(axis=1)
                        & prices.Volume.gt(0) & prices.CanSell.eq(True)).to_numpy()
            sample_values = q * prices.Close.to_numpy() * .9995 + income - row.entry_cost
            peak = max(float(sample_values[is_valid].max()), row.pnl) if is_valid.any() else row.pnl
            checked(row.peak_close_pnl, peak)
            samples.append(dict(case_id=case.case_id, trade_id=row.trade_id, peak_close_verified=True))
        checks.append(dict(case_id=case.case_id, purchase_pnl_verified=True, after_tax_wealth_verified=True,
            candidate_coverage_verified=True, lost_profit_and_avoided_loss_verified=True,
            all_entries=len(details), price_path_samples=len(sample_indices)))
        if number % 35 == 0:
            print(f'全明細・先行価格可否・注文更新の再照合 {number}/140', flush=True)
    pairs = pd.read_csv(output / 'matched_case_comparisons.csv', float_precision='round_trip')
    nav = summary.set_index('case_id').liquidation_nav
    for row in pairs.itertuples():
        a, b = details_by_case[row.left_case_id], details_by_case[row.right_case_id]
        keys = a.index.intersection(b.index)
        checked(row.common_entries, len(keys))
        checked(row.left_only, len(a) - len(keys))
        checked(row.right_only, len(b) - len(keys))
        checked(row.matched_pnl_difference, (b.loc[keys, 'pnl'] - a.loc[keys, 'pnl']).sum())
        checked(row.actual_wealth_difference_right_minus_left, nav[row.right_case_id] - nav[row.left_case_id])
    target = output / 'review'
    target.mkdir(exist_ok=True)
    pd.DataFrame(checks).to_csv(target / 'all_case_checks.csv', index=False)
    pd.DataFrame(samples).to_csv(target / 'price_path_samples.csv', index=False)
    pd.DataFrame(coverage).to_csv(target / 'forward_coverage.csv', index=False)
    pd.DataFrame(feature_rows).to_csv(target / 'feature_profit_loss.csv', index=False, float_format='%.17g')
    pd.DataFrame(threshold_rows).to_csv(target / 'profit_thresholds.csv', index=False, float_format='%.17g')
    pd.DataFrame(execution_rows).to_csv(target / 'execution_decomposition.csv', index=False, float_format='%.17g')
    pd.DataFrame(post_summary).to_csv(target / 'post_exit_benchmark_summary.csv', index=False, float_format='%.17g')
    pd.DataFrame(exit_summary).to_csv(target / 'exit_followup_by_reason.csv', index=False, float_format='%.17g')
    pd.concat(post_rows, ignore_index=True).to_csv(target / 'post_exit_benchmark_details.csv.gz',
        index=False, float_format='%.17g', compression='gzip')
    write_json(target / 'additional_sources.json', dict(reference_1306=str(reference_file.relative_to(REPO)),
        reference_sha256=digest(reference_file), reference_basis='承認済み配当込み調整終値',
        fund_source='採用済みnominal.pickle内のオルカン基準価額',
        timing='株式実約定から将来終値、比較指数は同日の終値・基準価額'))
    order_details = pd.DataFrame(orders_rows)
    order_details.to_csv(target / 'order_response.csv.gz', index=False, float_format='%.17g', compression='gzip')
    responses = order_details.groupby('case_id').agg(
        entries=('trade_id', 'size'), profitable_then_loss=('profitable_then_loss', 'sum'),
        planned_breakeven=('planned_breakeven', 'sum'),
        losers_with_breakeven=('pnl', lambda values: int(((values < 0)
            & order_details.loc[values.index, 'planned_breakeven']).sum())),
        mean_max_stop_return=('max_planned_stop_return', 'mean')).reset_index()
    responses.to_csv(target / 'order_response_summary.csv', index=False, float_format='%.17g')
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    software = json.loads((output / 'software-verification.json').read_text(encoding='utf-8'))
    if not software['passed']:
        raise ArithmeticError('関連ソフトウェアテストが成功していません')
    result = dict(cases=len(checks), entries=sum(c['all_entries'] for c in checks),
        candidates=complete['candidates'], matched_pairs=len(pairs), price_path_samples=len(samples),
        all_purchase_pnl_verified=True, all_forward_coverage_verified=True,
        all_matched_comparisons_verified=True, software_tests=software['tests'])
    write_json(output / 'final-review.json', result)
    complete['final_review_completed'] = True
    complete['hashes'] = {str(p.relative_to(output)): digest(p) for p in output.rglob('*')
                         if p.is_file() and p.name not in ('completion.json', 'run.log', 'review.log')}
    write_json(output / 'completion.json', complete)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.output.resolve())
