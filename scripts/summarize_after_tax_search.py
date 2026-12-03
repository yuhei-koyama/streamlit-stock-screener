#!/usr/bin/env python3
"""本探索の保存原票から会計・価格欠損・日々の清算税額を再照合する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_search import read_pickle, verify_accounting, liquidation, checked_equal
from scripts.run_finite_capital_backtest import write_json
from scripts.summarize_after_tax_preparation import read_table
from stock_screener.capital_tax import CapitalTaxLedger, settlement_sessions
from stock_screener.exploratory_data import digest
from stock_screener.screening_workspace import NAMES
from stock_screener.strategy_search import SearchSetting, ENTRY_NAMES


def position_intervals(result):
    closed = result.trades[['ticker', 'trade_id', 'entry_date', 'exit_date', 'quantity', 'entry_cost']].copy()
    opened = result.positions[['ticker', 'trade_id', 'entry_date', 'quantity', 'entry_cost']].copy()
    opened['exit_date'] = result.daily.index[-1] + pd.Timedelta(days=1)
    return pd.concat([closed, opened], ignore_index=True)


def path_audit(result, execution):
    intervals = position_intervals(result)
    rows = []
    for position in intervals.itertuples():
        days = result.daily.index[(result.daily.index >= position.entry_date)
                                   & (result.daily.index < position.exit_date)]
        quotes = execution[position.ticker].reindex(days)
        missing = ~quotes[['Open', 'High', 'Low', 'Close', 'Volume']].notna().all(axis=1)
        for day in days[missing]:
            rows.append(dict(ticker=position.ticker, trade_id=position.trade_id, date=day,
                             reason='保有中のOHLCV取得欠損'))
    return pd.DataFrame(rows, columns=['ticker', 'trade_id', 'date', 'reason'])


def daily_liquidation(result):
    days = result.daily.index
    basis = pd.Series(0., index=days)
    for position in position_intervals(result).itertuples():
        active = (days >= position.entry_date) & (days < position.exit_date)
        basis.loc[active] += position.entry_cost
    ledger = CapitalTaxLedger(result.config['tax_rate'], settlement_sessions())
    settlement_years = pd.Series([ledger.settlement_date(d).year for d in days], index=days)
    ytd = pd.Series(0., index=days)
    if len(result.trades):
        trades = result.trades.copy()
        trades['year'] = [ledger.settlement_date(d).year for d in trades.exit_date]
        for year, group in trades.groupby('year'):
            cash = group.groupby('exit_date').net_pnl.sum().reindex(days, fill_value=0).cumsum()
            selected = settlement_years.eq(year)
            ytd.loc[selected] = cash.loc[selected]
    sell_cost = result.daily.market_value * result.config['slippage']
    unrealized = result.daily.market_value - basis - sell_cost
    extra_tax = ((ytd + unrealized).clip(lower=0) - ytd.clip(lower=0)) * result.config['tax_rate']
    return pd.DataFrame(dict(nav=result.daily.nav - sell_cost - extra_tax,
        sell_cost=sell_cost, hypothetical_incremental_tax=extra_tax,
        open_cost_basis=basis, settlement_year=settlement_years), index=days)


def verify_fills(result, execution):
    """原価格と数量から約定・損益・費用を再計算する。"""
    positions = pd.concat([result.trades, result.positions], ignore_index=True)
    slip = result.config['slippage']
    fee = result.config['commission']
    total_cost = 0.
    for position in positions.itertuples():
        frame = execution[position.ticker]
        row = frame.loc[position.entry_date]
        expected_entry = float(row.Open) * (1 + slip)
        checked_equal(position.entry_price, expected_entry)
        checked_equal(position.entry_cost, position.quantity * expected_entry * (1 + fee))
        total_cost += position.quantity * (expected_entry - float(row.Open) + expected_entry * fee)
        signal = pd.Timestamp(position.signal_date)
        index = result.daily.index.get_loc(signal)
        if index + 1 >= len(result.daily) or result.daily.index[index + 1] != position.entry_date:
            raise ArithmeticError('引けシグナルと翌寄付購入の日付が不一致です')
        allocation = result.config.get('allocation')
        if allocation is not None and position.entry_cost > result.daily.nav.loc[signal] * allocation + 1e-5:
            raise ArithmeticError('判定日資産額に対する購入予算を超過しています')
    for trade in result.trades.itertuples():
        row = execution[trade.ticker].loc[trade.exit_date]
        if trade.exit_reason == 'stop':
            base = trade.exit_stop
            if not row.Low <= base < row.Open:
                raise ArithmeticError('日中ストップの価格経路が不一致です')
        else:
            base = float(row.Open)
            if trade.exit_reason == 'gap_stop' and base > trade.exit_stop:
                raise ArithmeticError('寄付ストップの価格経路が不一致です')
        checked_equal(trade.exit_price, base * (1 - slip))
        checked_equal(trade.net_pnl, trade.quantity * trade.exit_price * (1 - fee) - trade.entry_cost)
        total_cost += trade.quantity * (base - trade.exit_price + trade.exit_price * fee)
    checked_equal(result.daily.costs.iloc[-1], total_cost)
    cap = result.config.get('max_positions')
    if cap is not None and result.daily.positions.gt(cap).any():
        raise ArithmeticError('保有上限を超過しています')
    return dict(next_open_entries=True, prices_and_quantities=True,
                market_stop_fills=True, fees_and_slippage=True, allocation_and_cap=True)


def label(record):
    setting = record.get('setting')
    if setting is None:
        name = record['setting_id'].removeprefix('baseline-')
        strategy, policy, stop = name.rsplit('-', 2)
        return f'{NAMES[strategy]}・{policy}・損切り{float(stop):.0%}'
    setting = SearchSetting(**setting)
    market = '市場条件あり' if setting.market_filter else '市場条件なし'
    change = dict(base='', slip10='・ずれ0.1%', slip20='・ずれ0.2%',
                  shorter='・入口短縮', longer='・入口延長')[setting.change]
    return f'{ENTRY_NAMES[setting.entry]}・{market}・{setting.slots}銘柄・ATR{setting.atr_multiple}{change}'


def summarize(output):
    state = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    if state['status'] != 'completed':
        raise ValueError('本探索の完了が必要です')
    for name, expected in state['identity']['code'].items():
        if digest(output / 'code' / name) != expected or digest(REPO / name) != expected:
            raise ValueError('実行時コードが不一致です')
    execution, _, _, calendar, nav, _ = read_pickle(output / 'prepared.pickle')
    target = output / 'analysis'
    target.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    records, checks, impacts, annual, contributions, annual_portfolio = [], [], [], [], [], []
    for number, completion in enumerate(sorted((output / 'cases').glob('*/*/completed.json')), 1):
        case = completion.parent
        saved = json.loads(completion.read_text(encoding='utf-8'))
        for name, expected in saved['hashes'].items():
            if digest(case / name) != expected:
                raise ValueError(f'保存原票が不一致です {case}/{name}')
        record = saved['record']
        result = SimpleNamespace(config=json.loads((case / 'config.json').read_text(encoding='utf-8')),
            daily=read_table(case / 'daily.csv', index=0),
            trades=read_table(case / 'trades.csv', ('entry_date', 'exit_date', 'signal_date')),
            positions=read_table(case / 'positions.csv', ('entry_date', 'mark_date', 'signal_date')),
            contributions=read_table(case / 'contributions.csv'),
            tax_events=read_table(case / 'tax_events.csv', ('trade_date', 'settlement_date')))
        tickers = set(result.trades.ticker).union(result.positions.ticker)
        selected = {t: execution[t] for t in tickers}
        verification = verify_accounting(result, selected, result.config['tax_rate'])
        verification.update(verify_fills(result, selected))
        liquidated, events = liquidation(result, selected, result.config['tax_rate'])
        checked_equal(liquidated['liquidation_nav'], record['liquidation_nav'])
        liquidated_daily = daily_liquidation(result)
        checked_equal(liquidated_daily.nav.iloc[-1], record['liquidation_nav'])
        ends = liquidated_daily.nav.resample('YE').last()
        fund_curve = nav.reindex(result.daily.index) * result.config['initial_cash'] / nav.loc[result.daily.index[0]]
        fund_ends = fund_curve.resample('YE').last()
        bases = ends.shift(1).fillna(result.config['initial_cash'])
        fund_bases = fund_ends.shift(1).fillna(result.config['initial_cash'])
        for date in ends.index:
            annual_portfolio.append(dict(setting_id=record['setting_id'], period=record['period'],
                year=date.year, liquidation_wealth=ends.loc[date],
                annual_change=ends.loc[date] - bases.loc[date],
                annual_return=ends.loc[date] / bases.loc[date] - 1,
                all_country_wealth=fund_ends.loc[date],
                all_country_annual_return=fund_ends.loc[date] / fund_bases.loc[date] - 1))
        path = path_audit(result, selected)
        record['terminal_comparable'] = record['comparable']
        record['purchase_budget_mode'] = '判定日NAV比率' if result.config.get('allocation') is not None else '固定購入枠'
        record['allocation_fraction'] = result.config.get('allocation')
        record['position_cap'] = result.config.get('max_positions')
        if result.config.get('allocation') is not None:
            record['purchase_budget'] = None
        record['trade_pnl_tax_basis'] = '譲渡益税控除前・売買費用控除後'
        record['held_missing_price_rows'] = len(path)
        record['comparable'] = bool(record['terminal_comparable'] and not len(path))
        record['label'] = label(record)
        record['liquidation_max_drawdown'] = float((liquidated_daily.nav / liquidated_daily.nav.cummax() - 1).min())
        record['liquidation_profit'] = record['liquidation_nav'] - result.config['initial_cash']
        record['comparison_status'] = '仮想条件内で確認可能' if record['comparable'] else '参考値'
        if len(path):
            path['setting_id'] = record['setting_id']
            path['period'] = record['period']
            impacts.append(path)
        checks.append(dict(setting_id=record['setting_id'], period=record['period'],
                           **verification, terminal_liquidation=True, daily_liquidation=True,
                           stored_hashes=True))
        for year, group in events.groupby('tax_year') if len(events) else []:
            annual.append(dict(setting_id=record['setting_id'], period=record['period'], tax_year=year,
                realized_pnl=group.realized_pnl.sum(), tax=max(group.realized_pnl.sum(), 0)
                * result.config['tax_rate']))
        for row in result.contributions.sort_values('total_pnl', ascending=False).head(20).to_dict('records'):
            contributions.append(dict(setting_id=record['setting_id'], period=record['period'], **row))
        daily_path = target / 'daily_liquidation' / record['period'] / (record['setting_id'] + '.csv')
        daily_path.parent.mkdir(parents=True, exist_ok=True)
        liquidated_daily.to_csv(daily_path, float_format='%.17g')
        records.append(record)
        if number % 30 == 0:
            print(f'保存原票再照合 {number}/{state["completed_cases"]}', flush=True)
    summary = pd.DataFrame(records)
    if len(summary) != state['completed_cases']:
        raise ArithmeticError('完了件数と原票件数が不一致です')
    summary.to_csv(target / 'all_conditions.csv', index=False, float_format='%.17g')
    pd.DataFrame(checks).to_csv(target / 'accounting_checks.csv', index=False)
    pd.DataFrame(annual).to_csv(target / 'annual_realized_tax.csv', index=False, float_format='%.17g')
    pd.DataFrame(annual_portfolio).to_csv(target / 'annual_portfolio_wealth.csv', index=False, float_format='%.17g')
    pd.DataFrame(contributions).to_csv(target / 'top_contributions.csv', index=False, float_format='%.17g')
    if impacts:
        pd.concat(impacts, ignore_index=True).to_csv(target / 'held_price_gaps.csv', index=False)
    base = summary[summary.baseline | summary.setting_id.str.endswith('-base')].copy()
    overview, rank_rows, all_rank_rows = [], [], []
    for period, group in base.groupby('period'):
        available = group[group.comparable]
        current = group.iloc[0]
        start, end = [state['identity']['periods'][period][i] for i in (1, 2)]
        span = calendar[(calendar >= start) & (calendar <= end)]
        fund = nav.reindex(span)
        fund = fund * 1e7 / fund.iloc[0]
        fund_row = dict(setting_id='all_country', label='オルカン非課税相当', period=period,
            baseline=False, comparable=True, comparison_status='同額非課税相当の仮定',
            liquidation_nav=float(fund.iloc[-1]), liquidation_profit=float(fund.iloc[-1] - 1e7),
            liquidation_cagr=current.benchmark_cagr, liquidation_return=float(fund.iloc[-1] / 1e7 - 1),
            liquidation_max_drawdown=float((fund / fund.cummax() - 1).min()), after_tax_excess=0.)
        ranking = pd.concat([group, pd.DataFrame([fund_row])], ignore_index=True).sort_values('liquidation_nav', ascending=False)
        ranking['rank'] = np.arange(1, len(ranking) + 1)
        rank_rows.append(ranking)
        all_ranking = pd.concat([summary[summary.period.eq(period)], pd.DataFrame([fund_row])],
                                ignore_index=True).sort_values('liquidation_nav', ascending=False)
        all_ranking['rank'] = np.arange(1, len(all_ranking) + 1)
        all_rank_rows.append(all_ranking)
        overview.append(dict(period=period, cases=len(group), comparable=len(available),
            outperformers=int(available.after_tax_excess.gt(0).sum()),
            new_outperformers=int((available.after_tax_excess.gt(0) & ~available.baseline).sum()),
            reference_cases=len(group) - len(available), benchmark_nav=float(fund.iloc[-1])))
    rankings = pd.concat(rank_rows, ignore_index=True)
    rankings.to_csv(target / 'primary_rankings_with_all_country.csv', index=False, float_format='%.17g')
    pd.concat(all_rank_rows, ignore_index=True).to_csv(target / 'all_rankings_with_all_country.csv',
                                                       index=False, float_format='%.17g')
    pd.DataFrame(overview).to_csv(target / 'period_overview.csv', index=False)
    summary[~(summary.baseline | summary.setting_id.str.endswith('-base'))].to_csv(
        target / 'sensitivity.csv', index=False, float_format='%.17g')
    robust = []
    for name, group in summary[~summary.baseline].groupby('setting_id'):
        split = group[group.period.ne('2019_2025')]
        full = group[group.period.eq('2019_2025')].iloc[0]
        robust.append(dict(setting_id=name, label=full.label, primary=name.endswith('-base'),
            comparable_all=bool(group.comparable.all()),
            excess_periods=int(split.after_tax_excess.gt(0).sum()),
            all_split_periods_outperform=bool(split.after_tax_excess.gt(0).all()),
            worst_excess_cagr=float(split.liquidation_excess_cagr.min()),
            full_liquidation_nav=full.liquidation_nav, full_excess=full.after_tax_excess))
    robust = pd.DataFrame(robust).sort_values(['excess_periods', 'worst_excess_cagr', 'full_liquidation_nav'],
                                             ascending=False)
    robust.to_csv(target / 'robustness.csv', index=False, float_format='%.17g')
    full = summary[summary.period.eq('2019_2025')]
    confirmed = full[full.comparable].sort_values('liquidation_nav', ascending=False)
    winner = confirmed.iloc[0] if len(confirmed) else None
    observed_tests = (output / 'software-tests.log').read_text(encoding='utf-8', errors='replace')
    if 'Ran 270 tests' not in observed_tests or not observed_tests.rstrip().endswith('OK'):
        raise ValueError('自動テストの完了記録がありません')
    elapsed = (pd.Timestamp(state['finished_at']) - pd.Timestamp(state['started_at'])).total_seconds()
    lines = ['# 課税後オルカン超過を目的とする戦略探索', '',
        '2026年11月15日。入口6方式、市場条件2方式、保有枠10/20、ATR出口2/3倍を比較した。', '',
        f'基本192ケースと既存40ケース、感応度{len(summary) - 232}ケース、合計{len(summary)}ケースを保存し、保存原票から全件の資金会計・税額・日次清算評価を再照合した。全270自動テスト成功。', '',
        '## 期間別の比較', '',
        '|期間|基本・既存設定|確認可能|オルカン超過|うち新設定|参考値|オルカン期末相当額|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in overview:
        lines.append(f'|{row["period"].replace("_", "〜")}|{row["cases"]}|{row["comparable"]}|'
            f'{row["outperformers"]}|{row["new_outperformers"]}|{row["reference_cases"]}|{row["benchmark_nav"]:,.0f}円|')
    lines += ['', '## 2019〜2025年の課税後期末資産順', '',
        '基本48設定・既存10設定とオルカンを同額初期資金で並べた。参考値の理由は条件一覧へ保存した。', '',
        '|順位|設定|期末資産|年率|清算評価最大下落率|オルカンとの差|確認状況|',
        '|---:|---|---:|---:|---:|---:|---|']
    full_rank = rankings[rankings.period.eq('2019_2025')]
    display = pd.concat([full_rank.head(10), full_rank[full_rank.setting_id.eq('all_country')]]).drop_duplicates('setting_id')
    for row in display.itertuples():
        lines.append(f'|{row.rank}|{row.label}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|'
            f'{row.liquidation_max_drawdown:.2%}|{row.after_tax_excess:+,.0f}円|{row.comparison_status}|')
    if winner is not None:
        lines += ['', f'感応度を含む全条件で、価格経路と期末売却の確認を通った仮想設定の最高は{winner.label}。課税後清算額{winner.liquidation_nav:,.0f}円、'
                  f'オルカンとの差{winner.after_tax_excess:+,.0f}円。']
    all_win = robust[robust.comparable_all & robust.all_split_periods_outperform & robust.full_excess.gt(0)]
    lines += ['', f'3分割すべてと連続運用でオルカンを上回った確認可能な新設定は{len(all_win)}設定。', '',
        '## 費用と近傍設定', '',
        '初期の期間別評価から最大8設定を固定し、スリッページ0.1/0.2%と入口期間・閾値の近傍を比較した。感応度128ケースを上限とし、個別の比較はsensitivity.csvとrobustness.csvへ保存した。', '',
        '## 条件と確認範囲', '',
        '普通株3,641銘柄の保存済み対象、初期1,000万円、手数料0%、基本スリッページ0.05%、仮想端数株。新設定は20日平均売買代金10億円以上、株価>SMA200、判定日引けの資産額の10%または5%を購入予算とする。', '',
        '購入予算は期中の課税拘束・還付を反映した未清算NAVから算出する。期末資産の主比較は清算時の税額も反映した額とする。取引単位の平均損益などは譲渡益税控除前・売買費用控除後で保存している。', '',
        '年内実現損益を受渡年で通算して20.315%を課税。増税分は約定時拘束、還付は受渡日朝から利用可能。期末保有も清算した税額で比較した。損失繰越・他口座取引・円未満丸めは省略。配当内包価格による課税区分の近似が残る。', '',
        '日次の未清算NAVによる最大下落率に加え、各日に全保有を売却した場合の費用・増減税を計算した清算評価最大下落率を併記した。最終日の清算評価は独立計算と一致した。', '',
        '期末に売却を確認できない保有、または保有中のOHLCV取得欠損を含む成績は参考値へ区分した。既存・感応度を含む全条件を保存している。途中の価格欠損による追加区分はheld_price_gaps.csvで追跡できる。', '',
        '固定対象一覧の生存者バイアスと、既に参照した過去期間・多数設定からの選択を含む探索結果。実売買単位・配当課税・未使用データでの確認が採用判断に必要となる。同額オルカン非課税相当はNISA年間投資枠や投入経路を再現していない。', '',
        '## 保存と実測', '',
        f'計算・ケースごとの照合・保存の実行時間は{elapsed / 60:.1f}分。最終集計の再照合時間は別途。', '',
        '- analysis/all_conditions.csvに全条件、primary_rankings_with_all_country.csvに主順位とオルカン。',
        '- analysis/accounting_checks.csvに保存原票の再照合、annual_realized_tax.csvに受渡年別税額。',
        '- analysis/annual_portfolio_wealth.csvに各年末の清算評価額・年間増減・オルカン比較。',
        '- analysis/top_contributions.csvに各ケース上位20銘柄の税引前寄与。',
        '- cases/に取引・日次会計・注文更新・保有・除外影響・税明細とハッシュ、code/に固定コード。',
        '- analysis/daily_liquidation/に日々の清算評価と税額。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(output / 'completion.json', dict(status='completed', cases=len(summary),
        baseline_parity=int(summary.get('baseline_parity', pd.Series(dtype=bool)).eq(True).sum()),
        accounting_checks=len(checks), comparable_full_period_outperformers=int(
            (confirmed.after_tax_excess.gt(0)).sum()),
        full_period_settings=len(full), comparable_full_period_settings=len(confirmed),
        reference_full_period_settings=len(full) - len(confirmed),
        full_period_positive_excess_including_reference=int(full.after_tax_excess.gt(0).sum()),
        primary_full_period_outperformers=int((confirmed.after_tax_excess.gt(0)
            & (confirmed.baseline | confirmed.setting_id.str.endswith('-base'))).sum()),
        sensitivity_full_period_outperformers=int((confirmed.after_tax_excess.gt(0)
            & ~confirmed.baseline & ~confirmed.setting_id.str.endswith('-base')).sum()),
        new_all_period_outperformers=len(all_win), elapsed_seconds=elapsed,
        report_sha256=digest(output / 'REPORT.md'),
        output_hashes={p.relative_to(output).as_posix(): digest(p) for p in target.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    summarize(parser.parse_args().output)
