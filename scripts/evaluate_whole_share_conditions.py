#!/usr/bin/env python3
"""保存済み整数株140条件のリスクと、過去2期間を含む総合順位を評価する。"""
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
from scripts.run_finite_capital_backtest import write_json
from scripts.review_whole_share_comparison import read_table
from stock_screener.capital_tax import CapitalTaxLedger, settlement_sessions
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import drawdown_periods
from stock_screener.screening_workspace import NAMES

ACTUAL = REPO / 'artifacts/whole-share-million-20261117-03'
VIRTUAL = REPO / 'artifacts/finite-capital-zero-fee-20261112-01'
SEARCH = REPO / 'artifacts/after-tax-strategy-search-20261115-01'
MATCHED = REPO / 'artifacts/swing-matched-20261115-02'
INDEPENDENT = REPO / 'artifacts/backtest/ratchet-exits-20261105-01'
SOURCES = [ACTUAL / 'completion.json', ACTUAL / 'all_conditions.csv', ACTUAL / 'all_country_daily.csv',
    ACTUAL / 'review/held_gap_breakdown.csv', VIRTUAL / 'primary-analysis-01/summary.csv',
    VIRTUAL / 'primary-analysis-01/verification.json', VIRTUAL / 'primary-run-01/run.json',
    SEARCH / 'analysis/all_conditions.csv', SEARCH / 'completion.json', MATCHED / 'summary.csv',
    INDEPENDENT / 'all_exits_summary.csv']


def checked(actual, expected):
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-5, equal_nan=True):
        raise ArithmeticError('保存値と追加集計の独立照合が一致しません')


def keyed(frame):
    frame = frame.rename(columns={'strategy_id': 'strategy'}).copy()
    frame['stop_percent'] = (frame.initial_stop * 100).round().astype(int)
    frame['case_id'] = frame.strategy + '-' + frame.exit_policy + '-' + frame.stop_percent.astype(str)
    return frame


def risk_score(cagr, drawdown):
    cagr, drawdown = np.asarray(cagr, dtype=float), np.abs(np.asarray(drawdown, dtype=float))
    result = np.divide(cagr, drawdown, out=np.zeros_like(cagr), where=drawdown > 0)
    result = np.where((drawdown == 0) & (cagr > 0), np.inf, result)
    return np.where((drawdown == 0) & (cagr < 0), -np.inf, result)


def liquidation_curve(daily, events, tax_events, config):
    """購入・決済・分割端数の原価フローと受渡年別損益から日次清算額を作る。"""
    if config['commission'] != 0:
        raise ValueError('承認済みの手数料0%だけを集計します')
    days = daily.index
    change = np.where(events.kind.eq('buy'), events.basis,
             np.where(events.kind.isin(['sell', 'fraction_cash']), -events.basis, 0.))
    basis = pd.Series(change, index=events.date).groupby(level=0).sum().reindex(days, fill_value=0.).cumsum()
    if basis.min() < -1e-5:
        raise ArithmeticError('保有取得原価が負です')
    ledger = CapitalTaxLedger(config['tax_rate'], settlement_sessions())
    years = pd.Series([ledger.settlement_date(day).year for day in days], index=days)
    ytd = pd.Series(0., index=days)
    if len(tax_events):
        for year, group in tax_events.groupby('tax_year'):
            cumulative = group.groupby('trade_date').realized_pnl.sum().reindex(days, fill_value=0.).cumsum()
            ytd.loc[years.eq(year)] = cumulative.loc[years.eq(year)]
    sell_cost = daily.market_value * config['slippage']
    pnl = daily.market_value - sell_cost - basis
    extra_tax = ((ytd + pnl).clip(lower=0) - ytd.clip(lower=0)) * config['tax_rate']
    return pd.DataFrame(dict(nav=daily.nav - sell_cost - extra_tax, open_cost_basis=basis,
        sell_cost=sell_cost, hypothetical_incremental_tax=extra_tax, settlement_year=years), index=days)


def verify_curve(curve, daily, events, config):
    """取引単位の原価と税台帳を日付順に再生して、全日を別方式で照合する。"""
    ledger = CapitalTaxLedger(config['tax_rate'], settlement_sessions())
    grouped = {date: group.to_dict('records') for date, group in events.groupby('date')}
    bases = {}
    values = []
    for day, row in daily.iterrows():
        ledger.release(day)
        for event in grouped.get(day, []):
            key = event['trade_id']
            if event['kind'] == 'buy':
                bases[key] = -event['amount']
            elif event['kind'] == 'fraction_cash':
                bases[key] -= event['basis']
                ledger.sell(day, event['amount'] - event['basis'], key + ':fraction')
            elif event['kind'] == 'sell':
                checked(bases[key], event['basis'])
                ledger.sell(day, event['amount'] - bases.pop(key), key)
            elif event['kind'] == 'empty_position':
                checked(bases.pop(key), 0.)
        checked(ledger.liability, row.tax_liability)
        year = ledger.settlement_date(day).year
        basis = sum(bases.values())
        proceeds = row.market_value * (1 - config['slippage'])
        realized = ledger.realized_by_year.get(year, 0.)
        new_year_tax = max(realized + proceeds - basis, 0.) * config['tax_rate']
        change = new_year_tax - ledger.tax_by_year.get(year, 0.)
        values.append((row.nav - row.market_value * config['slippage'] - change, basis))
    checked(curve[['nav', 'open_cost_basis']], values)


def curve_metrics(nav, initial):
    if nav.isna().any() or (nav <= 0).any():
        raise ValueError('評価曲線に欠損または非正値があります')
    years = (nav.index[-1] - nav.index[0]).days / 365.2425
    cagr = float((nav.iloc[-1] / initial) ** (1 / years) - 1)
    dd = float((nav / nav.cummax() - 1).min())
    return dict(cagr=cagr, max_drawdown=dd, score=float(risk_score(cagr, dd)))


def add_ranks(frame):
    frame = frame.copy()
    frame['wealth_rank'] = frame.liquidation_nav.rank(ascending=False, method='min').astype(int)
    frame['drawdown_rank'] = frame.liquidation_max_drawdown.rank(ascending=False, method='min').astype(int)
    frame['score_rank'] = frame.liquidation_score.rank(ascending=False, method='min').astype(int)
    return frame


def overall_ranks(frame):
    frame = frame.copy()
    columns = ['actual_score_rank', 'virtual_2016_2020_rank', 'virtual_2021_2025_rank']
    if frame[columns].isna().any().any():
        raise ValueError('総合順位に必要な対応条件が不足しています')
    frame['worst_rank'] = frame[columns].max(axis=1).astype(int)
    frame['mean_rank'] = frame[columns].mean(axis=1)
    frame = frame.sort_values(['worst_rank', 'mean_rank', 'liquidation_nav', 'case_id'],
                             ascending=[True, True, False, True]).reset_index(drop=True)
    keys = list(zip(frame.worst_rank, frame.mean_rank, frame.liquidation_nav))
    ranks, previous, rank = [], None, 0
    for number, key in enumerate(keys, 1):
        if key != previous:
            rank = number
        ranks.append(rank)
        previous = key
    frame['overall_rank'] = ranks
    return frame


def dominance_pairs(frame, columns):
    """値が高いほど良い指標の全てで同等以上、1指標以上で優れるペア。"""
    values = frame[columns].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('優劣判定の指標が有限値ではありません')
    rows = []
    for i, strong in enumerate(values):
        equal = np.isclose(values, strong, rtol=1e-10, atol=1e-12)
        no_worse = ((strong >= values) | equal).all(axis=1)
        better = ((strong > values) & ~equal).any(axis=1)
        for j in np.flatnonzero(no_worse & better):
            rows.append(dict(better_case_id=frame.iloc[i].case_id,
                worse_case_id=frame.iloc[j].case_id,
                **{column + '_advantage': float(strong[k] - values[j, k]) for k, column in enumerate(columns)}))
    return pd.DataFrame(rows, columns=['better_case_id', 'worse_case_id', *[c + '_advantage' for c in columns]])


def neighborhood(frame):
    rows = []
    for (strategy, policy), group in frame.groupby(['strategy', 'exit_policy']):
        group = group.sort_values('stop_percent').reset_index(drop=True)
        for i, row in group.iterrows():
            near = group.iloc[[j for j in (i - 1, i + 1) if 0 <= j < len(group)]]
            rows.append(dict(case_id=row.case_id, strategy=strategy, exit_policy=policy,
                stop_percent=row.stop_percent, neighbor_stops=' / '.join(f'{int(s)}%' for s in near.stop_percent),
                neighbor_min_cagr=float(near.liquidation_cagr.min()),
                neighbor_max_drawdown=float(near.liquidation_max_drawdown.min()),
                neighbor_worst_overall_rank=int(near.overall_rank.max()),
                neighbor_best_overall_rank=int(near.overall_rank.min()),
                center_cagr_minus_neighbor_mean=float(row.liquidation_cagr - near.liquidation_cagr.mean()),
                group_worst_cagr=float(group.liquidation_cagr.min()),
                group_worst_drawdown=float(group.liquidation_max_drawdown.min()),
                group_worst_overall_rank=int(group.overall_rank.max())))
    return pd.DataFrame(rows)


def label(row):
    if row.case_id == 'all_country':
        return 'オルカン非課税相当'
    return f'{NAMES[row.strategy]}・{row.exit_policy}・{int(row.stop_percent)}%'


def initialize(output):
    output.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), REPO / 'stock_screener/capital_tax.py',
        REPO / 'stock_screener/finite_capital.py', REPO / 'stock_screener/trading_calendar.py',
        REPO / 'scripts/review_whole_share_comparison.py', REPO / 'scripts/run_finite_capital_backtest.py',
        REPO / 'docs/specs/whole-share-evaluation-v1.md', REPO / 'tests/test_whole_share_evaluation.py']
    identity = dict(sources={str(p.relative_to(REPO)): digest(p) for p in SOURCES},
                    code={str(p.relative_to(REPO)): digest(p) for p in files},
                    runtime=dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__))
    if (output / 'run.json').exists():
        old = json.loads((output / 'run.json').read_text(encoding='utf-8'))
        if old['identity'] != identity:
            raise ValueError('再開元とコード・入力が異なります。新しい保存先が必要です')
    state = dict(status='running', identity=identity)
    write_json(output / 'run.json', state)
    write_json(output / 'approval.json', dict(call='call_56d7a09bac69468eb8a17e33020676f3',
        actual='課税後清算額を主順位。最大下落・年率÷最大下落も併記',
        overall='3評価内の収益下落比順位の最悪順位、平均順位、100万円清算額の順',
        scope='保存済み結果の追加集計・照合・日本語保存'))
    for file in files:
        target = output / 'code' / file.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    proof = json.loads((ACTUAL / 'completion.json').read_text(encoding='utf-8'))
    if not proof['final_review_completed'] or proof['cases'] != 140:
        raise ValueError('100万円の原票照合が未完了です')
    for name, expected in proof['hashes'].items():
        if digest(ACTUAL / name) != expected:
            raise ValueError(f'100万円の集計元が不一致です {name}')
    return state


def actual_evaluation(output):
    summary = keyed(pd.read_csv(ACTUAL / 'all_conditions.csv', float_precision='round_trip'))
    if len(summary) != 140 or summary.case_id.duplicated().any():
        raise ValueError('100万円の140条件が不一致です')
    quality = keyed(pd.read_csv(ACTUAL / 'review/held_gap_breakdown.csv'))
    summary = summary.merge(quality[['case_id', 'missing_price_or_volume_rows', 'zero_volume_rows']],
                            on='case_id', validate='one_to_one')
    curves = output / 'daily_liquidation'
    curves.mkdir(exist_ok=True)
    metrics, checks, periods, hashes = [], [], [], {}
    for number, row in enumerate(summary.itertuples(), 1):
        case = ACTUAL / 'cases' / row.strategy / f'{row.exit_policy}_stop_{row.initial_stop:.2f}'
        proof = json.loads((case / 'completed.json').read_text(encoding='utf-8'))
        for name, expected in proof['hashes'].items():
            if digest(case / name) != expected:
                raise ValueError('100万円ケースの原票ハッシュが不一致です')
        needed = ['daily.csv', 'events.csv', 'tax_events.csv', 'config.json', 'terminal_sales.csv', 'completed.json']
        hashes.update({str((case / name).relative_to(REPO)): digest(case / name) for name in needed})
        daily = read_table(case / 'daily.csv', index=True)
        events = read_table(case / 'events.csv')
        tax = read_table(case / 'tax_events.csv')
        cfg = json.loads((case / 'config.json').read_text(encoding='utf-8'))
        curve = liquidation_curve(daily, events, tax, cfg)
        verify_curve(curve, daily, events, cfg)
        checked(curve.nav.iloc[-1], row.liquidation_nav)
        terminal = read_table(case / 'terminal_sales.csv')
        checked(curve.open_cost_basis.iloc[-1], terminal.basis.sum() if len(terminal) else 0.)
        result = curve_metrics(curve.nav, cfg['initial_cash'])
        held = curve_metrics(daily.nav, cfg['initial_cash'])
        checked(held['max_drawdown'], row.max_drawdown)
        checked(result['cagr'], row.liquidation_cagr)
        total_position_days = float(daily.positions.sum())
        metrics.append(dict(case_id=row.case_id, liquidation_max_drawdown=result['max_drawdown'],
            liquidation_score=result['score'], average_invested_ratio=float((daily.market_value / daily.nav).mean()),
            held_position_days=total_position_days,
            held_gap_ratio=row.held_gap_events / total_position_days if total_position_days else 0.))
        checks.append(dict(case_id=row.case_id, daily_liquidation_verified=True,
            terminal_value_verified=True, held_drawdown_verified=True, cost_basis_verified=True))
        down = drawdown_periods(curve.nav)
        if len(down):
            down.insert(0, 'case_id', row.case_id)
            periods.append(down)
        curve.to_csv(curves / f'{row.case_id}.csv', float_format='%.17g')
        if number % 35 == 0:
            print(f'100万円の日次清算評価・独立照合 {number}/140', flush=True)
    result = add_ranks(summary.merge(pd.DataFrame(metrics), on='case_id', validate='one_to_one'))
    result['actual_score_rank'] = result.score_rank
    fund = read_table(ACTUAL / 'all_country_daily.csv', index=True).nav
    f = curve_metrics(fund, 1_000_000)
    benchmark = dict(case_id='all_country', strategy='all_country', exit_policy='', stop_percent=0,
        liquidation_nav=float(fund.iloc[-1]), liquidation_return=float(fund.iloc[-1] / 1_000_000 - 1),
        liquidation_cagr=f['cagr'], liquidation_max_drawdown=f['max_drawdown'], liquidation_score=f['score'],
        max_drawdown=f['max_drawdown'], average_invested_ratio=1., price_comparable=True,
        trade_count=0, average_holding_sessions=np.nan, quality_status='同額非課税相当')
    fund_down = drawdown_periods(fund)
    fund_down.insert(0, 'case_id', 'all_country')
    periods.append(fund_down)
    pd.concat(periods, ignore_index=True).to_csv(output / 'drawdown_periods.csv', index=False)
    with_fund = add_ranks(pd.concat([result, pd.DataFrame([benchmark])], ignore_index=True))
    with_fund['quality_status'] = np.where(with_fund.case_id.eq('all_country'), '同額非課税相当', '参考値')
    result.to_csv(output / 'actual_rankings.csv', index=False, float_format='%.17g')
    with_fund.sort_values('wealth_rank').to_csv(output / 'actual_with_all_country.csv', index=False, float_format='%.17g')
    pd.DataFrame(checks).to_csv(output / 'liquidation_checks.csv', index=False)
    return result, with_fund, hashes


def virtual_evaluation(output, actual):
    proof = json.loads((VIRTUAL / 'primary-analysis-01/verification.json').read_text(encoding='utf-8'))
    if proof['status'] != 'completed' or proof['accounting_passed_cases'] != 560:
        raise ValueError('仮想取引の会計照合が未完了です')
    if digest(VIRTUAL / 'primary-run-01/run.json') != proof['source_run_sha256']:
        raise ValueError('仮想取引の実行記録が不一致です')
    summary = keyed(pd.read_csv(VIRTUAL / 'primary-analysis-01/summary.csv', float_precision='round_trip'))
    summary = summary[summary.asset_class.eq('stock')].copy()
    if len(summary) != 280 or summary.duplicated(['period', 'case_id']).any():
        raise ValueError('仮想取引の280条件が不一致です')
    combined = actual.copy()
    rows, checks, hashes = [], [], {}
    for period, group in summary.groupby('period'):
        group = group.copy()
        if set(group.case_id) != set(actual.case_id):
            raise ValueError('実売買条件と仮想条件を対応付けできません')
        for row in group.itertuples():
            case = VIRTUAL / 'primary-run-01' / period / 'stock' / row.strategy / f'{row.exit_policy}_stop_{row.initial_stop:.2f}'
            for name in ('daily.csv', 'config.json', 'metrics.json'):
                file = case / name
                relative = str(file.relative_to(VIRTUAL / 'primary-run-01')).replace('\\', '/')
                if digest(file) != proof['source_result_hashes'][relative]:
                    raise ValueError('仮想取引原票のハッシュが不一致です')
                hashes[str(file.relative_to(REPO))] = digest(file)
            daily = read_table(case / 'daily.csv', index=True)
            cfg = json.loads((case / 'config.json').read_text(encoding='utf-8'))
            if cfg['initial_cash'] != 10_000_000 or cfg['purchase_budget'] != 100_000 or cfg['commission'] != 0:
                raise ValueError('仮想取引の資金・費用条件が不一致です')
            metrics = curve_metrics(daily.nav, cfg['initial_cash'])
            checked(metrics['cagr'], row.cagr)
            checked(metrics['max_drawdown'], row.max_drawdown)
            checked(daily.nav.iloc[-1], row.final_nav)
            original = json.loads((case / 'metrics.json').read_text(encoding='utf-8'))
            for name in ('cagr', 'max_drawdown', 'final_nav'):
                checked(original[name], getattr(row, name))
            checks.append(dict(case_id=row.case_id, period=period, nav_and_drawdown_verified=True))
        group['score'] = risk_score(group.cagr, group.max_drawdown)
        group['rank'] = group.score.rank(ascending=False, method='min').astype(int)
        rows.append(group)
        fields = ['case_id', 'cagr', 'max_drawdown', 'score', 'rank', 'final_nav', 'trade_count',
                  'excluded_price_rows_while_held']
        selected = group[fields].rename(columns={name: f'virtual_{period}_{name}' for name in fields if name != 'case_id'})
        combined = combined.merge(selected, on='case_id', validate='one_to_one')
    pd.concat(rows).to_csv(output / 'virtual_conditions.csv', index=False, float_format='%.17g')
    pd.DataFrame(checks).to_csv(output / 'virtual_checks.csv', index=False)
    return overall_ranks(combined), hashes


def supplemental(output, combined):
    frames = []
    original = pd.read_csv(INDEPENDENT / 'all_exits_summary.csv', float_precision='round_trip')
    original['initial_stop'] = .08
    original = keyed(original)
    selected = original[['case_id', 'all_mean_strategy_return', 'all_mean_excess_return', 'all_trade_count']]
    combined = combined.merge(selected.rename(columns={n: 'independent70_' + n for n in selected if n != 'case_id'}),
                              on='case_id', how='left', validate='one_to_one')
    for row in original.itertuples():
        frames.append(dict(source='旧70銘柄・独立取引・期限なし', case_id=row.case_id,
            period='2021_2025', return_value=row.all_mean_strategy_return,
            return_basis='取引等加重・含み益込み・費用後税前・個別株ETF混合',
            excess_return=row.all_mean_excess_return, initial_cash=np.nan, comparable=np.nan))
    search = pd.read_csv(SEARCH / 'analysis/all_conditions.csv', float_precision='round_trip')
    search = search[search.baseline & search.period.eq('2019_2025')].copy()
    records = []
    for row in search.itertuples():
        strategy, policy, stop = row.setting_id.removeprefix('baseline-').rsplit('-', 2)
        case_id = f'{strategy}-{policy}-{round(float(stop) * 100)}'
        records.append(dict(case_id=case_id, historical_taxed_return=row.liquidation_return,
            historical_taxed_cagr=row.liquidation_cagr, historical_taxed_max_drawdown=row.liquidation_max_drawdown,
            historical_taxed_comparable=row.comparable))
        frames.append(dict(source='課税後連続運用・仮想端数株', case_id=case_id, period=row.period,
            return_value=row.liquidation_return, return_basis='配当内包価格・年次譲渡課税近似',
            excess_return=row.liquidation_return - (row.all_country_final_nav / row.initial_cash - 1),
            initial_cash=row.initial_cash, comparable=row.comparable))
    combined = combined.merge(pd.DataFrame(records), on='case_id', how='left', validate='one_to_one')
    matched = keyed(pd.read_csv(MATCHED / 'summary.csv', float_precision='round_trip'))
    combined = combined.merge(matched[['case_id', 'liquidation_return_after_tax', 'after_tax_comparable']].rename(
        columns={'liquidation_return_after_tax': 'matched32_after_tax_return',
                 'after_tax_comparable': 'matched32_comparable'}), on='case_id', how='left', validate='one_to_one')
    for row in matched.itertuples():
        frames.append(dict(source='同期間スイング32営業日', case_id=row.case_id, period='2026_09_25_11_11',
            return_value=row.liquidation_return_after_tax, return_basis='期末正の利益への一括課税近似',
            excess_return=row.liquidation_return_after_tax - (row.all_country_final_nav / row.initial_cash - 1),
            initial_cash=row.initial_cash, comparable=row.after_tax_comparable))
    pd.DataFrame(frames).to_csv(output / 'supplemental_history.csv', index=False, float_format='%.17g')
    return combined


def comparison_outputs(output, actual, overall):
    actual_pairs = dominance_pairs(actual, ['liquidation_cagr', 'liquidation_max_drawdown'])
    columns = ['liquidation_cagr', 'liquidation_max_drawdown', 'virtual_2016_2020_cagr',
               'virtual_2016_2020_max_drawdown', 'virtual_2021_2025_cagr', 'virtual_2021_2025_max_drawdown']
    overall_pairs = dominance_pairs(overall, columns)
    actual_pairs.to_csv(output / 'actual_dominance_pairs.csv', index=False, float_format='%.17g')
    overall_pairs.to_csv(output / 'overall_dominance_pairs.csv', index=False, float_format='%.17g')
    for name, pairs in [('actual', actual_pairs), ('overall', overall_pairs)]:
        counts = pairs.worse_case_id.value_counts()
        overall[name + '_dominated_by_count'] = overall.case_id.map(counts).fillna(0).astype(int)
        ranks = dict(zip(overall.case_id, overall.overall_rank))
        ranks['all_country'] = 0
        ordered = pairs.assign(comparison_rank=pairs.better_case_id.map(ranks))
        witness = ordered.sort_values(['comparison_rank', 'better_case_id']).drop_duplicates('worse_case_id')
        lookup = witness.set_index('worse_case_id').better_case_id
        overall[name + '_better_example'] = overall.case_id.map(lookup)
    near = neighborhood(overall)
    near.to_csv(output / 'stop_neighborhood.csv', index=False, float_format='%.17g')
    overall = overall.merge(near.drop(columns=['strategy', 'exit_policy', 'stop_percent']), on='case_id', validate='one_to_one')
    overall.to_csv(output / 'overall_rankings.csv', index=False, float_format='%.17g')
    overall[overall.overall_dominated_by_count.gt(0)].to_csv(output / 'lower_priority_candidates.csv', index=False, float_format='%.17g')
    return overall, actual_pairs, overall_pairs


def markdown_table(frame, rank):
    lines = ['|順位|条件|期末清算額|年率|清算最大DD|時価最大DD|収益／下落比|',
             '|---:|---|---:|---:|---:|---:|---:|']
    for row in frame.itertuples():
        lines.append(f'|{int(getattr(row, rank))}|{label(row)}|{row.liquidation_nav:,.0f}円|'
            f'{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|{row.max_drawdown:.2%}|{row.liquidation_score:.3f}|')
    return lines


def reports(output, actual, with_fund, overall, actual_pairs, overall_pairs):
    fund = with_fund[with_fund.case_id.eq('all_country')].iloc[0]
    common = ['全140設定が保有中の出来高0等を含む参考値。順位は今回の入力・費用・税モデル内の暫定評価として参照する。',
        '固定上場一覧による生存者バイアス、多数条件からの選択、S株の注文と配当入金日の近似を引き継ぐ。',
        '日次清算評価は各日の評価用に全売却を仮定する。元の資金会計と売買履歴を維持して算出した。', '']
    lines = ['# 100万円・100株とS株の条件比較', '',
        '2019年1月4日〜2025年12月30日、初期100万円、購入上限10万円、100株またはS株、手数料0%・成行スリッページ0.05%。株式は期中課税と期末全清算を反映した税引後評価、オルカンは同額非課税相当。', '', *common,
        '## 主順位・課税後清算額', '', *markdown_table(with_fund.sort_values('wealth_rank').head(16), 'wealth_rank'), '',
        '## 下落が小さい順', '', *markdown_table(with_fund.sort_values('drawdown_rank').head(11), 'drawdown_rank'), '',
        '## 年率と下落率の比率順', '', *markdown_table(with_fund.sort_values('score_rank').head(11), 'score_rank'), '',
        f'オルカンの期末資産は{fund.liquidation_nav:,.0f}円、年率{fund.liquidation_cagr:.2%}、最大ドローダウン{fund.liquidation_max_drawdown:.2%}、収益／下落比{fund.liquidation_score:.3f}。', '',
        f'期末資産でオルカンを上回った株式設定は{int(actual.liquidation_nav.gt(fund.liquidation_nav).sum())}、最大下落が小さかった設定は{int(actual.liquidation_max_drawdown.gt(fund.liquidation_max_drawdown).sum())}、収益／下落比が高かった設定は{int(actual.liquidation_score.gt(fund.liquidation_score).sum())}。', '',
        '## 入口ごとの期末資産最高条件', '', *markdown_table(actual.sort_values('wealth_rank').drop_duplicates('strategy'), 'wealth_rank'), '',
        '## 条件間の優劣と品質', '',
        f'株式140設定のうち、年率が同等以上で最大下落も同等以下の別設定がある設定は{actual_pairs.worse_case_id.nunique()}。比較ペアはactual_dominance_pairs.csvへ保存した。少なくとも1指標の優位を必要とし、数値計算の微小差を同等扱いした。', '',
        '全条件の取引数、平均保有期間、資金稼働率、保有銘柄数、価格欠損・出来高0の件数と率、端数換金、期末売却可否はactual_rankings.csvとoverall_rankings.csvで参照する。drawdown_periods.csvに下落の起点・底・回復日と未回復期間を保存した。', '',
        '## 最大ドローダウンの定義', '',
        '清算最大DDは日次の清算税引後資産が過去最高値から何%下落したかの最大値。時価最大DDは実現分の税を控除し、保有分を時価で評価した元の純資産に基づく。日次終値評価のため、日中だけの下落は含めない。両指標は税額と評価経路により大小関係が変わり得る。', '',
        '各日の清算損益はその日の受渡年に通算する。含み損の仮清算により年内損益通算の還付が増える場合も反映する。取得原価は株式分割で維持し、端数換金に配賦された原価だけを減らす。', '']
    (output / 'ACTUAL_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    lines = ['# 過去結果を含む総合評価', '', *common,
        '## 承認された評価式', '',
        '100万円・2019〜2025年の清算税引後と、初期1,000万円・1回10万円の仮想端数株・税引前の2016〜2020年／2021〜2025年について、それぞれ年率÷最大ドローダウン絶対値を株式140設定内で順位化した。最も悪い順位が良い順、同点は平均順位、さらに同点は100万円の清算額の順とした。', '',
        '期間の重複と税・資金・執行・配当・売買単位の違いを含む相対評価。3評価の数値を独立標本とみなす統計的評価や将来成績の保証は含まない。', '',
        '## 総合順位', '',
        '|総合|条件|最悪順位|平均順位|100万円の収益下落比順位|仮想2016〜20順位|仮想2021〜25順位|100万円清算額|',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in overall.head(15).itertuples():
        lines.append(f'|{row.overall_rank}|{label(row)}|{row.worst_rank}|{row.mean_rank:.2f}|'
            f'{row.actual_score_rank}|{row.virtual_2016_2020_rank}|{row.virtual_2021_2025_rank}|{row.liquidation_nav:,.0f}円|')
    lines += ['', '## 上位条件の期間別年率と最大下落', '',
        '|条件|100万円・課税後年率／DD|仮想2016〜20・税前年率／DD|仮想2021〜25・税前年率／DD|',
        '|---|---:|---:|---:|']
    for row in overall.head(10).itertuples():
        lines.append(f'|{label(row)}|{row.liquidation_cagr:.2%}／{row.liquidation_max_drawdown:.2%}|'
            f'{row.virtual_2016_2020_cagr:.2%}／{row.virtual_2016_2020_max_drawdown:.2%}|'
            f'{row.virtual_2021_2025_cagr:.2%}／{row.virtual_2021_2025_max_drawdown:.2%}|')
    lines += ['', '## 損切り近傍での安定性', '',
        '|条件|隣接する損切り幅|隣接幅の最低年率|隣接幅の最大下落|隣接幅の最悪総合順位|5水準の最悪総合順位|',
        '|---|---|---:|---:|---:|---:|']
    for row in overall.head(10).itertuples():
        lines.append(f'|{label(row)}|{row.neighbor_stops}|{row.neighbor_min_cagr:.2%}|'
            f'{row.neighbor_max_drawdown:.2%}|{row.neighbor_worst_overall_rank}|{row.group_worst_overall_rank}|')
    lines += ['', '## 優先度を下げる候補', '',
        f'3評価すべての年率と最大下落の計6指標で、同等以上の別設定がある設定は{overall_pairs.worse_case_id.nunique()}。lower_priority_candidates.csvに候補と比較相手を保存した。実取引での採否には価格品質・約定条件と未使用データでの再確認が必要となる。', '',
        '## オルカンと過去の補足評価', '',
        'オルカンは100万円の全順位へ追加した。2016〜2020年は実ファンド設定前を含むため、同期間全体と3評価総合のオルカン順位は比較不可。2021〜2025年のオルカン年率・最大下落はvirtual_conditions.csvのbenchmark_cagr・benchmark_max_drawdownで確認できる。', '',
        'supplemental_history.csvとoverall_rankings.csvに、条件が対応する範囲で旧70銘柄の独立取引、1,000万円の課税後連続運用、32営業日スイングを追加した。対応がない設定は欠損として保持した。これらの補足は総合順位の算式へ加えていない。', '',
        '旧70銘柄の結果は普通株50とETF20を含む独立取引・手数料0.1%・初期損切り8%。取引平均損益率は資産年率と尺度が異なる。課税後連続運用も仮想端数株・配当内包価格で、今回と税と配当の扱いが異なる。32営業日は短期探索標本。', '',
        '全140条件の課税後清算額は今回のモデルではオルカンを下回っている。総合順位は、検証した株式条件どうしの収益・下落の安定性を整理した指標として参照する。', '']
    (output / 'OVERALL_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    (output / 'REPORT.md').write_text('\n'.join(['# 条件評価の索引', '',
        '[100万円・100株とS株の評価](ACTUAL_REPORT.md)', '',
        '[過去結果を含む総合評価](OVERALL_REPORT.md)', '',
        'actual_with_all_country.csvにオルカン込みの3順位、overall_rankings.csvに140設定の総合順位と補足結果を保存した。', '',
        '全140条件は参考値。固定コード・入力ハッシュ・開始承認・日次清算と仮想取引の照合を同じ保存先で確認できる。', '']), encoding='utf-8')


def run(output):
    started = time.perf_counter()
    state = initialize(output)
    actual, with_fund, hashes = actual_evaluation(output)
    overall, more_hashes = virtual_evaluation(output, actual)
    hashes.update(more_hashes)
    overall = supplemental(output, overall)
    overall, pairs, combined_pairs = comparison_outputs(output, with_fund, overall)
    reports(output, actual, with_fund, overall, pairs, combined_pairs)
    if len(overall) != 140 or overall.case_id.duplicated().any():
        raise ArithmeticError('総合評価の140条件が不一致です')
    state['status'] = 'completed'
    write_json(output / 'input_hashes.json', hashes)
    write_json(output / 'run.json', state)
    write_json(output / 'completion.json', dict(actual_cases=140, virtual_cases=280,
        actual_with_fund=141, all_reference=True, independent_daily_liquidation_verified=True,
        virtual_nav_verified=True, elapsed_seconds=time.perf_counter() - started,
        best_actual=actual.sort_values('wealth_rank').iloc[0].to_dict(),
        best_overall=overall.iloc[0].to_dict(),
        output_hashes={str(p.relative_to(output)): digest(p) for p in output.rglob('*')
                       if p.is_file() and p.name not in ('completion.json', 'run.log')}))
    print(f'評価・保存完了 {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve())
