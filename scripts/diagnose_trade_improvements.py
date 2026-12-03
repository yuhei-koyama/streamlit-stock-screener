#!/usr/bin/env python3
"""承認済み140条件の入口・出口・資金・執行を保存原票から詳細診断する。"""
import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.review_whole_share_comparison import read_table
from scripts.run_after_tax_search import read_pickle, save_pickle
from scripts.run_finite_capital_backtest import write_json
from stock_screener.exploratory_data import digest
from stock_screener.screening_workspace import NAMES
from stock_screener.trade_diagnostics import (DiagnosticMarket, FEATURE_NAMES, candidate_diagnostics,
    candidate_groups, checked, entry_features, filter_diagnostics, priority_diagnostics,
    trade_diagnostics, trade_groups)

ACTUAL = REPO / 'artifacts/whole-share-million-20261117-03'
EVALUATION = REPO / 'artifacts/whole-share-evaluation-20261117-01'
SOURCE = REPO / 'artifacts/after-tax-strategy-search-20261115-01'
COMPRESS = dict(method='gzip', compresslevel=1, mtime=0)


def identity():
    sources = [ACTUAL / 'completion.json', ACTUAL / 'all_conditions.csv', ACTUAL / 'nominal.pickle',
        ACTUAL / 'nominal.json', EVALUATION / 'completion.json', EVALUATION / 'overall_rankings.csv',
        SOURCE / 'prepared.pickle', SOURCE / 'prepared.json', SOURCE / 'run.json',
        SOURCE / 'cache/baseline-2019_2025-rsi2_screen_v1.pickle',
        SOURCE / 'cache/baseline-2019_2025-rsi2_screen_v1.json']
    code = [Path(__file__), REPO / 'stock_screener/trade_diagnostics.py',
        REPO / 'stock_screener/volatility.py', REPO / 'scripts/review_whole_share_comparison.py',
        REPO / 'scripts/run_after_tax_search.py', REPO / 'scripts/run_finite_capital_backtest.py',
        REPO / 'docs/specs/trade-improvement-diagnosis-v1.md', REPO / 'tests/test_trade_diagnostics.py']
    return dict(sources={str(p.relative_to(REPO)): digest(p) for p in sources},
        code={str(p.relative_to(REPO)): digest(p) for p in code},
        runtime=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__))


def initialize(output):
    output.mkdir(parents=True, exist_ok=True)
    current = identity()
    path = output / 'run.json'
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        if state['identity'] != current:
            raise ValueError('診断の入力・コード・仕様が変化しています。新しい保存先が必要です')
    else:
        state = dict(identity=current, status='running', completed_cases=0,
                     started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(path, state)
        for name in current['code']:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, target)
        write_json(output / 'approval.json', dict(call='call_1443399165114992ad5e386e9645e957',
            answer='全140条件を詳細解析して保存することを承認する',
            period='2019〜2025年', initial_cash=1_000_000, cases=140,
            scope='保存原票からの詳細診断と改善候補・失う利益・優先順位の日本語保存'))
    for source, hash_key in [(ACTUAL, 'hashes'), (EVALUATION, 'output_hashes')]:
        proof = json.loads((source / 'completion.json').read_text(encoding='utf-8'))
        for name, expected in proof[hash_key].items():
            if digest(source / name) != expected:
                raise ValueError(f'診断元の保存原票が不一致です {source / name}')
    old = json.loads((SOURCE / 'run.json').read_text(encoding='utf-8'))['identity']['code']
    for name in ('stock_screener/search.py', 'stock_screener/backtest_signals.py', 'stock_screener/volatility.py'):
        if digest(REPO / name) != old[name]:
            raise ValueError('再利用する補助指標の計算式が変化しています')
    return state


def prepare_market(output):
    target = output / 'market.pickle'
    if target.exists():
        return read_pickle(target)
    nominal, actions, days, nav = read_pickle(ACTUAL / 'nominal.pickle')
    data = read_pickle(SOURCE / 'prepared.pickle')
    prices, turnover, calendar = data[1], data[2], data[3]
    del data
    rsi = read_pickle(SOURCE / 'cache/baseline-2019_2025-rsi2_screen_v1.pickle')
    tickers = tuple(sorted(nominal))
    shape = (len(tickers), len(days))
    quotes = np.full((*shape, 5), np.nan)
    valid = np.zeros(shape, bool)
    scale, split_steps, dividends = np.ones(shape), np.ones(shape), np.zeros(shape)
    features = np.full((*shape, len(FEATURE_NAMES)), np.nan)
    grid = calendar[(calendar >= '2017-01-01') & (calendar <= days[-1])]
    market = prices['1306.T'].Close.reindex(grid)
    if market.loc[days].isna().any():
        raise ValueError('RS参照の価格が欠けています')
    for i, ticker in enumerate(tickers):
        frame = nominal[ticker].reindex(days)
        quotes[i] = frame[['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(float)
        valid[i] = np.isfinite(quotes[i]).all(axis=1) & (quotes[i] > 0).all(axis=1) & frame.CanSell.eq(True).to_numpy()
        dividend = np.zeros(len(days))
        for session, (ratio, amount) in actions[ticker].items():
            split_steps[i, session] = ratio
            dividend[session] = amount
        scale[i] = np.cumprod(split_steps[i])
        dividends[i] = np.cumsum(dividend * scale[i] * (1 - .20315))
        source = prices[ticker].loc['2017-01-01':days[-1]].reindex(grid)
        features_frame = entry_features(source, turnover[ticker], market, rsi[ticker].rsi)
        features[i] = features_frame.loc[days, list(FEATURE_NAMES)].to_numpy(float)
        if (i + 1) % 500 == 0:
            print(f'価格経路・判定時点特徴の準備 {i + 1}/{len(tickers)}', flush=True)
    context = DiagnosticMarket(tickers, days, quotes, valid, scale, split_steps, dividends,
                               features, nav.reindex(days).to_numpy(float))
    del nominal, actions, prices, turnover, rsi
    save_pickle(target, context)
    write_json(output / 'market-verification.json', dict(stocks=len(tickers), sessions=len(days),
        feature_names=FEATURE_NAMES, price_sha256=digest(ACTUAL / 'nominal.pickle'),
        indicator_source_sha256=digest(SOURCE / 'prepared.pickle'),
        entry_feature_timing='シグナル日引けまで。ギャップは別途寄付時判明として扱う'))
    return context


def save_table(frame, path):
    frame.to_csv(path, index=False, float_format='%.17g', compression=COMPRESS if path.suffix == '.gz' else None)


def analyze_case(output, market, row):
    case_id = row.case_id
    target = output / 'cases' / case_id
    target.mkdir(parents=True, exist_ok=True)
    completed = target / 'completed.json'
    source = ACTUAL / 'cases' / row.strategy / f'{row.exit_policy}_stop_{row.initial_stop:.2f}'
    proof = json.loads((source / 'completed.json').read_text(encoding='utf-8'))
    for name, expected in proof['hashes'].items():
        if digest(source / name) != expected:
            raise ValueError(f'ケースの入力原票が変化しています {case_id} {name}')
    if completed.exists():
        saved = json.loads(completed.read_text(encoding='utf-8'))
        if saved['source_proof'] != digest(source / 'completed.json'):
            raise ValueError('再開時のケース原票が異なります')
        for name, expected in saved['hashes'].items():
            if digest(target / name) != expected:
                raise ValueError('診断済みケースが変化しています')
        return saved['summary']
    tables = {name: read_table(source / f'{name}.csv', index=name == 'daily') for name in
              ('events', 'trades', 'positions', 'terminal_sales', 'order_updates', 'rejections', 'daily')}
    trades = trade_diagnostics(market, tables['events'], tables['trades'], tables['positions'],
                               tables['terminal_sales'], tables['order_updates'])
    checked(trades.pnl.sum() - row.total_capital_tax, row.liquidation_nav - 1_000_000)
    checked(trades.entry_cost.sum(), -tables['events'].loc[tables['events'].kind.eq('buy'), 'amount'].sum())
    candidates = candidate_diagnostics(market, tables['events'], tables['rejections'])
    if int(candidates.executed.sum()) != len(trades):
        raise ArithmeticError('実購入と候補の対応数が一致しません')
    filters = filter_diagnostics(trades)
    groups = trade_groups(trades)
    candidate_summary = candidate_groups(candidates)
    priorities = priority_diagnostics(candidates)
    contributions = trades.groupby('ticker').agg(
        entries=('trade_id', 'size'), pnl=('pnl', 'sum'), entry_cost=('entry_cost', 'sum'),
        winning_profit=('pnl', lambda v: v[v > 0].sum()), losing_loss=('pnl', lambda v: -v[v < 0].sum()),
        giveback_reference=('giveback_reference', 'sum'), complete_paths=('complete_path', 'sum')).reset_index()
    names = pd.read_csv(ACTUAL / 'universe.csv').set_index('ticker').name
    contributions['name'] = contributions.ticker.map(names)
    contributions = contributions.sort_values('pnl', ascending=False)
    checked(contributions.pnl.sum(), trades.pnl.sum())
    liquidated = pd.read_csv(EVALUATION / 'daily_liquidation' / f'{case_id}.csv', index_col=0, parse_dates=True)
    daily = tables['daily']
    checked(liquidated.nav.iloc[-1], row.liquidation_nav)
    prior_market = pd.Series(market.features[0, :, FEATURE_NAMES.index('market_up')], index=market.days).shift(1)
    phases = pd.DataFrame(dict(market_up=prior_market, wealth_change=liquidated.nav.diff(),
                               daily_return=liquidated.nav.pct_change()))
    phase = phases.groupby('market_up', dropna=False).agg(
        days=('daily_return', 'count'), wealth_change=('wealth_change', 'sum'),
        mean_daily_return=('daily_return', 'mean'), negative_days=('daily_return', lambda v: v.lt(0).sum())).reset_index()
    annual = liquidated.nav.resample('YE').last()
    base = annual.shift(1).fillna(1_000_000)
    annual = pd.DataFrame(dict(wealth=annual, annual_return=annual / base - 1,
        change=annual - base)).reset_index()
    file_tables = dict(trade_details=trades, candidate_details=candidates, filters=filters, trade_groups=groups,
        candidate_groups=candidate_summary, priority_comparison=priorities, contributions=contributions,
        market_phases=phase, annual=annual)
    for name, frame in file_tables.items():
        save_table(frame, target / (name + ('.csv.gz' if name.endswith('details') else '.csv')))
    stops = trades[trades.exit_reason.str.contains('stop')]
    s = trades[trades.s_price_exit]
    priority_difference = priorities.selected_mean20 - priorities.actual_mean20 if len(priorities) else pd.Series(dtype=float)
    winner_profit = float(trades.loc[trades.pnl > 0, 'pnl'].sum())
    loss = float(-trades.loc[trades.pnl < 0, 'pnl'].sum())
    summary = dict(case_id=case_id, strategy=row.strategy, exit_policy=row.exit_policy,
        stop_percent=row.stop_percent, liquidation_nav=row.liquidation_nav,
        liquidation_cagr=row.liquidation_cagr, liquidation_max_drawdown=row.liquidation_max_drawdown,
        overall_rank=row.overall_rank, entries=len(trades), closed=int(trades.closed.sum()),
        complete_path_entries=int(trades.complete_path.sum()), independent_pnl=float(trades.pnl.sum()),
        winners_profit=winner_profit, losers_loss=loss, median_return=float(trades.net_return.median()),
        mean_return=float(trades.net_return.mean()), capital_tax=row.total_capital_tax,
        dividend_withholding=row.dividend_withholding, trading_costs=row.total_costs + row.terminal_sale_cost,
        top5_winner_share=float(contributions.head(5).pnl.clip(lower=0).sum()
            / contributions.pnl.clip(lower=0).sum()) if contributions.pnl.clip(lower=0).sum() else np.nan,
        s_price_exits=len(s), s_adverse_close_difference=float(-s.delay_close_reference_delta.clip(upper=0).sum()),
        s_favorable_close_difference=float(s.delay_close_reference_delta.clip(lower=0).sum()),
        stop_adverse_level_difference=float(-stops.stop_fill_reference_delta.clip(upper=0).sum()),
        mean_post_exit20=float(trades.loc[trades.closed, 'post_exit_20'].mean()),
        post_exit20_samples=int(trades.loc[trades.closed, 'post_exit_20'].notna().sum()),
        giveback_reference=float(trades.giveback_reference.sum()),
        positive_profit_given_back=float(trades.positive_profit_given_back.sum()),
        profitable_then_loss=int(trades.profitable_then_loss.sum()),
        candidates=len(candidates), insufficient_cash=int(candidates.reason.eq('insufficient_cash').sum()),
        mean_priority20_difference=float(priority_difference.mean()))
    write_json(target / 'accounting.json', dict(all_purchases_reconciled=True, pnl_to_after_tax_wealth=True,
        stock_contributions_reconciled=True, source_proof=digest(source / 'completed.json')))
    write_json(completed, dict(summary=summary, source_proof=digest(source / 'completed.json'),
        hashes={p.name: digest(p) for p in target.iterdir() if p.name != 'completed.json'}))
    return summary


def matched_comparisons(output, summary):
    rows = []
    path = output / 'matched_trade_differences.csv.gz'
    header = True
    with gzip.open(path, 'wt', encoding='utf-8', compresslevel=1) as stream:
        for strategy, group in summary.groupby('strategy'):
            loaded = {r.case_id: pd.read_csv(output / 'cases' / r.case_id / 'trade_details.csv.gz',
                usecols=['trade_id', 'entry_cost', 'entry_quantity', 'pnl', 'net_return', 'complete_path', 'end_date'],
                float_precision='round_trip') for r in group.itertuples()}
            for left, right in combinations(sorted(loaded), 2):
                a, b = loaded[left], loaded[right]
                pairs = a.merge(b, on='trade_id', suffixes=('_left', '_right'), validate='one_to_one')
                checked(pairs.entry_cost_left, pairs.entry_cost_right)
                checked(pairs.entry_quantity_left, pairs.entry_quantity_right)
                pairs['pnl_difference_right_minus_left'] = pairs.pnl_right - pairs.pnl_left
                pairs['complete_both'] = pairs.complete_path_left & pairs.complete_path_right
                pairs.insert(0, 'left_case_id', left)
                pairs.insert(1, 'right_case_id', right)
                pairs.to_csv(stream, index=False, header=header, float_format='%.17g')
                header = False
                rows.append(dict(strategy=strategy, left_case_id=left, right_case_id=right,
                    common_entries=len(pairs), left_only=len(a) - len(pairs), right_only=len(b) - len(pairs),
                    matched_pnl_difference=float(pairs.pnl_difference_right_minus_left.sum()),
                    matched_mean_return_difference=float((pairs.net_return_right - pairs.net_return_left).mean()),
                    complete_both=int(pairs.complete_both.sum()),
                    complete_matched_pnl_difference=float(pairs.loc[pairs.complete_both, 'pnl_difference_right_minus_left'].sum())))
            print(f'同一購入の出口・損切り比較 {strategy} 190組', flush=True)
    pairs = pd.DataFrame(rows)
    nav = summary.set_index('case_id').liquidation_nav
    pairs['actual_wealth_difference_right_minus_left'] = pairs.right_case_id.map(nav) - pairs.left_case_id.map(nav)
    save_table(pairs, output / 'matched_case_comparisons.csv')
    if len(pairs) != 1330:
        raise ArithmeticError('同一入口の比較組数が不一致です')
    return pairs


def collect(output, summary):
    tables = {name: [] for name in ['filters', 'trade_groups', 'candidate_groups', 'market_phases', 'annual']}
    priority, contributors = [], []
    for row in summary.itertuples():
        case = output / 'cases' / row.case_id
        for name in tables:
            frame = pd.read_csv(case / f'{name}.csv', float_precision='round_trip')
            frame.insert(0, 'case_id', row.case_id)
            tables[name].append(frame)
        frame = pd.read_csv(case / 'priority_comparison.csv', float_precision='round_trip')
        for rule, group in frame.groupby('rule'):
            both = group.actual_mean20.notna() & group.selected_mean20.notna()
            diff = group.loc[both, 'selected_mean20'] - group.loc[both, 'actual_mean20']
            priority.append(dict(case_id=row.case_id, rule=rule, comparable_days=int(both.sum()),
                fixed_purchase_days=len(group), mean_difference20=float(diff.mean()),
                median_difference20=float(diff.median()), positive_days=int(diff.gt(0).sum())))
        c = pd.read_csv(case / 'contributions.csv', float_precision='round_trip')
        c.insert(0, 'case_id', row.case_id)
        contributors.append(c)
    for name, frames in tables.items():
        save_table(pd.concat(frames, ignore_index=True), output / f'all_{name}.csv')
    filters = pd.read_csv(output / 'all_filters.csv', float_precision='round_trip')
    aggregate = filters.groupby(['rule', 'quality']).agg(
        cases=('case_id', 'size'), cases_positive_effect=('standalone_reference_effect', lambda v: v.gt(0).sum()),
        median_reference_effect=('standalone_reference_effect', 'median'),
        median_removed_winner_profit=('removed_winners_profit', 'median'),
        median_removed_loser_loss=('removed_losers_loss', 'median')).reset_index()
    save_table(aggregate, output / 'filter_overview.csv')
    save_table(pd.DataFrame(priority), output / 'priority_overview.csv')
    save_table(pd.concat(contributors, ignore_index=True), output / 'all_stock_contributions.csv')
    return aggregate


def label(case_id):
    strategy, policy, stop = case_id.rsplit('-', 2)
    return f'{NAMES[strategy]}・{policy}・{stop}%'


def report(output, summary, filters):
    top = summary.sort_values('liquidation_nav', ascending=False)
    lines = ['# 利益拡大・損失削減の要因診断', '',
        '保存済み2019〜2025年・初期100万円・100株／S株の140条件を全明細で解析した。入口・出口・損切り・銘柄選択・資金配分・S株・費用・税・市場局面・保有期間を対象とした。', '',
        '## 数値の読み方', '',
        '全条件は価格品質と約定条件の確認を伴う参考値。以下の取引別損益は売買費用と配当源泉税を控除し、年内損益通算の譲渡税を配賦する前の値。期末保有は元の期末清算額を使った。', '',
        '見送る取引の利益・損失、売却後の価格、最高含み益、購入順位変更は振り返りの独立取引診断。新しい資金配分・課税・再投資を組み直した戦略成績の改善額は、後続の有限資金検証で確認する。', '',
        '## 主な条件の損益・資金制約', '',
        '|条件|購入数|費用・配当源泉税後の取引損益|譲渡税|期末課税後資産|資金不足見送り|',
        '|---|---:|---:|---:|---:|---:|']
    for row in top.head(10).itertuples():
        lines.append(f'|{label(row.case_id)}|{row.entries}|{row.independent_pnl:,.0f}円|{row.capital_tax:,.0f}円|{row.liquidation_nav:,.0f}円|{row.insufficient_cash:,}|')
    lines += ['', '## 判定時点の特徴による見送り候補', '',
        '各条件で元の取引だけを仮に除いた場合の参考差額を集計した。失う利益と回避する損失を両方保存し、未知の特徴は別区分とした。複数の特徴の効果は重なりがある。', '',
        '|候補|全参考標本で差額が正の条件数|確認済み価格経路で差額が正の条件数|全参考標本の差額中央値|失う利益中央値|回避損失中央値|',
        '|---|---:|---:|---:|---:|---:|']
    for row in filters[filters.quality.eq('all_reference')].sort_values('cases_positive_effect', ascending=False).itertuples():
        quality = filters[(filters.rule.eq(row.rule)) & filters.quality.eq('complete_path_only')].iloc[0]
        lines.append(f'|{row.rule}|{row.cases_positive_effect}/140|{quality.cases_positive_effect}/140|'
            f'{row.median_reference_effect:+,.0f}円|{row.median_removed_winner_profit:,.0f}円|{row.median_removed_loser_loss:,.0f}円|')
    lines += ['', '## S株の価格出口と予定水準との差', '',
        'S株固有の価格到達による翌寄付売却について、トリガー日終値での売却相当との差を両方向で保存した。反対シグナルによる翌寄付決済はS株固有の価格出口遅延へ加えない。', '',
        '|条件|S株価格出口件数|終値相当より不利な差の合計|有利な差の合計|ストップ予定水準からの不利差・全売買単位|',
        '|---|---:|---:|---:|---:|']
    for row in top.head(10).itertuples():
        lines.append(f'|{label(row.case_id)}|{row.s_price_exits}|{row.s_adverse_close_difference:,.0f}円|'
            f'{row.s_favorable_close_difference:,.0f}円|{row.stop_adverse_level_difference:,.0f}円|')
    lines += ['', 'これらは売買水準を揃えた参考差額。トリガー日終値やストップ水準で実際にS株を売れたという意味での改善可能額は確定しない。分割の単位を揃え、価格欠損・売却待ちの営業日数を全明細へ残した。', '',
        '## 入口・市場・売却後の価格', '',
        'cases/各条件/trade_groups.csvで、流動性、株価・市場200日線、寄付ギャップ、ATR、RSI、相対強度、売買単位、出口理由、保有期間、年別の損益を確認できる。candidate_groups.csvは購入後1/5/20/60営業日の参考価格診断とオルカンとの差を、実購入・見送り理由・候補順位ごとに表示する。', '',
        '売却後1/5/20営業日の続伸・反落はtrade_details.csv.gzへ保存した。将来価格が不足するもの、途中のOHLCV・売却可能性を確認できないものは評価対象数から区別した。最高含み益は売却日を除いた保有中終値と実約定損益を使い、終値の仮清算費用も反映した。日足内の順序が不明な売却日高値を含む理想売却は計上しない。', '',
        '## 出口・損切りの同一購入比較', '',
        '同一入口の20設定を全190ペア、7入口で1,330ペア比較した。matched_case_comparisons.csvに共通購入損益差・共通購入数・片方だけの購入数・元の課税後資産差、matched_trade_differences.csv.gzに全対応明細を保存した。共通取引の差だけでは保有拘束・再購入・年次税の差を説明しきれないため、元の資産差を併記した。', '',
        '## 資金と候補順位', '',
        '各条件の候補を銘柄コード順、流動性順、20日相対強度順で比較した。流動性と相対強度はシグナル日までの情報。購入件数と候補集合は元の当日に固定した参考診断。売却時期・取得数量・資金余力の変化を伴う実運用比較は次回の確認事項とする。', '',
        'priority_overview.csvに当日均等の20営業日先参考リターン差と評価日数、cases/各条件/priority_comparison.csvに日ごとの対象銘柄を保存した。将来欠損による評価数の差も確認する。寄付ギャップは約定時に判明するため、同じ寄付での取消ルールへ直接転用する解釈は適用しない。', '',
        '## 保存と注意事項', '',
        '各条件のtrade_details.csv.gzが全購入、candidate_details.csv.gzが実購入と全見送り、contributions.csvが銘柄別寄与、market_phases.csvとannual.csvが前日市場条件別・年別の課税後資産変化。年別税額の帰属と取引の購入年別損益は一致するとは限らない。', '',
        '価格経路確認済み標本も当時のS株取扱い・約定・配当支払日を全件復元したものではない。独立先行診断では分割後の端数の実換金を省略し、再投資を含まない1単位の配当源泉税後経路を用いた。オルカンとの時刻差、固定一覧の生存者バイアス、重なるシグナル、多数条件の比較、同じ期間の再利用を引き継ぐ。', '',
        '各ケースの会計照合と元原票ハッシュを保存した。全購入の損益から譲渡税を控除した額が元の課税後資産増加と一致することを確認する。code/、run.json、approval.json、completion.jsonに固定コード・承認・入力・完了証跡を保存する。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def run(output):
    started = time.perf_counter()
    state = initialize(output)
    market = prepare_market(output)
    source = pd.read_csv(EVALUATION / 'overall_rankings.csv', float_precision='round_trip')
    summaries = []
    for number, row in enumerate(source.itertuples(), 1):
        summaries.append(analyze_case(output, market, row))
        state['completed_cases'] = number
        write_json(output / 'run.json', state)
        if number % 10 == 0:
            print(f'全明細の診断・会計照合 {number}/140', flush=True)
    summary = pd.DataFrame(summaries)
    save_table(summary, output / 'case_summary.csv')
    filters = collect(output, summary)
    matched_comparisons(output, summary)
    report(output, summary, filters)
    if len(summary) != 140 or summary.case_id.duplicated().any():
        raise ArithmeticError('140条件の完了数が不一致です')
    state.update(status='completed', completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(output / 'run.json', state)
    write_json(output / 'completion.json', dict(cases=140, entries=int(summary.entries.sum()),
        candidates=int(summary.candidates.sum()), matched_case_pairs=1330,
        elapsed_seconds=time.perf_counter() - started, all_purchase_pnl_reconciled=True,
        hashes={str(p.relative_to(output)): digest(p) for p in output.rglob('*')
                if p.is_file() and p.name not in ('completion.json', 'run.log')}))
    print(f'詳細診断・保存完了 {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve())
