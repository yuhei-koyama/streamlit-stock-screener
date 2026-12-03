#!/usr/bin/env python3
"""大引け・前引けの日足シグナルと買付時刻を、保存価格で比較する。"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stock_screener.entry_timing_inputs import load_entry_timing_inputs
from stock_screener.entry_timing_signals import entry_timing_signals
from stock_screener.screening_workspace import write_json
from stock_screener.whole_share_backtest import purchase_quantity


BUDGET = 100_000
SLIPPAGE = .0005
HORIZONS = (1, 5, 10)


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    signal: str
    entry_lag: int
    lot_price: str
    s_price: str


METHODS = (
    Method('close_next_am', '① 大引け→翌朝寄付', 'eod', 1, 'daily_open', 'daily_open'),
    Method('noon_same_pm', '② 前引け→当日午後', 'noon', 0, 'post_open', 'daily_close'),
    Method('noon_next_am', '③ 前引け→翌朝寄付', 'noon', 1, 'daily_open', 'daily_open'),
    Method('close_next_8', '④ 大引け→翌朝8時発注', 'eod', 1, 'daily_open', 'post_open'),
)
PAIRS = (
    ('earlier_fill', METHODS[1].key, METHODS[2].key),
    ('eight_am_order', METHODS[3].key, METHODS[0].key),
    ('practical_change', METHODS[1].key, METHODS[0].key),
    ('earlier_signal_common', METHODS[2].key, METHODS[0].key),
)
LABELS = {method.key: method.label for method in METHODS}
PRICE_LABELS = {'daily_open': '前場寄付', 'post_open': '後場寄付', 'daily_close': '大引け'}


def stock_rows(stock, dates):
    timing = stock.timing.reindex(dates)
    observations = stock.daily[['Adj Close']].dropna().rename(columns={'Adj Close': 'Close'})
    signals = entry_timing_signals(observations,
                                  timing['am_adjusted_close']).reindex(dates)
    daily = stock.daily.reindex(dates)
    factor = daily['Adj Close'].div(daily['Close'])
    out = pd.DataFrame(index=dates)
    traded = daily['Volume'].gt(0)
    out['eod_ready'] = signals['ready'].fillna(False).astype(bool) & traded
    out['eod_signal'] = signals['buy_signal'].fillna(False).astype(bool) & out['eod_ready']
    out['noon_ready'] = signals['noon_ready'].fillna(False).astype(bool)
    out['noon_signal'] = signals['noon_buy_signal'].fillna(False).astype(bool) & out['noon_ready']
    out['am_source'] = timing['am_source']
    out['am_quality'] = timing['am_quality']
    out['post_quality'] = timing['post_quality']
    out['am_close'] = timing['am_close']
    out['nominal_factor'] = daily['nominal_factor']
    out['daily_open'] = daily['Open'].where(traded)
    out['adjusted_daily_open'] = out['daily_open'] * factor
    out['post_open'] = timing['post_open']
    out['adjusted_post_open'] = timing['post_adjusted_open']
    out['daily_close'] = daily['Close'].where(traded)
    out['adjusted_daily_close'] = daily['Adj Close']
    return out


def positive(value):
    return pd.notna(value) and math.isfinite(value) and value > 0


def entry_event(method, records, position, ticker):
    observed = records[position]
    target_index = position + method.entry_lag
    target = records[target_index] if target_index < len(records) else None
    reference = observed.am_close if method.signal == 'noon' else observed.daily_close
    event = dict(ticker=ticker, signal_date=observed.Index, method=method.key,
                 cohort='both' if observed.noon_signal and observed.eod_signal else (
                     f'{method.signal}_only' if observed.noon_ready and observed.eod_ready else 'other_unavailable'
                 ),
                 reference_price=reference, entry_date=target.Index if target else pd.NaT,
                 reference_at_entry=np.nan, quantity=0, unit='unknown', price_kind=None,
                 raw_fill=np.nan, adjusted_fill=np.nan, cost=np.nan,
                 raw_buy_slippage=SLIPPAGE, status='filled')
    if not positive(reference) or not positive(observed.nominal_factor):
        event['status'] = 'order_reference_missing'
        return event
    if target is None:
        event['status'] = 'entry_beyond_window'
        return event
    if not positive(target.nominal_factor):
        event['status'] = 'entry_price_unit_missing'
        return event
    reference_at_entry = reference * (target.nominal_factor / observed.nominal_factor)
    quantity = purchase_quantity(reference_at_entry * (1 + SLIPPAGE), BUDGET)
    unit = 'lot' if quantity == 100 else 'S' if quantity > 0 else 'unknown'
    event.update(reference_at_entry=reference_at_entry, quantity=quantity, unit=unit)
    if not quantity:
        event['status'] = 'one_share_above_budget'
        return event
    price_kind = method.lot_price if unit == 'lot' else method.s_price
    raw = getattr(target, price_kind)
    adjusted = getattr(target, f'adjusted_{price_kind}')
    event.update(price_kind=price_kind, raw_fill=raw, adjusted_fill=adjusted)
    if not positive(raw) or not positive(adjusted):
        event['status'] = 'entry_price_missing'
        return event
    cost = quantity * raw * (1 + SLIPPAGE)
    event['cost'] = cost
    if cost > BUDGET + 1e-8:
        event['status'] = 'fill_above_budget'
    return event


def make_outcomes(event, records, position):
    next_row = records[position + 1] if position + 1 < len(records) else None
    base_close = records[position].adjusted_daily_close
    gap = next_row.adjusted_daily_open / base_close - 1 if (
        next_row and positive(next_row.adjusted_daily_open) and positive(base_close)
    ) else np.nan
    rows = []
    for horizon in HORIZONS:
        end_position = position + horizon
        end_row = records[end_position] if end_position < len(records) else None
        row = dict(ticker=event['ticker'], signal_date=event['signal_date'], method=event['method'],
                   unit=event['unit'], cohort=event['cohort'], entry_date=event['entry_date'],
                   horizon=horizon, date_limit=end_row.Index if end_row else pd.NaT,
                   overnight_gap=gap, next_open=next_row.adjusted_daily_open if next_row else np.nan,
                   adjusted_fill=event['adjusted_fill'], value=np.nan, return_rate=np.nan,
                   status=event['status'])
        if event['status'] == 'filled':
            if end_row is None:
                row['status'] = 'endpoint_beyond_window'
            elif not positive(end_row.adjusted_daily_close):
                row['status'] = 'endpoint_price_missing'
            else:
                row['status'] = 'evaluated'
                row['value'] = end_row.adjusted_daily_close
                row['return_rate'] = row['value'] * (1 - SLIPPAGE) / (event['adjusted_fill'] * (1 + SLIPPAGE)) - 1
        rows.append(row)
    return rows


def market_results(inputs):
    audit, source, signal_candidates, order_events, return_rows = [], [], [], [], []
    for ticker in inputs.assets['ticker']:
        stock = inputs.stocks[ticker]
        rows = stock_rows(stock, inputs.dates)
        source.append(dict(ticker=ticker, **stock.source))
        keep = rows['eod_signal'] | rows['noon_signal']
        selected = rows.loc[keep].copy()
        if len(selected):
            selected.index.name = 'signal_date'
            signal_candidates.append(selected.assign(ticker=ticker).reset_index())
        audit.append(rows[['eod_ready', 'eod_signal', 'noon_ready', 'noon_signal',
                           'am_source', 'am_quality', 'post_quality']].reset_index(drop=True))
        if not keep.any():
            continue
        records = list(rows.itertuples())
        for position in np.flatnonzero(keep):
            for method in METHODS:
                if getattr(records[position], f'{method.signal}_signal'):
                    event = entry_event(method, records, position, ticker)
                    order_events.append(event)
                    return_rows.extend(make_outcomes(event, records, position))

    checked = pd.concat(audit, ignore_index=True)
    checked['date'] = np.tile(inputs.dates.to_numpy(), len(audit))
    compared = checked['noon_ready'] & checked['eod_ready']
    checked['both_ready'] = compared
    checked['both_signal'] = compared & checked['noon_signal'] & checked['eod_signal']
    checked['noon_only'] = compared & checked['noon_signal'] & ~checked['eod_signal']
    checked['eod_only'] = compared & ~checked['noon_signal'] & checked['eod_signal']
    checked['noon_unknown'] = checked['eod_signal'] & ~checked['noon_ready']
    checked['eod_unknown'] = checked['noon_signal'] & ~checked['eod_ready']
    columns = ['eod_ready', 'eod_signal', 'noon_ready', 'noon_signal', 'both_ready',
               'both_signal', 'noon_only', 'eod_only', 'noon_unknown', 'eod_unknown']
    coverage = checked.groupby('date')[columns].sum().reset_index()
    coverage.insert(1, 'stocks', len(audit))
    timing_availability = pd.concat(
        [checked.groupby(['date', column], dropna=False).size().rename('stock_days').reset_index()
         .rename(columns={column: 'status'}).assign(metric=column)
         for column in ('am_source', 'am_quality', 'post_quality')], ignore_index=True)
    return (pd.concat(signal_candidates, ignore_index=True), pd.DataFrame(order_events),
            pd.DataFrame(return_rows), coverage, timing_availability, pd.DataFrame(source))


def equal_day(frame, column):
    return frame.groupby('signal_date')[column].mean().mean()


def summarize(outcomes):
    result = []
    for (method, horizon), group in outcomes.groupby(['method', 'horizon'], sort=False):
        for unit in ('all', 'lot', 'S'):
            rows = group if unit == 'all' else group.loc[group['unit'].eq(unit)]
            evaluated = rows.loc[rows['status'].eq('evaluated')]
            returns = evaluated['return_rate']
            result.append(dict(method=method, horizon=horizon, unit=unit, signals=len(rows),
                               with_entry=int(rows['status'].isin(['evaluated', 'endpoint_beyond_window', 'endpoint_price_missing']).sum()),
                               evaluated=len(evaluated), signal_days=evaluated['signal_date'].nunique(),
                               average=returns.mean(), equal_day=equal_day(evaluated, 'return_rate'),
                               median=returns.median(), win_rate=(returns > 0).mean() if len(returns) else np.nan))
    return pd.DataFrame(result)


def compare(outcomes):
    evaluated = outcomes.loc[outcomes['status'].eq('evaluated')]
    keys = ['ticker', 'signal_date', 'horizon']
    detail, totals = [], []
    for name, left, right in PAIRS:
        pair = evaluated.loc[evaluated['method'].eq(left)].merge(
            evaluated.loc[evaluated['method'].eq(right)], on=keys, suffixes=('_a', '_b'), validate='one_to_one')
        if not pair['date_limit_a'].eq(pair['date_limit_b']).all() or not np.allclose(pair['value_a'], pair['value_b']):
            raise ValueError('対応する取引の評価終点が揃っていません')
        pair['difference'] = pair['return_rate_a'] - pair['return_rate_b']
        pair['entry_price_change'] = pair['adjusted_fill_a'] / pair['adjusted_fill_b'] - 1
        pair['gap_band'] = pd.cut(pair['overnight_gap_a'], [-np.inf, 0, .01, .03, np.inf], right=False,
                                  labels=['下落', '0〜1%未満', '1〜3%未満', '3%以上'])
        pair['comparison'] = name
        detail.append(pair)
        for horizon in HORIZONS:
            horizon_rows = pair.loc[pair['horizon'].eq(horizon)]
            for unit in ('all', 'lot', 'S'):
                rows = horizon_rows if unit == 'all' else horizon_rows.loc[
                    horizon_rows['unit_a'].eq(unit) & horizon_rows['unit_b'].eq(unit)]
                for band in ('all', '下落', '0〜1%未満', '1〜3%未満', '3%以上'):
                    group = rows if band == 'all' else rows.loc[rows['gap_band'].eq(band)]
                    if not len(group) and band != 'all':
                        continue
                    totals.append(dict(comparison=name, a=left, b=right, horizon=horizon, unit=unit,
                                       gap_band=band, evaluated=len(group), signal_days=group['signal_date'].nunique(),
                                       a_equal_day=equal_day(group, 'return_rate_a'),
                                       b_equal_day=equal_day(group, 'return_rate_b'),
                                       difference_equal_day=equal_day(group, 'difference'),
                                       difference_average=group['difference'].mean(),
                                       entry_price_change_median=group['entry_price_change'].median(),
                                       better=int(group['difference'].gt(1e-12).sum()),
                                       worse=int(group['difference'].lt(-1e-12).sum())))
    return pd.DataFrame(totals), pd.concat(detail, ignore_index=True)


def cohort_summary(outcomes):
    same_time = outcomes.loc[outcomes['method'].isin(['noon_next_am', 'close_next_am'])
                             & outcomes['status'].eq('evaluated')]
    rows = []
    for (method, cohort, horizon), group in same_time.groupby(['method', 'cohort', 'horizon']):
        rows.append(dict(method=method, cohort=cohort, horizon=horizon, evaluated=len(group),
                         signal_days=group['signal_date'].nunique(),
                         equal_day=equal_day(group, 'return_rate'), mean=group['return_rate'].mean(),
                         median=group['return_rate'].median()))
    return pd.DataFrame(rows)


def reconciliation(orders, outcomes, summary, paired, daily, candidates):
    if orders.duplicated(['ticker', 'signal_date', 'method']).any() or not orders['quantity'].between(0, 100).all():
        raise ValueError('重複注文または購入上限外の株数があります')
    by_method = orders.groupby('method').size()
    for method in METHODS:
        if by_method[method.key] != daily[f'{method.signal}_signal'].sum():
            raise ValueError('注文数とシグナル件数が一致しません')
    if len(candidates) != (daily['noon_signal'] + daily['eod_signal'] - daily['both_signal']).sum():
        raise ValueError('銘柄日ごとのシグナルが一致しません')
    filled = orders.loc[orders['status'].eq('filled')]
    if not (filled['cost'] <= BUDGET + 1e-8).all():
        raise ValueError('購入枠以上の約定があります')
    for method in METHODS:
        rows = filled.loc[filled['method'].eq(method.key)]
        if (not rows.loc[rows['unit'].eq('lot'), 'price_kind'].eq(method.lot_price).all()
                or not rows.loc[rows['unit'].eq('S'), 'price_kind'].eq(method.s_price).all()):
            raise ValueError('約定時刻が方式と一致しません')
    evaluated = outcomes.loc[outcomes['status'].eq('evaluated')]
    if (not (evaluated['date_limit'] >= evaluated['entry_date']).all()
            or len(outcomes) != len(orders) * len(HORIZONS)
            or int(summary.loc[summary['unit'].eq('all'), 'evaluated'].sum()) != len(evaluated)):
        raise ValueError('評価日または評価件数が一致しません')
    unchanged = paired.loc[(paired['comparison'].eq('eight_am_order') &
                            paired['unit_a'].eq('lot') & paired['unit_b'].eq('lot')) |
                            paired['comparison'].eq('earlier_signal_common')]
    if not np.allclose(unchanged['difference'], 0., atol=1e-12, rtol=0.):
        raise ValueError('同じ寄付価格同士の損益率に差があります')
    return dict(candidates=len(candidates), orders=len(orders), filled=len(filled),
                outcomes=len(outcomes), evaluated=len(evaluated), matched=len(paired),
                calendar_days=len(daily), unchanged_returns=len(unchanged))


def pct(value):
    return f'{value:+.3%}' if pd.notna(value) else '—'


def pts(value):
    return f'{100*value:+.3f}pt' if pd.notna(value) else '—'


def write_report(path, inputs, summary, pairing, daily, cohorts, checks, elapsed):
    total = daily.sum(numeric_only=True)
    unit_label = {'all': '全体', 'lot': '100株', 'S': 'S株'}
    section = [
        '# 大引け・前引けの判定と買付時刻の比較',
        '',
        f"保存済み日足と5分足の対象一覧に共通する東証普通株{len(inputs.assets):,}銘柄。"
        f"{inputs.dates[0].date()}〜{inputs.dates[-1].date()}の{len(inputs.dates)}営業日をローカルで検証した。"
        '現行Anti 3/10（押し期間3本・交差許可）を使った。',
        '',
        '|方式|100株の買付|S株の買付|',
        '|---|---|---|',
    ]
    for method in METHODS:
        when = '翌営業日の' if method.entry_lag else '当日の'
        section.append(f'|{method.label}|{when}{PRICE_LABELS[method.lot_price]}|{when}{PRICE_LABELS[method.s_price]}|')
    section += [
        '', '## 主結果　シグナルの5営業日後',
        '',
        '手数料0%と売買各0.05%のスリッページを反映し、各シグナルの1・5・10営業日後の終値で評価した。'
        '日付均等平均は同日の候補を平均してから営業日を等しく重み付けした。'
        '買付が当日か翌日かで評価日が動かないよう、シグナル日を0日とした。',
        '',
        '|方式|区分|評価件数|日数|日付均等平均|取引平均|中央値|プラス割合|',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for method in METHODS:
        for row in summary.loc[summary['method'].eq(method.key) & summary['horizon'].eq(5)].itertuples():
            win = f'{row.win_rate:.1%}' if pd.notna(row.win_rate) else '—'
            section.append(f'|{method.label}|{unit_label[row.unit]}|{row.evaluated:,}|{row.signal_days}|'
                           f'{pct(row.equal_day)}|{pct(row.average)}|{pct(row.median)}|{win}|')
    section += [
        '', '上表の単純差には、方式ごとに変わる銘柄や約定可否の違いも含まれる。',
        '', '## 同じ銘柄・シグナル日に限った差',
        '',
        '|比較（左−右）|区分|対応件数|日付均等の損益率差|買値差の中央値（左÷右−1）|改善／悪化件数|',
        '|---|---|---:|---:|---:|---:|',
    ]
    for row in pairing.loc[pairing['horizon'].eq(5) & pairing['gap_band'].eq('all')].itertuples():
        section.append(f'|{LABELS[row.a]} − {LABELS[row.b]}|{unit_label[row.unit]}|{row.evaluated:,}|'
                       f'{pts(row.difference_equal_day)}|{pct(row.entry_price_change_median)}|'
                       f'{row.better:,}／{row.worse:,}|')
    section += [
        '',
        '②−③は同じ前引けシグナル、④−①は同じ大引けシグナルを使用する。'
        '③−①は両方でシグナルが出て買付が成立した場合、同じ翌朝寄付になることの照合。'
        '区分別の対応比較は両方で同じ売買単位のものを集計した。',
        '', '## 前引けに判定する影響',
        '',
        f"両時点で判定可能な銘柄日で、両方成立{int(total.both_signal):,}件、"
        f"前引けのみ{int(total.noon_only):,}件、大引けのみ{int(total.eod_only):,}件。"
        f"大引け成立で前引け判定不可{int(total.noon_unknown):,}件、"
        f"前引け成立で大引け判定不可{int(total.eod_unknown):,}件。",
        '',
        '|翌朝寄付で買う候補|評価件数|5営業日後の日付均等平均|取引平均|',
        '|---|---:|---:|---:|',
    ]
    category = {'both': '両方成立', 'noon_only': '前引けのみ', 'eod_only': '大引けのみ',
                'other_unavailable': '他方は判定不可'}
    for row in cohorts.loc[cohorts['horizon'].eq(5)].itertuples():
        section.append(f'|{LABELS[row.method]}・{category[row.cohort]}|{row.evaluated:,}|'
                       f'{pct(row.equal_day)}|{pct(row.mean)}|')
    section += [
        '', '## 翌朝のギャップ別に見た早期購入の影響', '',
        '判定日の調整終値から翌朝調整寄付までの変化。発注後に観測される区分で、売買条件には使用していない。',
        '',
        '|翌朝のギャップ|②−③の対応件数|日付均等の損益率差|買値差の中央値（②÷③−1）|',
        '|---|---:|---:|---:|',
    ]
    gaps = pairing.loc[pairing['comparison'].eq('earlier_fill') & pairing['horizon'].eq(5)
                       & pairing['unit'].eq('all') & ~pairing['gap_band'].eq('all')]
    for row in gaps.itertuples():
        section.append(f'|{row.gap_band}|{row.evaluated:,}|{pts(row.difference_equal_day)}|'
                       f'{pct(row.entry_price_change_median)}|')
    section += [
        '', '## 価格・注文条件と制約', '',
        '- 注文額は10万円。判定時点の価格に基づき100株を上限として整数株を発注する。'
        '買付日の株価単位に基準価格を接続し、約定価格で1銘柄の予算を超えた場合は試算上の見送りとした。',
        '- 前引けは11:30の補助行または11:25開始の終端足で近似した。'
        '日足の確定終値は前引け判定に使わず、後場寄付は12:30開始足の始値。'
        '後場寄付や大引けの実際の板寄せ・取扱可否までは再現していない。',
        '- 手数料とスリッページを反映した譲渡税前の独立取引。'
        '資金制約、再投資、損切り、出口B、実際の売却予約、現金配当の入金は含めず、配当等は調整価格へ反映した。',
        '- 両方の時刻を確認できる価格と評価終点が必要。'
        '欠損した後場寄付を後続足で補わず、32営業日の短期標本として扱う。'
        '後日固定した上場一覧による生存者バイアスを含む。',
        '',
        f"銘柄日シグナル{checks['candidates']:,}、方式別注文候補{checks['orders']:,}、"
        f"買付近似成立{checks['filled']:,}、期限別評価値{checks['evaluated']:,}、"
        f"対応比較{checks['matched']:,}を照合した。価格準備と主計算は{elapsed:.1f}秒。",
        '',
        '全期限と売買区分は [summary.csv](summary.csv)、対応差は [pair_summary.csv](pair_summary.csv)、'
        '時刻別の準備状況は [signal_coverage.csv](signal_coverage.csv) と [price_coverage.csv](price_coverage.csv)、'
        '見送り理由は [order_statuses.csv](order_statuses.csv) に保存した。',
        '',
    ]
    path.write_text('\n'.join(section), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--intraday-root', type=Path, default=ROOT/'artifacts'/'intraday-universe-20261113-01')
    parser.add_argument('--daily-root', type=Path, default=ROOT/'artifacts'/'swing-matched-20261115-02')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    inputs = load_entry_timing_inputs(args.intraday_root, args.daily_root)
    print(f'照合入力　普通株{len(inputs.assets):,}銘柄・{len(inputs.dates)}営業日', flush=True)
    candidates, orders, outcomes, daily, coverage, source = market_results(inputs)
    results = summarize(outcomes)
    pairing, detail = compare(outcomes)
    cohorts = cohort_summary(outcomes)
    checks = reconciliation(orders, outcomes, results, detail, daily, candidates)
    elapsed = time.perf_counter() - started
    for name, frame in {
        'summary': results, 'pair_summary': pairing, 'cohort_summary': cohorts,
        'signal_coverage': daily, 'price_coverage': coverage, 'input_sources': source,
        'order_statuses': orders.groupby(['method', 'unit', 'price_kind', 'status'], dropna=False)
        .size().rename('orders').reset_index(),
        'evaluation_statuses': outcomes.groupby(['method', 'unit', 'horizon', 'status'])
        .size().rename('orders').reset_index(),
    }.items():
        frame.to_csv(args.output/f'{name}.csv', index=False, encoding='utf-8-sig')
    for name, frame in {'signal_events': candidates, 'orders': orders, 'outcomes': outcomes, 'pairs': detail}.items():
        frame.to_parquet(args.output/f'{name}.parquet', index=False)
    write_report(args.output/'REPORT.md', inputs, results, pairing, daily, cohorts, checks, elapsed)
    write_json(args.output/'run.json', dict(
        initial_order_budget=BUDGET, slippage_one_way=SLIPPAGE, commission=0.0, horizons=HORIZONS,
        start=str(inputs.dates[0].date()), end=str(inputs.dates[-1].date()), stocks=len(inputs.assets),
        source=inputs.source,
        approved_request='どのタイミングで買っていたらどのように成績が変わっていたかを知りたい。検証して。',
        seconds=elapsed, checks=checks,
    ))
    print(json.dumps(checks, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
