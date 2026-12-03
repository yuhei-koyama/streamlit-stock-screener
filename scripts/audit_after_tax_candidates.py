#!/usr/bin/env python3
"""比較上位候補の原票を、保存済み株式分割・原価格・100株単位と照合する。"""
import argparse
import io
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_search import RAW
from scripts.run_finite_capital_backtest import write_json
from scripts.summarize_after_tax_preparation import read_table
from stock_screener.exploratory_data import digest


def source_info(ticker, expected):
    path = RAW / 'cache' / f'{ticker}.json'
    if digest(path) != expected:
        raise ValueError('候補診断の取得原本が不一致です')
    data = json.loads(path.read_text(encoding='utf-8'))['chart']['result'][0]
    dates = pd.to_datetime(data['timestamp'], unit='s', utc=True).tz_convert('Asia/Tokyo').tz_localize(None).normalize()
    prices = pd.DataFrame(data['indicators']['quote'][0], index=dates)
    prices['adjusted'] = data['indicators']['adjclose'][0]['adjclose']
    events = data.get('events', {})
    splits = {}
    for event in events.get('splits', {}).values():
        date = pd.Timestamp(event['date'], unit='s', tz='UTC').tz_convert('Asia/Tokyo').normalize().tz_localize(None)
        splits[date] = float(event['numerator']) / float(event['denominator'])
    dividends = []
    for event in events.get('dividends', {}).values():
        date = pd.Timestamp(event['date'], unit='s', tz='UTC').tz_convert('Asia/Tokyo').normalize().tz_localize(None)
        dividends.append((date, float(event['amount'])))
    return prices, splits, sorted(dividends)


def audit(output):
    target = output / 'candidate-audit'
    target.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    summary = pd.read_csv(output / 'analysis/all_conditions.csv', float_precision='round_trip')
    selection = json.loads((output / 'selection.json').read_text(encoding='utf-8'))['selected']
    full = summary[summary.period.eq('2019_2025') & summary.comparable]
    chosen = sorted(set(selection).union(full.nlargest(3, 'liquidation_nav').setting_id))
    source_hashes = json.loads((output / 'input-verification.json').read_text(encoding='utf-8'))['raw_response_hashes']
    collection = json.loads((RAW / 'collection.json').read_text(encoding='utf-8'))['assets']
    cache, sources, rows, totals = {}, {}, [], []
    for name in chosen:
        case = output / 'cases/2019_2025' / name
        trades = read_table(case / 'trades.csv', ('entry_date', 'exit_date', 'signal_date'))
        opened = read_table(case / 'positions.csv', ('entry_date', 'signal_date'))
        opened['exit_date'] = pd.Timestamp('2025-12-30')
        positions = pd.concat([trades, opened], ignore_index=True)
        cfg = json.loads((case / 'config.json').read_text(encoding='utf-8'))
        for position in positions.itertuples():
            ticker = position.ticker
            if ticker not in cache:
                native, splits, dividends = source_info(ticker, source_hashes[ticker])
                asof = pd.Timestamp(collection[ticker]['retrieved_at']).tz_convert('Asia/Tokyo').normalize().tz_localize(None)
                local = REPO / 'outputs/screener/prices' / f'{ticker}.csv'
                metadata = local.with_suffix('.json')
                available = local.exists() and metadata.exists()
                status = '2026年企業行動の保存情報不足'
                if available:
                    meta = json.loads(metadata.read_text(encoding='utf-8'))
                    if digest(local) != meta.get('price_sha256'):
                        raise ValueError('検索保存価格の取得記録が不一致です')
                    frame = pd.read_csv(io.BytesIO(local.read_bytes()), index_col=0, parse_dates=True,
                                        float_precision='round_trip')
                    if ('Stock Splits' in frame and pd.Timestamp(meta['start']) <= pd.Timestamp('2026-01-01')
                            and pd.Timestamp(meta['end']) > asof):
                        for date, ratio in frame.loc['2026-01-01':, 'Stock Splits'].items():
                            if ratio > 0 and date <= asof:
                                splits[date] = float(ratio)
                        later = frame.loc[(frame.index > asof) & frame['Stock Splits'].gt(0), 'Stock Splits'].prod()
                        overlap = native.index.intersection(frame.index)
                        compare = pd.DataFrame(dict(old=native.close.reindex(overlap),
                                                     new=frame.Close.reindex(overlap))).dropna().tail(20)
                        connected = (len(compare) >= 5 and np.allclose(compare.old / later, compare.new,
                                                                      rtol=1e-4, atol=1e-5))
                        status = '価格単位の接続確認' if connected else '取得日間の価格単位接続を確認待ち'
                    sources[ticker] = dict(raw_sha256=source_hashes[ticker], cached_sha256=digest(local),
                        metadata_sha256=digest(metadata), raw_asof=str(asof), status=status)
                else:
                    sources[ticker] = dict(raw_sha256=source_hashes[ticker], raw_asof=str(asof), status=status)
                cache[ticker] = (native, splits, dividends, asof, status)
            native, splits, dividends, asof, status = cache[ticker]
            record = dict(setting_id=name, ticker=ticker, trade_id=position.trade_id,
                entry_date=position.entry_date, exit_date=position.exit_date,
                entry_budget=position.entry_cost, unit_status=status)
            if status == '価格単位の接続確認' and position.entry_date in native.index:
                future_factor = np.prod([ratio for date, ratio in splits.items() if position.entry_date < date <= asof])
                nominal_open = native.loc[position.entry_date, 'open'] * future_factor
                lot_cost = nominal_open * 100 * (1 + cfg['slippage']) * (1 + cfg['commission'])
                lots = int(np.floor(position.entry_cost / lot_cost + 1e-12))
                entry_factor = native.loc[position.entry_date, 'adjusted'] / native.loc[position.entry_date, 'close']
                normalized_quantity = position.quantity * entry_factor
                gross_dividends = normalized_quantity * sum(amount for date, amount in dividends
                    if position.entry_date < date <= position.exit_date)
                record.update(nominal_open=nominal_open, minimum_100_share_cost=lot_cost,
                    affordable_lots=lots, budget_use_ratio=lots * lot_cost / position.entry_cost,
                    historical_lot_100_assumption=True, gross_dividend_diagnostic=gross_dividends,
                    closed_trade_pnl=getattr(position, 'net_pnl', np.nan))
            rows.append(record)
        current = pd.DataFrame([r for r in rows if r['setting_id'] == name])
        valid = current[current.unit_status.eq('価格単位の接続確認')]
        impossible = valid[valid.affordable_lots.eq(0)] if 'affordable_lots' in valid else valid.iloc[:0]
        totals.append(dict(setting_id=name, entries=len(current), unit_connected=len(valid),
            pending_unit_entries=len(current) - len(valid),
            below_100_share_budget=len(impossible),
            average_budget_use_ratio=float(valid.budget_use_ratio.mean()) if len(valid) else None,
            gross_dividend_diagnostic=float(valid.gross_dividend_diagnostic.sum()) if len(valid) else None))
    pd.DataFrame(rows).to_csv(target / 'entry_lot_and_dividend_diagnostics.csv', index=False, float_format='%.17g')
    pd.DataFrame(totals).to_csv(target / 'candidate_summary.csv', index=False, float_format='%.17g')
    write_json(target / 'sources.json', sources)
    lines = ['# 比較上位候補の売買単位・配当内包の追加診断', '',
        '感応度を含む連続運用上位3件と感応度採用候補を対象に、保存済み原本・株式分割・検索用価格を照合した。', '',
        '|設定|購入件数|価格単位の接続確認|100株予算不足|単位確認待ち|予算使用率平均|',
        '|---|---:|---:|---:|---:|---:|']
    for row in totals:
        ratio = f'{row["average_budget_use_ratio"]:.1%}' if row['average_budget_use_ratio'] is not None else '確認待ち'
        lines.append(f'|{row["setting_id"]}|{row["entries"]}|{row["unit_connected"]}|'
                     f'{row["below_100_share_budget"]}|{row["pending_unit_entries"]}|{ratio}|')
    lines += ['', '## 算出方法と適用範囲', '',
        'Yahooの保存済みCloseは後年の株式分割を反映した単位なので、原本期間内の分割と2026年の保存済み企業行動を接続し、購入日の価格単位を復元した。原本取得日以後の分割は検索保存価格との単位照合に使う。各株の売買単位は100株とする仮定で診断した。', '',
        '100株予算不足は、元の購入予算から1単位を買えない取引。予算使用率は端数を切り捨てた購入額÷元の予算。東証の内国株式は2018年10月に100株単位へ統一されている。丸めた数量での資金会計・銘柄入替の再試算は採用前に確認する。[日本取引所グループの売買単位](https://www.jpx.co.jp/equities/trading/domestic/03.html)', '',
        '保有中の配当相当額は、購入時の原価格と調整価格の比率から換算した数量と、原本の配当イベントで診断した。再投資を省略した概算で、課税による買付余力・支払日・損益通算の再現には追加計算が必要となる。現行モデルの調整価格には配当が含まれるため、譲渡益への組込分と配当課税を組み替えて評価する必要がある。', '',
        '価格単位の接続を確認できない取引は明細へ残した。今回の診断は保存済み取引と原本を参照した。価格補正・再取得・実売買単位での追加試算が必要となる場合は、その対象と条件を提示する。', '']
    (target / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(target / 'completed.json', dict(status='completed', candidates=len(totals),
        hashes={p.name: digest(p) for p in target.iterdir() if p.name != 'completed.json'}))
    completion = json.loads((output / 'completion.json').read_text(encoding='utf-8'))
    for name, expected in completion['output_hashes'].items():
        if digest(output / name) != expected:
            raise ValueError('集計済み出力のハッシュが不一致です')
    full = summary[summary.period.eq('2019_2025')]
    confirmed = full[full.comparable]
    new = full[~full.baseline]
    fields = ['setting_id', 'label', 'liquidation_nav', 'liquidation_cagr', 'after_tax_excess',
              'liquidation_max_drawdown', 'comparable', 'held_missing_price_rows']
    def best(frame):
        if frame.empty:
            return None
        return json.loads(frame.nlargest(1, 'liquidation_nav')[fields].to_json(orient='records'))[0]
    periods = []
    for period, group in summary.groupby('period'):
        available = group[group.comparable]
        periods.append(dict(period=period, settings=len(group), comparable=len(available),
            reference=len(group) - len(available), outperformers=int(available.after_tax_excess.gt(0).sum()),
            all_country_final_nav=float(group.all_country_final_nav.iloc[0])))
    now = pd.Timestamp.now(tz='Asia/Tokyo')
    final = dict(finalized_at=now.isoformat(), cases=len(summary), full_period_settings=len(full),
        comparable_full_period_settings=len(confirmed), reference_full_period_settings=len(full) - len(confirmed),
        full_period_outperformers=int(confirmed.after_tax_excess.gt(0).sum()),
        full_period_positive_excess_including_reference=int(full.after_tax_excess.gt(0).sum()),
        all_country_full_period_nav=float(full.all_country_final_nav.iloc[0]),
        best_confirmed=best(confirmed), best_new_confirmed=best(new[new.comparable]),
        best_trial_including_reference=best(full), best_new_trial_including_reference=best(new),
        periods=periods, unit_audit_candidates=len(totals))
    write_json(output / 'final_summary.json', final)
    report_path = output / 'REPORT.md'
    report = report_path.read_text(encoding='utf-8')
    if '## 最終確認の結果' in report:
        before, rest = report.split('## 最終確認の結果', 1)
        report = before + '## 期間別の比較' + rest.split('## 期間別の比較', 1)[1]
    outcome = ['## 最終確認の結果', '', f'{now:%Y年%m月%d日 %H:%M}（日本時間）に最終確認を完了した。', '',
        f'2019〜2025年の連続運用{len(full)}設定のうち、価格経路・期末売却の確認可能は{len(confirmed)}設定、'
        f'参考値は{len(full) - len(confirmed)}設定。課税後のオルカン超過は{final["full_period_outperformers"]}設定。'
        f'参考値を含めた試算額でも超過は{final["full_period_positive_excess_including_reference"]}設定。', '',
        '感応度を含む各期間の全条件を集計した。', '',
        '|期間|全設定|確認可能|参考値|課税後オルカン超過|',
        '|---|---:|---:|---:|---:|']
    for item in periods:
        outcome.append(f'|{item["period"].replace("_", "〜")}|{item["settings"]}|{item["comparable"]}|'
                       f'{item["reference"]}|{item["outperformers"]}|')
    outcome += ['', '以下の主順位は基本48設定と既存10設定を対象とする。感応度を含む全順位はanalysis/all_rankings_with_all_country.csvへ保存した。', '']
    report = report.replace('## 期間別の比較', '\n'.join(outcome) + '\n## 期間別の比較', 1)
    section = '## 売買単位・配当内包の追加診断'
    report = report.split(section, 1)[0].rstrip()
    report += '\n\n' + section + '\n\n'
    report += (f'比較上位{len(totals)}候補の購入価格単位を保存済み企業行動と照合した。'
               '100株単位では元の予算から購入できない取引があり、数量を丸めた運用での再確認が必要となる。'
               '保有中の配当相当額も診断した。詳細は[candidate-audit/REPORT.md](candidate-audit/REPORT.md)と明細CSVに保存した。\n')
    report_path.write_text(report, encoding='utf-8')
    completion.update(finalized_at=now.isoformat(), candidate_audit_sha256=digest(target / 'completed.json'),
                      final_summary_sha256=digest(output / 'final_summary.json'),
                      report_sha256=digest(report_path))
    write_json(output / 'completion.json', completion)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output)
