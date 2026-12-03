#!/usr/bin/env python3
"""全市場分足560条件の保存原票を独立照合し、日本語の比較報告を保存する。"""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_intraday_universe import WINDOWS, close, finished_case
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.exploratory_data import digest
from stock_screener.intraday import STOPS
from stock_screener.linda_versions import VERSIONS
from stock_screener.market_research import write_json

NAMES = {key: value[0] for key, value in VERSIONS.items()} | {
    'minervini_screen_v1': 'ミネルヴィニ派生版',
    'rsi2_screen_v1': 'RSI2', 'rsi14_screen_v1': 'RSI14'}
LABELS = {'stock': '個別株', 'etf': 'ETF', 'full_session': '通常版',
          'morning_0900_0930': '朝9時30分手仕舞い版'}


def read_table(path, indexed=False):
    return pd.read_csv(path, index_col=0 if indexed else None, float_precision='round_trip')


def run(root, source, output, stops=STOPS):
    if not stops or len(set(stops)) != len(stops) or any(not 0 < stop < 1 for stop in stops):
        raise ValueError('損切り幅は重複のない0〜1の範囲の数値で指定してください')
    case_count = len(STRATEGIES) * 4 * len(WINDOWS) * 2 * len(stops)
    state = json.loads((source / 'run.json').read_text(encoding='utf-8'))
    if state['status'] != 'completed' or state['completed_cases'] != case_count:
        raise ValueError(f'全{case_count}条件の完了が必要です')
    base_identity = state['identity'].get('base', state['identity'])
    for name, expected in state.get('code_hashes', base_identity['code']).items():
        if digest(source / 'code' / name) != expected:
            raise ValueError(f'固定コードが不一致です {name}')
    for name, expected in base_identity['inputs'].items():
        if digest(root / name) != expected:
            raise ValueError(f'固定入力が不一致です {name}')
    summary = read_table(source / 'summary.csv')
    keys = ['asset_class', 'window', 'strategy_id', 'exit_policy', 'initial_stop']
    expected = {(a, w, s, p, stop) for a in ('stock', 'etf') for w in WINDOWS
                for s in STRATEGIES for p in 'ABCD' for stop in stops}
    if len(summary) != case_count or set(summary[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError(f'{case_count}条件の組合せが不一致です')
    checks, quality, open_positions = [], [], []
    evaluation = pd.read_csv(root / 'sessions.csv').Date.tolist()[5:]
    for row in summary.itertuples():
        key = {k: getattr(row, k) for k in keys}
        folder = source / row.asset_class / row.window / row.strategy_id / f'{row.exit_policy}_stop_{row.initial_stop:.3f}'
        record = finished_case(folder)
        if record is None:
            raise ValueError('保存条件が不足しています')
        config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        if config['commission'] != 0 or config['slippage'] != .0005:
            raise AssertionError('費用設定が不一致です')
        daily = read_table(folder / 'daily.csv', True)
        bars = read_table(folder / 'bars.csv', True)
        trades = read_table(folder / 'trades.csv')
        held = read_table(folder / 'positions.csv')
        contributions = read_table(folder / 'contributions.csv')
        events = read_table(folder / 'quality_events.csv')
        if daily.index.tolist() != evaluation[:len(daily)] or len(daily) != row.evaluated_sessions:
            raise AssertionError('評価営業日の保存が不一致です')
        close(bars.nav, bars.cash + bars.market_value)
        close(daily.nav, daily.cash + daily.market_value)
        close(daily.nav.iloc[-1], row.final_nav)
        close(config['initial_cash'] + trades.net_pnl.sum() + held.unrealized_pnl.sum(), row.final_nav)
        close(contributions.total_pnl.sum(), row.final_nav - config['initial_cash'])
        close(trades.costs.sum() + held.entry_costs.sum(), row.total_costs)
        close(row.max_drawdown, (bars.nav / bars.nav.cummax() - 1).min())
        close(row.total_return, row.final_nav / config['initial_cash'] - 1)
        if len(trades) != row.trade_count or len(events) != row.quality_event_count:
            raise AssertionError('取引・品質イベント件数が不一致です')
        if bars.cash.lt(-1e-6).any():
            raise ArithmeticError('現金が負になっています')
        if len(trades):
            entry, exit_time = pd.to_datetime(trades.entry_time), pd.to_datetime(trades.exit_time)
            signal = pd.to_datetime(trades.signal_bar_start)
            if not entry.eq(signal + pd.Timedelta(5, unit='min')).all() or not entry.dt.date.eq(exit_time.dt.date).all():
                raise AssertionError('注文時刻・日内決済が不一致です')
            cutoff = '09:30' if row.window == 'morning_0900_0930' else '15:30'
            if not exit_time.dt.strftime('%H:%M').le(cutoff).all():
                raise AssertionError('時間手仕舞い後の決済があります')
            close(trades.net_pnl, trades.quantity * trades.exit_price - trades.entry_cost)
            close(trades.net_return, trades.net_pnl / trades.entry_cost)
            close(trades.entry_cost, config['purchase_budget'])
            if held.empty:
                pnl = trades.net_pnl.groupby(exit_time.dt.strftime('%Y-%m-%d')).sum()
                close(daily.nav, config['initial_cash'] + pnl.reindex(daily.index, fill_value=0).cumsum())
        if bool(row.rank_eligible) != bool(row.evaluation_complete and len(events) == 0 and held.empty):
            raise AssertionError('参考成績の区分が不一致です')
        checks.append(dict(**key, passed=True, evaluated_sessions=len(daily), held_positions=len(held),
                           same_day_closed_trades=len(trades), quality_events=len(events)))
        if len(events):
            quality.append(events.assign(**key))
        if len(held):
            open_positions.append(held.assign(**key))
    output.mkdir(parents=True, exist_ok=False)
    summary.to_csv(output / 'all_conditions.csv', index=False, float_format='%.17g')
    pd.DataFrame(checks).to_csv(output / 'accounting_verification.csv', index=False)
    if quality:
        pd.concat(quality, ignore_index=True).to_csv(output / 'quality_impacts.csv', index=False)
    if open_positions:
        pd.concat(open_positions, ignore_index=True).to_csv(output / 'unclosed_positions.csv', index=False)
    coverage = read_table(source / 'signal_coverage.csv').groupby(['asset_class', 'strategy_id'])[
        ['evaluation_bars', 'ready_bars', 'buy_signal_bars']].sum().reset_index()
    coverage.to_csv(output / 'signal_coverage.csv', index=False)
    assets = pd.read_csv(root / 'prepared-proposed-03/assets.csv')
    included = assets.loc[assets.proposed_status.eq('include'), 'ticker']
    input_quality = pd.read_csv(root / 'quality-audit-01/asset_quality.csv')
    input_quality = input_quality.loc[input_quality.ticker.isin(included)].copy()
    removed = pd.read_csv(root / 'prepared-proposed-03/excluded_reference_bars.csv').ticker.value_counts()
    adjustment = input_quality.ticker.map(removed).fillna(0).astype(int)
    for column in ('valid_bars', 'evaluation_valid_bars', 'zero_volume_bars'):
        input_quality[column] -= adjustment
    input_quality['missing_or_invalid_bars'] += adjustment
    input_quality = input_quality.groupby('asset_class').agg(
        assets=('ticker', 'size'), valid_bars=('valid_bars', 'sum'),
        evaluation_valid_bars=('evaluation_valid_bars', 'sum'),
        missing_bars=('missing_or_invalid_bars', 'sum'), zero_volume_bars=('zero_volume_bars', 'sum')).reset_index()
    input_quality['missing_ratio'] = input_quality.missing_bars / (input_quality.valid_bars + input_quality.missing_bars)
    input_quality.to_csv(output / 'input_quality_by_asset_class.csv', index=False)
    statistics = []
    for (asset, window), group in summary.groupby(['asset_class', 'window']):
        complete = group[group.evaluation_complete]
        eligible = complete[complete.rank_eligible & complete.trade_count.gt(0)]
        statistics.append(dict(asset_class=asset, window=window, cases=len(group),
            complete_cases=len(complete), incomplete_cases=len(group)-len(complete),
            rank_eligible_traded_cases=len(eligible), zero_closed_trade_cases=int(group.trade_count.eq(0).sum()),
            positive_complete_cases=int(complete.total_return.gt(0).sum()),
            negative_complete_cases=int(complete.total_return.lt(0).sum())))
    pd.DataFrame(statistics).to_csv(output / 'group_statistics.csv', index=False)
    lines = ['# 全市場5分足デイトレ試算の独立照合と集計', '',
        f'普通株3,685銘柄・ETF442銘柄、2026年9月25日〜11月11日の32営業日。各区分の初期資金1,000万円、費用込み10万円枠、仮想端数株、片道手数料0%・成行スリッページ0.05%、税引前。7入口×4出口×{len(stops)}損切り×2時間帯×2区分の{case_count}条件。', '',
        f'保存済み全{case_count}条件の取引・日次と足ごとの資金会計・未決済評価・銘柄別寄与・費用を独立照合し、すべて一致した。確定足の次足注文と決済済み取引の日内手仕舞いも一致した。', '',
        '| 対象 | 時間帯 | 完走 | 未完走 | 比較可能な取引あり条件 | 決済0件 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for stat in statistics:
        lines.append(f"| {LABELS[stat['asset_class']]} | {LABELS[stat['window']]} | {stat['complete_cases']} | {stat['incomplete_cases']} | {stat['rank_eligible_traded_cases']} | {stat['zero_closed_trade_cases']} |")
    lines += ['', '取引数と平均損益は決済済み取引を対象にした。決済0件でも未決済の保有が残る条件があり、その保有と含み損益は別に保存している。', '']
    for (asset, window), group in summary.groupby(['asset_class', 'window']):
        lines += ['', f'## {LABELS[asset]}・{LABELS[window]}', '']
        for title, selected in [
            ('全期間を完走し品質条件を満たす取引あり条件', group[group.rank_eligible & group.trade_count.gt(0)]),
            ('全期間を完走した参考条件', group[group.evaluation_complete & ~group.rank_eligible & group.trade_count.gt(0)])]:
            lines += [f'### {title}', '']
            if selected.empty:
                lines += ['該当条件は0件。', '']
                continue
            selected = selected.sort_values('final_nav', ascending=False).head(10)
            lines += ['| 入口 | 出口 | 損切り | 期末資産 | 増減額 | 損益率 | 最大DD | 取引数 | 平均損益 |',
                      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
            for row in selected.itertuples():
                lines += [f'| {NAMES[row.strategy_id]} | {row.exit_policy} | {row.initial_stop:.1%} | {row.final_nav:,.0f}円 | {row.final_nav-10000000:+,.0f}円 | {row.total_return:.3%} | {row.max_drawdown:.3%} | {row.trade_count} | {row.average_net_pnl:,.0f}円 |']
            lines += ['']
        incomplete = group[~group.evaluation_complete]
        if len(incomplete):
            lines += [f'未完走は{len(incomplete)}条件。評価できた日数は{int(incomplete.evaluated_sessions.min())}〜{int(incomplete.evaluated_sessions.max())}営業日。終端価格不足の未決済保有が発生した日に停止した。停止時点の資産・日付・保有はall_conditions.csvとunclosed_positions.csvで確認できる。', '']
        complete = group[group.evaluation_complete]
        if len(complete):
            row = complete.iloc[0]
            for label, prefix in [('オルカン', 'all_country'), ('TOPIX連動ETF1306.T', 'topix_etf')]:
                change = row[f'{prefix}_benchmark_total_return']
                lines += [f'{label}は期末{10000000*(1+change):,.0f}円、損益率{change:.3%}。比較系列は評価開始日の終値・基準価額を1,000万円として規格化した。', '']
    lines += ['## 解釈と制約', '',
        '比較可能欄は全32営業日を完走し、保有中の欠損等が記録されず、実際に取引があった条件を数えた。参考条件は保有中の価格経路の欠損等を含む。未完走条件は評価期間が短くなるため、期末資産の同列比較とベンチマークを上回ったかの判定を保留する。', '',
        f'ミネルヴィニはRS参照1306.Tの有効価格が連続する区間の最長が194本で、252本高安を含む準備条件を満たせず、{case_count // len(STRATEGIES)}条件が判定機会0となる。RSI系にも準備不足があり、入口ごとの実際の判定可能数はsignal_coverage.csvに保存した。', '',
        '13足の旧単位等は承認された銘柄・時刻・値・元ハッシュに限定して欠損化した。3932.T・4762.Tの分割後単位と整合する参考足、原因未確定の538A.Tの参考足は保持した。12銘柄を全体から除外し、56企業行動の境界で指標を再準備した。原本、採否と一覧は入力準備フォルダに保存した。', '',
        '損切り・利確の成立を時間手仕舞いより先に処理する。同一足で両方に到達した場合は損切り優先。足内の約定順序はOHLCによる近似で、約定足の正の出来高も確認する。通常版の大引けは同日日足終値、朝版の9時30分は9時25分足終値を使う近似。', '',
        '固定した現在上場一覧による生存者・選択バイアス、32営業日の短期標本、無料Yahoo分足の欠損を含む。5分足への本数読み替えを評価した探索試算として参照する。従来20銘柄の試算とは銘柄数・費用・評価開始日が異なる。', '',
        '### 準備期間を含む採用入力の価格空行', '',
        '| 対象 | 銘柄数 | 有効価格足 | 価格空行等 | 空行率 | 有値の出来高0足 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in input_quality.itertuples():
        lines += [f'| {LABELS[row.asset_class]} | {row.assets:,} | {row.valid_bars:,} | {row.missing_bars:,} | {row.missing_ratio:.2%} | {row.zero_volume_bars:,} |']
    lines += ['', '価格空行等には約定がなかった時間帯、上場前の期間、配信欠損を区別できない足を含む。空行数を誤価格の確定件数として扱わない。13足の承認済み欠損化を反映し、原監査から採用銘柄だけを集計した。', '',
        '## 保存先と再開', '',
        f'all_conditions.csvに{case_count}条件の実数値、accounting_verification.csvに全条件の照合、quality_impacts.csvに保有中欠損等、unclosed_positions.csvに未決済保有を保存する。原票は{source.name}の資産区分・時間帯・入口・出口フォルダにある。各条件のcompleted.jsonで保存原票のハッシュを検証できる。', '',
        f'実行途中は同じ{state.get("runner_script", "scripts/run_intraday_universe_parallel.py")}と入力を使い、同じ出力先を指定して再開できる。入力・コード・カレンダー・ランタイムの変更があれば停止する。指標・条件の保存済みハッシュを照合して再開する。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(output / 'verification.json', dict(status='completed', cases=case_count, accounting_passed=True,
        source_run_sha256=digest(source / 'run.json'), source_summary_sha256=digest(source / 'summary.csv'),
        input_quality_source_sha256=digest(root / 'quality-audit-01/asset_quality.csv'),
        script_sha256=digest(Path(__file__)), output_hashes={p.name: digest(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps(statistics, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--stops', type=float, nargs='+', default=list(STOPS))
    args = parser.parse_args()
    run(Path(args.data), Path(args.source), Path(args.output), args.stops)
