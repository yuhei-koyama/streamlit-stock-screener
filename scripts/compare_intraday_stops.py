#!/usr/bin/env python3
"""追加336条件を独立照合し、既存560条件との損切り幅比較を保存する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_intraday_universe import finished_case
from scripts.run_intraday_wide_stops import WIDE_STOPS
from scripts.summarize_intraday_universe import LABELS, NAMES, run as verify_conditions
from stock_screener.exploratory_data import digest
from stock_screener.market_research import write_json

KEYS = ['asset_class', 'window', 'strategy_id', 'exit_policy']


def trade_diagnostics(folder, row):
    path = folder / row.asset_class / row.window / row.strategy_id / f'{row.exit_policy}_stop_{row.initial_stop:.3f}'
    finished_case(path)
    trades = pd.read_csv(path / 'trades.csv', float_precision='round_trip')
    losses = trades.loc[trades.net_pnl.lt(0), 'net_pnl']
    stops = trades.exit_reason.isin(['stop', 'gap_stop'])
    return dict(**{key: getattr(row, key) for key in KEYS}, initial_stop=row.initial_stop,
        closed_trade_count=len(trades), stop_exit_count=int(stops.sum()),
        losing_stop_exit_count=int((stops & trades.net_pnl.lt(0)).sum()),
        stop_exit_ratio=float(stops.mean()) if len(trades) else None,
        losing_trade_count=len(losses), average_loss_amount=float(-losses.mean()) if len(losses) else None,
        average_stop_net_pnl=float(trades.loc[stops, 'net_pnl'].mean()) if stops.any() else None)


def choose_baseline(frame):
    complete = frame.loc[frame.evaluation_complete]
    observed = complete.loc[complete.rank_eligible & complete.trade_count.gt(0)]
    selection = observed if len(observed) else complete
    if selection.empty:
        return None
    return selection.sort_values(['final_nav', 'initial_stop'], ascending=[False, True]).iloc[0]


def comparison_rows(previous, added):
    comparisons = []
    for key, group in added.groupby(KEYS):
        mask = pd.Series(True, index=previous.index)
        for name, value in zip(KEYS, key):
            mask &= previous[name].eq(value)
        baseline = choose_baseline(previous.loc[mask])
        for row in group.itertuples():
            values = dict(**{name: getattr(row, name) for name in KEYS}, initial_stop=row.initial_stop,
                final_nav=row.final_nav, total_return=row.total_return, max_drawdown=row.max_drawdown,
                stop_exit_count=row.stop_exit_count, average_loss_amount=row.average_loss_amount,
                losing_stop_exit_count=row.losing_stop_exit_count,
                trade_count=row.trade_count, evaluated_sessions=row.evaluated_sessions,
                rank_eligible=bool(row.rank_eligible), evaluation_complete=bool(row.evaluation_complete))
            values.update(baseline_stop=None, baseline_final_nav=None, baseline_max_drawdown=None,
                          baseline_stop_exit_count=None, baseline_average_loss_amount=None,
                          asset_change_difference=None, max_drawdown_change=None)
            if baseline is not None:
                values.update(baseline_stop=float(baseline.initial_stop), baseline_final_nav=float(baseline.final_nav),
                    baseline_max_drawdown=float(baseline.max_drawdown), baseline_stop_exit_count=int(baseline.stop_exit_count),
                    baseline_average_loss_amount=baseline.average_loss_amount)
            if not row.evaluation_complete or baseline is None:
                status = 'incomplete_or_no_full_period_baseline'
            elif row.trade_count == 0 or baseline.trade_count == 0:
                status = 'no_closed_trades'
            else:
                status = 'comparable_observed_paths' if row.rank_eligible and baseline.rank_eligible else 'reference_missing_paths'
                values.update(asset_change_difference=float(row.final_nav-baseline.final_nav),
                              max_drawdown_change=float(row.max_drawdown-baseline.max_drawdown))
            comparisons.append(dict(**values, comparison_status=status))
    return pd.DataFrame(comparisons)


def run(root, baseline, added, output):
    baseline_proof = json.loads((root / 'primary-analysis-02/verification.json').read_text(encoding='utf-8'))
    if digest(baseline / 'run.json') != baseline_proof['source_run_sha256'] or digest(baseline / 'summary.csv') != baseline_proof['source_summary_sha256']:
        raise ValueError('既存560条件の独立照合記録が不一致です')
    output.mkdir(parents=True, exist_ok=True)
    conditions = output / 'conditions'
    if not conditions.exists():
        verify_conditions(root, added, conditions, WIDE_STOPS)
    proof = json.loads((conditions / 'verification.json').read_text(encoding='utf-8'))
    if proof['source_run_sha256'] != digest(added / 'run.json') or proof['script_sha256'] != digest(REPO / 'scripts/summarize_intraday_universe.py'):
        raise ValueError('追加条件の独立照合の入力・コードが不一致です')
    for name, expected in proof['output_hashes'].items():
        if digest(conditions / name) != expected:
            raise ValueError(f'独立照合保存物が不一致です {name}')
    previous = pd.read_csv(baseline / 'summary.csv', float_precision='round_trip')
    extra = pd.read_csv(added / 'summary.csv', float_precision='round_trip')
    diagnostics = []
    for folder, frame in [(baseline, previous), (added, extra)]:
        for row in frame.itertuples():
            diagnostics.append(trade_diagnostics(folder, row))
    diagnostic_frame = pd.DataFrame(diagnostics)
    combined = pd.concat([previous.assign(run_group='existing'), extra.assign(run_group='wide')], ignore_index=True)
    combined = combined.merge(diagnostic_frame, on=KEYS+['initial_stop'], validate='one_to_one')
    combined.to_csv(output / 'all_896_conditions.csv', index=False, float_format='%.17g')
    diagnostic_frame.to_csv(output / 'trade_diagnostics.csv', index=False, float_format='%.17g')
    paired = comparison_rows(combined.loc[combined.run_group.eq('existing')], combined.loc[combined.run_group.eq('wide')])
    paired.to_csv(output / 'paired_comparison.csv', index=False, float_format='%.17g')
    observed = paired.loc[paired.comparison_status.eq('comparable_observed_paths')]
    improved = observed.loc[observed.asset_change_difference.gt(.01)]
    worsened = observed.loc[observed.asset_change_difference.lt(-.01)]
    lines = ['# デイトレ損切り幅1.5・2・3%の追加比較', '',
        '普通株3,685銘柄・ETF442銘柄、2026年9月25日〜11月11日の32営業日。各区分初期1,000万円、購入枠10万円、手数料0%・成行スリッページ0.05%、税引前。既存0.3・0.5・0.8・1・1.2%の560条件に、1.5・2・3%の336条件を追加した。', '',
        f'追加336条件の保存原票から資金会計・費用・含み損益を独立照合してすべて一致した。32営業日を完走した条件は{int(extra.evaluation_complete.sum())}、終端価格不足の途中停止は{int((~extra.evaluation_complete).sum())}条件だった。', '',
        f'同じ資産区分・時間帯・入口・出口の既存条件で、完走・価格経路品質・決済ありを満たす期末資産最高の設定を比較基準にした。追加設定との両方がこの品質条件を満たす比較は{len(observed)}件で、資産増加額が改善した設定は{len(improved)}件、悪化した設定は{len(worsened)}件、差が1銭以内の設定は{len(observed)-len(improved)-len(worsened)}件だった。', '',
        '基準設定は過去の結果から選択した探索上の比較対象。価格経路欠損を含む比較は参考として区分した。途中停止や期間不一致の場合は資産額の差による優劣判定を保留した。', '',
        '## ETF朝限定・Anti 7/4/10・出口Aの幅別成績', '',
        '| 損切り幅 | 資産増減 | 最大DD | 決済件数 | 損失ストップ件数 | 平均損失額 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: |']
    example = combined.loc[combined.asset_class.eq('etf') & combined.window.eq('morning_0900_0930')
        & combined.strategy_id.eq('lbr_anti_stochastic_v1') & combined.exit_policy.eq('A')].sort_values('initial_stop')
    for row in example.itertuples():
        loss = f'{row.average_loss_amount:,.0f}円' if pd.notna(row.average_loss_amount) else '該当なし'
        lines.append(f'| {row.initial_stop:.1%} | {row.final_nav-10000000:+,.0f}円 | {row.max_drawdown:.3%} | {row.trade_count} | {row.losing_stop_exit_count} | {loss} |')
    lines += ['', '## 比較可能な追加条件の上位', '',
        '| 対象 | 時間帯 | 入口 | 出口 | 損切り幅 | 資産増減 | 既存最高との差 | 最大DD |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for row in observed.sort_values('final_nav', ascending=False).head(15).itertuples():
        lines.append(f'| {LABELS[row.asset_class]} | {LABELS[row.window]} | {NAMES[row.strategy_id]} | {row.exit_policy} | {row.initial_stop:.1%} | {row.final_nav-10000000:+,.0f}円 | {row.asset_change_difference:+,.0f}円 | {row.max_drawdown:.3%} |')
    if observed.empty:
        lines.append('| 該当条件0件 | | | | | | | |')
    lines += ['', '## 運用条件と解釈', '',
        '初期損切り幅を1.5・2・3%として計算した。出口C/Dの切り上げ基準幅は0.5%、初期利確幅は1.5%。出口Cは固定利確、出口Dは利確も段階更新する。購入金額10万円による資金配分、入口、時間手仕舞い、欠損規則は承認済み設定を使用した。', '',
        'stop_exit_countはexit_reasonがstopまたはgap_stopの全ストップ決済件数。losing_stop_exit_countと表の損失ストップ件数は、そのうち費用込み損益が負の件数。切り上げ後に利益となったストップ決済も区別できる。平均損失額は費用込み決済損益が負の取引の平均絶対額。決済0件でも未決済保有がある場合がある。', '',
        'all_896_conditions.csvに既存と追加の全数値、trade_diagnostics.csvに幅別の損切り件数と平均損失、paired_comparison.csvに既存最高との比較を保存した。追加条件の独立照合・欠損影響・未決済保有・判定機会はconditions/に保存した。原票と固定コードは追加実行フォルダに保存した。', '',
        '32営業日の短期標本、固定上場一覧による生存者・選択バイアス、多数設定からの選択、分足価格経路の欠損と約定近似を含む。5分足への既存ロジックの本数読み替えを対象にした探索試算として参照する。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    code = output / 'code'
    code.mkdir(exist_ok=True)
    for name in ('compare_intraday_stops.py', 'summarize_intraday_universe.py'):
        shutil.copy2(REPO / 'scripts' / name, code / name)
    write_json(output / 'verification.json', dict(status='completed', additional_cases=336, total_cases=896,
        accounting_passed=True, comparable_pairs=len(observed), improved_pairs=len(improved), worsened_pairs=len(worsened),
        baseline_run_sha256=digest(baseline / 'run.json'), added_run_sha256=digest(added / 'run.json'),
        output_hashes={p.relative_to(output).as_posix(): digest(p) for p in output.rglob('*') if p.is_file() and p != output / 'verification.json'}))
    print(f'追加336条件の独立照合と全896条件の比較保存が完了。比較可能{len(observed)}件、改善{len(improved)}件。', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--added', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run(Path(args.data), Path(args.baseline), Path(args.added), Path(args.output))
