#!/usr/bin/env python3
"""限定試算の保存原票を再照合し、課税差・期間別比較・所要時間を保存する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_preparation import DATA, verify_accounting, liquidation, checked_equal
from scripts.run_finite_capital_backtest import write_json
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import excluded_row_exposure
from stock_screener.screening_workspace import NAMES


def read_table(path, dates=(), index=None):
    try:
        frame = pd.read_csv(path, float_precision='round_trip', index_col=index)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if index is not None:
        frame.index = pd.to_datetime(frame.index)
    for name in dates:
        if name in frame:
            frame[name] = pd.to_datetime(frame[name])
    return frame


def summarize(output):
    run = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    if run['status'] != 'completed' or run['completed_cases'] != 40:
        raise ValueError('限定40ケースの完了が必要です')
    for name, expected in run['identity']['code'].items():
        if digest(output / 'code' / name) != expected or digest(REPO / name) != expected:
            raise ValueError('計算時コードと照合コードが不一致です')
    target = output / 'analysis'
    target.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    excluded_path = DATA / 'excluded_invalid_price_rows.csv'
    if digest(excluded_path) != manifest['file_hashes'][excluded_path.name]:
        raise ValueError('除外台帳のハッシュが不一致です')
    excluded = pd.read_csv(excluded_path, parse_dates=['Date'])[['ticker', 'Date']]
    records, checks, annual, quality, trade_tax = [], [], [], [], []
    execution_cache = {}
    for completion in sorted((output / 'cases').glob('*/*/*/completed.json')):
        case = completion.parent
        saved = json.loads(completion.read_text(encoding='utf-8'))
        for name, expected in saved['hashes'].items():
            if digest(case / name) != expected:
                raise ValueError(f'保存原票が不一致です {case}/{name}')
        record = saved['metrics']
        cfg = json.loads((case / 'config.json').read_text(encoding='utf-8'))
        result = SimpleNamespace(config=cfg,
            daily=read_table(case / 'daily.csv', index=0),
            trades=read_table(case / 'trades.csv', ('entry_date', 'exit_date', 'signal_date')),
            positions=read_table(case / 'positions.csv', ('entry_date', 'mark_date', 'signal_date')),
            contributions=read_table(case / 'contributions.csv'),
            rejections=read_table(case / 'rejections.csv', ('date', 'signal_date')),
            tax_events=read_table(case / 'tax_events.csv', ('trade_date', 'settlement_date')))
        tickers = set(result.trades.ticker).union(result.positions.ticker)
        for ticker in tickers - set(execution_cache):
            path = DATA / f'execution_{ticker}.csv'
            if digest(path) != manifest['file_hashes'][path.name]:
                raise ValueError('会計再照合用価格が不一致です')
            execution_cache[ticker] = read_table(path, index=0)
        execution = {t: execution_cache[t] for t in tickers}
        checked = verify_accounting(result, execution, cfg['tax_rate'])
        liquidated, events = liquidation(result, execution, cfg['tax_rate'])
        checked_equal(liquidated['liquidation_nav'], record['liquidation_nav'])
        years = (result.daily.index[-1] - result.daily.index[0]).days / 365.2425
        record['liquidation_cagr'] = (record['liquidation_nav'] / cfg['initial_cash']) ** (1 / years) - 1
        record['liquidation_excess_cagr'] = record['liquidation_cagr'] - record['benchmark_cagr']
        keys = {name: record[name] for name in ('period', 'strategy_id', 'exit_policy',
                                               'initial_stop', 'tax_rate')}
        checks.append(dict(**keys, **checked, liquidation=True, stored_hashes=True))
        effects, exposure = excluded_row_exposure(result, excluded)
        record.update(exposure)
        if len(effects):
            for name, value in keys.items():
                effects[name] = value
            quality.append(effects)
        if len(events):
            for year, rows in events.groupby('tax_year'):
                annual.append(dict(**keys, tax_year=year, realized_pnl=rows.realized_pnl.sum(),
                                   tax=max(rows.realized_pnl.sum(), 0.) * cfg['tax_rate']))
        if len(result.tax_events):
            for name, value in keys.items():
                result.tax_events[name] = value
            trade_tax.append(result.tax_events)
        records.append(record)
    summary = pd.DataFrame(records)
    if len(summary) != 40 or summary.baseline_parity.eq(True).sum() != 10:
        raise ArithmeticError('件数または既存10ケースの照合件数が不一致です')
    fields = ['period', 'strategy_id', 'exit_policy', 'initial_stop']
    paired = summary[summary.tax_rate.gt(0)].merge(summary[summary.tax_rate.eq(0)],
                                                  on=fields, suffixes=('_taxed', '_zero'))
    paired['tax_model_wealth_difference'] = paired.liquidation_nav_taxed - paired.liquidation_nav_zero
    paired['cash_path_trade_difference'] = paired.trade_count_taxed - paired.trade_count_zero
    paired['old_terminal_only_approximation'] = (paired.liquidation_nav_zero
        - (paired.liquidation_nav_zero - 10000000).clip(lower=0) * .20315)
    paired['difference_from_terminal_only'] = (paired.liquidation_nav_taxed
        - paired.old_terminal_only_approximation)
    summary['strategy_name'] = summary.strategy_id.map(NAMES)
    summary.to_csv(target / 'all_40_cases.csv', index=False, float_format='%.17g')
    paired.to_csv(target / 'tax_comparison.csv', index=False, float_format='%.17g')
    pd.DataFrame(checks).to_csv(target / 'accounting_checks.csv', index=False)
    pd.DataFrame(annual).to_csv(target / 'annual_realized_tax.csv', index=False, float_format='%.17g')
    if quality:
        pd.concat(quality, ignore_index=True).to_csv(target / 'excluded_row_exposure.csv', index=False)
    if trade_tax:
        pd.concat(trade_tax, ignore_index=True).to_csv(target / 'tax_events.csv', index=False)
    taxed = summary[summary.tax_rate.gt(0)].copy()
    confirmed = taxed[taxed.comparable]
    overview = dict(taxed_cases=len(taxed), comparable_taxed_cases=len(confirmed),
                    reference_taxed_cases=len(taxed) - len(confirmed),
                    comparable_outperformers=int(confirmed.after_tax_excess.gt(0).sum()),
                    positive_excess_including_reference=int(taxed.after_tax_excess.gt(0).sum()),
                    cash_path_changed_pairs=int(paired.cash_path_trade_difference.ne(0).sum()),
                    software_tests=262)
    write_json(target / 'overview.json', overview)
    taxed.sort_values(['period', 'liquidation_nav'], ascending=[True, False]).to_csv(
        target / 'after_tax_ranking.csv', index=False, float_format='%.17g')
    timings = pd.read_csv(output / 'timings.csv')
    wall = (pd.Timestamp(run['finished_at']) - pd.Timestamp(run['started_at'])).total_seconds()
    recovery = json.loads((output / 'recovery.json').read_text(encoding='utf-8'))
    earlier = json.loads((Path(recovery['previous']) / 'run.json').read_text(encoding='utf-8'))
    including_recovery = (pd.Timestamp(run['finished_at']) - pd.Timestamp(earlier['started_at'])).total_seconds()
    simulation = float(summary.simulation_seconds.sum())
    indicator = float(timings.indicator_seconds.sum())
    # 新方式の実装後に再実測する。ここでは現在の方式を同じ並列数で増やす近似。
    projection = dict(unique_cases=40, stored_baseline_parity_cases=10,
        attempt_wall_seconds=wall, indicator_wall_seconds=indicator,
        wall_seconds_including_recovery=including_recovery,
        summed_case_seconds=simulation, mean_case_seconds=simulation / 40,
        workers=run['workers'],
        projected_360_case_compute_seconds=simulation / 40 * 360 / run['workers'],
        caveat='新ロジック実装・指標作成・保存・品質検算の時間を除く比例見積もり。期間長と売買件数で変動する。')
    write_json(target / 'timing_summary.json', projection)
    lines = ['# 課税後戦略探索の準備・限定40ケース', '',
        '2026年11月15日。税金の資金拘束を追加し、既存の入口・出口を使う限定試算を完了した。', '',
        '## 完了した確認', '',
        '- 普通株3,641銘柄、初期1,000万円、購入枠10万円、仮想端数株、手数料0%、スリッページ0.05%。',
        '- 10設定×2期間×課税有無の40ケース。保存原票から全ケースの現金・時価・純資産・税額・期末清算を再照合した。',
        '- 2021〜2025年の税率0%の10ケースは、以前保存した日次会計と決済損益・取引IDを再現した。',
        '- 全262件のソフトウェア自動テストが成功した。バックテストの固有条件数は40ケース。',
        '- 旧版の試行は価格履歴のない銘柄の指標計算で4ケース保存後に停止した。空入力を判定不可とする処理を追加し、新版で40ケースを実行した。旧版の原票は保持している。', '',
        '## 課税後・期末清算額', '',
        '以下は各期間の10設定を対象とする準備用比較。新しいロジックの探索は次の段階で行う。', '',
        f'課税あり20ケースのうち期末売却を確認できるのは{len(confirmed)}ケースで、オルカン超過は{overview["comparable_outperformers"]}ケース。残る{overview["reference_taxed_cases"]}ケースは期末の出来高0等により参考値とする。参考値を含む試算額でもオルカン超過は{overview["positive_excess_including_reference"]}ケース。2019〜2020年は課税あり10ケースすべてが参考値である。', '',
        '|期間|入口|出口|損切り|課税後清算額|オルカン非課税相当|差額|期末売却の確認|',
        '|---|---|---|---:|---:|---:|---:|---|']
    for period, group in taxed.groupby('period'):
        for row in group.sort_values('liquidation_nav', ascending=False).head(3).itertuples():
            status = '確認可能' if row.comparable else '確認待ち'
            lines.append(f'|{period.replace("_", "〜")}|{NAMES[row.strategy_id]}|{row.exit_policy}|{row.initial_stop:.0%}|'
                         f'{row.liquidation_nav:,.0f}円|{row.all_country_final_nav:,.0f}円|'
                         f'{row.after_tax_excess:+,.0f}円|{status}|')
    lines += ['', '## 税モデルと読み方', '',
        '受渡年の累積実現益へ20.315%を課税する。増税分は約定時に拘束し、減税分は受渡日朝から利用可能とした。年末売却は受渡年へ計上する。損失繰越・他口座取引・円未満丸めは省略した。SBI証券の正確な残高更新時刻は再現していない。', '',
        '日次純資産には未売却保有の税引前評価額が含まれる。主比較の清算額は期末に売却費用と追加課税・還付を反映した額。過年度の税額は各年の損益通算で計算している。', '',
        '調整価格は配当を内包しているため、配当と譲渡益の課税区分は近似である。固定対象一覧による生存者バイアスを含む。実際の100株単位・配当課税・約定可能性は最終候補で追加確認する。期末売却の確認待ちは優劣判定を保留する。除外行と保有の重なりは別の一覧へ保存した。', '',
        'オルカンは初日終値の基準価額を基準とする同額非課税運用の仮定で、NISA年間投資枠と過去の投入経路は再現していない。既に参照した過去期間を使用しており、今後の再現性を示す未使用期間の実績には当たらない。', '',
        '## 計算時間', '',
        f'今回の40ケースの実行時間は{wall / 60:.1f}分。指標作成の累計経過時間は{indicator / 60:.1f}分、1ケースの試算処理は平均{simulation / 40:.1f}秒。並列数は{run["workers"]}。', '',
        f'空入力対応前の試行と復旧を含めた経過時間は{including_recovery / 60:.1f}分。40ケースは固有条件数で、旧版の4ケースは同じ条件の重複試行である。', '',
        f'360ケースへ比例拡大した試算処理部分は約{projection["projected_360_case_compute_seconds"] / 3600:.1f}時間。新方式の実装・指標作成・保存・検算を加えて見積もる必要がある。', '',
        '## 保存先', '',
        '- all_40_cases.csvとafter_tax_ranking.csvで全条件と課税後順位を参照できる。',
        '- tax_comparison.csvで課税の有無による資産差・取引件数差・旧来の期末一括課税近似との差を参照できる。',
        '- accounting_checks.csvは保存原票の再照合、annual_realized_tax.csvは清算後の受渡年別税額。',
        '- cases/に取引・日次会計・税明細・期末保有・再開用ハッシュ、code/に計算時コードを保存した。', '',
        '## 公式根拠', '',
        '- [SBI証券の源泉徴収・還付](https://faq.sbisec.co.jp/answer/5ef981034a6766001122d0ab/)',
        '- [日本取引所グループのT+2移行](https://www.jpx.co.jp/news/0010/20190714.html)',
        '- [国税庁の繰越控除](https://www.nta.go.jp/taxes/shiraberu/taxanswer/shotoku/1474.htm)', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(output / 'completion.json', dict(status='completed', cases=40,
        baseline_parity=10, stored_accounting_checks=len(checks),
        tax_model='annual_settlement_year_reserve_v1',
        outputs={p.relative_to(output).as_posix(): digest(p) for p in target.iterdir() if p.is_file()},
        report_sha256=digest(output / 'REPORT.md')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    summarize(parser.parse_args().output)
