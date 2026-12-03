"""照合済みのAnti 3/10買いシグナル改造結果を日本語で保存する。"""

import argparse
from itertools import product
import json
import math
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_and_swing_capital import PERIODS


DEFAULT_OUTPUT = ROOT / 'artifacts/anti-entry-variants-20261127-01'
CONTINUOUS = '2019_2025'
LABELS = {
    'baseline': '現行版',
    'ratio': '比率版',
    'relative': 'TOPIX相対価格版',
    'confirmation': '上抜け確認版',
    'all_country': 'オルカン非課税相当',
}
STRATEGIES = tuple(label for label in LABELS if label != 'all_country')


def table(headings, rows):
    output = ['| ' + ' | '.join(headings) + ' |', '| ' + ' | '.join(['---'] * len(headings)) + ' |']
    output.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return output


def load_grid(output, name, settings):
    rows = pd.read_csv(output / name, float_precision='round_trip')
    actual = set(zip(rows.period, rows.setting_id))
    expected = set(product(PERIODS, settings))
    if actual != expected or len(rows) != len(expected):
        raise ValueError(f'期間・設定の件数が一致しません {name}')
    return rows.set_index(['period', 'setting_id'])


def yen(value):
    return f'{value:,.0f}円'


def difference(value):
    return f'{value:+,.0f}円'


def advantages(summary, funds):
    continuous = summary.loc[CONTINUOUS]
    baseline = continuous.loc['baseline']
    variants = continuous.drop(index='baseline')
    fund = funds.loc[(CONTINUOUS, 'all_country')]
    best_id = variants.liquidation_nav.idxmax()
    best = variants.loc[best_id]
    beat_baseline = variants.index[variants.liquidation_nav.gt(baseline.liquidation_nav)]
    beat_fund = variants.index[variants.liquidation_nav.gt(fund.liquidation_nav)]
    better_drawdown = variants.index[variants.liquidation_max_drawdown.gt(baseline.liquidation_max_drawdown)]
    return [
        f'連続2019〜2025年で現行版より期末資産が増えた改造案は{len(beat_baseline)}/3、'
        f'オルカン非課税相当を上回った案は{len(beat_fund)}/3、'
        f'清算最大下落率が小さくなった案は{len(better_drawdown)}/3だった。',
        '',
        f'改造案の中で期末資産が最大の{LABELS[best_id]}は{yen(best.liquidation_nav)}'
        f'（年率{best.liquidation_cagr:.2%}、清算最大下落率{best.liquidation_max_drawdown:.2%}）。'
        f'現行版は{yen(baseline.liquidation_nav)}、同額オルカンは{yen(fund.liquidation_nav)}。'
        f'同案の現行比は{difference(best.liquidation_nav - baseline.liquidation_nav)}、'
        f'オルカン比は{difference(best.liquidation_nav - fund.liquidation_nav)}。',
    ]


def performance_rows(period, summary, funds):
    baseline = summary.loc[(period, 'baseline')].liquidation_nav
    fund = funds.loc[(period, 'all_country')]
    for setting in STRATEGIES:
        row = summary.loc[(period, setting)]
        yield [
            LABELS[setting], yen(row.liquidation_nav), f'{row.liquidation_cagr:.2%}',
            f'{row.liquidation_max_drawdown:.2%}', f'{row.purchases:,d}', f'{row.trade_count:,d}',
            f'{row.average_invested_ratio:.2%}', difference(row.liquidation_nav - baseline),
            difference(row.liquidation_nav - fund.liquidation_nav), row.quality_status,
        ]
    yield [LABELS['all_country'], yen(fund.liquidation_nav), f'{fund.liquidation_cagr:.2%}',
           f'{fund.liquidation_max_drawdown:.2%}', '—', '—', '—',
           difference(fund.liquidation_nav - baseline), '基準', '基準価額比較']


def independent_rows(summary, funds):
    independent = [period for period in PERIODS if period != CONTINUOUS]
    for setting in STRATEGIES[1:]:
        wealth = [summary.loc[(period, setting)].liquidation_nav for period in independent]
        wealth_above_baseline = sum(value > summary.loc[(period, 'baseline')].liquidation_nav
                                    for period, value in zip(independent, wealth))
        wealth_above_fund = sum(value > funds.loc[(period, 'all_country')].liquidation_nav
                                for period, value in zip(independent, wealth))
        lower_drawdown = sum(summary.loc[(period, setting)].liquidation_max_drawdown
                             > summary.loc[(period, 'baseline')].liquidation_max_drawdown
                             for period in independent)
        yield [LABELS[setting], f'{wealth_above_baseline}/3', f'{wealth_above_fund}/3', f'{lower_drawdown}/3']


def run(output):
    state = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    review = json.loads((output / 'independent-review.json').read_text(encoding='utf-8'))
    if state['status'] != 'reviewed_report_pending' or review['status'] != 'passed':
        raise ValueError('独立照合後に報告を生成できます')

    summary = load_grid(output, 'all_conditions.csv', STRATEGIES)
    funds = load_grid(output, 'ranking_with_all_country.csv', LABELS)
    signals = load_grid(output, 'signal_summary.csv', STRATEGIES)
    paired = load_grid(output, 'paired_comparisons.csv', STRATEGIES[1:])
    metrics = ['liquidation_nav', 'liquidation_cagr', 'liquidation_max_drawdown', 'purchases',
               'trade_count', 'average_invested_ratio']
    pd.testing.assert_frame_equal(summary[metrics], funds.loc[summary.index, metrics], check_dtype=False)
    if not summary.reused.eq(summary.index.get_level_values('setting_id') == 'baseline').all():
        raise ValueError('現行4原票の参照再利用の区分が一致しません')
    for (period, setting), row in summary.iterrows():
        base = summary.loc[(period, 'baseline')]
        fund = funds.loc[(period, 'all_country')]
        if not math.isclose(row.excess_yen, row.liquidation_nav - fund.liquidation_nav, abs_tol=1e-7):
            raise ValueError(f'オルカン差が一致しません {period} {setting}')
        if setting != 'baseline':
            pair = paired.loc[(period, setting)]
            if (not math.isclose(pair.wealth_difference, row.liquidation_nav - base.liquidation_nav, abs_tol=1e-7)
                    or not math.isclose(pair.drawdown_difference,
                                        row.liquidation_max_drawdown - base.liquidation_max_drawdown, abs_tol=1e-10)):
                raise ValueError(f'現行版との差が一致しません {period} {setting}')

    findings = ['# Anti 3/10の買いシグナル改造・課税後比較', '', *advantages(summary, funds), '',
                '各独立期間の現行版との比較を下に示す。既評価期間の結果であり、改善の再現性は別期間で確認する。', '']
    findings += table(['改造案', '現行より期末資産が増加', 'オルカン超過', '現行より清算最大下落が小さい'],
                      independent_rows(summary, funds))
    lines = findings + ['', '## 検証条件', '',
        '2026年11月27日、利用者の回答「1」で承認された16比較。保存済みの普通株3,641銘柄の日足をローカルで利用した。'
        '独立期間は毎回100万円の現金から開始し、連続期間は保有と資産の推移を引き継いだ。現行4ケースは原票を再現照合して参照し、改造3案の12ケースを新規計算した。', '',
        '比率版は3日線÷10日線−1の16日平均を、TOPIX相対価格版は株価÷1306.Tの相対価格のAntiを用いる。'
        '上抜け確認版は、現行の買いシグナル翌日から3営業日以内に終値が元シグナル日の高値を上回った初日に判定する。売りシグナルの成立を先に適用する。', '',
        '全設定で現行の反対シグナルによる出口B、初期損切り8%、翌営業日寄付の買い、初期100万円・固定10万円枠・最大100株／S株を共通にした。'
        '手数料0%・成行スリッページ片道0.05%。既存の税拘束と還付、配当・分割の処理を継承し、期中の税と期末清算費用・追加税を含む資産で比較した。'
        'オルカンは同額の非課税相当。 [固定仕様](specification.md)', '', '## 全期間・全設定', '',
        '購入件数は新規購入、完了取引は決済済みの取引数。清算最大下落率は日次の課税後清算評価から算出した。', '']
    headings = ['設定', '期末清算額', '年率', '清算最大下落率', '購入件数', '完了取引', '平均資金稼働率',
                '現行との差', 'オルカンとの差', '品質']
    for period, (start, end) in PERIODS.items():
        label = '連続' if period == CONTINUOUS else '独立'
        lines += [f'### {label} {start}〜{end}', '', *table(headings, performance_rows(period, summary, funds)), '']

    signal_rows = []
    for setting in STRATEGIES:
        row = signals.loc[(CONTINUOUS, setting)]
        signal_rows.append([LABELS[setting], *(f'{int(row[field]):,d}' for field in (
            'ready_days', 'buy_candidates', 'common_candidates', 'new_candidates', 'omitted_candidates'))])
    lines += ['## 買い候補の変化', '',
              '連続運用の銘柄・日付の組を数えた。候補から実際の購入までは、翌寄付の価格、売買可否、余力、保有状況によって変わる。', '',
              *table(['設定', '判定可能な銘柄日', '買い候補', '現行と共通', '改造案で追加', '現行だけで成立'], signal_rows), '',
              '## 前提と照合', '',
              '固定銘柄の生存者バイアスと過去期間の反復を含む。判定に必要な価格・参照値の欠損は補完せず、'
              '既存指標の観測行順と上抜け確認の営業日順を引き継いだ。出来高0・価格欠損、S株の翌売却可能寄付、'
              '分割端数、配当源泉徴収・権利落ち日入金、税のモデル化による影響が残る。'
              '価格品質と期末売却可否は各結果の品質欄と集計CSVに記録した。', '',
              '買い判定、現行の売り、日次会計、期末清算、比較表の照合結果を保存した。', '',
              '- [全16比較](all_conditions.csv)・[オルカン込み順位](ranking_with_all_country.csv)・[現行との差](paired_comparisons.csv)',
              '- [全期間の候補数](signal_summary.csv)・[年別](annual_wealth.csv)・[月別](monthly_returns.csv)',
              '- [下落期間](drawdown_periods.csv)・[回復期間](recovery_summary.csv)',
              '- [独立照合](independent-review.json)・[現行原票の回帰照合](regression_checks.json)・[実行記録](run.json)', '',
              '取引原票の場所は全比較CSVの `source` 列に記録した。', '']

    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    (output / 'FINDINGS.md').write_text('\n'.join(findings + ['', '[詳細報告](REPORT.md)', '']), encoding='utf-8')
    print('Anti 3/10の検証報告を保存しました。', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output)
