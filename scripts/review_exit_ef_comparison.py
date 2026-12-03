#!/usr/bin/env python3
"""保存済みE/Fの注文水準を原価格・分割・設定値に直接照合する。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import BASELINE, case_label, checked, verify_files
from scripts.run_finite_capital_backtest import write_json
from scripts.review_whole_share_comparison import read_table
from stock_screener.backtest_signals import MINERVINI
from stock_screener.exploratory_data import digest
from stock_screener.screening_workspace import NAMES


def findings(output, summary):
    ranking = pd.read_csv(output / 'ranking_with_all_country.csv', float_precision='round_trip')
    pairs = pd.read_csv(output / 'paired_comparisons.csv', float_precision='round_trip')
    e = summary[summary.exit_policy.eq('E')].sort_values('liquidation_nav', ascending=False).iloc[0]
    f = summary[summary.exit_policy.eq('F')].sort_values('liquidation_nav', ascending=False).iloc[0]
    best = summary.sort_values('liquidation_nav', ascending=False).iloc[0]
    fund = ranking[ranking.case_id.eq('all_country')].iloc[0]
    lines = ['# 出口E・Fの比較結果', '',
        '2019〜2025年、初期100万円、1銘柄10万円上限、100株／S株、初期損切り8%。手数料0%・スリッページ0.05%。株式は期末全売却費用・清算税引後、オルカンは同額非課税相当で比較した。', '',
        '## 最高成績', '',
        '|区分|条件|期末資産|年率|清算評価最大DD|', '|---|---|---:|---:|---:|']
    for label, row in [('比較基準', fund), ('A〜Fの全63条件', best), ('新規Eの14条件', e), ('新規Fの21条件', f)]:
        lines.append(f'|{label}|{case_label(row)}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|')
    lines += ['', f'全63条件の試算額でオルカン超過は{int(summary.beats_all_country.sum())}件だった。', '',
        '## 保護と更新刻みの効果', '']
    for policy, baseline in [('E','B'), ('F','D')]:
        group = pairs[pairs.case_id.str.contains(f'-{policy}-', regex=False)]
        improved = int((group.wealth_difference > 0).sum())
        both = int(((group.wealth_difference > 0) & (group.drawdown_difference > 0)).sum())
        lines.append(f'- {policy}は同じ入口の{baseline}と比べ、期末資産が増えたのは{improved}/{len(group)}条件。資産と最大下落幅の両方が改善したのは{both}条件。')
    e_pair = pairs[pairs.case_id.eq(e.case_id)].iloc[0]
    f_pair = pairs[pairs.case_id.eq(f.case_id)].iloc[0]
    lines += ['',
        f'- {case_label(e)}は元のBより期末資産が{e_pair.wealth_difference:+,.0f}円変化し、最大DDは{e_pair.drawdown_difference*100:+.2f}ポイント改善した。',
        f'- {case_label(f)}は元のDより期末資産が{f_pair.wealth_difference:+,.0f}円変化した。最大DDの改善幅は{f_pair.drawdown_difference*100:.4f}ポイントと小さかった。',
        '- RSI2では更新刻み1%・2%・4%のFすべてが、保存済みDより期末資産で劣った。刻み幅の効果は入口ごとに異なった。', '',
        '## 品質と保存先', '',
        '全63条件に保有中の価格欠損・出来高0等があり、成績は参考値。配当支払日の近似、S株の約定と取扱可否の近似、固定一覧の生存者バイアスを引き継ぐ。今回の数値による実運用の優劣判定は品質確認を要する。', '',
        'BY_ENTRY.mdで全7入口・全63条件の資産と最大DDを比較できる。REPORT.mdが全体の仕様・保存案内、all_conditions.csvが全条件、ranking_with_all_country.csvがオルカン込みの各順位、paired_comparisons.csvがE対B・F対D。annual_wealth.csvが年別資産とリターン。', '',
        '## 復旧履歴', '',
        'v01は新規保存先のパス処理で停止し、修正版v02で新規35条件の計算・原票保存と63条件の会計照合まで完了した。v02の報告整形を修正したv03が現在の正本。戦略・入力・設定の一致を照合してv02の35原票を再利用し、全63条件を再照合した。', '',
        '別端末へ引き継ぐ場合はv03と原票参照先のv02、既存A〜Dのwhole-share-million-20261117-03を併せて引き継ぐ。code/に固定コードを保存した。']
    (output / 'FINDINGS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    lines = ['# 入口ごとの全出口比較', '',
        '2019〜2025年・初期100万円・初期損切り8%。資産額は期末清算税引後、最大DDも日次清算評価で算出した。全条件は価格品質上の参考値。', '']
    for strategy, group in summary.groupby('strategy', sort=False):
        lines += [f'## {NAMES[strategy]}', '', '|出口|期末資産|年率|最大DD|決済件数|', '|---|---:|---:|---:|---:|']
        for row in group.sort_values(['exit_policy','variant']).itertuples():
            label = case_label(row).split('・',1)[1]
            lines.append(f'|{label}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|{row.trade_count}|')
        lines.append('')
    (output / 'BY_ENTRY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def review(output):
    output = Path(output).resolve()
    completion = json.loads((output / 'completion.json').read_text(encoding='utf-8'))
    verify_files(output, completion['hashes'])
    market, actions, days, _ = read_pickle(BASELINE / 'nominal.pickle')
    summary = pd.read_csv(output / 'all_conditions.csv', float_precision='round_trip')
    rows = []
    for case in summary[~summary.reused].itertuples():
        path = REPO / case.source
        cfg = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        events = read_table(path / 'events.csv')
        buys = events[events.kind.eq('buy')].set_index('trade_id')
        orders = read_table(path / 'order_updates.csv')
        formula_count = 0
        effective_count = 0
        for order in orders[orders.event.isin(['entry', 'update'])].itertuples():
            purchase = buys.loc[order.trade_id]
            first = days.get_loc(purchase.date)
            current = days.get_loc(order.date)
            ratios = [ratio for session, (ratio, _) in actions[order.ticker].items()
                      if first < session <= current]
            entry = float(purchase.price) / float(np.prod(ratios))
            if order.event == 'entry':
                checked(order.stop, entry * (1-cfg['initial_stop']))
                if order.effective_from != order.date:
                    raise ArithmeticError('初期注文の適用日が不一致です')
            else:
                if current+1 >= len(days) or order.effective_from != days[current+1]:
                    raise ArithmeticError('終値更新の翌営業日適用が不一致です')
                effective_count += 1
            if case.exit_policy == 'F':
                step = int(order.ratchet_step)
                amount = entry * cfg['progressive_step']
                checked(order.stop, entry * (1-cfg['initial_stop']) + step * amount)
                checked(order.target, entry * (1+cfg['initial_profit']) + step * amount)
                if order.event == 'update':
                    close = market[order.ticker].at[order.date, 'Close']
                    if close < entry + step*amount - 1e-8 or close >= entry + (step+1)*amount + 1e-8:
                        raise ArithmeticError('終値の到達段階が不一致です')
                formula_count += 1
            elif order.event == 'update' and case.strategy != MINERVINI:
                close = market[order.ticker].at[order.date, 'Close']
                if close < entry * (1+cfg['breakeven_trigger']) - 1e-8:
                    raise ArithmeticError('Eの発動前に建値保護が適用されています')
                floor = entry * (1+cfg['commission']) / ((1-cfg['commission']) * (1-cfg['slippage']))
                checked(order.stop, floor)
                formula_count += 1
        rows.append(dict(case_id=case.case_id, formula_checked_orders=formula_count,
                         effective_date_checked_updates=effective_count,
                         minervini_high_trailing_inherited=case.strategy == MINERVINI and case.exit_policy == 'E'))
    checks = pd.DataFrame(rows)
    if len(checks) != 35:
        raise ArithmeticError('新規35条件の注文照合が不足しています')
    checks.to_csv(output / 'price_order_checks.csv', index=False)
    findings(output, summary)
    write_json(output / 'price_order_review.json', dict(cases=35,
        formula_checked_orders=int(checks.formula_checked_orders.sum()),
        effective_date_checked_updates=int(checks.effective_date_checked_updates.sum()),
        check_sha256=digest(output / 'price_order_checks.csv'), reviewer_sha256=digest(Path(__file__)),
        note='全21Fの数式、ミネルヴィニ以外の12Eの建値保護、全35条件の注文適用日を照合。ミネルヴィニEの高値トレーリングは既存B共通処理と自動テストで検算。'))
    print(checks.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    review(parser.parse_args().output)
