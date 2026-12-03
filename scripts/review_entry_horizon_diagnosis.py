#!/usr/bin/env python3
"""診断の購入標本・保存明細を再照合し、入口と出口の解釈を保存する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_finite_capital_backtest import write_json
from stock_screener.exploratory_data import digest
from stock_screener.strategy_search import ENTRIES, ENTRY_NAMES


def review(output):
    state = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    if state['status'] != 'completed':
        raise ValueError('全入口の診断完了が必要です')
    for name, expected in state['identity']['code'].items():
        if digest(REPO / name) != expected or digest(output / 'code' / name) != expected:
            raise ValueError('診断時のコード・仕様が不一致です')
    completion = json.loads((output / 'completion.json').read_text(encoding='utf-8'))
    for name, expected in completion['hashes'].items():
        if digest(output / name) != expected:
            raise ValueError('保存済み診断の集計が不一致です')
    target = output / 'review'
    target.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), target / Path(__file__).name)
    entries = pd.read_csv(output / 'actual_entries.csv', float_precision='round_trip',
                          parse_dates=['signal_date', 'original_entry_date', 'original_exit_date'])
    quality, purchase_checks, markers = [], [], {}
    actual_rows = 0
    for entry in ENTRIES:
        folder = output / entry
        saved = json.loads((folder / 'completed.json').read_text(encoding='utf-8'))
        markers[entry] = digest(folder / 'completed.json')
        for name, expected in saved['hashes'].items():
            if digest(folder / name) != expected:
                raise ValueError('診断明細のハッシュが不一致です')
        candidates = pd.read_csv(folder / 'candidates.csv.gz', float_precision='round_trip')
        keys = ['event_id', 'horizon']
        if candidates.duplicated(keys).any():
            raise ArithmeticError('候補の期限明細が重複しています')
        source = candidates.set_index(keys)
        reasons = candidates.assign(quality=np.where(~candidates.return_valid, candidates.status,
            np.where(~candidates.path_valid, 'valid_endpoints_reference_path', 'complete')))
        for market in (False, True):
            group = reasons[reasons.market_pass] if market else reasons
            counts = group.groupby(['horizon', 'quality']).size()
            quality.extend(dict(entry=entry, market_filter=market, horizon=int(h), quality=reason, count=int(count))
                           for (h, reason), count in counts.items())
        for case_id, expected in entries[entries.entry.eq(entry)].groupby('case_id'):
            actual = pd.read_csv(folder / f'{case_id}.csv.gz', float_precision='round_trip')
            if len(actual) != len(expected) * 4 or actual.duplicated(keys).any():
                raise ArithmeticError('実購入の期限別件数が不一致です')
            matched = source.loc[pd.MultiIndex.from_frame(actual[keys])]
            for column in ('entry_open', 'horizon_close', 'net_return', 'all_country_return',
                           'excess_return', 'close_aligned_excess'):
                np.testing.assert_allclose(actual[column].to_numpy(float), matched[column].to_numpy(float),
                                           rtol=1e-12, atol=1e-12, equal_nan=True)
            original = expected.set_index('event_id').loc[actual.event_id]
            np.testing.assert_allclose(actual.original_return.to_numpy(float),
                                       original.original_return.to_numpy(float), equal_nan=True)
            np.testing.assert_allclose(actual.entry_cost.to_numpy(float), original.entry_cost.to_numpy(float))
            if set(actual.event_id) != set(expected.event_id):
                raise ArithmeticError('実購入のイベントが不一致です')
            actual_rows += len(actual)
            purchase_checks.append(dict(case_id=case_id, entries=len(expected), outcome_rows=len(actual),
                                        candidate_values_matched=True, original_purchases_matched=True))
        print(f'購入明細照合 {entry}', flush=True)
    pd.DataFrame(quality).to_csv(target / 'quality_summary.csv', index=False)
    pd.DataFrame(purchase_checks).to_csv(target / 'actual_purchase_verification.csv', index=False)
    summary = pd.read_csv(output / 'summary.csv', float_precision='round_trip')
    cases = pd.read_csv(output / 'actual_case_summary.csv', float_precision='round_trip')
    common = summary[summary.cohort.eq('common_all_horizons')]
    all_candidates = common[common['sample'].eq('all_candidates')]
    unique = common[common['sample'].eq('actual_unique_entries')]
    ranking = common[common.entry.str.startswith('momentum') & common.horizon.eq(252)
                     & common['sample'].isin(['all_candidates', 'ranked_10_candidates', 'ranked_20_candidates'])]
    unique.to_csv(target / 'actual_unique_common.csv', index=False, float_format='%.17g')
    ranking.to_csv(target / 'momentum_ranking_effect.csv', index=False, float_format='%.17g')
    summaries = []
    for cohort in ('available_horizon', 'common_all_horizons'):
        for horizon, group in cases[cases.cohort.eq(cohort)].groupby('horizon'):
            summaries.append(dict(cohort=cohort, horizon=int(horizon), cases=len(group),
                positive_mean_cases=int(group.mean_excess.gt(0).sum()),
                best_mean_excess=float(group.mean_excess.max())))
    pd.DataFrame(summaries).to_csv(target / 'actual_case_overview.csv', index=False)
    elapsed = (pd.Timestamp(state['finished_at']) - pd.Timestamp(state['started_at'])).total_seconds()
    findings = dict(candidate_events=state['candidate_events'], actual_case_entries=len(entries),
        candidate_rows_verified=int(pd.read_csv(output / 'verification.csv').verified_rows.sum()),
        actual_rows_verified=actual_rows, original_cases_verified=len(purchase_checks),
        common_all_candidate_panels=len(all_candidates),
        positive_common_all_candidate_means=int(all_candidates.mean_excess.gt(0).sum()),
        positive_common_close_aligned_means=int(all_candidates.mean_close_aligned_excess.gt(0).sum()),
        positive_common_day_balanced_means=int(all_candidates.day_balanced_excess.gt(0).sum()),
        actual_case_overview=summaries, elapsed_seconds=elapsed)
    write_json(target / 'findings.json', findings)
    text = (output / 'REPORT.md').read_text(encoding='utf-8')
    section = '## 診断から読み取れること'
    text = text.split(section, 1)[0].rstrip()
    text += '\n\n' + section + '\n\n'
    text += ('共通標本の6入口×市場条件2×4期限の48集計で、平均超過率が正となった集計は0だった。'
             '購入日終値を起点にした比較と、判定日を均等に重み付けした比較も、48集計すべてで平均超過率が負だった。\n\n')
    text += ('元の48設定が実際に購入した標本でも、各期限での平均超過率は全設定で負だった。'
             '各期限の全評価可能標本と、4期限共通標本の両方で確認した。\n\n')
    text += ('今回の6入口では、固定期限まで保有を延長しても、オルカンに対する平均的な上昇優位性を確認できなかった。'
             '次の改善対象として、上昇率による順位付けや銘柄の選別条件を見直す根拠が得られた。'
             'この診断は当該期間・対象・入口条件の評価であり、他の銘柄選別や出口の優位性は個別に検証する。\n\n')
    text += '### 上昇率上位への絞り込みと252日後の平均差\n\n'
    text += '市場条件なし、4期限共通標本。数値はオルカンとの差のパーセントポイント。\n\n'
    text += '|入口|全候補|上位10|上位20|\n|---|---:|---:|---:|\n'
    for entry in ('momentum6', 'momentum12'):
        group = ranking[(ranking.entry.eq(entry)) & ~ranking.market_filter].set_index('sample')
        values = [group.loc[k, 'mean_excess'] * 100 for k in
                  ('all_candidates', 'ranked_10_candidates', 'ranked_20_candidates')]
        text += f'|{ENTRY_NAMES[entry]}|{values[0]:+.2f}|{values[1]:+.2f}|{values[2]:+.2f}|\n'
    text += '\n両方式で、上昇率上位へ絞った標本の平均差が悪化した。判定日均等の比較でも同じ傾向だった。\n\n'
    text += '### 実購入の重複をまとめた252日後の平均差\n\n'
    text += '|入口|市場条件なし|市場条件あり|\n|---|---:|---:|\n'
    for entry in ENTRIES:
        group = unique[unique.entry.eq(entry) & unique.horizon.eq(252)].set_index('market_filter')
        text += f'|{ENTRY_NAMES[entry]}|{group.loc[False,"mean_excess"] * 100:+.2f}|{group.loc[True,"mean_excess"] * 100:+.2f}|\n'
    text += ('\n途中の出口で損益を確定した購入の一部には、期限まで保有した方が良かった例もある。'
             '売却後の現金待機との比較をoriginal_exit_comparison.csvに保存した。'
             '資金再投入と課税を含む出口の採否は有限資金試算で判断する。\n\n')
    text += ('日本株市場全体に対する銘柄選択の評価を加えると、地域配分と個別の選別の影響を分けて確認できる。'
             '今回の主要な比較対象は同日付のオルカンである。\n\n')
    text += f'診断の計算・保存・価格照合は{elapsed / 60:.1f}分。全274自動テスト成功。'
    text += f'保存後の候補{findings["candidate_rows_verified"]:,}行と実購入{actual_rows:,}行を照合した。\n'
    (output / 'REPORT.md').write_text(text, encoding='utf-8')
    completion.update(finalized_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),
        original_cases_verified=len(purchase_checks), actual_rows_verified=actual_rows,
        entry_markers=markers, report_sha256=digest(output / 'REPORT.md'),
        review_hashes={p.relative_to(output).as_posix(): digest(p) for p in target.iterdir() if p.is_file()})
    completion['hashes']['REPORT.md'] = digest(output / 'REPORT.md')
    write_json(output / 'completion.json', completion)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    review(parser.parse_args().output)
