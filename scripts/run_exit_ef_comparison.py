#!/usr/bin/env python3
"""承認済みE/Fの35条件を計算し、保存済みA〜Dの28条件と照合・比較する。"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.evaluate_whole_share_conditions import liquidation_curve, verify_curve, curve_metrics
from scripts.review_whole_share_comparison import read_table
from scripts.run_after_tax_search import read_pickle
from scripts.run_finite_capital_backtest import write_json
from scripts.run_whole_share_comparison import dependencies, verify_result, checked, SOURCE, START, END, TAX_RATE
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import FiniteCapitalConfig, drawdown_periods
from stock_screener.screening_workspace import NAMES
from stock_screener.trading_calendar import calendar_metadata
from stock_screener.whole_share_backtest import compile_context, run_whole_share_backtest

BASELINE = REPO / 'artifacts/whole-share-million-20261117-03'


def variants():
    return [('E', 'trigger_04', dict(breakeven_trigger=.04)),
            ('E', 'trigger_08', dict(breakeven_trigger=.08)),
            ('F', 'step_01', dict(progressive_step=.01)),
            ('F', 'step_02', dict(progressive_step=.02)),
            ('F', 'step_04', dict(progressive_step=.04))]


def configuration(**overrides):
    return FiniteCapitalConfig(start=START, end=END, initial_cash=1_000_000,
        purchase_budget=100_000, commission=0., slippage=.0005, initial_stop=.08,
        ratchet_reference_stop=.08, tax_rate=TAX_RATE, **overrides)


def verify_files(directory, hashes):
    for name, expected in hashes.items():
        if digest(directory / name) != expected:
            raise ValueError(f'保存ファイルのハッシュが不一致です {directory / name}')


def initialize(output, recovered=None):
    output.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), REPO / 'scripts/evaluate_whole_share_conditions.py',
             REPO / 'scripts/review_whole_share_comparison.py',
             REPO / 'docs/specs/exit-e-breakeven-v1.md', REPO / 'docs/specs/exit-f-progressive-v1.md']
    code = dependencies() | {str(p.relative_to(REPO)): digest(p) for p in files}
    source_files = [BASELINE / 'completion.json', BASELINE / 'run.json',
                    BASELINE / 'nominal.json', BASELINE / 'all_country_daily.csv',
                    BASELINE / 'nominal_input_summary.csv', BASELINE / 'final-review.json',
                    BASELINE / 'input-verification.json']
    source_files += [SOURCE / 'cache' / f'baseline-2019_2025-{s}.json' for s in STRATEGIES]
    for strategy in STRATEGIES:
        for policy in 'ABCD':
            source_files.append(BASELINE / 'cases' / strategy / f'{policy}_stop_0.08/completed.json')
    sources = {str(p.relative_to(REPO)): digest(p) for p in source_files}
    if recovered is not None:
        recovery_state = json.loads((recovered / 'run.json').read_text(encoding='utf-8'))
        verify_files(REPO, {name: expected for name, expected in recovery_state['identity']['code'].items()
                            if name != str(Path(__file__).relative_to(REPO))})
        verify_files(REPO, recovery_state['identity']['sources'])
        if recovery_state['settings'] != asdict(configuration()):
            raise ValueError('回収元の計算設定が異なります')
        sources[str((recovered / 'run.json').relative_to(REPO))] = digest(recovered / 'run.json')
        for strategy in STRATEGIES:
            for policy, variant, _ in variants():
                file = recovered / 'cases' / f'{strategy}-{policy}-{variant}' / 'completed.json'
                sources[str(file.relative_to(REPO))] = digest(file)
    baseline_proof = json.loads((BASELINE / 'completion.json').read_text(encoding='utf-8'))
    if baseline_proof['cases'] != 140 or not baseline_proof['final_review_completed']:
        raise ValueError('参照元140条件の最終照合が未完了です')
    for name in ('run.json', 'all_country_daily.csv', 'input-verification.json', 'final-review.json'):
        if name in baseline_proof['hashes']:
            verify_files(BASELINE, {name: baseline_proof['hashes'][name]})
    state = dict(status='running', identity=dict(code=code, sources=sources,
        calendar=calendar_metadata(), runtime=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__)),
        settings=asdict(configuration()), new_cases=35, reused_cases=28,
        started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    path = output / 'run.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old['identity'] != state['identity'] or old['settings'] != state['settings']:
            raise ValueError('入力・コード・設定が異なります。新しい作業先が必要です')
        state['started_at'] = old['started_at']
    for name in code:
        target = output / 'code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / name, target)
    write_json(path, state)
    write_json(output / 'approval.json', dict(date='2026-11-18', user_reply='では、それでお願いします',
        scope='新規E14・F21条件、保存済みA〜D28条件、全63条件を比較・集計・保存',
        rules='2019〜2025年、普通株3641、初期100万円、上限10万円、100株/S株、損切り8%、F初期利確24%',
        fee='手数料0%・スリッページ0.05%、従来課税モデル、同額オルカン非課税相当'))
    return state


def load_case(path):
    result = {}
    for file in path.glob('*.csv'):
        result[file.stem] = read_table(file, index=file.stem == 'daily')
    for name in ('metrics', 'config'):
        result[name] = json.loads((path / f'{name}.json').read_text(encoding='utf-8'))
    return result


def validate_config(config, strategy, policy, overrides):
    expected = asdict(configuration(**overrides)) | dict(strategy=strategy, exit_policy=policy)
    # 追加パラメーターが存在しないA〜D原票は、その出口で使用する設定を照合する。
    common = {'start','end','initial_cash','purchase_budget','commission','slippage','initial_stop',
              'ratchet_reference_stop','calendar_policy','tax_rate','allocation','max_positions',
              'atr_multiple','rebalance_monthly','time_exit_enabled','strategy','exit_policy'}
    active = {'E':{'breakeven_trigger'},'F':{'progressive_step','initial_profit'}}.get(policy,set())
    for key in common | active:
        if config.get(key) != expected[key]:
            raise ValueError(f'比較条件が不一致です {strategy} {policy} {key}')


def annual_rows(case_id, curve, held, initial):
    rows = []
    amounts = curve.nav.resample('YE').last()
    previous = initial
    for day, amount in amounts.items():
        rows.append(dict(case_id=case_id, year=day.year, liquidation_nav=amount,
                         annual_return=amount / previous - 1,
                         held_nav=float(held.loc[str(day.year)].iloc[-1])))
        previous = amount
    return rows


def analyze_case(output, case_id, strategy, policy, variant, result, context, source, reused):
    verification = verify_result(result, context)
    config, metrics, daily = result['config'], result['metrics'], result['daily']
    curve = liquidation_curve(daily, result['events'], result['tax_events'], config)
    verify_curve(curve, daily, result['events'], config)
    checked(curve.nav.iloc[-1], metrics['liquidation_nav'])
    risk = curve_metrics(curve.nav, config['initial_cash'])
    checked(risk['cagr'], metrics['liquidation_cagr'])
    curves = output / 'daily_liquidation'
    curves.mkdir(exist_ok=True)
    curve.to_csv(curves / f'{case_id}.csv', float_format='%.17g')
    down = drawdown_periods(curve.nav)
    if len(down):
        down.insert(0, 'case_id', case_id)
    row = dict(case_id=case_id, strategy=strategy, exit_policy=policy, variant=variant,
        reused=reused, source=str(source.relative_to(REPO)), initial_stop=.08,
        breakeven_trigger=config.get('breakeven_trigger') if policy == 'E' else np.nan,
        progressive_step=config.get('progressive_step') if policy == 'F' else np.nan,
        initial_profit=.24 if policy in ('C', 'D', 'F') else np.nan,
        **metrics, liquidation_max_drawdown=risk['max_drawdown'], liquidation_score=risk['score'],
        average_invested_ratio=float((daily.market_value / daily.nav).mean()),
        quality_status='確認可能' if metrics['price_comparable'] else '参考値')
    verification.update(case_id=case_id, daily_liquidation=True, terminal_liquidation=True, reused=reused)
    return row, annual_rows(case_id, curve, daily.nav, config['initial_cash']), down, verification


def paired_comparisons(summary):
    rows = []
    for strategy, group in summary.groupby('strategy'):
        for policy, base_policy in (('E', 'B'), ('F', 'D')):
            base = group[group.exit_policy.eq(base_policy)].iloc[0]
            for row in group[group.exit_policy.eq(policy)].itertuples():
                rows.append(dict(strategy=strategy, case_id=row.case_id, baseline_case_id=base.case_id,
                    liquidation_nav=row.liquidation_nav, baseline_liquidation_nav=base.liquidation_nav,
                    wealth_difference=row.liquidation_nav-base.liquidation_nav,
                    cagr_difference=row.liquidation_cagr-base.liquidation_cagr,
                    drawdown_difference=row.liquidation_max_drawdown-base.liquidation_max_drawdown,
                    trade_count_difference=row.trade_count-base.trade_count,
                    price_comparable=bool(row.price_comparable and base.price_comparable)))
    return pd.DataFrame(rows)


def case_label(row):
    if row.case_id == 'all_country':
        return 'オルカン非課税相当'
    extra = f'発動{row.breakeven_trigger:.0%}' if row.exit_policy == 'E' else (
        f'刻み{row.progressive_step:.0%}' if row.exit_policy == 'F' else '')
    return f'{NAMES[row.strategy]}・{row.exit_policy}{extra}'


def report(output, summary, ranking, pairs, fund):
    lines = ['# 出口E・Fと保存済みA〜Dの63条件比較', '',
        '普通株3,641銘柄、2019年1月4日〜2025年12月30日。初期100万円・1銘柄10万円上限、100株を上限に購入し、予算不足時は整数1〜99株のS株を購入した。', '',
        '初期損切り8%。Eは建値保護発動4%／8%、Fは初期利確24%・更新刻み1%／2%／4%。保存済みA〜D28条件を再利用し、E14・F21条件を新規計算した。', '',
        '手数料0%・成行スリッページ0.05%。受渡年ごとの実現損益による課税・還付と期末全売却費用・清算税額を反映する。配当は権利落ち日に税引後額を計上する近似、損失繰越と他口座取引は含めない。', '',
        f'同額オルカン非課税相当は{fund.iloc[-1]:,.0f}円。基準価額比による同額非課税運用で比較した。', '',
        '## データ品質と比較の範囲', '',
        f'価格経路・端株精算・期末売却の条件を満たす確認可能設定は{int(summary.price_comparable.sum())}/63。参考値を含む試算額でオルカンを上回った設定は{int(summary.beats_all_country.sum())}件、確認可能設定での超過は{int((summary.price_comparable & summary.beats_all_country).sum())}件。', '',
        '価格欠損、出来高0、端株精算近似、S株の当時の取扱可否・約定価格の近似、固定上場一覧の生存者バイアスと多数条件からの選択を含む。品質区分を伴って金額を参照する。過去の入力と判定を再利用しており、未使用期間での再現性は後続の検証事項。', '',
        '## 課税後清算額の上位', '',
        '|順位|条件|課税後清算額|年率|清算評価最大DD|オルカン差|品質|',
        '|---:|---|---:|---:|---:|---:|---|']
    for row in ranking.head(20).itertuples():
        lines.append(f'|{row.wealth_rank}|{case_label(row)}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|{row.excess_yen:+,.0f}円|{row.quality_status}|')
    lines += ['', '## 同じ入口でのE対B、F対D', '',
        '|入口|追加出口|比較元|資産差|年率差|最大DDの差|', '|---|---|---|---:|---:|---:|']
    by_id = summary.set_index('case_id', drop=False)
    for row in pairs.itertuples():
        candidate, base = by_id.loc[row.case_id], by_id.loc[row.baseline_case_id]
        lines.append(f'|{NAMES[row.strategy]}|{case_label(candidate).split("・",1)[1]}|{base.exit_policy}|{row.wealth_difference:+,.0f}円|{row.cagr_difference*100:+.2f}ポイント|{row.drawdown_difference*100:+.2f}ポイント|')
    lines += ['', '最大DDの差が正なら下落幅が縮小した。各ペアの優劣は有限資金・課税・資金再投入を含む今回のモデルでの比較となる。', '',
        '## 保存内容', '',
        '- all_conditions.csvに全63条件。ranking_with_all_country.csvにオルカンを加えた64行の期末資産・最大DD・収益下落比の順位。',
        '- paired_comparisons.csvにE対B・F対Dの35比較。annual_wealth.csvに清算評価での年末資産・年別リターンと含み損益込み資産。',
        '- 各条件のsource列に取引・注文更新・日次資産・税・配当・品質影響の原票保存先。input_hashes.jsonで保存済みA〜Dと新規E/Fの同一性を確認できる。',
        '- daily_liquidation/とdrawdown_periods.csvに課税後の日次清算評価と下落・回復期間。accounting_checks.csvに63条件の日次現金・保有・税・清算額の独立照合。',
        '- run.json・approval.json・code/・completion.jsonに開始承認、設定、入力とコードの同一性、完了証跡。']
    (output / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def run(output, reuse_new_cases=None):
    started = time.perf_counter()
    output = Path(output).resolve()
    recovered = Path(reuse_new_cases).resolve() if reuse_new_cases else None
    state = initialize(output, recovered)
    try:
        market, actions, days, nav = read_pickle(BASELINE / 'nominal.pickle')
        if len(market) != 3641 or days[0] != pd.Timestamp(START) or days[-1] != pd.Timestamp(END):
            raise ValueError('名目価格の対象または期間が不一致です')
        fund = read_table(BASELINE / 'all_country_daily.csv', index=True).nav
        if not fund.index.equals(days):
            raise ValueError('オルカンの比較営業日が不一致です')
        checked(fund, nav / nav.iloc[0] * 1_000_000)
        original_state = json.loads((BASELINE / 'run.json').read_text(encoding='utf-8'))
        sources = state['identity']['sources'].copy()
        sources[str((BASELINE / 'nominal.pickle').relative_to(REPO))] = digest(BASELINE / 'nominal.pickle')
        rows, annual, downs, checks = [], [], [], []
        for strategy in STRATEGIES:
            flag_file = SOURCE / 'cache' / f'baseline-2019_2025-{strategy}.pickle'
            if digest(flag_file.with_suffix('.json')) != original_state['identity']['flag_cache_proofs'][strategy]:
                raise ValueError('元の入口判定と参照キャッシュが不一致です')
            flags = read_pickle(flag_file)
            sources[str(flag_file.relative_to(REPO))] = digest(flag_file)
            if set(flags) != set(market) or any(not f.strategy_id.eq(strategy).all() for f in flags.values()):
                raise ValueError('入口判定の対象またはIDが不一致です')
            context = compile_context(market, flags, actions, days, strategy)
            del flags
            specs = [(p, 'baseline', {}) for p in 'ABCD'] + variants()
            for policy, variant, overrides in specs:
                case_id = f'{strategy}-{policy}-{variant}'
                reused = policy in 'ABCD'
                path = BASELINE / 'cases' / strategy / f'{policy}_stop_0.08' if reused else output / 'cases' / case_id
                if not reused and recovered is not None:
                    path = recovered / 'cases' / case_id
                proof_path = path / 'completed.json'
                if proof_path.exists():
                    proof = json.loads(proof_path.read_text(encoding='utf-8'))
                    verify_files(path, proof['hashes'])
                    result = load_case(path)
                else:
                    result = run_whole_share_backtest(context, configuration(**overrides), policy)
                    path.mkdir(parents=True, exist_ok=True)
                    for name, value in result.items():
                        if isinstance(value, pd.DataFrame):
                            value.to_csv(path / f'{name}.csv', index=name == 'daily', float_format='%.17g')
                        else:
                            write_json(path / f'{name}.json', value)
                    result = load_case(path)
                validate_config(result['config'], strategy, policy, overrides)
                row, years, down, check = analyze_case(output, case_id, strategy, policy, variant,
                                                       result, context, path, reused)
                if not reused and recovered is None:
                    write_json(path / 'verification.json', check)
                    write_json(proof_path, dict(hashes={p.name: digest(p) for p in path.iterdir() if p.name != 'completed.json'}))
                sources[str(proof_path.relative_to(REPO))] = digest(proof_path)
                rows.append(row)
                annual.extend(years)
                checks.append(check)
                if len(down):
                    downs.append(down)
                state['completed_comparisons'] = len(rows)
                write_json(output / 'run.json', state)
                print(f'{len(rows)}/63 {case_id} {row["liquidation_nav"]:,.0f}円 照合完了', flush=True)
                del result
            del context
            gc.collect()
        summary = pd.DataFrame(rows)
        if len(summary) != 63 or summary.case_id.duplicated().any() or summary.reused.sum() != 28:
            raise ArithmeticError('新規35・再利用28の完了件数が不一致です')
        summary['benchmark_final'] = float(fund.iloc[-1])
        summary['excess_yen'] = summary.liquidation_nav - fund.iloc[-1]
        summary['beats_all_country'] = summary.excess_yen > 0
        summary = summary.sort_values('liquidation_nav', ascending=False)
        summary.to_csv(output / 'all_conditions.csv', index=False, float_format='%.17g')
        f = curve_metrics(fund, 1_000_000)
        benchmark = dict(case_id='all_country', strategy='all_country', exit_policy='',
            liquidation_nav=float(fund.iloc[-1]), liquidation_cagr=f['cagr'], liquidation_max_drawdown=f['max_drawdown'],
            liquidation_score=f['score'], excess_yen=0., quality_status='同額非課税相当', price_comparable=True)
        ranking = pd.concat([summary, pd.DataFrame([benchmark])], ignore_index=True)
        for name, field in [('wealth_rank', 'liquidation_nav'), ('drawdown_rank', 'liquidation_max_drawdown'),
                            ('score_rank', 'liquidation_score')]:
            ranking[name] = ranking[field].rank(ascending=False, method='min').astype(int)
        ranking.sort_values('wealth_rank', inplace=True)
        ranking.to_csv(output / 'ranking_with_all_country.csv', index=False, float_format='%.17g')
        pairs = paired_comparisons(summary)
        if len(pairs) != 35:
            raise ArithmeticError('対応比較35件が不足しています')
        pairs.to_csv(output / 'paired_comparisons.csv', index=False, float_format='%.17g')
        annual.extend(annual_rows('all_country', pd.DataFrame(dict(nav=fund)), fund, 1_000_000))
        pd.DataFrame(annual).to_csv(output / 'annual_wealth.csv', index=False, float_format='%.17g')
        pd.concat(downs, ignore_index=True).to_csv(output / 'drawdown_periods.csv', index=False, float_format='%.17g')
        pd.DataFrame(checks).to_csv(output / 'accounting_checks.csv', index=False)
        report(output, summary, ranking, pairs, fund)
        verify_files(REPO, state['identity']['code'])
        verify_files(REPO, sources)
        write_json(output / 'input_hashes.json', sources)
        state.update(status='completed', completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),
                     elapsed_seconds=time.perf_counter()-started)
        write_json(output / 'run.json', state)
        write_json(output / 'completion.json', dict(cases=63, new_cases=35, reused_cases=28,
            verified_cases=len(checks), paired_comparisons=len(pairs),
            all_beaters=int(summary.beats_all_country.sum()),
            comparable_beaters=int((summary.price_comparable & summary.beats_all_country).sum()),
            price_comparable=int(summary.price_comparable.sum()), benchmark_final=float(fund.iloc[-1]),
            best_new=summary[~summary.reused].iloc[0].to_dict(), elapsed_seconds=state['elapsed_seconds'],
            hashes={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file() and p.name != 'completion.json'}))
        print(f'全63条件の比較・照合・保存完了 {state["elapsed_seconds"]:.1f}秒', flush=True)
    except Exception as exc:
        state.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        write_json(output / 'run.json', state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reuse-new-cases')
    args = parser.parse_args()
    run(args.output, args.reuse_new_cases)
