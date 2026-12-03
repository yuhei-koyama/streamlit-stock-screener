"""承認済みのAnti 3/10改良3案を既存会計で比較・独立照合する。"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import gc
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_whole_share_conditions import curve_metrics, liquidation_curve
from scripts.finalize_cash_allocation_search import admission_audit
from scripts.review_all_country_downturn import vector_drawdowns
from scripts.review_anti_entry_variants_signals import verify_entry_variants
from scripts.review_cash_allocation import checked, replay
from scripts.run_after_tax_search import read_pickle
from scripts.run_and_swing_capital import BASELINE, CACHE, PERIODS, benchmark_rows, configuration, save_case
from scripts.run_cash_allocation_search import PREPARED, PREVIOUS, audit_exits, write_json
from scripts.run_exit_ef_comparison import annual_rows, load_case, verify_files
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from stock_screener.and_swing import slice_actions
from stock_screener.anti_entry_variants import entry_variants
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import drawdown_periods
from stock_screener.linda_versions import ANTI_310
from stock_screener.trading_calendar import validate_execution_calendar
from stock_screener.whole_share_backtest import compile_context, run_whole_share_backtest


OUTPUT = ROOT / 'artifacts/anti-entry-variants-20261127-01'
DIAGNOSTIC = ROOT / 'artifacts/signal-quality-diagnosis-20261121-02'
FLAGS = CACHE / f'baseline-2019_2025-{ANTI_310}.pickle'
SPEC = ROOT / 'docs/specs/anti-entry-variants-v1.md'
SETTINGS = {'baseline': '現行Anti 3/10', 'ratio': '比率版',
            'relative': '対TOPIX版', 'confirmation': '上抜け確認版'}
INITIAL_CASH = 1_000_000


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def hashes(root, paths):
    return {path.relative_to(root).as_posix(): digest(path) for path in paths}


def initialize(output):
    proof_path = PREVIOUS / 'completion.json'
    source_summary = PREVIOUS / 'all_conditions.csv'
    proof = read_json(proof_path)
    if proof['status'] != 'completed_and_reviewed':
        raise ValueError('現行基準の独立照合が未完了')
    verify_files(PREVIOUS, {source_summary.name: proof['hashes'][source_summary.name]})
    sources = pd.read_csv(source_summary).loc[lambda f: f.setting_id.eq(ANTI_310)]
    if len(sources) != 4 or set(sources.period) != set(PERIODS):
        raise ValueError('比較対象となる現行4期間が揃っていません')
    refs = {row.period: ROOT / row.source for row in sources.itertuples()}
    preparation = read_json(DIAGNOSTIC / 'preparation.json')
    verify_files(DIAGNOSTIC, {name: preparation['hashes'][name] for name in ('days.csv', 'tickers.csv')})
    input_paths = [proof_path, source_summary, DIAGNOSTIC / 'preparation.json',
                   DIAGNOSTIC / 'days.csv', DIAGNOSTIC / 'tickers.csv',
                   ROOT / 'data/screener/calendar.json']
    for path in (FLAGS, PREPARED, BASELINE / 'nominal.pickle'):
        input_paths.extend((path, path.with_suffix('.json')))
    for path in refs.values():
        marker = path / 'completed.json'
        old = read_json(marker)
        verify_files(path, old['hashes'])
        input_paths.extend([marker, *(path / name for name in old['hashes'])])

    code_paths = [Path(__file__), SPEC, ROOT / 'tests/test_anti_entry_variants.py',
                  *ROOT.joinpath('stock_screener').glob('*.py')]
    code_paths.extend(ROOT / 'scripts' / name for name in (
        'review_anti_entry_variants_signals.py', 'report_anti_entry_variants.py',
        'evaluate_whole_share_conditions.py', 'finalize_cash_allocation_search.py',
        'review_all_country_downturn.py', 'review_cash_allocation.py', 'review_and_swing_capital.py',
        'review_whole_share_comparison.py', 'run_after_tax_search.py', 'run_and_swing_capital.py',
        'run_cash_allocation_search.py', 'run_exit_ef_comparison.py', 'run_fixed_profit_capital.py'))
    identity = dict(inputs=hashes(ROOT, input_paths), code=hashes(ROOT, code_paths),
                    settings=SETTINGS, periods={key: list(value) for key, value in PERIODS.items()},
                    runtime=dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__))
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / 'run.json'
    if state_path.exists():
        state = read_json(state_path)
        if state['identity'] != identity:
            raise ValueError('保存時と入力・コード・設定が異なります。別の保存先を指定してください')
        if state['status'] != 'running':
            raise ValueError('計算済みです。保存結果を参照してください')
        verify_files(output / 'code', identity['code'])
        return state, refs
    for name in identity['code']:
        target = output / 'code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    shutil.copy2(SPEC, output / 'specification.md')
    write_json(output / 'approval.json', dict(reply='1', approved='この範囲で検証・保存を承認する',
        settings=SETTINGS, scope='3案の買い判定実装、4期間の比較・照合・日本語保存',
        environment='local', new_cases=12, reused_cases=4, new_downloads=0, ui_changes=0))
    state = dict(status='running', identity=identity, environment='local',
                 started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(state_path, state)
    return state, refs


def prepare_batch(inputs):
    instruments, reference, sessions, dates = inputs
    masks = np.zeros((len(instruments), len(SETTINGS), 2, len(dates)), dtype=bool)
    audits = []
    for i, (ticker, prices, original) in enumerate(instruments):
        try:
            variants = entry_variants(prices, reference, original, sessions)
            if set(variants) != set(SETTINGS) - {'baseline'}:
                raise ValueError('改良案の設定が不一致')
            result = verify_entry_variants(prices, reference, original, sessions, variants)
            audits.append(dict(ticker=ticker, **result))
            for j, frame in enumerate((original, *(variants[key] for key in list(SETTINGS)[1:]))):
                frame = frame.reindex(dates)
                ready = frame.ready.eq(True).to_numpy(bool)
                masks[i, j, 0] = ready
                masks[i, j, 1] = ready & frame.buy_signal.eq(True).to_numpy(bool)
        except Exception as exc:
            raise ValueError(f'{ticker}のシグナル検算で停止: {exc}') from exc
    return masks, audits


def prepare_signals(output, flags, tickers, dates, workers):
    marker = output / 'signals.json'
    if marker.exists():
        verify_files(output, read_json(marker)['hashes'])
        with np.load(output / 'signal_masks.npz', allow_pickle=False) as stored:
            return stored['masks']
    execution, prices, _, calendar, *_ = read_pickle(PREPARED)
    validate_execution_calendar(execution, prices, calendar)
    sessions = calendar[(calendar >= '2017-01-01') & (calendar <= dates[-1])]
    if set(execution) != set(tickers) or not sessions[sessions >= dates[0]].equals(dates):
        raise ValueError('銘柄一覧・営業日と準備済み価格が不一致')
    reference = prices['1306.T'].Close.reindex(sessions)
    if not np.isfinite(reference).all() or (reference <= 0).any():
        raise ValueError('市場参照1306.Tの営業日価格不足')
    masks = np.empty((len(tickers), len(SETTINGS), 2, len(dates)), dtype=bool)
    audits, received = [], 0
    batch_size = 40

    def job(first):
        batch = []
        for ticker in tickers[first:first + batch_size]:
            raw = prices[ticker].loc[sessions[0]:sessions[-1], ['Close', 'High']]
            original = flags[ticker][['ready', 'buy_signal', 'sell_signal']]
            batch.append((ticker, raw, original))
        return batch, reference, sessions, dates

    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        size = batch_size * workers
        for first in range(0, len(tickers), size):
            jobs = [job(i) for i in range(first, min(first + size, len(tickers)), batch_size)]
            results = executor.map(prepare_batch, jobs) if executor else map(prepare_batch, jobs)
            for block, checks in results:
                masks[received:received + len(block)] = block
                audits.extend(checks)
                received += len(block)
            print(f'シグナル計算・独立照合 {received:,}/{len(tickers):,}銘柄', flush=True)
    finally:
        if executor:
            executor.shutdown(cancel_futures=True)
    if [row['ticker'] for row in audits] != tickers:
        raise ValueError('シグナル検算の対象順が不一致')
    np.savez_compressed(output / 'signal_masks.npz', masks=masks)
    pd.DataFrame(audits).to_csv(output / 'signal_checks.csv', index=False)
    totals = Counter()
    for row in audits:
        totals.update({key: int(value) for key, value in row.items() if key != 'ticker'})
    write_json(marker, dict(status='independently_checked', settings=list(SETTINGS),
        axes=['stock', 'setting', 'ready_or_buy', 'session'], shape=list(masks.shape),
        tickers=len(tickers), checks=dict(totals),
        hashes=hashes(output, [output / 'signal_masks.npz', output / 'signal_checks.csv'])))
    return masks


def from_mask(base, buys, tickers):
    # 売りには現行シグナルとそのreadyを使い、買い注文候補だけ入れ替える。
    result = {}
    for i, ticker in enumerate(tickers):
        for session in np.flatnonzero(buys[i]):
            result.setdefault(int(session), []).append(ticker)
    return replace(base, candidates=result)


def verify_drawdowns(nav, observed):
    direct = vector_drawdowns(nav)
    if len(direct) != len(observed):
        raise ValueError('ドローダウン件数の照合不一致')
    for expected, row in zip(direct, observed.itertuples()):
        if (expected['peak'], expected['trough'], expected['end'], expected['recovered']) != (
                row.peak_date, row.trough_date, row.end_date, row.recovered):
            raise ValueError('ドローダウン日付の照合不一致')
        checked([expected['drawdown'], expected['sessions']], [row.max_drawdown, row.trading_sessions])
    worst = min(direct, key=lambda row: row['drawdown'], default=None)
    return dict(max_dd_sessions=worst['sessions'] if worst else 0,
                recovered=worst['recovered'] if worst else True,
                longest_dd_sessions=max((row['sessions'] for row in direct), default=0))


def audit_case(output, case_id, result, context, config, flags, market, actions, dates, admission_cache):
    expected = asdict(config) | dict(strategy=ANTI_310, exit_policy='B')
    for key in ('start', 'end', 'initial_cash', 'purchase_budget', 'commission', 'slippage', 'initial_stop',
                'tax_rate', 'calendar_policy', 'strategy', 'exit_policy'):
        if result['config'][key] != expected[key]:
            raise ValueError(f'{case_id}の売買条件が不一致: {key}')
    curve, held, buys, audit = replay(result, context)
    audit.update(audit_exits(result, context, market, actions, dates, flags))
    audited = liquidation_curve(result['daily'], result['events'], result['tax_events'], result['config'])
    checked(audited[curve.columns].to_numpy(), curve.to_numpy())
    checked(audited.nav.iloc[-1], result['metrics']['liquidation_nav'])
    audited.to_csv(output / 'daily_liquidation' / f'{case_id}.csv', float_format='%.17g')
    days = context.days
    held_by_day = {day: set(frame.ticker) for day, frame in held.groupby('date')} if len(held) else {}
    orders = {days[i+1]: [dict(signal_date=days[i], ticker=ticker) for ticker in selected
                          if ticker not in held_by_day.get(days[i], set())]
              for i, selected in context.candidates.items() if i + 1 < len(days)}
    admissions = admission_audit(result, orders, market, actions, dates, admission_cache)
    admissions.to_csv(output / 'admission_checks' / f'{case_id}.csv.gz', index=False, float_format='%.17g')
    buys.to_csv(output / 'purchase_audits' / f'{case_id}.csv', index=False, float_format='%.17g')
    audit.update(admission_checks=len(admissions), candidate_checks=sum(map(len, context.candidates.values())))
    return curve, audit


def monthly_rows(nav, period, setting):
    end = nav.resample('ME').last()
    returns = end / np.r_[INITIAL_CASH, end.to_numpy()[:-1]] - 1
    return [dict(period=period, setting_id=setting, month=day, nav=end.loc[day], monthly_return=value)
            for day, value in returns.items()]


def run(output, workers):
    begin = time.perf_counter()
    state, refs = initialize(output)
    tickers = pd.read_csv(DIAGNOSTIC / 'tickers.csv').ticker.tolist()
    dates = pd.DatetimeIndex(pd.read_csv(DIAGNOSTIC / 'days.csv', parse_dates=['date']).date)
    if len(tickers) != 3641 or tickers != sorted(set(tickers)) or len(dates) != 1706:
        raise ValueError('固定対象の銘柄・営業日が不一致')
    flags = read_pickle(FLAGS)
    print('保存済みデータと現行4原票の確認完了', flush=True)
    masks = prepare_signals(output, flags, tickers, dates, workers)
    signal_seconds = time.perf_counter() - begin
    market, actions, nominal_dates, nav = read_pickle(BASELINE / 'nominal.pickle')
    if not nominal_dates.equals(dates) or set(market) != set(tickers):
        raise ValueError('名目株価の対象・営業日と不一致')
    for folder in ('daily_liquidation', 'admission_checks', 'purchase_audits'):
        (output / folder).mkdir(exist_ok=True)
    summary, funds, annual, monthly, drawdowns = [], [], [], [], []
    checks, recovery, signal_rows, baseline_checks = [], [], [], []
    admission_cache = {}

    for period, (start, end) in PERIODS.items():
        days = dates[(dates >= start) & (dates <= end)]
        local = np.asarray(masks[..., dates.get_indexer(days)])
        config = configuration(days)
        base = compile_context(market, flags, slice_actions(actions, dates, days), days, ANTI_310)
        fund, row, annual_fund = benchmark_rows(period, days, nav, output)
        checked(fund, nav.loc[days] / nav.loc[days[0]] * INITIAL_CASH)
        checked(row['liquidation_max_drawdown'], (fund / fund.cummax() - 1).min())
        funds.append(row)
        annual.extend(annual_fund)
        monthly.extend(monthly_rows(fund, period, 'all_country'))
        fund_down = drawdown_periods(fund)
        fund_recovery = verify_drawdowns(fund, fund_down)
        fund_down.insert(0, 'case_id', f'{period}--all_country')
        drawdowns.append(fund_down)
        recovery.append(dict(case_id=f'{period}--all_country', period=period, setting_id='all_country', **fund_recovery))
        original = local[:, 0, 1]
        if from_mask(base, original, tickers).candidates != base.candidates:
            raise ValueError('現行候補と保存済みマスクの不一致')
        for j, (setting, name) in enumerate(SETTINGS.items()):
            buys = local[:, j, 1]
            ctx = base if j == 0 else from_mask(base, buys, tickers)
            case_id = f'{period}--{setting}'
            reused = setting == 'baseline'
            path = refs[period] if reused else output / 'cases' / case_id
            marker = path / 'completed.json'
            if reused:
                result = load_case(path)
                same = run_whole_share_backtest(ctx, config, 'B')
                checked(same['metrics']['liquidation_nav'], result['metrics']['liquidation_nav'])
                baseline_checks.append(dict(period=period, tables=assert_financial_tables_equal(same, result)))
                del same
            elif marker.exists():
                verify_files(path, read_json(marker)['hashes'])
                result = load_case(path)
            else:
                result = run_whole_share_backtest(ctx, config, 'B')
                save_case(path, result)
                write_json(path / 'entry_identity.json', dict(setting_id=setting, exit_signal=ANTI_310))
                write_json(marker, dict(status='computed', hashes=hashes(path, path.iterdir())))
                result = load_case(path)
            curve, audit = audit_case(output, case_id, result, ctx, config, flags, market, actions, dates, admission_cache)
            checks.append(dict(case_id=case_id, **audit))
            risk = curve_metrics(curve.nav, INITIAL_CASH)
            metrics = result['metrics']
            cagr = (curve.nav.iloc[-1] / INITIAL_CASH) ** (365.2425 / (days[-1] - days[0]).days) - 1
            checked([metrics['liquidation_cagr'], risk['max_drawdown']], [cagr, (curve.nav / curve.nav.cummax() - 1).min()])
            summary.append(dict(setting_id=setting, name=name, period=period, case_id=case_id,
                source=path.relative_to(ROOT).as_posix(), reused=reused, **metrics,
                liquidation_max_drawdown=risk['max_drawdown'], liquidation_score=risk['score'],
                purchases=audit['buy_checks'], average_invested_ratio=(result['daily'].market_value / result['daily'].nav).mean(),
                excess_yen=metrics['liquidation_nav'] - fund.iloc[-1],
                quality_status='確認可能' if metrics['price_comparable'] else '参考値'))
            signal_rows.append(dict(period=period, setting_id=setting, ready_days=int(local[:, j, 0].sum()),
                buy_candidates=int(buys.sum()), common_candidates=int((buys & original).sum()),
                new_candidates=int((buys & ~original).sum()), omitted_candidates=int((original & ~buys).sum())))
            annual.extend(dict(**row, period=period, setting_id=setting)
                          for row in annual_rows(case_id, curve, result['daily'].nav, INITIAL_CASH))
            monthly.extend(monthly_rows(curve.nav, period, setting))
            down = drawdown_periods(curve.nav)
            recovery.append(dict(case_id=case_id, period=period, setting_id=setting, **verify_drawdowns(curve.nav, down)))
            down.insert(0, 'case_id', case_id)
            drawdowns.append(down)
            print(f'計算・会計照合 {len(summary)}/16 {period} {name} {metrics["liquidation_nav"]:,.0f}円', flush=True)
            del result, curve, ctx
        del base, local
        gc.collect()

    summaries = pd.DataFrame(summary)
    ranking = pd.concat([summaries, pd.DataFrame(funds)], ignore_index=True)
    ranking['rank'] = ranking.groupby('period').liquidation_nav.rank(ascending=False, method='min').astype(int)
    paired = []
    for period, group in summaries.groupby('period'):
        base = group[group.setting_id.eq('baseline')].iloc[0]
        for row in group[~group.setting_id.eq('baseline')].itertuples():
            paired.append(dict(period=period, setting_id=row.setting_id,
                wealth_difference=row.liquidation_nav - base.liquidation_nav,
                drawdown_difference=row.liquidation_max_drawdown - base.liquidation_max_drawdown))
    tables = dict(all_conditions=summaries, ranking_with_all_country=ranking.sort_values(['period', 'rank']),
                  annual_wealth=pd.DataFrame(annual), monthly_returns=pd.DataFrame(monthly),
                  drawdown_periods=pd.concat(drawdowns, ignore_index=True), recovery_summary=pd.DataFrame(recovery),
                  accounting_checks=pd.DataFrame(checks), signal_summary=pd.DataFrame(signal_rows),
                  paired_comparisons=pd.DataFrame(paired))
    for name, frame in tables.items():
        frame.to_csv(output / f'{name}.csv', index=False, float_format='%.17g')
    write_json(output / 'regression_checks.json', baseline_checks)
    seconds = time.perf_counter() - begin
    write_json(output / 'independent-review.json', dict(status='passed', cases=len(checks),
        daily_sessions=sum(row['daily_sessions'] for row in checks), buy_checks=sum(row['buy_checks'] for row in checks),
        admission_checks=sum(row['admission_checks'] for row in checks),
        candidate_checks=sum(row['candidate_checks'] for row in checks),
        signal_checks=read_json(output / 'signals.json')['checks'], seconds=seconds))
    state.update(status='reviewed_report_pending', seconds=seconds, signal_seconds=signal_seconds,
                 new_cases=12, reused_cases=4, total_cases=16)
    write_json(output / 'run.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workersは1以上を指定してください')
    run(args.output.resolve(), args.workers)
