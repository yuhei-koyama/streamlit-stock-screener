"""承認済み未評価期間の固定2方式を、価格対象外指定後の別入力で比較する。"""
from dataclasses import fields
from pathlib import Path
import gc
import json
import pickle
import shutil
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_after_tax_search import read_pickle
from scripts.run_and_swing_capital import save_case, benchmark_rows, write_json
from scripts.run_exit_ef_comparison import load_case, verify_files
from scripts.review_cash_allocation import replay, checked
from scripts.review_holding_rotation import audit_rotation
from scripts.run_cash_allocation_search import audit_exits
from scripts.finalize_cash_allocation_search import admission_audit
from scripts.evaluate_whole_share_conditions import curve_metrics
from scripts.run_concentration_market_risk import trade_economics
from stock_screener.finite_capital import FiniteCapitalConfig, drawdown_periods
from stock_screener.cash_allocation import AllocationPlan
from stock_screener.whole_share_backtest import compile_context, run_whole_share_backtest
from stock_screener.linda_versions import ANTI_310
from stock_screener.trading_calendar import POLICY_2026
from stock_screener.exploratory_data import digest

OUTPUT = ROOT / 'artifacts/unseen-2026-swing-20261120-01'
AUDIT = ROOT / 'artifacts/unused-period-audit-20261120-01'
PERIOD = '2026_0105_0918'
SETTINGS = [('baseline', '従来・入替えなし', None), ('rotation_60', '60営業日入替え', 60)]


def approved_input():
    preparation = json.loads((OUTPUT / 'preparation.json').read_text(encoding='utf-8'))
    verify_files(ROOT, preparation['source_hashes'])
    verify_files(OUTPUT / 'preparation-code', preparation['code'])
    original = OUTPUT / 'inputs.pickle'
    if digest(original) != preparation['input_sha256']:
        raise ValueError('準備済み入力の変更')
    directory = OUTPUT / 'approved-input'
    proof_path = directory / 'revision.json'
    expected = dict(call='call_54feadef25fe4ad880550d37432ffed3',
                    answer='8227.Tを購入対象外として進める（推奨）',
                    original_sha256=digest(original), ticker='8227.T',
                    scope=['2026-01-05', '2026-09-18'],
                    changes=['8227.TのCanBuyを全評価日False', '8227.Tのbuy_signalをFalseにして候補から除外'],
                    note='価格・企業行動・売却可否・他銘柄・固定一覧は不変。購入候補からも外し、入替えの新規候補判定に使わない。')
    if proof_path.exists():
        proof = json.loads(proof_path.read_text(encoding='utf-8'))
        if proof['approval'] != expected:
            raise ValueError('対象外指定の変更')
        verify_files(directory, proof['hashes'])
        return read_pickle(directory / 'inputs.pickle')
    if directory.exists():
        raise ValueError('未完の入力版。上書きせず点検が必要')
    directory.mkdir()
    market, actions, days, nav, flags = read_pickle(original)
    market['8227.T'] = market['8227.T'].copy()
    flags['8227.T'] = flags['8227.T'].copy()
    market['8227.T']['CanBuy'] = False
    flags['8227.T']['buy_signal'] = False
    path = directory / 'inputs.pickle'
    path.write_bytes(pickle.dumps((market, actions, days, nav, flags), protocol=pickle.HIGHEST_PROTOCOL))
    write_json(path.with_suffix('.json'), dict(sha256=digest(path)))
    write_json(proof_path, dict(status='approved_exclusion_applied', approval=expected,
                               hashes={p.name: digest(p) for p in directory.iterdir() if p.is_file()}))
    return market, actions, days, nav, flags


def configuration(days):
    references = json.loads((AUDIT / 'full-config-references.json').read_text(encoding='utf-8'))['reference_configs']
    ref = references['baseline']
    source = ROOT / ref['source']
    if digest(source) != ref['source_sha256']:
        raise ValueError('固定元の設定変更')
    original = json.loads(source.read_text(encoding='utf-8'))
    allowed = {f.name for f in fields(FiniteCapitalConfig) if f.init}
    values = {k: v for k, v in original.items() if k in allowed}
    values.update(start=str(days[0].date()), end=str(days[-1].date()), calendar_policy=POLICY_2026)
    return FiniteCapitalConfig(**values)


def initialize():
    deps = json.loads((AUDIT / 'freeze-dependencies.json').read_text(encoding='utf-8'))
    verify_files(ROOT, deps['source_code'])
    verify_files(AUDIT / 'frozen-code', deps['source_code'])
    if digest(AUDIT / 'candidate-freeze.json') != deps['candidate_freeze_sha256']:
        raise ValueError('条件固定の変更')
    code = [*ROOT.joinpath('scripts').glob('*.py'), *ROOT.joinpath('stock_screener').glob('*.py'),
            ROOT / 'docs/specs/unseen-2026-swing-v1.md']
    inputs = [OUTPUT / p for p in ['inputs.pickle', 'inputs.json', 'preparation.json',
              'external-use-confirmation.json', 'approval.json', 'input-review-hold.json',
              'approved-input/inputs.pickle', 'approved-input/inputs.json', 'approved-input/revision.json']]
    inputs += [AUDIT / p for p in ['candidate-freeze.json', 'freeze-dependencies.json',
               'full-config-references.json', 'frozen-universe.csv']]
    identity = dict(inputs={str(p.relative_to(ROOT)): digest(p) for p in inputs},
                    code={str(p.relative_to(ROOT)): digest(p) for p in code},
                    settings=SETTINGS, period=['2026-01-05', '2026-09-18'],
                    runtime=dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__))
    identity = json.loads(json.dumps(identity))
    path = OUTPUT / 'run.json'
    if path.exists():
        state = json.loads(path.read_text(encoding='utf-8'))
        if state['identity'] != identity or (OUTPUT / 'completion.json').exists():
            raise ValueError('入力・コードの変更または完了済み。別作業先が必要')
        return state
    state = dict(status='running', identity=identity, started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(path, state)
    for name in identity['code']:
        target = OUTPUT / 'execution-code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    for folder in ['daily_liquidation', 'holdings', 'purchase_audits', 'admission_checks']:
        (OUTPUT / folder).mkdir(exist_ok=True)
    return state


def monthly(series, setting):
    ends = series.resample('ME').last()
    returns = ends.pct_change()
    returns.iloc[0] = ends.iloc[0] / 1e6 - 1
    return [dict(setting_id=setting, month=str(d.date()), nav=float(ends.loc[d]),
                 monthly_return=float(v), partial_month=d.month in (1, 9),
                 evaluation_start='2026-01-05', evaluation_end='2026-09-18')
            for d, v in returns.items()]


def run():
    started = time.perf_counter()
    market, actions, days, nav, flags = approved_input()
    state = initialize()
    if len(days) != 175 or len(market) != 3641 or set(market) != set(flags):
        raise ValueError('対象と期間の不一致')
    cfg = configuration(days)
    ctx = compile_context(market, flags, actions, days, ANTI_310)
    if any('8227.T' in values for values in ctx.candidates.values()) or ctx.tradable['8227.T'].any():
        raise ValueError('8227が購入可能')
    fund, fund_row, _ = benchmark_rows(PERIOD, days, nav, OUTPUT)
    fund_row.update(case_id=PERIOD + '--all_country', liquidation_return=float(fund.iloc[-1] / 1e6 - 1),
                    increase_yen=float(fund.iloc[-1] - 1e6), purchases=0, rotation_orders=0, rotation_executions=0)
    rows, checks, outcomes, downs = [], [], [], []
    months = monthly(fund, 'all_country')
    down = drawdown_periods(fund)
    down.insert(0, 'case_id', fund_row['case_id'])
    downs.append(down)
    results = {}
    for sid, name, minimum in SETTINGS:
        case_id = PERIOD + '--' + sid
        path = OUTPUT / 'cases' / case_id
        marker = path / 'completed.json'
        if marker.exists():
            verify_files(path, json.loads(marker.read_text(encoding='utf-8'))['hashes'])
        else:
            result = run_whole_share_backtest(ctx, cfg, 'B',
                **({} if minimum is None else dict(allocation_plan=AllocationPlan(), rotation_min_sessions=minimum)))
            save_case(path, result)
            write_json(marker, dict(status='calculated', hashes={p.name: digest(p) for p in path.iterdir() if p.is_file()}))
            del result
        result = load_case(path)
        curve, held, buys, audit = replay(result, ctx)
        ordinary = dict(result, trades=result['trades'][result['trades'].exit_reason.ne('rotation')])
        audit.update(audit_exits(ordinary, ctx, market, actions, days, flags))
        execution_rows, rotation_checks = audit_rotation(result, ctx, held)
        audit.update(rotation_checks)
        outcomes.extend(dict(case_id=case_id, **r) for r in execution_rows)
        if minimum is None:
            held_dates = {d: set(g.ticker) for d, g in held.groupby('date')}
            planned = pd.DataFrame([dict(signal_date=days[i], effective_from=days[i + 1], ticker=t)
                        for i, ts in ctx.candidates.items() if i + 1 < len(days)
                        for t in ts if t not in held_dates.get(days[i], set())])
        else:
            planned = result['planned_orders']
        admissions = admission_audit(result, {d: g.to_dict('records') for d, g in planned.groupby('effective_from')}, market, actions, days)
        audit['admission_checks'] = len(admissions)
        checks.append(dict(case_id=case_id, **audit))
        admissions.to_csv(OUTPUT / 'admission_checks' / (case_id + '.csv.gz'), index=False, float_format='%.17g')
        curve.to_csv(OUTPUT / 'daily_liquidation' / (case_id + '.csv'), float_format='%.17g')
        held.to_csv(OUTPUT / 'holdings' / (case_id + '.csv.gz'), index=False, float_format='%.17g')
        buys.to_csv(OUTPUT / 'purchase_audits' / (case_id + '.csv'), index=False, float_format='%.17g')
        risk = curve_metrics(curve.nav, 1e6)
        metrics = result['metrics']
        daily = result['daily']
        weights = held.market_value / held.date.map(daily.nav)
        row = dict(**metrics, setting_id=sid, name=name, case_id=case_id, period=PERIOD,
                   source=str(path.relative_to(ROOT)), increase_yen=metrics['liquidation_nav'] - 1e6,
                   liquidation_max_drawdown=risk['max_drawdown'], liquidation_score=risk['score'],
                   average_invested_ratio=float((daily.market_value / daily.nav).mean()),
                   max_position_weight=float(weights.max()), purchases=len(buys), closed_trades=len(result['trades']),
                   **rotation_checks, excess_yen=metrics['liquidation_nav'] - fund.iloc[-1],
                   beats_all_country=bool(metrics['liquidation_nav'] > fund.iloc[-1]),
                   quality_status='確認可能' if metrics['price_comparable'] else '参考値',
                   sessions=len(days), initial_cash=1e6)
        rows.append(row)
        down = drawdown_periods(curve.nav)
        down.insert(0, 'case_id', case_id)
        downs.append(down)
        months.extend(monthly(curve.nav, sid))
        results[sid] = result
        print(name, '計算・全日会計・注文照合完了', flush=True)
        gc.collect()
    a, b = (trade_economics(results[s]) for s in ['baseline', 'rotation_60'])
    comparison = pd.concat([a.rename('baseline'), b.rename('rotation_60')], axis=1)
    comparison['group'] = np.where(comparison.baseline.isna(), 'new_purchase', np.where(comparison.rotation_60.isna(), 'omitted_purchase', 'common_purchase'))
    comparison['difference'] = comparison.rotation_60.fillna(0) - comparison.baseline.fillna(0)
    comparison.to_csv(OUTPUT / 'trade_comparison.csv', index_label='trade_id', float_format='%.17g')
    economic = float(comparison.difference.sum())
    tax = rows[1]['total_capital_tax'] - rows[0]['total_capital_tax']
    cost = rows[1]['terminal_sale_cost'] - rows[0]['terminal_sale_cost']
    wealth = rows[1]['liquidation_nav'] - rows[0]['liquidation_nav']
    checked(economic - tax - cost, wealth)
    pd.DataFrame([dict(economic_difference=economic, tax_difference=tax, terminal_cost_difference=cost, wealth_difference=wealth)]).to_csv(OUTPUT / 'wealth_difference_bridge.csv', index=False, float_format='%.17g')
    summary = pd.DataFrame(rows)
    ranking = pd.concat([summary, pd.DataFrame([fund_row])], ignore_index=True).sort_values('liquidation_nav', ascending=False)
    ranking['rank'] = ranking.liquidation_nav.rank(ascending=False, method='min').astype(int)
    for filename, frame in [('all_conditions', summary), ('ranking_with_all_country', ranking),
                            ('accounting_checks', pd.DataFrame(checks)), ('monthly_returns', pd.DataFrame(months)),
                            ('drawdown_periods', pd.concat(downs, ignore_index=True)),
                            ('rotation_outcomes', pd.DataFrame(outcomes))]:
        frame.to_csv(OUTPUT / (filename + '.csv'), index=False, float_format='%.17g')
    state.update(status='calculated_and_accounting_checked', seconds=time.perf_counter() - started,
                 cases=2, sessions=175, universe=3641, approved_purchase_exclusions=['8227.T'], new_downloads=0)
    write_json(OUTPUT / 'run.json', state)
    print('固定2方式の試算・会計照合・保存完了', flush=True)


if __name__ == '__main__':
    run()
