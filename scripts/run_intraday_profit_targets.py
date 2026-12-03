#!/usr/bin/env python3
"""朝9時30分・出口C/Dの利確幅4水準896条件を再開可能に検証する。"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import scripts.run_intraday_universe_parallel as shared
from scripts.run_intraday_universe import TABLES, close, fingerprint, finished_case, save_case
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.exploratory_data import digest
from stock_screener.intraday import IntradayConfig, run_intraday_backtest
from stock_screener.linda_versions import VERSIONS
from stock_screener.market_research import write_json
from stock_screener.screening_workspace import acquire_price_lock, release_price_lock

STOPS = (.003, .005, .008, .01, .012, .015, .02, .03)
TARGETS = (.015, .02, .03, .05)
KEYS = ['asset_class', 'strategy_id', 'exit_policy', 'initial_stop', 'profit_target_rate']
WINDOW = 'morning_0900_0930'
COUNT = 896


def verify_inputs(root):
    baseline = root / 'primary-run-03'
    state = json.loads((baseline / 'run.json').read_text(encoding='utf-8'))
    current = fingerprint(root)
    previous = state['identity']['base']
    if state['status'] != 'completed' or any(previous[k] != current[k] for k in ('inputs', 'settings', 'runtime')):
        raise ValueError('既存入力・設定・ランタイムが不一致です')
    changed = {'stock_screener/intraday.py', 'stock_screener/ratchet.py'}
    for name, expected in state['code_hashes'].items():
        if digest(baseline / 'code' / name) != expected:
            raise ValueError(f'既存固定コードが不一致です {name}')
        if name not in changed and digest(REPO / name) != expected:
            raise ValueError(f'共有コードが不一致です {name}')
    # 価格整列・営業日グリッド・入口計算は元ソースと構文木で照合する。
    for name in ('regular_bar_index', '_aligned_prices', 'intraday_signals'):
        definitions = []
        for path in (baseline / 'code/stock_screener/intraday.py', REPO / 'stock_screener/intraday.py'):
            definitions.append(next(ast.dump(node) for node in ast.parse(path.read_text(encoding='utf-8')).body
                                    if isinstance(node, ast.FunctionDef) and node.name == name))
        if definitions[0] != definitions[1]:
            raise ValueError(f'入口・価格処理が不一致です {name}')
    manifest = json.loads((root / 'prepared-proposed-03/manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['file_hashes'].items():
        if digest(root / name) != expected:
            raise ValueError(f'入力一覧が不一致です {name}')
    assets = pd.read_csv(root / 'prepared-proposed-03/assets.csv')
    assets = assets[assets.proposed_status.eq('include')]
    if len(assets) != 4127:
        raise ValueError('対象数が不一致です')
    for row in assets.itertuples():
        for field in ('minute', 'daily'):
            if digest(root / getattr(row, field + '_file')) != getattr(row, field + '_sha256'):
                raise ValueError(f'価格入力が不一致です {row.ticker}')
    contexts = {}
    for asset in ('stock', 'etf'):
        for strategy in STRATEGIES:
            name = f'contexts/{asset}-{strategy}.pickle'
            path = baseline / name
            expected = path.with_suffix('.sha256').read_text(encoding='utf-8')
            if digest(path) != expected:
                raise ValueError(f'固定指標・約定入力が不一致です {name}')
            contexts[name] = expected
    return current, contexts


def baseline_folder(root, key):
    source = root / ('primary-run-03' if key['initial_stop'] <= .012 else 'wide-stops-20261113-01')
    return source / key['asset_class'] / WINDOW / key['strategy_id'] / f'{key["exit_policy"]}_stop_{key["initial_stop"]:.3f}'


def execute(key, target, root):
    prices, flags, daily, auxiliary, days, evaluation, nav, reference, tickers = shared.CONTEXT
    config = IntradayConfig(start=str(evaluation[0].date()), end=str(evaluation[-1].date()),
        window=WINDOW, commission=0, slippage=.0005, initial_stop=key['initial_stop'],
        profit_multiple=key['profit_target_rate'] / .005)
    result = run_intraday_backtest(prices, flags, key['strategy_id'], key['exit_policy'], days, daily, config, auxiliary)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    record = save_case(target, result, config, key, nav, reference, tickers)
    if key['profit_target_rate'] == .015:
        old = baseline_folder(Path(root), key)
        finished_case(old)
        for name in (*TABLES, 'all_country_comparison', 'topix_etf_comparison'):
            pd.testing.assert_frame_equal(pd.read_csv(target / f'{name}.csv', float_precision='round_trip'),
                pd.read_csv(old / f'{name}.csv', float_precision='round_trip'), check_exact=False, rtol=1e-12, atol=1e-8)
        write_json(target / 'baseline-parity.json', dict(passed=True, baseline=str(old),
                   baseline_proof_sha256=digest(old / 'completed.json')))
    return record


def case_folder(output, row):
    return output / row.asset_class / WINDOW / row.strategy_id / f'{row.exit_policy}_stop_{row.initial_stop:.3f}' / f'tp_{row.profit_target_rate:.3f}'


def run(root, output):
    approval_path = output / 'approval.json'
    approval = json.loads(approval_path.read_text(encoding='utf-8'))
    if approval['status'] != 'approved' or approval['cases'] != COUNT:
        raise ValueError('896条件の採用承認が必要です')
    base, contexts = verify_inputs(root)
    code = base['code'] | {'scripts/run_intraday_universe_parallel.py': digest(REPO / 'scripts/run_intraday_universe_parallel.py'),
                           Path(__file__).relative_to(REPO).as_posix(): digest(Path(__file__))}
    identity = dict(base=base, code=code, contexts=contexts, approval_sha256=digest(approval_path),
        baseline_sha256=digest(root / 'primary-run-03/run.json'),
        wide_baseline_sha256=digest(root / 'wide-stops-20261113-01/run.json'), targets=list(TARGETS), stops=list(STOPS))
    state_path = output / 'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('再開時の入力・コード・条件が不一致です')
    else:
        state = dict(status='running', identity=identity, completed_cases=0)
        for name in code:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((REPO / name).read_bytes())
        write_json(state_path, state)
    records = []
    for strategy in STRATEGIES:
        for asset in ('stock', 'etf'):
            name = f'contexts/{asset}-{strategy}.pickle'
            with ProcessPoolExecutor(max_workers=8, initializer=shared.initialize_context,
                    initargs=(str(root / 'primary-run-03' / name), contexts[name])) as executor:
                pending = {}
                for policy in 'CD':
                    for stop in STOPS:
                        for profit in TARGETS:
                            key = dict(asset_class=asset, window=WINDOW, strategy_id=strategy,
                                       exit_policy=policy, initial_stop=stop, profit_target_rate=profit)
                            target = output / asset / WINDOW / strategy / f'{policy}_stop_{stop:.3f}' / f'tp_{profit:.3f}'
                            for path in (target, target.with_name(target.name + '.partial')):
                                if not path.resolve().is_relative_to(output.resolve()):
                                    raise ValueError('出力先が指定フォルダの外です')
                            record = finished_case(target)
                            if record is not None and (profit != .015 or (target / 'baseline-parity.json').exists()):
                                records.append(record)
                            else:
                                if record is not None:
                                    # 保存済み原票の未完了照合を再開する。
                                    old = baseline_folder(root, key)
                                    finished_case(old)
                                    for table in (*TABLES, 'all_country_comparison', 'topix_etf_comparison'):
                                        pd.testing.assert_frame_equal(pd.read_csv(target / f'{table}.csv'), pd.read_csv(old / f'{table}.csv'), check_exact=False, rtol=1e-12, atol=1e-8)
                                    write_json(target / 'baseline-parity.json', dict(passed=True, baseline=str(old), baseline_proof_sha256=digest(old / 'completed.json')))
                                    records.append(record)
                                    continue
                                pending[executor.submit(execute, key, str(target), str(root))] = key
                for future in as_completed(pending):
                    records.append(future.result())
                    state.update(completed_cases=len(records), current_case=pending[future])
                    write_json(state_path, state)
                    print(f'保存 {len(records)}/{COUNT} {pending[future]}', flush=True)
    pd.DataFrame(records).to_csv(output / 'summary.csv', index=False, float_format='%.17g')
    state.update(status='completed', completed_cases=len(records))
    write_json(state_path, state)


def analyze(root, output):
    state = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    if state['status'] != 'completed' or state['completed_cases'] != COUNT:
        raise ValueError('全896条件の完了が必要です')
    for name, expected in state['identity']['code'].items():
        if digest(output / 'code' / name) != expected or digest(REPO / name) != expected:
            raise ValueError(f'解析コードの同一性が不一致です {name}')
    frame = pd.read_csv(output / 'summary.csv', float_precision='round_trip')
    expected = {(a, s, p, st, tp) for a in ('stock', 'etf') for s in STRATEGIES for p in 'CD' for st in STOPS for tp in TARGETS}
    if len(frame) != COUNT or set(frame[KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError('組合せが不一致です')
    checks, details, events, held_rows = [], [], [], []
    sessions = pd.read_csv(root / 'sessions.csv').Date.tolist()[5:]
    for row in frame.itertuples():
        folder = case_folder(output, row)
        finished_case(folder)
        cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
        if cfg['profit_multiple'] * cfg['ratchet_reference_stop'] != row.profit_target_rate:
            raise ValueError('利確幅が不一致です')
        trades = pd.read_csv(folder / 'trades.csv', float_precision='round_trip')
        held = pd.read_csv(folder / 'positions.csv', float_precision='round_trip')
        daily = pd.read_csv(folder / 'daily.csv', index_col=0, float_precision='round_trip')
        bars = pd.read_csv(folder / 'bars.csv', index_col=0, float_precision='round_trip')
        quality = pd.read_csv(folder / 'quality_events.csv')
        if daily.index.tolist() != sessions[:len(daily)] or bool(row.evaluation_complete) != (len(daily) == 32):
            raise ValueError('評価期間の保存が不一致です')
        if bool(row.rank_eligible) != bool(len(daily) == 32 and quality.empty and held.empty):
            raise ValueError('参考値の区分が不一致です')
        if len(trades) != row.trade_count or len(quality) != row.quality_event_count or bars.cash.lt(-1e-6).any():
            raise ValueError('取引・品質件数または現金が不一致です')
        close(daily.nav, daily.cash + daily.market_value)
        close(bars.nav, bars.cash + bars.market_value)
        close(row.final_nav, cfg['initial_cash'] + trades.net_pnl.sum() + held.unrealized_pnl.sum())
        close(row.total_costs, trades.costs.sum() + held.entry_costs.sum())
        close(row.max_drawdown, (bars.nav/bars.nav.cummax()-1).min())
        close(row.total_return, row.final_nav/cfg['initial_cash']-1)
        close(row.final_nav-cfg['initial_cash'], pd.read_csv(folder / 'contributions.csv').total_pnl.sum())
        if len(trades):
            close(trades.net_pnl, trades.quantity * trades.exit_price - trades.entry_cost)
            close(trades.entry_cost, cfg['purchase_budget'])
            entry, exit_time = pd.to_datetime(trades.entry_time), pd.to_datetime(trades.exit_time)
            if not entry.eq(pd.to_datetime(trades.signal_bar_start)+pd.Timedelta(5,unit='min')).all() or not entry.dt.date.eq(exit_time.dt.date).all() or not entry.dt.strftime('%H:%M').between('09:05','09:25').all() or not exit_time.dt.strftime('%H:%M').le('09:30').all():
                raise ValueError('売買時刻が不一致です')
        if row.profit_target_rate == .015:
            if not json.loads((folder / 'baseline-parity.json').read_text(encoding='utf-8'))['passed']:
                raise ValueError('既存結果の照合が不一致です')
        key = {name:getattr(row,name) for name in KEYS}
        losses = trades.loc[trades.net_pnl.lt(0),'net_pnl']
        details.append(dict(**key, take_profit_count=int(trades.exit_reason.eq('take_profit').sum()),
            loss_stop_count=int((trades.exit_reason.isin(['stop','gap_stop']) & trades.net_pnl.lt(0)).sum()),
            time_exit_count=int(trades.exit_reason.eq('window_end').sum()),
            average_loss_amount=float(-losses.mean()) if len(losses) else None))
        checks.append(dict(**key, accounting_passed=True, baseline_parity=row.profit_target_rate == .015))
        if len(quality): events.append(quality.assign(**key))
        if len(held): held_rows.append(held.assign(**key))
    analysis = output / 'analysis'
    analysis.mkdir(exist_ok=True)
    result = frame.merge(pd.DataFrame(details), on=KEYS, validate='one_to_one')
    base = result[result.profit_target_rate.eq(.015)].drop(columns=['profit_target_rate'])
    paired = result.merge(base, on=KEYS[:-1], suffixes=('','_baseline'), validate='many_to_one')
    paired['comparable'] = paired.rank_eligible & paired.rank_eligible_baseline & paired.trade_count.gt(0) & paired.trade_count_baseline.gt(0)
    paired['same_period'] = paired.evaluation_complete & paired.evaluation_complete_baseline
    paired['asset_difference'] = (paired.final_nav-paired.final_nav_baseline).where(paired.same_period)
    paired.to_csv(analysis / 'comparison.csv', index=False, float_format='%.17g')
    result.to_csv(analysis / 'all_896_conditions.csv', index=False, float_format='%.17g')
    pd.DataFrame(checks).to_csv(analysis / 'accounting_checks.csv', index=False)
    if events: pd.concat(events,ignore_index=True).to_csv(analysis / 'quality_impacts.csv',index=False)
    if held_rows: pd.concat(held_rows,ignore_index=True).to_csv(analysis / 'unclosed_positions.csv',index=False)
    valid = paired[paired.comparable & ~paired.profit_target_rate.eq(.015)]
    improved, worse = int(valid.asset_difference.gt(.01).sum()), int(valid.asset_difference.lt(-.01).sum())
    lines = ['# 朝9時30分・利確幅の比較', '',
        '普通株3,685・ETF442、2026年9月25日〜11月11日の32営業日。購入9:05〜9:25、残る保有を9:30に手仕舞い。各区分初期1,000万円、費用込み購入枠10万円、手数料0%・スリッページ0.05%、税引前。', '',
        '全7入口・出口C/D・損切り0.3/0.5/0.8/1/1.2/1.5/2/3%・初期利確1.5/2/3/5%の896条件。出口Cは固定利確、出口Dは初期利確から上昇に応じて目標も切り上げる。損切り・出口D利確の切り上げ刻みは0.5%。', '',
        f'896条件の原票会計を独立照合し、初期利確1.5%の既存224条件と全表が一致した。完走{int(frame.evaluation_complete.sum())}条件、終端価格不足による途中停止{int((~frame.evaluation_complete).sum())}条件。', '',
        f'同じ入口・出口・損切り等の1.5%条件との両方が完走・価格経路品質・決済ありを満たす追加比較は{len(valid)}件。資産増加は{improved}件、減少は{worse}件、差が1銭以内は{len(valid)-improved-worse}件。', '',
        '| 対象 | 入口 | 出口 | 損切り | 初期利確 | 資産増減 | 1.5%との差 | 利確決済 | 時間決済 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    names = {key:value[0] for key,value in VERSIONS.items()} | {'minervini_screen_v1':'ミネルヴィニ','rsi2_screen_v1':'RSI2','rsi14_screen_v1':'RSI14'}
    for row in valid.sort_values('final_nav',ascending=False).head(20).itertuples():
        lines.append(f'| {row.asset_class} | {names[row.strategy_id]} | {row.exit_policy} | {row.initial_stop:.1%} | {row.profit_target_rate:.1%} | {row.final_nav-10000000:+,.0f}円 | {row.asset_difference:+,.0f}円 | {row.take_profit_count} | {row.time_exit_count} |')
    lines += ['', '損切り・利確の先行成立を時間手仕舞いより先に処理する。9時30分は9時25分足終値による近似。未決済保有・保有中欠損を含む条件の優劣判定は保留する。32営業日の短期標本・固定一覧の生存者バイアス・多数設定からの選択を含む探索試算。ミネルヴィニは準備不足による判定機会0。', '',
        'analysis/all_896_conditions.csvに全結果と出口件数、comparison.csvに既存利確幅との差、accounting_checks.csvに会計照合、quality_impacts.csvに保有中欠損、unclosed_positions.csvに未決済を保存した。取引数は決済件数。原票は各条件フォルダ、固定コードと再開同一性はcode/とrun.jsonに保存した。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(output / 'completion.json',dict(status='completed_with_reference_limitations',cases=896,
        baseline_parity_cases=224,additional_cases=672,comparable_additional_cases=len(valid),improved=improved,worse=worse,
        equal=len(valid)-improved-worse,full_period_cases=int(frame.evaluation_complete.sum()),
        incomplete_cases=int((~frame.evaluation_complete).sum()),accounting_passed=True,
        run_sha256=digest(output/'run.json'),report_sha256=digest(output/'REPORT.md'),
        baseline_parity_hashes={p.relative_to(output).as_posix():digest(p) for p in output.rglob('baseline-parity.json')},
        output_hashes={p.relative_to(output).as_posix():digest(p) for p in analysis.iterdir() if p.is_file()}))
    print(f'全896条件の照合・比較・保存完了。比較可能{len(valid)}件、改善{improved}件。',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--analyze',action='store_true')
    args = parser.parse_args()
    root,output = Path(args.data),Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    guard = acquire_price_lock(output/'runner.lock')
    try:
        if args.analyze: analyze(root,output)
        else: run(root,output)
    finally:
        release_price_lock(guard)
