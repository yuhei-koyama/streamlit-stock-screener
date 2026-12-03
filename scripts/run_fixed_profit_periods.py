"""残りの期間別54ケースを計算し、固定利確72・旧28・オルカンを比較する。"""
from dataclasses import asdict
from pathlib import Path
import gc
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_after_tax_search import read_pickle
from scripts.run_fixed_profit_capital import OUTPUT as FULL,PREVIOUS
from scripts.run_and_swing_capital import BASELINE,CACHE,PARENTS,PERIODS,configuration,save_case,liquidation_checked,benchmark_rows
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_whole_share_comparison import verify_result
from scripts.evaluate_whole_share_conditions import curve_metrics,checked
from stock_screener.and_swing import compose_and_flags,slice_actions
from stock_screener.backtest_signals import RSI2
from stock_screener.fixed_profit import ENTRIES,fixed_profit_settings
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest

OUTPUT = REPO/'artifacts/fixed-profit-periods-20261119-01'
SUBPERIODS = {k:v for k,v in PERIODS.items() if k!='2019_2025'}


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def canonical_identity(value):
    """JSONへ保存した後も、期間のtuple／listの型差で誤停止しないようにする。"""
    return json.loads(json.dumps(value))


def initialize(output):
    inputs = {}
    for source in (FULL,PREVIOUS):
        proof = json.loads((source/'completion.json').read_text(encoding='utf-8'))
        if proof['status']!='completed_and_reviewed':
            raise ValueError('参照する保存結果の最終照合が未完了です')
        verify_files(source,proof['hashes'])
        old = json.loads((source/'run.json').read_text(encoding='utf-8'))
        for name,value in old['identity']['inputs'].items():
            if digest(REPO/name)!=value:
                raise ValueError('参照入力が変更されています '+name)
            inputs[name] = value
        for name in ('completion.json','run.json','all_conditions.csv','annual_wealth.csv',
                     'monthly_with_all_country.csv','drawdown_periods.csv'):
            inputs[str((source/name).relative_to(REPO))] = digest(source/name)
    code = [Path(__file__),REPO/'scripts/review_fixed_profit_capital.py',
        REPO/'scripts/run_fixed_profit_capital.py',REPO/'scripts/run_and_swing_capital.py',
        REPO/'scripts/run_exit_ef_comparison.py',REPO/'scripts/run_whole_share_comparison.py',
        REPO/'scripts/evaluate_whole_share_conditions.py',REPO/'scripts/review_whole_share_comparison.py',
        REPO/'scripts/run_after_tax_search.py',REPO/'tests/test_fixed_profit_periods.py',
        REPO/'docs/specs/fixed-profit-periods-v1.md',*REPO.joinpath('stock_screener').glob('*.py')]
    identity = dict(inputs=inputs,code={str(p.relative_to(REPO)):digest(p) for p in code},
        settings=fixed_profit_settings(),periods=SUBPERIODS,
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))
    identity = canonical_identity(identity)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'run.json').exists():
        state = json.loads((output/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity:
            raise ValueError('コード・入力・条件が違います。新しい保存先が必要です')
        if (output/'completion.json').exists():
            raise ValueError('完了済みです。保存結果を参照してください')
    else:
        state = dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(output/'run.json',state)
        write_json(output/'approval.json',dict(user_request='残る検証を開始して',date='2026-11-19',
            scope='固定利確18設定×未実行の3独立期間＝54ケース。既存連続18と旧28を再利用。新規取得なし'))
        pd.DataFrame(fixed_profit_settings()).to_csv(output/'settings.csv',index=False)
        for name in identity['code']:
            target = output/'code'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(REPO/name,target)
        shutil.copy2(REPO/'docs/specs/fixed-profit-periods-v1.md',output/'specification.md')
    return state


def write_report(output,new,fixed,existing,bench,robust,seconds):
    lines = ['# 固定利確の期間別54ケースと全期間比較','',
        '初期100万円・1銘柄上限10万円・100株／S株、固定利確8/16/24%、損切り8%、手数料0%・スリッページ0.05%。18設定を3区間で独立運用した54ケースを追加。連続固定利確18と既存28を再利用し、株式100ケース・オルカン4期間を比較した。',
        '', '## 追加3期間の最良試算額', '',
        '| 期間 | 固定利確の最良設定 | 課税後清算額 | 年率 | 清算最大下落率 | 同額オルカン | 超過ケース数 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for period,group in new.groupby('period',sort=False):
        best = group.sort_values('liquidation_nav',ascending=False).iloc[0]
        fund = bench[bench.period.eq(period)].iloc[0]
        lines.append(f'| {period} | {best["name"]} | {best.liquidation_nav:,.0f}円 | {best.liquidation_cagr:.2%} | {best.liquidation_max_drawdown:.2%} | {fund.liquidation_nav:,.0f}円 | {int(group.beats_all_country.sum())}/18 |')
    lines += ['', '## 設定を固定した期間別比較', '',
        '下表は設定を後から期間ごとに切り替えた運用成績ではない。同じ設定を4期間で比べ、区間ごとの勝ち負けと品質を示す。',
        '', '| 設定 | 3独立区間の超過数 | 最低の年率差 | 連続7年のオルカン差 | 全期間価格条件 |',
        '|---|---:|---:|---:|---|']
    for r in robust.itertuples():
        lines.append(f'| {r.name} | {r.subperiod_wins}/3 | {r.worst_subperiod_cagr_excess*100:+.2f}ポイント | {r.continuous_excess_yen:+,.0f}円 | {"充足" if r.all_price_comparable else "参考値含む"} |')
    lines += ['', '## 比較方法と制約', '',
        '各区間は最初の営業日の引けから判定し、現金100万円・保有0・税台帳0で開始。指標だけは区間前の保存履歴で準備。連続運用の年別表を切り出す方法とは異なる。分割・配当を元の日付から区間内の営業日位置へ付け直し、区間末のS株予約を次の区間へ引き継いでいない。',
        'Anti併用ありの固定利確と、同じ入口・同じ期間のAnti反対だけの基準との差が利確追加の比較。Antiなしとの比較は売却シグナルの削除も含むため、その影響を分けて保存した。全期間A8の補助比較を短い独立区間へ流用していない。',
        '配当込み調整価格の単純な入口診断ではなく、名目価格・整数株・余力・受渡年課税・税拘束と還付・源泉税後配当入金近似・期末仮清算を含む。損失繰越・他口座・実際の配当支払日・当時のS株取扱可否等は省略。オルカンは実基準価額で同額を保有する非課税相当で、歴史上のNISA枠は再現しない。',
        'S株は利確到達後も翌売却可能な寄付の成行価格となり、利益を保証しない。寄付を先に処理し、その後の高安の両到達は損切り優先。固定水準は分割以外で変えない。期末清算はS株も含め終値の仮売却として評価する。',
        '価格欠損・出来高0・端数・期末売却等の影響を保存し、品質に問題のある成績は参考値。固定対象一覧の生存者バイアス、少標本、過去期間の反復探索を引き継ぐ。期間ごとの最良設定を事後的に繋いだ資産推移は作らない。',
        '', '## 保存内容', '',
        'all_conditions.csvが新規54、fixed_all_periods.csvが連続を含む固定利確72、comparison_with_existing.csvが既存28を加えた株式100、ranking_with_all_country.csvがオルカン4を加えた104行。robustness.csvに同じ18設定の期間別安定性。',
        'paired_comparisons.csvは同入口・同期間の従来Anti売却との差、signal_mode_comparisons.csvは同利確幅でAnti併用の有無を変えた差。annual_wealth.csvとmonthly_with_all_country.csvに全比較の年・月別、daily_liquidation/に新規54の日次清算。',
        'cases/に新規原票、accounting_checks.csvに全54の別会計再生、drawdown_periods.csvに新規・既存の下落期間。既存の原票と日次清算は各source列と過去保存先へ接続する。benchmarks/に4期間の同額オルカン。',
        'run.json・approval.json・code/・各completed.json・completion.jsonが開始指示、固定条件と入力、完了証跡。別端末での再計算・原票確認には既存参照元も必要。',
        f'計算・保存・会計再生・集計は{seconds:.1f}秒。実装・動作テスト・後続の注文照合と所見作成は別。新規価格取得・補正なし。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output=OUTPUT):
    started = time.perf_counter()
    state = initialize(output)
    market,actions,full_days,nav = read_pickle(BASELINE/'nominal.pickle')
    if len(market)!=3641:
        raise ValueError('3,641銘柄が一致しません')
    raw = {s:read_pickle(CACHE/f'baseline-2019_2025-{s}.pickle') for s in PARENTS}
    rows,checks,years,months,downs,benchmarks = [],[],[],[],[],[]
    for period,(start,end) in SUBPERIODS.items():
        days = full_days[(full_days>=start)&(full_days<=end)]
        cfg = configuration(days)
        local_actions = slice_actions(actions,full_days,days)
        fund,fund_row,_ = benchmark_rows(period,days,nav,output)
        benchmarks.append(fund_row)
        for entry in ENTRIES:
            signals = raw[entry['anti']] if entry['kind']=='single' else {
                t:compose_and_flags(raw[entry['anti']][t],raw[RSI2][t],entry['anti'],'anti_only') for t in market}
            strategy = entry['anti'] if entry['kind']=='single' else 'and_swing--'+entry['anti']+'--anti_only'
            ctx = compile_context(market,signals,local_actions,days,strategy)
            if entry['kind']=='and':
                del signals
            for setting in [s for s in fixed_profit_settings() if s['entry_id']==entry['entry_id']]:
                case_id = period+'--'+setting['setting_id']
                path = output/'cases'/case_id
                marker = path/'completed.json'
                if marker.exists():
                    verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes'])
                    result = load_case(path)
                else:
                    result = run_whole_share_backtest(ctx,cfg,'J',fixed_profit=setting['profit'],
                                                     fixed_profit_with_signal=setting['with_signal'])
                    save_case(path,result)
                    result = load_case(path)
                expected = asdict(cfg)|dict(strategy=strategy,exit_policy='J',fixed_profit=setting['profit'],
                                           fixed_profit_with_signal=setting['with_signal'])
                if result['config']!=expected:
                    raise ValueError('保存設定が不一致です')
                checked_case = verify_result(result,ctx)
                curve = liquidation_checked(result)
                risk = curve_metrics(curve.nav,1_000_000)
                checked(risk['cagr'],result['metrics']['liquidation_cagr'])
                target = output/'daily_liquidation'
                target.mkdir(exist_ok=True)
                curve.to_csv(target/(case_id+'.csv'),float_format='%.17g')
                trades,events,positions = result['trades'],result['events'],result['positions']
                stp = trades[trades.exit_reason.eq('S_next_open_take_profit')] if len(trades) else pd.DataFrame()
                row = dict(**{**setting,'name':setting['label']},**result['metrics'],period=period,case_id=case_id,
                    source=str(path.relative_to(REPO)),strategy=strategy,exit_policy='J',new_this_run=True,is_fixed_profit=True,
                    liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],
                    average_invested_ratio=float((result['daily'].market_value/result['daily'].nav).mean()),
                    cash_only_days=int(result['daily'].positions.eq(0).sum()),
                    purchases=int(events.kind.eq('buy').sum()) if len(events) else 0,
                    take_profit_trades=int(trades.exit_reason.str.contains('take_profit').sum()) if len(trades) else 0,
                    s_take_profit_trades=len(stp),s_take_profit_capital_losses=int(stp.capital_pnl.lt(0).sum()) if len(stp) else 0,
                    stop_trades=int(trades.exit_reason.str.contains('stop').sum()) if len(trades) else 0,
                    anti_exits=int(trades.exit_reason.eq('opposite_signal').sum()) if len(trades) else 0,
                    terminal_pending_exits=int(positions.pending_exit.notna().sum()) if len(positions) else 0,
                    quality_status='確認可能' if result['metrics']['price_comparable'] else '参考値',
                    excess_yen=float(result['metrics']['liquidation_nav']-fund.iloc[-1]),
                    beats_all_country=bool(result['metrics']['liquidation_nav']>fund.iloc[-1]))
                rows.append(row)
                for y in annual_rows(case_id,curve,result['daily'].nav,1_000_000):
                    years.append(dict(**y,setting_id=setting['setting_id'],period=period))
                amounts = curve.nav.resample('ME').last()
                returns = amounts.pct_change()
                returns.iloc[0] = amounts.iloc[0]/1_000_000-1
                months.extend(dict(period=period,setting_id=setting['setting_id'],month=d,nav=amounts.loc[d],monthly_return=v)
                              for d,v in returns.items())
                down = drawdown_periods(curve.nav)
                if len(down):
                    down.insert(0,'case_id',case_id)
                    down.insert(1,'period',period)
                    down.insert(2,'setting_id',setting['setting_id'])
                    downs.append(down)
                checks.append(dict(case_id=case_id,period=period,setting_id=setting['setting_id'],**checked_case,liquidation_curve=True))
                write_json(marker,dict(status='completed_and_accounting_checked',
                    hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
                print('期間別完了',len(rows),'/54',period,setting['label'],round(row['liquidation_nav']),flush=True)
                del result,curve
                gc.collect()
            del ctx
            gc.collect()
    new = pd.DataFrame(rows)
    full = pd.read_csv(FULL/'all_conditions.csv',float_precision='round_trip').drop(columns='is_new',errors='ignore')
    full['new_this_run'],full['is_fixed_profit'] = False,True
    full['case_id'] = full.period+'--'+full.setting_id
    fixed = pd.concat([new,full],ignore_index=True)
    existing = pd.read_csv(PREVIOUS/'all_conditions.csv',float_precision='round_trip')
    existing['new_this_run'],existing['is_fixed_profit'] = False,False
    _,full_bench,_ = benchmark_rows('2019_2025',full_days,nav,output)
    benchmarks.append(full_bench)
    bench = pd.DataFrame(benchmarks)
    bench['case_id'] = bench.period+'--all_country'
    comparison = pd.concat([fixed,existing],ignore_index=True)
    ranking = pd.concat([comparison,bench],ignore_index=True).sort_values(['period','liquidation_nav'],ascending=[True,False])
    ranking['wealth_rank'] = ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    if len(new)!=54 or len(fixed)!=72 or len(comparison)!=100 or len(ranking)!=104 or comparison.duplicated(['period','setting_id']).any():
        raise AssertionError('54新規・72固定利確・100株式・104比較の件数不一致')
    for name,table in [('all_conditions',new),('fixed_all_periods',fixed),('comparison_with_existing',comparison),
                       ('ranking_with_all_country',ranking),('accounting_checks',pd.DataFrame(checks))]:
        table.to_csv(output/(name+'.csv'),index=False,float_format='%.17g')
    old_years = pd.read_csv(FULL/'annual_wealth.csv',float_precision='round_trip')
    sub_years = pd.read_csv(PREVIOUS/'annual_wealth.csv',float_precision='round_trip')
    sub_years = sub_years[sub_years.period.ne('2019_2025')]
    year_table = pd.concat([pd.DataFrame(years),old_years,sub_years],ignore_index=True)
    year_table['case_id'] = year_table.period+'--'+year_table.setting_id
    year_table.to_csv(output/'annual_wealth.csv',index=False,float_format='%.17g')
    old_months = pd.read_csv(FULL/'monthly_with_all_country.csv',float_precision='round_trip')
    sub_months = pd.read_csv(PREVIOUS/'monthly_with_all_country.csv',float_precision='round_trip')
    sub_months = sub_months[sub_months.period.ne('2019_2025')]
    pd.concat([pd.DataFrame(months),old_months,sub_months],ignore_index=True).to_csv(output/'monthly_with_all_country.csv',index=False,float_format='%.17g')
    old_downs = pd.read_csv(FULL/'drawdown_periods.csv')
    old_downs['period'] = '2019_2025'
    old_downs['case_id'] = old_downs.period+'--'+old_downs.setting_id
    base_downs = pd.read_csv(PREVIOUS/'drawdown_periods.csv')
    split = base_downs.case_id.str.split('--',n=1,expand=True)
    base_downs['period'],base_downs['setting_id'] = split[0],split[1]
    pd.concat([*downs,old_downs,base_downs],ignore_index=True).to_csv(output/'drawdown_periods.csv',index=False)
    pairs,modes,robust = [],[],[]
    for setting in fixed_profit_settings():
        group = fixed[fixed.setting_id.eq(setting['setting_id'])].copy()
        for row in group.to_dict('records'):
            base_id = setting['anti'] if setting['kind']=='single' else 'and_swing--'+setting['anti']+'--anti_only'
            base = existing[existing.period.eq(row['period'])&existing.setting_id.eq(base_id)].iloc[0]
            pairs.append(dict(period=row['period'],setting_id=setting['setting_id'],baseline_id=base_id,
                comparison_type='利確追加のみ' if setting['with_signal'] else '利確追加＋Anti売却削除',
                wealth_difference=row['liquidation_nav']-base.liquidation_nav,
                drawdown_difference=row['liquidation_max_drawdown']-base.liquidation_max_drawdown))
        relative = group.merge(bench[['period','liquidation_cagr']],on='period',suffixes=('','_fund'))
        sub = relative[relative.period.ne('2019_2025')]
        whole = relative[relative.period.eq('2019_2025')].iloc[0]
        robust.append(dict(setting_id=setting['setting_id'],name=setting['label'],
            subperiod_wins=int(sub.beats_all_country.sum()),all_period_wins=int(relative.beats_all_country.sum()),
            worst_subperiod_cagr_excess=float((sub.liquidation_cagr-sub.liquidation_cagr_fund).min()),
            continuous_excess_yen=whole.excess_yen,continuous_nav=whole.liquidation_nav,
            all_price_comparable=bool(relative.price_comparable.all())))
    for (period,entry,profit),group in fixed.groupby(['period','entry_id','profit']):
        a,b = group.loc[group.with_signal].iloc[0],group.loc[~group.with_signal].iloc[0]
        modes.append(dict(period=period,entry_id=entry,profit=profit,wealth_difference=a.liquidation_nav-b.liquidation_nav,
                          drawdown_difference=a.liquidation_max_drawdown-b.liquidation_max_drawdown))
    robust = pd.DataFrame(robust).sort_values(['subperiod_wins','worst_subperiod_cagr_excess','continuous_nav'],ascending=False)
    pd.DataFrame(pairs).to_csv(output/'paired_comparisons.csv',index=False,float_format='%.17g')
    pd.DataFrame(modes).to_csv(output/'signal_mode_comparisons.csv',index=False,float_format='%.17g')
    robust.to_csv(output/'robustness.csv',index=False,float_format='%.17g')
    write_report(output,new,fixed,existing,bench,robust,time.perf_counter()-started)
    state.update(status='completed',elapsed_seconds=time.perf_counter()-started,
                 completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(output/'run.json',state)
    write_json(output/'completion.json',dict(status='completed',new_cases=54,fixed_cases=72,existing_cases=28,
        stock_cases=100,elapsed_seconds=state['elapsed_seconds'],
        hashes={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}))


if __name__=='__main__':
    run()
