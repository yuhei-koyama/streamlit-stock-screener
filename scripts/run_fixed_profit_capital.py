"""固定利確18ケース。旧Bの金融原票を再現してから新規設定を計算する。"""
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
from scripts.run_and_swing_capital import (BASELINE,CACHE,PARENTS,configuration,save_case,
    liquidation_checked,benchmark_rows)
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_whole_share_comparison import verify_result
from scripts.evaluate_whole_share_conditions import curve_metrics,checked
from stock_screener.and_swing import compose_and_flags
from stock_screener.backtest_signals import RSI2
from stock_screener.fixed_profit import ENTRIES,fixed_profit_settings
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import drawdown_periods

PREVIOUS = REPO/'artifacts/and-swing-capital-20261119-01'
OUTPUT = REPO/'artifacts/fixed-profit-capital-20261119-02'


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def initialize(output):
    proof = json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'))
    if proof['status']!='completed_and_reviewed' or proof['cases']!=28:
        raise ValueError('前回28ケースの最終照合が未完了です')
    verify_files(PREVIOUS,proof['hashes'])
    previous_run = json.loads((PREVIOUS/'run.json').read_text(encoding='utf-8'))
    for name,value in previous_run['identity']['inputs'].items():
        if digest(REPO/name)!=value:
            raise ValueError('前回の入力が変わっています '+name)
    files = [PREVIOUS/'completion.json',PREVIOUS/'run.json',PREVIOUS/'all_conditions.csv',
             PREVIOUS/'annual_wealth.csv',PREVIOUS/'monthly_with_all_country.csv']
    code = [Path(__file__),REPO/'scripts/run_and_swing_capital.py',REPO/'scripts/run_whole_share_comparison.py',
        REPO/'scripts/run_exit_ef_comparison.py',REPO/'scripts/evaluate_whole_share_conditions.py',
        REPO/'scripts/review_whole_share_comparison.py',REPO/'scripts/run_after_tax_search.py',
        REPO/'tests/test_fixed_profit.py',REPO/'tests/test_fixed_profit_capital.py',
        REPO/'docs/specs/fixed-profit-capital-v1.md',
        *REPO.joinpath('stock_screener').glob('*.py')]
    identity = dict(inputs=previous_run['identity']['inputs']|{str(p.relative_to(REPO)):digest(p) for p in files},
        code={str(p.relative_to(REPO)):digest(p) for p in code},plan=fixed_profit_settings(),
        start='2019-01-04',end='2025-12-30',runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))
    output.mkdir(parents=True,exist_ok=True)
    state_path = output/'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity']!=identity:
            raise ValueError('入力・コード・計画が変わりました。新しい保存先が必要です')
        if (output/'completion.json').exists():
            raise ValueError('完了済みです。保存結果を参照してください')
    else:
        state = dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(state_path,state)
        write_json(output/'approval.json',dict(call='call_19fbbfd326d54695ada57ad623c9fda5',new_cases=18,
            answers=['3入口で比較する','この利確幅・売却ルールを承認する','実装・検算・初回18ケースの試算と保存を承認する'],
            scope='連続2019〜2025年。固定利確8/16/24%、初期損切り8%、Anti反対併用なし／あり。新規取得なし'))
        pd.DataFrame(fixed_profit_settings()).to_csv(output/'settings.csv',index=False)
        for name in identity['code']:
            target = output/'code'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(REPO/name,target)
        shutil.copy2(REPO/'docs/specs/fixed-profit-capital-v1.md',output/'specification.md')
    return state


def assert_financial_tables_equal(current,old):
    """CSVの文字列日付・空欄だけを型統一し、金融値は変更せず比較する。"""
    compared = {}
    for name,value in current.items():
        if not isinstance(value,pd.DataFrame):
            continue
        a,b = value.copy(),old[name].copy()
        for column in a:
            if pd.api.types.is_datetime64_any_dtype(a[column]):
                b[column] = pd.to_datetime(b[column])
            elif a[column].dtype==object or b[column].dtype==object:
                a[column] = a[column].astype(object).where(a[column].notna(),None)
                b[column] = b[column].astype(object).where(b[column].notna(),None)
        pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-6)
        compared[name] = len(value)
    return compared


def check_old_b(context,cfg,reference,output):
    current = run_whole_share_backtest(context,cfg,'B')
    old = load_case(reference)
    compared = assert_financial_tables_equal(current,old)
    checked(current['metrics']['liquidation_nav'],old['metrics']['liquidation_nav'])
    verify_result(current,context)
    write_json(output/'regression_checks.json',dict(status='passed',policy='B',
        source=str(reference.relative_to(REPO)),compared_tables=compared,
        liquidation_nav=current['metrics']['liquidation_nav'],method='既存Bを再計算し全金融DataFrameを旧原票へ照合'))


def report(output,summary,combined,seconds):
    ranking = combined.sort_values('liquidation_nav',ascending=False)
    lines = ['# 固定利確18ケースの課税後比較','',
        '国内普通株3,641、連続2019〜2025年、初期100万円・1銘柄10万円・100株／S株。利確8/16/24%、損切り8%を固定し、Anti反対売却の併用なし／ありを比較。RSI回復、保有期限、価格切り上げは加えない。',
        '手数料0%、成行スリッページ0.05%、受渡年内の譲渡課税・配当源泉税の既存近似と期末仮清算を継承。通常100株の利確は目標価格で約定する保守的近似、S株は到達確認後の翌売却可能な寄付で成行売却する。',
        '', '## 既存7設定とオルカンを含む比較', '',
        '| 条件 | 課税後清算額 | 年率 | 清算最大下落率 | オルカン差 | 平均資金稼働率 | 品質 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in ranking.to_dict('records'):
        lines.append(f"| {r['name']} | {r['liquidation_nav']:,.0f}円 | {r['liquidation_cagr']:.2%} | {r['liquidation_max_drawdown']:.2%} | {r['excess_yen']:+,.0f}円 | {r['average_invested_ratio']:.2%} | {r['quality_status']} |")
    lines += ['', f"新規18ケースの試算額でオルカンを上回るものは{int(summary.beats_all_country.sum())}件。品質条件を満たす超過は{int((summary.beats_all_country&summary.price_comparable).sum())}件。", '',
        '## 効果の切り分け', '',
        'Anti反対を併用した固定利確と、同じ入口・Anti反対だけの従来運用を比較すれば、利確を追加した差を確認できる。利確・損切りのみと従来Anti反対売却との比較は、利確追加とAnti売却削除の両方を含む。同じ利確幅の併用あり／なしも対照した。',
        'paired_comparisons.csvは各新規設定と同じ入口・Anti反対のみの基準との差。signal_mode_comparisons.csvは同じ入口・利確幅でAnti売却を加えた差。結果は今回の資金・課税・再購入込みの運用差であり、元の取引への単純な価格差ではない。',
        '', '## 約定と品質', '',
        '寄付で既存OCOを先に処理し、その後の高安で両方に触れ順序不明なら損切りを優先する。通常100株の利確には成行スリッページを加えず、S株は翌寄付のスリッページを反映する。S株は利確条件で予約しても、実際の売却価格が低く取得原価割れとなる場合がある。',
        '固定水準は分割・併合だけで単位調整し、上昇に合わせて動かさない。Anti反対を併用しない方式では、その売却シグナルを使わない。期末に翌営業日がないS株予約は未約定の保有として残し、期末清算は既存どおり終値の仮売却で評価する。',
        '固定一覧の生存者バイアス、少標本・同期間反復探索、価格欠損・出来高0・端数処理・期末売却とS株・配当支払日の近似を引き継ぐ。品質影響がある結果は参考値。オルカンは実基準価額による同額非課税相当で過去NISA枠を再現しない。',
        '', '## 保存', '',
        'all_conditions.csvは新規18、comparison_with_existing.csvは既存7を加えた25、ranking_with_all_country.csvはオルカンを加えた26設定。annual_wealth.csvとmonthly_with_all_country.csvに既存・オルカンを含む年・月比較。',
        'cases/が18設定の売買・保有・配当・分割・税・見送り・注文・品質影響原票。daily_liquidation/とdrawdown_periods.csvが新規の日次清算・下落期間。source列とrun.jsonは既存比較原票の参照先を示す。',
        'accounting_checks.csvが全18の日次現金・株数・原価・税・清算評価の独立再生。regression_checks.jsonは旧B代表ケースの全金融表再現一致。code/・specification.md・approval.json・run.json・各completed.json・completion.jsonに入力とコードの同一性・開始承認・完了証跡。',
        f'計算・保存・会計再生・回帰確認・集計の所要時間{seconds:.1f}秒。実装・テスト・追加注文照合・所見作成の時間は含まない。新規価格取得なし。',
        '期間別の追加運用、対象・利確幅・売却ルールの拡張は、今回の結果を提示して別途開始確認する。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output=OUTPUT):
    started = time.perf_counter()
    state = initialize(output)
    market,actions,days,nav = read_pickle(BASELINE/'nominal.pickle')
    if len(market)!=3641 or days[0]!=pd.Timestamp('2019-01-04') or days[-1]!=pd.Timestamp('2025-12-30'):
        raise ValueError('評価対象または期間が不一致です')
    cfg = configuration(days)
    raw = {s:read_pickle(CACHE/f'baseline-2019_2025-{s}.pickle') for s in PARENTS}
    old = pd.read_csv(PREVIOUS/'all_conditions.csv',float_precision='round_trip')
    old = old[old.period.eq('2019_2025')].copy()
    old['is_new'] = False
    old['comparison_class'] = '既存・固定利確なし'
    old['profit'] = np.nan
    fund,fund_row,fund_annual = benchmark_rows('2019_2025',days,nav,output)
    fund_row.update(is_new=False,comparison_class='非課税基準',excess_yen=0.)
    annual = pd.read_csv(PREVIOUS/'annual_wealth.csv',float_precision='round_trip')
    annual = annual[annual.period.eq('2019_2025')].to_dict('records')
    monthly = pd.read_csv(PREVIOUS/'monthly_with_all_country.csv',parse_dates=['month'],float_precision='round_trip')
    monthly = monthly[monthly.period.eq('2019_2025')].to_dict('records')
    rows,checks,downs = [],[],[]
    for entry in ENTRIES:
        signals = raw[entry['anti']] if entry['kind']=='single' else {
            t:compose_and_flags(raw[entry['anti']][t],raw[RSI2][t],entry['anti'],'anti_only') for t in market}
        strategy = entry['anti'] if entry['kind']=='single' else 'and_swing--'+entry['anti']+'--anti_only'
        ctx = compile_context(market,signals,actions,days,strategy)
        if entry['kind']=='and':
            del signals
        if entry['kind']=='single' and not (output/'regression_checks.json').exists():
            source = REPO/old.loc[old.setting_id.eq(entry['anti']),'source'].iloc[0]
            check_old_b(ctx,cfg,source,output)
        for setting in [s for s in fixed_profit_settings() if s['entry_id']==entry['entry_id']]:
            path = output/'cases'/setting['setting_id']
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
                raise ValueError('固定利確の保存設定が不一致です')
            checked_case = verify_result(result,ctx)
            curve = liquidation_checked(result)
            risk = curve_metrics(curve.nav,1_000_000)
            checked(risk['cagr'],result['metrics']['liquidation_cagr'])
            target = output/'daily_liquidation'
            target.mkdir(exist_ok=True)
            curve.to_csv(target/(setting['setting_id']+'.csv'),float_format='%.17g')
            trades,events,positions = result['trades'],result['events'],result['positions']
            s_tp = trades[trades.exit_reason.eq('S_next_open_take_profit')] if len(trades) else pd.DataFrame()
            row = dict(**{**setting,'name':setting['label']},**result['metrics'],period='2019_2025',
                case_id=setting['setting_id'],source=str(path.relative_to(REPO)),strategy=strategy,exit_policy='J',
                is_new=True,comparison_class='新規・固定利確',liquidation_max_drawdown=risk['max_drawdown'],
                liquidation_score=risk['score'],average_invested_ratio=float((result['daily'].market_value/result['daily'].nav).mean()),
                cash_only_days=int(result['daily'].positions.eq(0).sum()),
                purchases=int(events.kind.eq('buy').sum()) if len(events) else 0,
                take_profit_trades=int(trades.exit_reason.str.contains('take_profit').sum()) if len(trades) else 0,
                s_take_profit_trades=len(s_tp),s_take_profit_capital_losses=int(s_tp.capital_pnl.lt(0).sum()) if len(s_tp) else 0,
                stop_trades=int(trades.exit_reason.str.contains('stop').sum()) if len(trades) else 0,
                anti_exits=int(trades.exit_reason.eq('opposite_signal').sum()) if len(trades) else 0,
                terminal_pending_exits=int(positions.pending_exit.notna().sum()) if len(positions) else 0,
                quality_status='確認可能' if result['metrics']['price_comparable'] else '参考値',
                excess_yen=float(result['metrics']['liquidation_nav']-fund.iloc[-1]),
                beats_all_country=bool(result['metrics']['liquidation_nav']>fund.iloc[-1]))
            rows.append(row)
            for record in annual_rows(setting['setting_id'],curve,result['daily'].nav,1_000_000):
                annual.append(dict(**record,setting_id=setting['setting_id'],period='2019_2025',is_new=True))
            amounts = curve.nav.resample('ME').last()
            returned = amounts.pct_change()
            returned.iloc[0] = amounts.iloc[0]/1_000_000-1
            monthly.extend(dict(setting_id=setting['setting_id'],period='2019_2025',month=d,nav=amounts.loc[d],
                                monthly_return=v,is_new=True) for d,v in returned.items())
            down = drawdown_periods(curve.nav)
            if len(down):
                down.insert(0,'setting_id',setting['setting_id'])
                downs.append(down)
            checks.append(dict(setting_id=setting['setting_id'],**checked_case,liquidation_curve=True))
            write_json(marker,dict(status='completed_and_accounting_checked',
                hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
            print('固定利確完了',len(rows),'/18',setting['label'],round(row['liquidation_nav']),flush=True)
            del result,curve
            gc.collect()
        del ctx
        gc.collect()
    summary = pd.DataFrame(rows)
    combined = pd.concat([summary,old],ignore_index=True)
    ranking = pd.concat([combined,pd.DataFrame([fund_row])],ignore_index=True).sort_values('liquidation_nav',ascending=False)
    ranking['wealth_rank'] = ranking.liquidation_nav.rank(ascending=False,method='min').astype(int)
    summary.to_csv(output/'all_conditions.csv',index=False,float_format='%.17g')
    combined.to_csv(output/'comparison_with_existing.csv',index=False,float_format='%.17g')
    ranking.to_csv(output/'ranking_with_all_country.csv',index=False,float_format='%.17g')
    pd.DataFrame(annual).to_csv(output/'annual_wealth.csv',index=False,float_format='%.17g')
    pd.DataFrame(monthly).to_csv(output/'monthly_with_all_country.csv',index=False,float_format='%.17g')
    pd.DataFrame(checks).to_csv(output/'accounting_checks.csv',index=False)
    pd.concat(downs,ignore_index=True).to_csv(output/'drawdown_periods.csv',index=False)
    pairs,modes = [],[]
    for entry in ENTRIES:
        reference_id = entry['anti'] if entry['kind']=='single' else 'and_swing--'+entry['anti']+'--anti_only'
        base = old.loc[old.setting_id.eq(reference_id)].iloc[0]
        group = summary[summary.entry_id.eq(entry['entry_id'])]
        for r in group.to_dict('records'):
            pairs.append(dict(setting_id=r['setting_id'],baseline_id=reference_id,
                comparison_type='利確追加のみ' if r['with_signal'] else '利確追加＋Anti売却削除',
                wealth_difference=r['liquidation_nav']-base.liquidation_nav,
                cagr_difference=r['liquidation_cagr']-base.liquidation_cagr,
                drawdown_difference=r['liquidation_max_drawdown']-base.liquidation_max_drawdown,
                exposure_difference=r['average_invested_ratio']-base.average_invested_ratio))
        for profit,part in group.groupby('profit'):
            a,b = part.loc[part.with_signal].iloc[0],part.loc[~part.with_signal].iloc[0]
            modes.append(dict(entry_id=entry['entry_id'],profit=profit,with_anti_id=a.setting_id,without_anti_id=b.setting_id,
                wealth_difference=a.liquidation_nav-b.liquidation_nav,
                drawdown_difference=a.liquidation_max_drawdown-b.liquidation_max_drawdown))
    pd.DataFrame(pairs).to_csv(output/'paired_comparisons.csv',index=False,float_format='%.17g')
    pd.DataFrame(modes).to_csv(output/'signal_mode_comparisons.csv',index=False,float_format='%.17g')
    report(output,summary,ranking,time.perf_counter()-started)
    state.update(status='completed',elapsed_seconds=time.perf_counter()-started,
                 completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(output/'run.json',state)
    write_json(output/'completion.json',dict(status='completed',new_cases=18,existing_comparisons=7,
        old_b_regression=True,elapsed_seconds=state['elapsed_seconds'],
        hashes={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}))


if __name__=='__main__':
    run()
