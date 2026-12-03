"""AND2入口と単独3入口の100万円・課税後28ケース。"""
from dataclasses import asdict
from pathlib import Path
import argparse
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
from scripts.run_whole_share_comparison import verify_result
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.evaluate_whole_share_conditions import liquidation_curve,verify_curve,curve_metrics,checked
from stock_screener.and_swing import swing_settings,compose_and_flags,slice_actions,stop_followup
from stock_screener.backtest_signals import RSI2
from stock_screener.linda_versions import ANTI_310,ANTI_STOCH
from stock_screener.finite_capital import FiniteCapitalConfig,drawdown_periods
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.exploratory_data import digest

BASELINE = REPO/'artifacts/whole-share-million-20261117-03'
PREVIOUS = REPO/'artifacts/entry-combinations-20261119-01'
CACHE = REPO/'artifacts/after-tax-strategy-search-20261115-01/cache'
DEFAULT = REPO/'artifacts/and-swing-capital-20261119-01'
PERIODS = {'2019_2025':('2019-01-04','2025-12-30'),
           '2019_2021':('2019-01-04','2021-12-30'),
           '2022_2023':('2022-01-04','2023-12-29'),
           '2024_2025':('2024-01-04','2025-12-30')}
PARENTS = (ANTI_310,ANTI_STOCH,RSI2)


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def configuration(days):
    return FiniteCapitalConfig(start=str(days[0].date()),end=str(days[-1].date()),initial_cash=1_000_000,
        purchase_budget=100_000,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)


def initialize(output):
    files = [BASELINE/'nominal.pickle',BASELINE/'nominal.json',BASELINE/'input-verification.json',
        BASELINE/'run.json',BASELINE/'all_country_daily.csv',PREVIOUS/'completion.json',
        PREVIOUS/'focus_candidates.csv',REPO/'data/screener/calendar.json']
    for strategy in PARENTS:
        files.extend(CACHE/f'baseline-2019_2025-{strategy}.{ext}' for ext in ('pickle','json'))
        case = BASELINE/'cases'/strategy/'B_stop_0.08'
        marker = json.loads((case/'completed.json').read_text(encoding='utf-8'))
        verify_files(case,marker['hashes'])
        files.extend([case/'completed.json',*[case/name for name in marker['hashes']]])
    code = [Path(__file__),REPO/'scripts/run_whole_share_comparison.py',REPO/'scripts/run_exit_ef_comparison.py',
        REPO/'scripts/evaluate_whole_share_conditions.py',REPO/'scripts/review_whole_share_comparison.py',
        REPO/'scripts/run_after_tax_search.py',REPO/'tests/test_and_swing.py',
        REPO/'tests/test_and_swing_capital.py',REPO/'docs/specs/and-swing-capital-v1.md',
        *REPO.joinpath('stock_screener').glob('*.py')]
    identity = dict(inputs={str(p.relative_to(REPO)):digest(p) for p in files},
        code={str(p.relative_to(REPO)):digest(p) for p in code},settings=swing_settings(),periods=PERIODS,
        fixed_take_profit=False,runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))
    identity = json.loads(json.dumps(identity))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'run.json').exists():
        state = json.loads((output/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity:
            raise ValueError('入力・コード・設定が違います。新しい作業先が必要です')
        if (output/'completion.json').exists():
            raise ValueError('完了済みです。保存結果を参照してください')
    else:
        state = dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(output/'run.json',state)
        write_json(output/'approval.json',dict(call='call_9eca98db812c46a7a222c75eae353f6d',settings=7,cases=28,
            replies=['7設定で比較する','今回はそれでいいが、後ほど固定利確の場合も計算したい',
                     '実装・検算・28ケースの試算と保存を承認する'],
            followup='固定利確の幅・併用出口・対象とケース数は後続で具体化し開始確認。今回は含めない'))
        pd.DataFrame(swing_settings()).to_csv(output/'settings.csv',index=False)
        for name in identity['code']:
            target = output/'code'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(REPO/name,target)
        shutil.copy2(REPO/'docs/specs/and-swing-capital-v1.md',output/'specification.md')
    return state


def liquidation_checked(result):
    events = result['events']
    if events.empty:
        events = pd.DataFrame(dict(date=pd.Series(dtype='datetime64[ns]'),kind=pd.Series(dtype=str),
            basis=pd.Series(dtype=float),amount=pd.Series(dtype=float),trade_id=pd.Series(dtype=str)))
    curve = liquidation_curve(result['daily'],events,result['tax_events'],result['config'])
    verify_curve(curve,result['daily'],events,result['config'])
    checked(curve.nav.iloc[-1],result['metrics']['liquidation_nav'])
    return curve


def validate_case(result,context,cfg,reused):
    expected = asdict(cfg)|dict(strategy=context.strategy,exit_policy='B')
    active = set(expected) if not reused else {'start','end','initial_cash','purchase_budget','commission',
        'slippage','initial_stop','ratchet_reference_stop','calendar_policy','tax_rate','allocation',
        'max_positions','atr_multiple','rebalance_monthly','time_exit_enabled','strategy','exit_policy'}
    for key in active:
        if result['config'].get(key)!=expected[key]:
            raise ValueError('ケースの設定が異なります '+key)
    return verify_result(result,context)


def save_case(path,result):
    path.mkdir(parents=True,exist_ok=True)
    for name,value in result.items():
        if isinstance(value,pd.DataFrame):
            value.to_csv(path/(name+'.csv'),index=name=='daily',float_format='%.17g')
        else:
            write_json(path/(name+'.json'),value)


def benchmark_rows(period,days,nav,output):
    fund = nav.reindex(days)/nav.loc[days[0]]*1_000_000
    if fund.isna().any():
        raise ValueError('オルカンの基準価額が不足しています')
    target = output/'benchmarks'
    target.mkdir(exist_ok=True)
    fund.to_csv(target/(period+'.csv'),index_label='date',header=['nav'],float_format='%.17g')
    risk = curve_metrics(fund,1_000_000)
    row = dict(period=period,setting_id='all_country',name='オルカン非課税相当',kind='benchmark',
        liquidation_nav=float(fund.iloc[-1]),liquidation_cagr=risk['cagr'],liquidation_max_drawdown=risk['max_drawdown'],
        liquidation_score=risk['score'],quality_status='基準価額比較',price_comparable=True,
        average_invested_ratio=1.,initial_cash=1_000_000.)
    annual = annual_rows(period+'--all_country',pd.DataFrame({'nav':fund}),fund,1_000_000)
    for r in annual:
        r.update(period=period,setting_id='all_country')
    return fund,row,annual


def report(output,summary,benchmarks,seconds):
    continuous = summary[summary.period.eq('2019_2025')].sort_values('liquidation_nav',ascending=False)
    fund = benchmarks[benchmarks.period.eq('2019_2025')].iloc[0]
    lines = ['# AND2入口と単独3入口・100万円課税後28ケース比較','',
        '普通株3,641銘柄、初期100万円・1銘柄上限10万円・100株／S株。初期損切り8%、手数料0%、成行スリッページ片道0.05%。固定利確・保有期限なし。',
        'AND2入口に売却2方式を適用した4設定と、親の単独出口B3設定を比較。連続2019〜2025年と、2019〜2021／2022〜2023／2024〜2025年の独立運用、計28ケース。各区間は現金100万円から始める。',
        '', '## 連続2019〜2025年の期末比較', '',
        '| 条件 | 課税後清算額 | 年率 | 清算最大下落率 | オルカン差 | 平均資金稼働率 | 購入件数 | 品質 |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    lines.append(f"| オルカン非課税相当 | {fund.liquidation_nav:,.0f}円 | {fund.liquidation_cagr:.2%} | {fund.liquidation_max_drawdown:.2%} | 0円 | 100% | — | 基準価額比較 |")
    for r in continuous.itertuples():
        lines.append(f'| {r.name} | {r.liquidation_nav:,.0f}円 | {r.liquidation_cagr:.2%} | {r.liquidation_max_drawdown:.2%} | {r.excess_yen:+,.0f}円 | {r.average_invested_ratio:.2%} | {r.purchases:,} | {r.quality_status} |')
    lines += ['', '## 28ケースと期間別の制約', '',
        '| 期間 | 株式ケース数 | オルカン超過（参考値含む） | 品質条件を満たす超過 |',
        '|---|---:|---:|---:|']
    for period,group in summary.groupby('period',sort=False):
        lines.append(f'| {period} | {len(group)} | {int(group.beats_all_country.sum())} | {int((group.beats_all_country&group.price_comparable).sum())} |')
    lines += ['', '方式1はRSI2の50回復またはAntiの反対で予約。方式2はAntiの反対だけで予約。引けの売りは翌売却可能な寄付。通常100株のストップは当日、S株は到達確認後の翌売却可能な寄付。既存の予約繰越を引き継ぐ。両方の指標が準備済みで成立した同日ANDだけで購入する。',
        '損切り優先とRSI売却の早さで、固定21／63／126日を保有する前回の入口診断とは結果が異なる。候補が少なく現金が余る影響も含む。平均稼働率は時価保有額÷日次純資産の日次平均。値動きのある保有を増やすために資金配分を変更した試算ではない。',
        '譲渡損益は受渡年内で通算し20.315%課税、増加分を売却時に拘束し受渡日に還付。損失繰越・他口座との通算なし。配当は20.315%源泉控除後、権利落ち日に入金する近似。実際の配当支払日・配当と譲渡損失の通算は省略。',
        '清算額と最大下落率は毎日全保有を売却した仮定の費用・税を含む。含み損益込み純資産とは区別。オルカンは各期間初日の実基準価額で同額を投資する非課税相当で、過去のNISA枠の実制度は再現していない。',
        '価格・出来高の欠損、保有中の出来高0、分割端数換金、期末売却不可の影響があるケースは参考値とし、比較の最終判定を保留する。固定対象一覧の生存者バイアス、少標本、過去期間の繰り返し探索も残る。指標・名目価格・株数・分割・配当は既存の準備済み入力を再利用。新規価格取得は行っていない。',
        '', '## 保存内容', '',
        'all_conditions.csvに全28ケース、ranking_with_all_country.csvに各期間のオルカンを含む順位、paired_comparisons.csvにAND同士と親との差。annual_wealth.csvは年末清算資産と年次損益率、monthly_returns.csvは月次損益率。独立期間の最初の年は年初からでなくその開始日からの成績。',
        'daily_liquidation/に日次清算額、benchmarks/に期間別オルカン、drawdown_periods.csvに下落・回復期間、accounting_checks.csvに原票からの別会計照合。各ケースのsource列が取引・配当・税・保有・注文・見送り・品質影響の原票を示す。新規25ケースはcases/、連続の親3ケースは従来原票を再利用した。',
        'stop_followup/はストップ理由で売却後の5／20営業日の1株相当の継続保有参考。期間末の将来不足と価格経路欠損を分離。分割・配当源泉税後の参考値だが譲渡税・再投資・整数株端数を省略し、損切り取消の運用利益とは扱わない。',
        'run.json・approval.json・code/・specification.md・各ケースcompleted.json・completion.jsonに開始承認、入力と設定の同一性、原票と完了証跡。別端末で再計算する際はidentity.inputsの参照元も必要。',
        f'計算・保存・会計再生・集計の所要時間 {seconds:.1f}秒。実装・テスト・後続の追加照合と所見作成時間は含まない。',
        '', '## 後続予定：固定利確', '',
        'ユーザーが後ほど固定利確の比較を希望。利確幅・Anti／RSI売却との併用・対象とケース数は未確定。具体化して開始承認を得る。今回の28ケースでは固定利確を適用していない。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output):
    started = time.perf_counter()
    state = initialize(output)
    market,actions,full_days,nav = read_pickle(BASELINE/'nominal.pickle')
    if len(market)!=3641:
        raise ValueError('対象3,641銘柄が一致しません')
    flags = {s:read_pickle(CACHE/f'baseline-2019_2025-{s}.pickle') for s in PARENTS}
    for s,f in flags.items():
        if set(f)!=set(market) or any(not x.strategy_id.eq(s).all() for x in f.values()):
            raise ValueError('元の入口判定ID・対象銘柄が一致しません')
    focus = pd.read_csv(PREVIOUS/'focus_candidates.csv')
    rows,annual,monthly,downs,checks,benchmarks,stop_summaries = [],[],[],[],[],[],[]
    for period,(start,end) in PERIODS.items():
        days = full_days[(full_days>=start)&(full_days<=end)]
        cfg = configuration(days)
        local_actions = slice_actions(actions,full_days,days)
        fund,fund_row,fund_annual = benchmark_rows(period,days,nav,output)
        benchmarks.append(fund_row)
        annual.extend(fund_annual)
        for setting in swing_settings():
            case_id = period+'--'+setting['setting_id']
            if setting['kind']=='single':
                signals = flags[setting['setting_id']]
            else:
                signals = {t:compose_and_flags(flags[setting['anti']][t],flags[RSI2][t],
                    setting['anti'],setting['mode']) for t in market}
            ctx = compile_context(market,signals,local_actions,days,setting['setting_id'])
            if setting['kind']=='and':
                del signals
                if period=='2019_2025':
                    original_id='and--'+setting['anti']+'--'+RSI2
                    expected = len(focus[focus.setting_id.eq(original_id)].drop_duplicates(['ticker','signal_date']))
                    if sum(len(x) for x in ctx.candidates.values())!=expected:
                        raise AssertionError('ANDの候補が前回診断と一致しません')
            reused = setting['kind']=='single' and period=='2019_2025'
            path = BASELINE/'cases'/setting['setting_id']/'B_stop_0.08' if reused else output/'cases'/case_id
            marker = path/'completed.json'
            if marker.exists():
                proof = json.loads(marker.read_text(encoding='utf-8'))
                verify_files(path,proof['hashes'])
                result = load_case(path)
            else:
                result = run_whole_share_backtest(ctx,cfg,'B')
                save_case(path,result)
                result = load_case(path)
            checked_case = validate_case(result,ctx,cfg,reused)
            curve = liquidation_checked(result)
            risk = curve_metrics(curve.nav,cfg.initial_cash)
            checked(risk['cagr'],result['metrics']['liquidation_cagr'])
            curve_dir = output/'daily_liquidation'
            curve_dir.mkdir(exist_ok=True)
            curve.to_csv(curve_dir/(case_id+'.csv'),float_format='%.17g')
            closed = result['trades']
            events = result['events']
            metrics = result['metrics']
            row = dict(period=period,case_id=case_id,**setting,source=str(path.relative_to(REPO)),reused=reused,
                **metrics,liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],
                initial_cash=cfg.initial_cash,average_invested_ratio=float((result['daily'].market_value/result['daily'].nav).mean()),
                cash_only_days=int(result['daily'].positions.eq(0).sum()),sessions=len(days),
                purchases=int(events.kind.eq('buy').sum()) if len(events) else 0,
                mean_holding_sessions=float(closed.holding_sessions.mean()) if len(closed) else np.nan,
                stop_trades=int(closed.exit_reason.str.contains('stop').sum()) if len(closed) else 0,
                excess_yen=float(metrics['liquidation_nav']-fund.iloc[-1]),
                beats_all_country=bool(metrics['liquidation_nav']>fund.iloc[-1]),
                quality_status='確認可能' if metrics['price_comparable'] else '参考値')
            rows.append(row)
            for r in annual_rows(case_id,curve,result['daily'].nav,cfg.initial_cash):
                annual.append(dict(**r,period=period,setting_id=setting['setting_id']))
            amounts = curve.nav.resample('ME').last()
            returns = amounts.pct_change()
            returns.iloc[0] = amounts.iloc[0]/cfg.initial_cash-1
            monthly.extend(dict(period=period,setting_id=setting['setting_id'],month=d,nav=amounts.loc[d],monthly_return=v)
                           for d,v in returns.items())
            draw = drawdown_periods(curve.nav)
            if len(draw):
                draw.insert(0,'case_id',case_id)
                downs.append(draw)
            followup = stop_followup(result,ctx)
            stops_dir = output/'stop_followup'
            stops_dir.mkdir(exist_ok=True)
            followup.to_csv(stops_dir/(case_id+'.csv'),index=False,float_format='%.17g')
            for horizon,part in followup.groupby('horizon'):
                valid = part[part.quality.eq('complete_path')]
                stop_summaries.append(dict(case_id=case_id,period=period,setting_id=setting['setting_id'],horizon=horizon,
                    stops=len(part),valid=len(valid),mean_forward_return=valid.forward_return.mean(),
                    positive_rate=valid.forward_return.gt(0).mean(),
                    future_short=int(part.quality.eq('future_period_short').sum()),
                    path_gap=int(part.quality.eq('price_or_volume_gap').sum())))
            checks.append(dict(case_id=case_id,reused=reused,**checked_case,liquidation_curve=True))
            if not reused:
                write_json(marker,dict(status='completed_and_accounting_checked',case_id=case_id,
                    hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
            print('完了',len(rows),'/28',period,setting['name'],round(metrics['liquidation_nav']),flush=True)
            del ctx,result,curve
            gc.collect()
    summary,benchmarks = pd.DataFrame(rows),pd.DataFrame(benchmarks)
    summary.to_csv(output/'all_conditions.csv',index=False,float_format='%.17g')
    rank = pd.concat([summary,benchmarks],ignore_index=True).sort_values(['period','liquidation_nav'],ascending=[True,False])
    rank['wealth_rank'] = rank.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    rank.to_csv(output/'ranking_with_all_country.csv',index=False,float_format='%.17g')
    pd.DataFrame(annual).to_csv(output/'annual_wealth.csv',index=False,float_format='%.17g')
    pd.DataFrame(monthly).to_csv(output/'monthly_returns.csv',index=False,float_format='%.17g')
    pd.DataFrame(checks).to_csv(output/'accounting_checks.csv',index=False)
    pd.DataFrame(stop_summaries).to_csv(output/'stop_summary.csv',index=False,float_format='%.17g')
    (pd.concat(downs,ignore_index=True) if downs else pd.DataFrame()).to_csv(output/'drawdown_periods.csv',index=False)
    pairs = []
    for period,group in summary.groupby('period'):
        for child in group[group.kind.eq('and')].to_dict('records'):
            targets = group[(group.kind.eq('single')&group.setting_id.isin([child['anti'],RSI2]))|
                            (group.kind.eq('and')&group.anti.eq(child['anti'])&group.setting_id.ne(child['setting_id']))]
            for parent in targets.to_dict('records'):
                pairs.append(dict(period=period,setting_id=child['setting_id'],comparison=parent['setting_id'],
                    wealth_difference=child['liquidation_nav']-parent['liquidation_nav'],
                    cagr_difference=child['liquidation_cagr']-parent['liquidation_cagr'],
                    drawdown_difference=child['liquidation_max_drawdown']-parent['liquidation_max_drawdown'],
                    exposure_difference=child['average_invested_ratio']-parent['average_invested_ratio']))
    pd.DataFrame(pairs).to_csv(output/'paired_comparisons.csv',index=False,float_format='%.17g')
    report(output,summary,benchmarks,time.perf_counter()-started)
    state.update(status='completed',elapsed_seconds=time.perf_counter()-started,
                 completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(output/'run.json',state)
    write_json(output/'completion.json',dict(status='completed',cases=28,new_cases=25,reused_cases=3,
        elapsed_seconds=state['elapsed_seconds'],
        hashes={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args = parser.parse_args()
    run(args.output)
