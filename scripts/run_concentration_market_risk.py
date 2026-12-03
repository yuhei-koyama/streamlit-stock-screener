"""集中上限・市場条件の新規32ケースと基準4ケースを比較する。"""
from dataclasses import replace
from pathlib import Path
import gc
import json
import math
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_and_swing_capital import BASELINE,CACHE,PERIODS,configuration,save_case,benchmark_rows
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from scripts.evaluate_whole_share_conditions import curve_metrics,checked
from scripts.review_whole_share_comparison import read_table
from stock_screener.concentration_market_risk import settings,market_gate,replay
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import drawdown_periods
from stock_screener.trading_calendar import trading_day_mask
from stock_screener.exploratory_data import digest

OUTPUT=REPO/'artifacts/concentration-market-risk-20261120-01'
PREVIOUS=REPO/'artifacts/and-swing-capital-20261119-01'
REFERENCE=REPO/'artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01/signals_1306.T.csv'


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def initialize():
    old=json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'))
    if old['status']!='completed_and_reviewed': raise ValueError('基準の最終照合が未完了')
    verify_files(PREVIOUS,old['hashes'])
    previous_state=json.loads((PREVIOUS/'run.json').read_text(encoding='utf-8'))
    verify_files(REPO,previous_state['identity']['inputs'])
    inputs=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',REFERENCE,PREVIOUS/'completion.json',
        PREVIOUS/'all_conditions.csv',PREVIOUS/'run.json',CACHE/f'baseline-2019_2025-{ANTI_310}.pickle',
        CACHE/f'baseline-2019_2025-{ANTI_310}.json',REPO/'data/screener/calendar.json']
    sources=pd.read_csv(PREVIOUS/'all_conditions.csv')
    sources=sources[sources.setting_id.eq(ANTI_310)]
    if len(sources)!=4: raise ValueError('基準4ケースが不足')
    for row in sources.itertuples():
        path=REPO/row.source
        proof=json.loads((path/'completed.json').read_text(encoding='utf-8'))
        verify_files(path,proof['hashes'])
        inputs.extend([path/'completed.json',*[path/name for name in proof['hashes']]])
    code=[Path(__file__),REPO/'scripts/review_concentration_market_risk.py',
        REPO/'tests/test_concentration_market_risk.py',REPO/'docs/specs/concentration-market-risk-v1.md',
        *REPO.joinpath('stock_screener').glob('*.py'),
        REPO/'scripts/run_and_swing_capital.py',REPO/'scripts/run_after_tax_search.py',
        REPO/'scripts/run_exit_ef_comparison.py',REPO/'scripts/run_fixed_profit_capital.py',
        REPO/'scripts/evaluate_whole_share_conditions.py',REPO/'scripts/review_whole_share_comparison.py']
    identity=dict(inputs={str(p.relative_to(REPO)):digest(p) for p in inputs},
        code={str(p.relative_to(REPO)):digest(p) for p in code},periods=PERIODS,settings=settings(),
        runtime=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__))
    identity=json.loads(json.dumps(identity))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity: raise ValueError('再開の入力・コード不一致。別の作業先が必要')
        if (OUTPUT/'completion.json').exists(): raise ValueError('完了済み。保存結果を参照')
    else:
        state=dict(status='running',identity=identity,
            started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_457813bc0d8c4ceda168017f19a15bfb',
            answers=['15%／20%の2案を比較する','20日線／200日線の2案を比較する',
                     'この範囲で実装・検証・保存を承認する'],new_cases=32,reused=4,new_downloads=0))
        for name in identity['code']:
            target=OUTPUT/'code'/name; target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(REPO/name,target)
        shutil.copy2(REPO/'docs/specs/concentration-market-risk-v1.md',OUTPUT/'specification.md')
    return state,sources


def audit_trims(result,context,holdings):
    records=result.get('trim_orders',pd.DataFrame())
    if records.empty: return []
    signals=records[records.status.isin(['scheduled','terminal_pending'])]
    rows=[]
    for r in signals.itertuples():
        signal=pd.Timestamp(r.signal_date); i=context.days.get_loc(signal)
        held=holdings[holdings.date.eq(signal)&holdings.trade_id.eq(r.trade_id)].iloc[0]
        close=context.prices[r.ticker][i,3]; nav=result['daily'].at[signal,'nav']
        checked([r.signal_nav,r.signal_close,r.signal_quantity],[nav,close,held.quantity])
        expected=min(held.quantity,math.ceil((held.market_value-r.limit*nav)/close-1e-12))
        checked(r.quantity,expected)
        if expected<=0: raise ArithmeticError('集中超過前の売却予約')
        later=records[records.trade_id.eq(r.trade_id)&pd.to_datetime(records.signal_date).eq(signal)]
        for execution in later[later.status.eq('executed')].itertuples():
            date=pd.Timestamp(execution.date); last=context.days.get_loc(date)
            eligible=np.flatnonzero(context.tradable[r.ticker][i+1:])+i+1
            if not len(eligible) or last!=eligible[0]:
                raise ArithmeticError('部分売却は最初の売却可能寄付ではありません')
            quantity=r.quantity
            for j in range(i+1,last+1):
                ratio=context.actions[r.ticker].get(j,(1.,0))[0]
                quantity=math.floor(quantity*ratio+1e-8)
            checked(execution.quantity,quantity)
            checked(execution.base_price,context.prices[r.ticker][last,0])
        rows.append(dict(trade_id=r.trade_id,signal_date=signal,quantity=r.quantity,checked=True))
    return rows


def trade_economics(result):
    events=result['events']
    flows=events[events.kind.isin(['buy','sell','partial_sell','fraction_cash','dividend'])].groupby('trade_id').amount.sum()
    if len(result['positions']):
        end=result['positions'].set_index('trade_id').market_value
        flows=flows.add(end,fill_value=0)
    return flows


def summary_row(period,setting,result,curve,holdings,path,fund,reused):
    risk=curve_metrics(curve.nav,1_000_000)
    metrics=result['metrics']; events=result['events']; trades=result['trades']; daily=result['daily']
    weights=holdings.market_value/holdings.date.map(daily.nav)
    max_daily=weights.groupby(holdings.date).max().reindex(daily.index,fill_value=0)
    partial=int(trades.exit_reason.eq('concentration_trim').sum()) if len(trades) else 0
    return dict(**setting,period=period,case_id=period+'--'+setting['setting_id'],
        source=str(path.relative_to(REPO)),reused=reused,**metrics,
        liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],
        average_invested_ratio=float((daily.market_value/daily.nav).mean()),
        purchases=int(events.kind.eq('buy').sum()),partial_or_trim_exits=partial,
        mean_max_position_weight=float(max_daily.mean()),max_position_weight=float(max_daily.max()),
        days_above_20_percent=int(max_daily.gt(.2+1e-10).sum()),
        days_above_15_percent=int(max_daily.gt(.15+1e-10).sum()),
        excess_yen=float(metrics['liquidation_nav']-fund.iloc[-1]),
        beats_all_country=bool(metrics['liquidation_nav']>fund.iloc[-1]),
        quality_status='確認可能' if metrics['price_comparable'] else '参考値')


def run():
    start=time.perf_counter(); state,sources=initialize()
    market,actions,full_days,nav=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    if len(market)!=3641 or set(flags)!=set(market): raise ValueError('対象・指標が不一致')
    reference=pd.read_csv(REFERENCE,index_col=0,parse_dates=True).Close
    calendar=pd.date_range(reference.index.min(),reference.index.max())
    calendar=calendar[trading_day_mask(calendar)]
    if len(calendar.difference(reference.index)):
        raise ValueError('1306.Tに共通営業日の欠損がある')
    gates={n:market_gate(reference,calendar,n) for n in (20,200)}
    for n,g in gates.items(): g.to_csv(OUTPUT/f'market_gate_{n}.csv',float_format='%.17g')
    rows=[]; checks=[]; trims=[]; annual=[]; monthly=[]; downs=[]; benchmarks=[]; comparisons=[]; regressions=[]; lost=[]; interval=[]; filters=[]
    for period,(first,last) in PERIODS.items():
        days=full_days[(full_days>=first)&(full_days<=last)]; cfg=configuration(days)
        ctx=compile_context(market,flags,slice_actions(actions,full_days,days),days,ANTI_310)
        fund,fund_row,fund_annual=benchmark_rows(period,days,nav,OUTPUT)
        benchmarks.append(fund_row); annual.extend(fund_annual)
        base_path=REPO/sources[sources.period.eq(period)].iloc[0].source
        baseline=load_case(base_path)
        # 旧APIと実データの出力一致。新しい売買条件の追加ではなく回帰検算。
        regression=run_whole_share_backtest(ctx,cfg,'B')
        parity=assert_financial_tables_equal(regression,baseline)
        regressions.append(dict(period=period,tables=parity))
        del regression
        baseline_econ=trade_economics(baseline)
        baseline_row=None
        for setting in [dict(setting_id='baseline',name='変更なし・Anti 3/10 B8',cap=None,ma=0),*settings()]:
            reused=setting['setting_id']=='baseline'; case_id=period+'--'+setting['setting_id']
            candidates=ctx.candidates
            if setting['ma']:
                gate=gates[setting['ma']].allowed.reindex(days)
                if gate.isna().any(): raise ValueError('市場条件が日付と一致しない')
                candidates={i:xs for i,xs in ctx.candidates.items() if bool(gate.iloc[i])}
                for i,xs in ctx.candidates.items():
                    filters.append(dict(case_id=case_id,signal_date=days[i],allowed=bool(gate.iloc[i]),candidates=len(xs)))
            local=replace(ctx,candidates=candidates)
            path=base_path if reused else OUTPUT/'cases'/case_id
            marker=path/'completed.json'
            if marker.exists():
                verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes'])
                result=load_case(path)
            else:
                result=run_whole_share_backtest(local,cfg,'B',concentration_limit=setting['cap'])
                result['config']['market_average_days']=setting['ma']
                save_case(path,result); result=load_case(path)
            curve,holdings,daily_checks=replay(result,local)
            trim_checks=audit_trims(result,local,holdings)
            trims.extend(dict(case_id=case_id,**r) for r in trim_checks)
            for folder in ['daily_liquidation','holdings','trade_comparison']:
                (OUTPUT/folder).mkdir(exist_ok=True)
            curve.to_csv(OUTPUT/'daily_liquidation'/f'{case_id}.csv',float_format='%.17g')
            holdings.to_csv(OUTPUT/'holdings'/f'{case_id}.csv.gz',index=False,float_format='%.17g')
            row=summary_row(period,setting,result,curve,holdings,path,fund,reused)
            checks.append(dict(case_id=case_id,days=len(daily_checks),max_nav_error=float(daily_checks.nav_error.abs().max()),
                partial_schedule_checks=len(trim_checks),initial_cash_reset=bool(result['daily'].cash.iloc[0]==1_000_000),
                initial_positions_reset=bool(result['daily'].positions.iloc[0]==0)))
            if reused: baseline_row=row
            else:
                comparisons.append(dict(period=period,setting_id=setting['setting_id'],name=setting['name'],
                    wealth_difference=row['liquidation_nav']-baseline_row['liquidation_nav'],
                    drawdown_difference=row['liquidation_max_drawdown']-baseline_row['liquidation_max_drawdown'],
                    cagr_difference=row['liquidation_cagr']-baseline_row['liquidation_cagr'],
                    improves_both=row['liquidation_nav']>baseline_row['liquidation_nav'] and row['liquidation_max_drawdown']>baseline_row['liquidation_max_drawdown']))
                joined=pd.concat([baseline_econ.rename('baseline_pnl'),trade_economics(result).rename('new_pnl')],axis=1)
                joined.index.name='trade_id'
                joined['group']=np.where(joined.baseline_pnl.isna(),'new_purchase',np.where(joined.new_pnl.isna(),'omitted_purchase','common_purchase'))
                joined['difference']=joined.new_pnl.fillna(0)-joined.baseline_pnl.fillna(0)
                joined.to_csv(OUTPUT/'trade_comparison'/f'{case_id}.csv',float_format='%.17g')
                omitted=joined[joined.group.eq('omitted_purchase')]
                lost.append(dict(case_id=case_id,avoided_baseline_losses=-omitted.baseline_pnl.clip(upper=0).sum(),
                    missed_baseline_profits=omitted.baseline_pnl.clip(lower=0).sum(),
                    omitted_purchases=len(omitted),new_purchases=int(joined.group.eq('new_purchase').sum()),
                    common_purchase_pnl_change=joined.loc[joined.group.eq('common_purchase'),'difference'].sum()))
                write_json(marker,dict(status='completed_and_accounting_checked',
                    hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
            rows.append(row)
            annual.extend(dict(**y,period=period,setting_id=setting['setting_id']) for y in annual_rows(case_id,curve,result['daily'].nav,1_000_000))
            amounts=curve.nav.resample('ME').last(); returns=amounts.pct_change(); returns.iloc[0]=amounts.iloc[0]/1_000_000-1
            monthly.extend(dict(period=period,setting_id=setting['setting_id'],month=d,nav=amounts.loc[d],monthly_return=v) for d,v in returns.items())
            d=drawdown_periods(curve.nav)
            if len(d): d.insert(0,'case_id',case_id); downs.append(d)
            if period=='2019_2025':
                window=curve.nav.loc['2020-01-20':'2020-03-16']
                interval.append(dict(setting_id=setting['setting_id'],start_nav=window.iloc[0],end_nav=window.iloc[-1],
                                     period_return=window.iloc[-1]/window.iloc[0]-1))
            print('完了',len(rows),'/36',period,setting['name'],round(row['liquidation_nav']),flush=True)
            del result,curve,holdings; gc.collect()
        del ctx,baseline; gc.collect()
    summary=pd.DataFrame(rows); bench=pd.DataFrame(benchmarks)
    ranking=pd.concat([summary,bench],ignore_index=True).sort_values(['period','liquidation_nav'],ascending=[True,False])
    ranking['rank']=ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    if len(summary)!=36 or len(ranking)!=40: raise ValueError('32新規・4基準・4オルカンの件数不一致')
    robust=[]
    for setting in settings():
        g=pd.DataFrame(comparisons)
        g=g[g.setting_id.eq(setting['setting_id'])]
        sub=g[g.period.ne('2019_2025')]
        robust.append(dict(**setting,subperiod_wealth_improvements=int(sub.wealth_difference.gt(0).sum()),
            subperiod_drawdown_improvements=int(sub.drawdown_difference.gt(0).sum()),
            subperiod_both_improvements=int(sub.improves_both.sum()),
            continuous_wealth_difference=float(g[g.period.eq('2019_2025')].wealth_difference.iloc[0]),
            worst_cagr_difference=float(sub.cagr_difference.min())))
    for name,data in [('all_conditions',summary),('ranking_with_all_country',ranking),('annual_wealth',pd.DataFrame(annual)),
        ('monthly_returns',pd.DataFrame(monthly)),('paired_comparisons',pd.DataFrame(comparisons)),
        ('robustness',pd.DataFrame(robust)),('accounting_checks',pd.DataFrame(checks)),
        ('trim_order_checks',pd.DataFrame(trims)),('market_candidate_filters',pd.DataFrame(filters)),
        ('missed_and_avoided',pd.DataFrame(lost)),('original_drawdown_window',pd.DataFrame(interval))]:
        data.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    pd.concat(downs,ignore_index=True).to_csv(OUTPUT/'drawdown_periods.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'regression_checks.json',regressions)
    state.update(status='calculated_and_accounting_checked',new_cases=32,reused_cases=4,
                 seconds=time.perf_counter()-start)
    write_json(OUTPUT/'run.json',state)
    print('計算・会計照合完了。追加の注文・保存結果照合へ進みます。',flush=True)


if __name__=='__main__': run()
