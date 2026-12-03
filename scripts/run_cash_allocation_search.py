"""承認済み現物配分48比較。44新規、従来4ケース再利用。"""
from dataclasses import asdict,replace
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_and_swing_capital import BASELINE,CACHE,PERIODS,configuration,save_case,benchmark_rows
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from scripts.evaluate_whole_share_conditions import curve_metrics
from scripts.review_cash_allocation import replay,checked
from scripts.review_and_swing_capital import check_stop
from stock_screener.cash_allocation import allocation_settings,momentum_scores,rank_candidates
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest

OUTPUT=REPO/'artifacts/cash-allocation-search-20261120-01'
PREVIOUS=REPO/'artifacts/and-swing-capital-20261119-01'
PREPARED=REPO/'artifacts/after-tax-strategy-search-20261115-01/prepared.pickle'
BASE_ID='fixed_100_cap100--code'

def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')

def initialize():
    proof=json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'))
    if proof['status']!='completed_and_reviewed': raise ValueError('基準の照合が未完了')
    verify_files(PREVIOUS,proof['hashes'])
    previous=json.loads((PREVIOUS/'run.json').read_text(encoding='utf-8'))
    verify_files(REPO,previous['identity']['inputs'])
    inputs=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',PREPARED,PREPARED.with_suffix('.json'),
        PREVIOUS/'completion.json',PREVIOUS/'all_conditions.csv',PREVIOUS/'run.json',
        CACHE/f'baseline-2019_2025-{ANTI_310}.pickle',CACHE/f'baseline-2019_2025-{ANTI_310}.json',REPO/'data/screener/calendar.json']
    sources=pd.read_csv(PREVIOUS/'all_conditions.csv'); sources=sources[sources.setting_id.eq(ANTI_310)]
    if len(sources)!=4: raise ValueError('基準4ケース不足')
    for r in sources.itertuples():
        p=REPO/r.source; proof=json.loads((p/'completed.json').read_text(encoding='utf-8')); verify_files(p,proof['hashes'])
        inputs.extend([p/'completed.json',*[p/n for n in proof['hashes']]])
    code=[Path(__file__),REPO/'scripts/review_cash_allocation.py',REPO/'tests/test_cash_allocation.py',
        REPO/'docs/specs/cash-allocation-search-v1.md',*REPO.joinpath('stock_screener').glob('*.py'),
        *[REPO/'scripts'/n for n in ['run_and_swing_capital.py','run_after_tax_search.py','run_exit_ef_comparison.py',
        'run_fixed_profit_capital.py','evaluate_whole_share_conditions.py','review_whole_share_comparison.py','review_and_swing_capital.py']]]
    settings=[{**s,'plan':asdict(s['plan'])} for s in allocation_settings()]
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(REPO)):digest(p) for p in inputs},
        code={str(p.relative_to(REPO)):digest(p) for p in code},settings=settings,periods=PERIODS,
        runtime=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity: raise ValueError('入力またはコード変更。新しい保存先が必要')
        if (OUTPUT/'completion.json').exists(): raise ValueError('完了済み')
    else:
        state=dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_4990e0bd041d4c14876ad720feb376b8',
            answers=['この6方式を比較する','この2方式で選び順を比較する','この範囲で実装・試算・照合・保存を承認する'],
            new_cases=44,reused_cases=4,new_downloads=0))
        for n in identity['code']:
            target=OUTPUT/'code'/n; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(REPO/n,target)
        shutil.copy2(REPO/'docs/specs/cash-allocation-search-v1.md',OUTPUT/'specification.md')
    return state,sources

def audit_exits(result,ctx,market,actions,full_days,flags):
    stops=signals=0
    for t in result['trades'].to_dict('records'):
        ticker=t['ticker']; frame=market[ticker].reindex(ctx.days); eligible=ctx.tradable[ticker]
        if 'stop' in t['exit_reason']:
            check_stop(t,frame,ctx.days,eligible,actions[ticker],full_days,result['config']['slippage']); stops+=1
        elif t['exit_reason']=='opposite_signal':
            trigger=pd.Timestamp(t['trigger_date']); entry=pd.Timestamp(t['entry_date']); date=pd.Timestamp(t['exit_date'])
            f=flags[ticker].reindex(ctx.days); window=f.loc[entry:trigger]
            hit=window.ready.eq(True)&window.sell_signal.eq(True)
            if not hit.any() or hit[hit].index[0]!=trigger: raise ArithmeticError('売却予約の元指標不一致')
            later=np.flatnonzero(eligible&(ctx.days>trigger))
            if not len(later) or ctx.days[later[0]]!=date: raise ArithmeticError('最初の売却可能寄付ではない')
            checked(t['exit_price'],frame.at[date,'Open']*(1-result['config']['slippage'])); signals+=1
        elif t['exit_reason']!='empty_position': raise ArithmeticError('不明な売却理由 '+str(t['exit_reason']))
    return dict(stop_checks=stops,opposite_exit_checks=signals)

def run():
    started=time.perf_counter(); state,sources=initialize()
    prepared=read_pickle(PREPARED); prices=prepared[1]; calendar=prepared[3]
    score_days=calendar[(calendar>='2019-01-04')&(calendar<='2025-12-30')]
    scores=momentum_scores(prices,calendar,score_days)
    # 同じ指標関数を呼び直さず、日付添字と原本2価格から全候補用系列を別式照合。
    checked_points=0
    for ticker,frame in prices.items():
        raw=frame.Close.reindex(calendar).to_numpy(float); indexes=calendar.get_indexer(score_days)
        a=raw[indexes]; b=raw[indexes-20]; valid=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
        expected=np.full(len(indexes),np.nan); expected[valid]=(a[valid]-b[valid])/b[valid]
        checked(expected,scores[ticker]); checked_points+=int(valid.sum())
    write_json(OUTPUT/'momentum_source_checks.json',dict(series=len(scores),valid_values=checked_points,lag_sessions=20))
    del prices,prepared; gc.collect()
    market,actions,full_days,nav=read_pickle(BASELINE/'nominal.pickle')
    if not full_days.equals(score_days) or len(market)!=3641: raise ValueError('対象・日付不一致')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    rows=[]; checks=[]; regressions=[]; annual=[]; monthly=[]; downs=[]; funds=[]
    for folder in ['daily_liquidation','holdings','purchase_audits','candidate_order']: (OUTPUT/folder).mkdir(exist_ok=True)
    for period,(first,last) in PERIODS.items():
        days=full_days[(full_days>=first)&(full_days<=last)]; cfg=configuration(days)
        ctx=compile_context(market,flags,slice_actions(actions,full_days,days),days,ANTI_310)
        local_scores={t:scores[t][full_days.get_indexer(days)] for t in market}
        ranked,rank_rows=rank_candidates(ctx.candidates,local_scores)
        rank_rows['signal_date']=rank_rows.session.map(lambda i:days[i])
        rank_rows.to_csv(OUTPUT/'candidate_order'/f'{period}.csv.gz',index=False,float_format='%.17g')
        momentum=replace(ctx,candidates=ranked)
        fund,fund_row,fund_annual=benchmark_rows(period,days,nav,OUTPUT); funds.append(fund_row); annual.extend(fund_annual)
        fa=fund.resample('ME').last(); fr=fa.pct_change(); fr.iloc[0]=fa.iloc[0]/1_000_000-1
        monthly.extend(dict(period=period,setting_id='all_country',month=d,nav=fa.loc[d],monthly_return=v) for d,v in fr.items())
        fd=drawdown_periods(fund)
        if len(fd): fd.insert(0,'case_id',period+'--all_country'); downs.append(fd)
        baseline_path=REPO/sources[sources.period.eq(period)].iloc[0].source
        baseline=load_case(baseline_path)
        old_api=run_whole_share_backtest(ctx,cfg,'B')
        parity=assert_financial_tables_equal(old_api,baseline)
        # 新APIの標準設定も全金融原票が一致することを確認。注文の追加説明列だけ除く。
        new_api=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=allocation_settings()[2]['plan'])
        trimmed={k:v for k,v in new_api.items() if k in baseline}
        for k,v in trimmed.items():
            if isinstance(v,pd.DataFrame): trimmed[k]=v.reindex(columns=baseline[k].columns)
        compatibility=assert_financial_tables_equal(trimmed,baseline)
        replay(new_api,ctx)
        regressions.append(dict(period=period,old_api=parity,new_default=compatibility))
        del old_api,new_api,trimmed; gc.collect()
        for setting in allocation_settings():
            sid=setting['setting_id']; reused=sid==BASE_ID; case_id=period+'--'+sid
            local=ctx if setting['order']=='code' else momentum
            path=baseline_path if reused else OUTPUT/'cases'/case_id
            marker=path/'completed.json'
            if marker.exists():
                verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes']); result=load_case(path)
            else:
                config=replace(cfg,purchase_budget=setting['plan'].fixed_budget)
                result=run_whole_share_backtest(local,config,'B',allocation_plan=setting['plan'])
                save_case(path,result); result=load_case(path)
            curve,held,buys,audit=replay(result,local)
            audit.update(audit_exits(result,local,market,actions,full_days,flags))
            curve.to_csv(OUTPUT/'daily_liquidation'/f'{case_id}.csv',float_format='%.17g')
            held.to_csv(OUTPUT/'holdings'/f'{case_id}.csv.gz',index=False,float_format='%.17g')
            buys.to_csv(OUTPUT/'purchase_audits'/f'{case_id}.csv',index=False,float_format='%.17g')
            risk=curve_metrics(curve.nav,1_000_000); daily=result['daily']; metrics=result['metrics']
            weight=held.market_value/held.date.map(daily.nav); maxw=weight.groupby(held.date).max().reindex(days,fill_value=0)
            events=result['events']; selected=events[events.kind.eq('buy')]; rejections=result['rejections']
            down=drawdown_periods(curve.nav)
            if len(down): down.insert(0,'case_id',case_id); downs.append(down)
            row=dict(**{k:v for k,v in setting.items() if k!='plan'},period=period,case_id=case_id,
                source=str(path.relative_to(REPO)),reused=reused,**metrics,
                liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],
                average_invested_ratio=float((daily.market_value/daily.nav).mean()),
                max_position_weight=float(maxw.max()),mean_max_position_weight=float(maxw.mean()),
                initial_s_purchase_ratio=float(selected.quantity.mod(100).ne(0).mean()),
                average_entry_amount=float(-selected.amount.mean()),average_order_budget=float(buys.budget.mean()),
                mean_budget_use=float((-selected.set_index('trade_id').amount/buys.set_index('trade_id').budget).mean()),
                insufficient_cash=int(rejections.reason.eq('insufficient_cash').sum()) if len(rejections) else 0,
                purchases=len(selected),purchases_over_1_percent_volume=int(buys.quantity_to_daily_volume.gt(.01).sum()),
                excess_yen=metrics['liquidation_nav']-fund.iloc[-1],beats_all_country=bool(metrics['liquidation_nav']>fund.iloc[-1]),
                quality_status='確認可能' if metrics['price_comparable'] else '参考値')
            rows.append(row); checks.append(dict(case_id=case_id,**audit))
            annual.extend(dict(**y,period=period,setting_id=sid) for y in annual_rows(case_id,curve,daily.nav,1_000_000))
            ma=curve.nav.resample('ME').last(); mr=ma.pct_change(); mr.iloc[0]=ma.iloc[0]/1_000_000-1
            monthly.extend(dict(period=period,setting_id=sid,month=d,nav=ma.loc[d],monthly_return=v) for d,v in mr.items())
            if not reused:
                write_json(marker,dict(status='completed_and_accounting_checked',hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
            print('完了',len(rows),'/48',period,setting['name'],round(row['liquidation_nav']),flush=True)
            del result,curve,held,buys; gc.collect()
        del ctx,momentum,baseline; gc.collect()
    summary=pd.DataFrame(rows); ranking=pd.concat([summary,pd.DataFrame(funds)],ignore_index=True)
    ranking=ranking.sort_values(['period','liquidation_nav'],ascending=[True,False])
    ranking['rank']=ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    if len(summary)!=48 or len(ranking)!=52 or sum(~summary.reused)!=44: raise ValueError('48比較の件数不一致')
    comparisons=[]; robustness=[]
    for period,g in summary.groupby('period'):
        base=g[g.setting_id.eq(BASE_ID)].iloc[0]
        for r in g.to_dict('records'):
            code=g[g.purchase_id.eq(r['purchase_id'])&g.order.eq('code')].iloc[0]
            comparisons.append(dict(period=period,setting_id=r['setting_id'],wealth_difference=r['liquidation_nav']-base.liquidation_nav,
                drawdown_difference=r['liquidation_max_drawdown']-base.liquidation_max_drawdown,
                order_wealth_difference=r['liquidation_nav']-code.liquidation_nav))
    for sid,g in summary.groupby('setting_id'):
        sub=g[g.period.ne('2019_2025')]; differences=pd.DataFrame(comparisons); differences=differences[differences.setting_id.eq(sid)]
        robustness.append(dict(setting_id=sid,subperiod_fund_wins=int(sub.beats_all_country.sum()),
            subperiod_baseline_wins=int(differences[differences.period.ne('2019_2025')].wealth_difference.gt(1e-6).sum()),
            worst_subperiod_cagr=float(sub.liquidation_cagr.min()),worst_drawdown=float(g.liquidation_max_drawdown.min())))
    for name,data in [('all_conditions',summary),('ranking_with_all_country',ranking),('annual_wealth',pd.DataFrame(annual)),
        ('monthly_returns',pd.DataFrame(monthly)),('paired_comparisons',pd.DataFrame(comparisons)),('robustness',pd.DataFrame(robustness)),
        ('accounting_checks',pd.DataFrame(checks)),('drawdown_periods',pd.concat(downs,ignore_index=True))]:
        data.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'regression_checks.json',regressions)
    state.update(status='calculated_and_accounting_checked',new_cases=44,reused_cases=4,seconds=time.perf_counter()-started)
    write_json(OUTPUT/'run.json',state)
    print('計算・原票照合終了。集計の最終照合と日本語報告へ。',flush=True)

if __name__=='__main__': run()
