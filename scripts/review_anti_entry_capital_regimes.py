"""Anti入口比較の保存原票・全採否・市場分類・診断集計を別式で確認する。"""
from pathlib import Path
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_anti_entry_capital_regimes import OUTPUT,DIAG,SETTINGS,REGIMES,BASELINE,CACHE,PREPARED,PERIODS,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.run_and_swing_capital import configuration
from scripts.review_cash_allocation import replay,checked
from scripts.run_cash_allocation_search import audit_exits
from scripts.finalize_cash_allocation_search import admission_audit
from scripts.review_all_country_downturn import vector_drawdowns
from scripts.run_concentration_market_risk import trade_economics
from scripts.review_signal_quality import balanced,scope,check
from stock_screener.anti_entry_comparison import entry_context
from stock_screener.signal_quality_diagnosis import extra_masks
from stock_screener.whole_share_backtest import compile_context
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest


def read(name):return pd.read_csv(OUTPUT/(name+'.csv'),float_precision='round_trip')


def verify_regimes(prepared,days,regimes):
    raw=prepared[1]['1306.T'].Close.reindex(prepared[3]);values=raw.to_numpy(float);indexes=raw.index.get_indexer(days)
    for i,k in enumerate(indexes):
        close=values[k];mean=np.mean(values[k-199:k+1]) if k>=199 else np.nan
        previous=np.mean(values[k-219:k-19]) if k>=219 else np.nan
        check([close,mean,previous],regimes.iloc[i][['close','sma200','sma200_lag20']].to_numpy(float))
        expected='判定不可'
        if np.isfinite([close,mean,previous]).all() and close>0:
            expected='上昇' if close>=mean and mean>previous else '下落' if close<mean and mean<previous else 'その他'
        if regimes.iloc[i].regime!=expected:raise ArithmeticError('当日局面の別算式不一致')
    return len(days)


def review_diagnostics(regimes):
    summaries=read('regime_signal_summary');series=read('regime_matched_series');matched=read('regime_matched_summary')
    choices=np.load(DIAG/'control_indices.npy',mmap_mode='r');outcomes=np.load(DIAG/'arrays/outcomes.npy',mmap_mode='r')
    quality=np.load(DIAG/'arrays/quality.npy',mmap_mode='r');feasible=np.load(DIAG/'arrays/feasible.npy',mmap_mode='r')
    source_summary=pd.read_csv(DIAG/'summary.csv',float_precision='round_trip');source_series=pd.read_csv(DIAG/'matched_series.csv',float_precision='round_trip')
    counts=dict(summary_rows=0,seed_rows=0,matched_rows=0,source_summary_parity=0,source_seed_parity=0)
    bits=sum(1<<s[2] for s in SETTINGS)
    for hi,h in enumerate((21,63,126)):
        f=pd.read_parquet(DIAG/f'event_outcomes_{h}.parquet');f=f[(f.membership.to_numpy()&bits)!=0].copy()
        dates=f.entry_date.to_numpy();sessions=f.signal_session.to_numpy(int);stocks=f.stock_index.to_numpy(int)
        labels=f.signal_date.map(regimes.regime).to_numpy();membership=f.membership.to_numpy()
        c=np.asarray(choices[f.event_id.to_numpy(int)]);safe=np.maximum(c,0)
        cr=outcomes[safe,hi,sessions[:,None],0]
        complete=(c>=0)&(quality[safe,hi,sessions[:,None]]==3)&feasible[safe,sessions[:,None]]
        target=f.return_valid.to_numpy()&f.path_valid.to_numpy()&f.purchase_feasible.to_numpy()
        # 対象側も元の価格配列と照合し、別日・別銘柄の明細混入を検出する。
        check(f[['net_return','mae','mfe']].to_numpy(),outcomes[stocks,hi,sessions])
        if not np.array_equal(f.purchase_feasible.to_numpy(),feasible[stocks,sessions]):raise ArithmeticError('購入可否の元配列不一致')
        for sid,_,j in SETTINGS:
            selected=(membership&(1<<j))!=0
            for period in ('all','2019_2021','2022_2023','2024_2025'):
                base=selected&scope(f,period)
                for regime in ('全局面',*REGIMES):
                    chosen=base&(np.ones(len(f),bool) if regime=='全局面' else labels==regime)
                    for sample,valid in [('all_endpoint',f.return_valid.to_numpy()),('purchasable_complete_path',target)]:
                        row=summaries[summaries.setting_id.eq(sid)&summaries.horizon.eq(h)&summaries.period.eq(period)&summaries.regime.eq(regime)&summaries['sample'].eq(sample)]
                        if len(row)!=1:raise ArithmeticError('診断集計の重複欠落')
                        row=row.iloc[0];g=f.loc[chosen&valid];x=g.net_return.to_numpy();mae=g.loc[g.path_valid,'mae'].to_numpy()
                        expected=[chosen.sum(),len(g),g.ticker.nunique(),g.entry_date.nunique(),
                            np.mean(x) if len(x) else np.nan,np.median(x) if len(x) else np.nan,np.mean(x>0) if len(x) else np.nan,
                            balanced(x,g.entry_date.to_numpy()),balanced(g.excess_all_country.to_numpy(),g.entry_date.to_numpy()),
                            balanced(g.excess_topix.to_numpy(),g.entry_date.to_numpy()),np.mean(mae) if len(mae) else np.nan,np.quantile(mae,.05) if len(mae) else np.nan]
                        check(row[['candidates','valid','tickers','entry_dates','mean_return','median_return','positive_rate','day_balanced_return','day_balanced_excess','day_balanced_excess_topix','mean_mae','mae_p05']].to_numpy(float),expected)
                        check(row[['purchase_infeasible','insufficient_future','invalid_endpoint','invalid_path']].to_numpy(float),
                            [(chosen&~f.purchase_feasible.to_numpy()).sum(),(chosen&f.horizon_date.isna().to_numpy()).sum(),
                            (chosen&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum(),(chosen&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()])
                        if regime=='全局面':
                            old=source_summary[source_summary.setting_id.eq(sid)&source_summary.horizon.eq(h)&source_summary.period.eq(period)&source_summary['sample'].eq(sample)].iloc[0]
                            cols=['candidates','purchase_infeasible','valid','tickers','entry_dates','mean_return','median_return','positive_rate','day_balanced_return','day_balanced_excess','day_balanced_excess_topix','mean_mae','mae_p05']
                            check(row[cols].to_numpy(float),old[cols].to_numpy(float));counts['source_summary_parity']+=1
                        counts['summary_rows']+=1
                    values=[];union=chosen&target&complete.any(axis=1)
                    for seed in range(20):
                        m=chosen&target&complete[:,seed];g=f.loc[m];x=g.net_return.to_numpy()
                        row=series[series.setting_id.eq(sid)&series.horizon.eq(h)&series.period.eq(period)&series.regime.eq(regime)&series.seed.eq(seed)]
                        if len(row)!=1:raise ArithmeticError('相手系列の重複欠落')
                        row=row.iloc[0]
                        expected=[m.sum(),g.entry_date.nunique(),balanced(x,g.entry_date.to_numpy()),balanced(cr[m,seed],g.entry_date.to_numpy()),balanced(x-cr[m,seed],g.entry_date.to_numpy())]
                        check(row[['pairs','entry_dates','target_return','control_return','excess_control']].to_numpy(float),expected)
                        values.append(expected[-1]);counts['seed_rows']+=1
                        if regime=='全局面':
                            old=source_series[source_series.setting_id.eq(sid)&source_series.horizon.eq(h)&source_series.period.eq(period)&source_series.seed.eq(seed)].iloc[0]
                            cols=['pairs','entry_dates','target_return','control_return','excess_control'];check(row[cols].to_numpy(float),old[cols].to_numpy(float));counts['source_seed_parity']+=1
                    row=matched[matched.setting_id.eq(sid)&matched.horizon.eq(h)&matched.period.eq(period)&matched.regime.eq(regime)].iloc[0]
                    v=np.array(values);valid=v[np.isfinite(v)]
                    check(row[['target_candidates','paired_candidates','entry_dates','valid_seeds','mean_seed_excess','min_seed_excess','max_seed_excess','positive_seeds']].to_numpy(float),
                        [(chosen&target).sum(),union.sum(),f.loc[union,'entry_date'].nunique(),len(valid),np.mean(valid) if len(valid) else np.nan,
                        np.min(valid) if len(valid) else np.nan,np.max(valid) if len(valid) else np.nan,np.sum(valid>0)])
                    if row.insufficient_sample!=bool(union.sum()<30 or f.loc[union,'entry_date'].nunique()<20):raise ArithmeticError('少標本区分不一致')
                    counts['matched_rows']+=1
        print('局面集計独立照合',h,flush=True)
        del f,c,cr,complete;gc.collect()
    if counts['summary_rows']!=480 or counts['seed_rows']!=4800 or counts['matched_rows']!=240:raise ArithmeticError('局面集計件数不一致')
    return counts


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status'] not in ('calculated_review_pending','reviewed_report_pending'):raise ValueError('計算完了が必要')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    review_files=[Path(__file__),ROOT/'scripts/review_cash_allocation.py',ROOT/'scripts/run_cash_allocation_search.py',
        ROOT/'scripts/finalize_cash_allocation_search.py',ROOT/'scripts/review_all_country_downturn.py',ROOT/'scripts/review_signal_quality.py',
        ROOT/'scripts/run_concentration_market_risk.py',ROOT/'scripts/review_and_swing_capital.py',ROOT/'scripts/review_whole_share_comparison.py']
    snapshot={str(p.relative_to(ROOT)):digest(p) for p in review_files}
    for name in snapshot:
        target=OUTPUT/'review-code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    days=pd.DatetimeIndex(pd.read_csv(DIAG/'days.csv',parse_dates=['date']).date);ticks=pd.read_csv(DIAG/'tickers.csv').ticker.tolist()
    masks=np.load(DIAG/'arrays/masks.npy',mmap_mode='r');regimes=pd.read_csv(OUTPUT/'market_regimes.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    prepared=read_pickle(PREPARED);regime_days=verify_regimes(prepared,days,regimes)
    # 既存診断は全株検算済み。今回は等間隔128銘柄について指標からの再計算も追加する。
    sampled=np.unique(np.linspace(0,len(ticks)-1,128).astype(int));sample_count=0
    for i in sampled:
        base=pd.Series(np.asarray(masks[i,1],bool),index=days)
        expected=extra_masks(prepared[1][ticks[i]].loc['2017-01-01':'2025-12-30'],base)
        np.testing.assert_array_equal(expected[:3],masks[i,7:10]);sample_count+=3*len(days)
    del prepared;gc.collect()
    market,actions,full_days,nav=read_pickle(BASELINE/'nominal.pickle');flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    summary=read('all_conditions');ranking=read('ranking_with_all_country');annual=read('annual_wealth');monthly=read('monthly_returns');downs=read('drawdown_periods')
    if len(summary)!=16 or len(ranking)!=20 or sum(summary.reused)!=4:raise ArithmeticError('運用件数不一致')
    checks=[];recoveries=[];pairs=[];bridges=[];tradesets=[];regime_daily=[];admission_cache={}
    for folder in ['holdings','purchase_audits','admission_checks','trade_comparisons']:(OUTPUT/folder).mkdir(exist_ok=True)
    for period,(lo,hi) in PERIODS.items():
        local=full_days[(full_days>=lo)&(full_days<=hi)];cfg=configuration(local)
        fund=nav.reindex(local)/nav.loc[local[0]]*1e6
        saved_fund=pd.read_csv(OUTPUT/'benchmarks'/f'{period}.csv',index_col=0,parse_dates=True,float_precision='round_trip').nav
        checked(fund,saved_fund)
        fundrow=ranking[ranking.period.eq(period)&ranking.setting_id.eq('all_country')].iloc[0]
        check([fundrow.liquidation_nav,fundrow.liquidation_cagr,fundrow.liquidation_max_drawdown],
            [fund.iloc[-1],(fund.iloc[-1]/1e6)**(365.2425/(local[-1]-local[0]).days)-1,(fund/fund.cummax()-1).min()])
        for frequency,frame,col in [('YE',annual,'annual_return'),('ME',monthly,'monthly_return')]:
            g=frame[frame.period.eq(period)&frame.setting_id.eq('all_country')]
            amounts=fund.resample(frequency).last().to_numpy()
            check(g[col],amounts/np.r_[1e6,amounts[:-1]]-1)
            checked(g.liquidation_nav if frequency=='YE' else g.nav,amounts)
        base=compile_context(market,flags,slice_actions(actions,full_days,local),local,ANTI_310)
        prior_economics=None;baseline_row=None;baseline_daily=None;baseline_curve=None
        for sid,name,j in SETTINGS:
            row=summary[summary.period.eq(period)&summary.setting_id.eq(sid)].iloc[0]
            ctx=entry_context(base,masks,ticks,days,j)
            # 先に全日の候補集合を行列の別軸集計と照合する。
            selected=masks[:,j][:,days.get_indexer(local)]
            for session in range(len(local)):
                expected=sorted(np.asarray(ticks)[np.flatnonzero(selected[:,session])].tolist())
                if ctx.candidates.get(session,[])!=expected:raise ArithmeticError('買い集合不一致')
            result=load_case(ROOT/row.source)
            for key in ['start','end','initial_cash','purchase_budget','commission','slippage','initial_stop','tax_rate']:
                if result['config'][key]!=asdict_cfg(cfg)[key]:raise ArithmeticError('固定設定不一致 '+key)
            if result['config']['strategy']!=ANTI_310 or result['config']['exit_policy']!='B':raise ArithmeticError('出口不一致')
            curve,held,buys,audit=replay(result,ctx);audit.update(audit_exits(result,ctx,market,actions,full_days,flags))
            saved=pd.read_csv(OUTPUT/'daily_liquidation'/f'{row.case_id}.csv',index_col=0,parse_dates=True,float_precision='round_trip')
            checked(curve.nav,saved.nav)
            held_bydate={d:set(g.ticker) for d,g in held.groupby('date')}
            orders={local[i+1]:[dict(signal_date=local[i],effective_from=local[i+1],ticker=t) for t in ts if t not in held_bydate.get(local[i],set())]
                for i,ts in ctx.candidates.items() if i+1<len(local)}
            admissions=admission_audit(result,orders,market,actions,full_days,admission_cache)
            admissions.to_csv(OUTPUT/'admission_checks'/f'{row.case_id}.csv.gz',index=False,float_format='%.17g')
            held.to_csv(OUTPUT/'holdings'/f'{row.case_id}.csv.gz',index=False,float_format='%.17g');buys.to_csv(OUTPUT/'purchase_audits'/f'{row.case_id}.csv',index=False,float_format='%.17g')
            # 資産順位と各指標を保存日次から別算式で確認。
            dd=curve.nav.to_numpy()/np.maximum.accumulate(curve.nav.to_numpy())-1
            cagr=(curve.nav.iloc[-1]/1e6)**(365.2425/(local[-1]-local[0]).days)-1
            check(row.liquidation_cagr,cagr)
            checked([row.liquidation_nav,row.liquidation_cagr,row.liquidation_max_drawdown,row.average_invested_ratio,row.purchases],
                [curve.nav.iloc[-1],cagr,dd.min(),(result['daily'].market_value/result['daily'].nav).mean(),len(buys)])
            f=nav.reindex(local);fund=1e6*f/f.iloc[0];checked(row.excess_yen,curve.nav.iloc[-1]-fund.iloc[-1])
            for frequency,frame,col in [('YE',annual,'annual_return'),('ME',monthly,'monthly_return')]:
                g=frame[frame.period.eq(period)&frame.setting_id.eq(sid)].copy()
                values=curve.nav.resample(frequency).last().to_numpy();prev=np.r_[1e6,values[:-1]]
                checked(g[col].to_numpy(),values/prev-1);checked(g.liquidation_nav.to_numpy() if frequency=='YE' else g.nav.to_numpy(),values)
            ddrows=vector_drawdowns(curve.nav);stored=downs[downs.case_id.eq(row.case_id)]
            if len(ddrows)!=len(stored):raise ArithmeticError('DD期間件数不一致')
            for e,r in zip(ddrows,stored.itertuples()):
                if (e['peak'],e['trough'],e['end'],e['recovered'])!=(pd.Timestamp(r.peak_date),pd.Timestamp(r.trough_date),pd.Timestamp(r.end_date),r.recovered):raise ArithmeticError('DD日付不一致')
                checked([e['drawdown'],e['sessions']],[r.max_drawdown,r.trading_sessions])
            maximum=min(ddrows,key=lambda x:x['drawdown']) if ddrows else None
            recoveries.append(dict(case_id=row.case_id,period=period,setting_id=sid,max_dd_sessions=maximum['sessions'] if maximum else 0,
                recovered=maximum['recovered'] if maximum else True,peak=maximum['peak'] if maximum else pd.NaT,trough=maximum['trough'] if maximum else pd.NaT,
                end=maximum['end'] if maximum else pd.NaT,longest_dd_sessions=max([r['sessions'] for r in ddrows],default=0),
                maximum_position_weight=float((held.market_value/held.date.map(result['daily'].nav)).max())))
            economics=trade_economics(result)
            checked(economics.sum()-result['daily'].tax_liability.iloc[-1],result['daily'].nav.iloc[-1]-1e6)
            if sid==ANTI_310:
                prior_economics=economics;baseline_row=row;baseline_daily=result['daily'];baseline_curve=curve
            else:
                difference=row.liquidation_nav-baseline_row.liquidation_nav
                pairs.append(dict(period=period,setting_id=sid,wealth_difference=difference,drawdown_difference=row.liquidation_max_drawdown-baseline_row.liquidation_max_drawdown))
                joined=pd.concat([prior_economics.rename('baseline_pnl'),economics.rename('new_pnl')],axis=1)
                joined['group']=np.where(joined.baseline_pnl.isna(),'new',np.where(joined.new_pnl.isna(),'omitted','common'))
                joined['difference']=joined.new_pnl.fillna(0)-joined.baseline_pnl.fillna(0)
                joined.to_csv(OUTPUT/'trade_comparisons'/f'{row.case_id}.csv',float_format='%.17g')
                tax_difference=result['daily'].tax_liability.iloc[-1]-baseline_daily.tax_liability.iloc[-1]
                cost_difference=curve.sell_cost.iloc[-1]-baseline_curve.sell_cost.iloc[-1]
                hypo_tax_difference=curve.hypothetical_incremental_tax.iloc[-1]-baseline_curve.hypothetical_incremental_tax.iloc[-1]
                checked(joined.difference.sum()-tax_difference-cost_difference-hypo_tax_difference,difference)
                bridges.append(dict(case_id=row.case_id,period=period,setting_id=sid,economic_difference=joined.difference.sum(),tax_difference=tax_difference,
                    terminal_cost_difference=cost_difference,terminal_tax_difference=hypo_tax_difference,wealth_difference=difference,
                    common_purchases=int(joined.group.eq('common').sum()),new_purchases=int(joined.group.eq('new').sum()),omitted_purchases=int(joined.group.eq('omitted').sum()),
                    missed_profits=joined.loc[joined.group.eq('omitted'),'baseline_pnl'].clip(lower=0).sum(),avoided_losses=-joined.loc[joined.group.eq('omitted'),'baseline_pnl'].clip(upper=0).sum()))
            daily_returns=curve.nav.pct_change();daily_returns.iloc[0]=curve.nav.iloc[0]/1e6-1
            for label in REGIMES:
                g=daily_returns[regimes.regime.reindex(local).eq(label)]
                regime_daily.append(dict(case_id=row.case_id,period=period,setting_id=sid,regime=label,sessions=len(g),mean_daily_return=g.mean(),positive_rate=g.gt(0).mean() if len(g) else np.nan,
                    linked_return=float(np.prod(1+g)-1) if len(g) else np.nan))
            checks.append(dict(case_id=row.case_id,**audit,admission_checks=len(admissions),candidate_checks=int(selected.sum()),annual_rows=len(annual[annual.period.eq(period)&annual.setting_id.eq(sid)]),monthly_rows=len(monthly[monthly.period.eq(period)&monthly.setting_id.eq(sid)])))
            print('原票・全注文照合',len(checks),'/16',period,name,flush=True)
            del result,held,buys,ctx,curve,admissions;gc.collect()
        del base;gc.collect()
    for name,rows in [('accounting_checks',checks),('recovery_summary',recoveries),('paired_comparisons',pairs),('wealth_bridges',bridges),('regime_daily_returns',regime_daily)]:
        pd.DataFrame(rows).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    for p,g in ranking.groupby('period'):
        checked(g['rank'],g.liquidation_nav.rank(ascending=False,method='min'))
    del market,flags,actions;gc.collect()
    diagnostic=review_diagnostics(regimes)
    write_json(OUTPUT/'independent-review.json',dict(status='passed',cases=16,new_cases=12,reused_cases=4,
        daily_sessions=sum(x['daily_sessions'] for x in checks),buy_checks=sum(x['buy_checks'] for x in checks),
        admission_checks=sum(x['admission_checks'] for x in checks),market_regime_days=regime_days,sampled_signal_cells=sample_count,
        diagnostic=diagnostic,benchmark_checks=4,seconds=time.perf_counter()-started,code=snapshot,
        calendar_year_days=365.2425,first_pass_preserved='review-first-pass/'))
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state)
    print('全16原票と局面診断の独立照合成功',flush=True)


def asdict_cfg(cfg):
    from dataclasses import asdict
    return asdict(cfg)

if __name__=='__main__':run()
