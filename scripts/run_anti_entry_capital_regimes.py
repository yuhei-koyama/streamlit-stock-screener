"""承認済みAnti入口4設定：旧4原票と新規12運用、保存済み診断の局面再集計。"""
from pathlib import Path
from dataclasses import asdict
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_and_swing_capital import BASELINE,CACHE,PERIODS,configuration,save_case,benchmark_rows
from scripts.run_cash_allocation_search import PREVIOUS,PREPARED,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files,annual_rows
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from scripts.analyze_signal_quality import stats,period_mask
from stock_screener.anti_entry_comparison import SETTINGS,REGIMES,entry_context,market_regimes,day_average
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest
from scripts.evaluate_whole_share_conditions import liquidation_curve,curve_metrics

OUTPUT=ROOT/'artifacts/anti-entry-capital-regimes-20261123-01'
DIAG=ROOT/'artifacts/signal-quality-diagnosis-20261121-02'


def initialize():
    completion=json.loads((DIAG/'completion.json').read_text(encoding='utf-8'))
    if completion['status']!='completed_and_reviewed':raise ValueError('元診断未完了')
    verify_files(DIAG,completion['hashes'])
    old=json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'))
    verify_files(PREVIOUS,old['hashes'])
    prep=json.loads((DIAG/'preparation.json').read_text(encoding='utf-8'))
    verify_files(ROOT,prep['identity']['inputs'])
    sources=pd.read_csv(PREVIOUS/'all_conditions.csv');sources=sources[sources.setting_id.eq(ANTI_310)]
    if len(sources)!=4:raise ValueError('現行4原票不足')
    files=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',PREPARED,PREPARED.with_suffix('.json'),
        CACHE/f'baseline-2019_2025-{ANTI_310}.pickle',CACHE/f'baseline-2019_2025-{ANTI_310}.json',
        PREVIOUS/'completion.json',PREVIOUS/'all_conditions.csv',DIAG/'completion.json',DIAG/'preparation.json',ROOT/'data/screener/calendar.json']
    files.extend(DIAG/n for n in completion['hashes'])
    for r in sources.itertuples():
        p=ROOT/r.source;mark=json.loads((p/'completed.json').read_text(encoding='utf-8'));verify_files(p,mark['hashes'])
        files.extend([p/'completed.json',*[p/n for n in mark['hashes']]])
    code=[Path(__file__),ROOT/'stock_screener/anti_entry_comparison.py',ROOT/'tests/test_anti_entry_comparison.py',
        ROOT/'docs/specs/anti-entry-capital-regimes-v1.md',*ROOT.joinpath('stock_screener').glob('*.py'),
        *[ROOT/'scripts'/n for n in ['run_and_swing_capital.py','run_cash_allocation_search.py','run_after_tax_search.py',
        'run_exit_ef_comparison.py','run_fixed_profit_capital.py','analyze_signal_quality.py','run_signal_quality_diagnosis.py',
        'evaluate_whole_share_conditions.py']]]
    identity=json.loads(json.dumps(dict(inputs={str(p.relative_to(ROOT)):digest(p) for p in files},
        code={str(p.relative_to(ROOT)):digest(p) for p in code},settings=SETTINGS,periods=PERIODS,
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'run.json').exists():
        state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('入力/コード変更または完了済み。別保存先が必要')
    else:
        state=dict(status='running',identity=identity,environment='local',started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(OUTPUT/'run.json',state)
        write_json(OUTPUT/'approval.json',dict(call='call_7d8857e5b4d54d119e84c075a8666a99',
            answers=['4設定・16比較を採用する','この局面別評価を採用する','この範囲の実装・検証・保存を承認する'],
            new_cases=12,reused_cases=4,new_downloads=0,environment='local',ui_changes=0))
        for n in identity['code']:
            p=OUTPUT/'code'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,p)
        shutil.copy2(ROOT/'docs/specs/anti-entry-capital-regimes-v1.md',OUTPUT/'specification.md')
    return state,sources


def diagnostic_regimes(regimes,days):
    """元の全事象/20相手を参照。新規価格や相手の作り直しはしない。"""
    source_settings=pd.read_csv(DIAG/'settings.csv').setting_id.tolist()
    for sid,_,j in SETTINGS:
        if source_settings[j]!=sid:raise ValueError('元診断マスク番号が変化')
    choices=np.load(DIAG/'control_indices.npy',mmap_mode='r')
    outcomes=np.load(DIAG/'arrays/outcomes.npy',mmap_mode='r')
    quality=np.load(DIAG/'arrays/quality.npy',mmap_mode='r')
    feasible=np.load(DIAG/'arrays/feasible.npy',mmap_mode='r')
    summaries=[];series=[];matched=[]
    bits=sum(1<<s[2] for s in SETTINGS)
    for hi,h in enumerate((21,63,126)):
        f=pd.read_parquet(DIAG/f'event_outcomes_{h}.parquet')
        f=f[(f.membership.to_numpy()&bits)!=0].copy()
        f['regime']=f.signal_date.map(regimes.regime)
        if f.regime.isna().any():raise ValueError('局面日付不足')
        s=f.signal_session.to_numpy(int);c=np.asarray(choices[f.event_id.to_numpy(int)]);safe=np.maximum(c,0)
        cr=outcomes[safe,hi,s[:,None],0]
        cq=quality[safe,hi,s[:,None]];cf=feasible[safe,s[:,None]]
        complete=(c>=0)&(cq==3)&cf
        target=f.return_valid.to_numpy()&f.path_valid.to_numpy()&f.purchase_feasible.to_numpy()
        dates=f.entry_date.to_numpy();returns=f.net_return.to_numpy();membership=f.membership.to_numpy()
        for sid,name,j in SETTINGS:
            selected=(membership&(1<<j))!=0
            for period in ('all','2019_2021','2022_2023','2024_2025'):
                scope=period_mask(f,period)
                for regime in ('全局面',*REGIMES):
                    chosen=selected&scope&(np.ones(len(f),bool) if regime=='全局面' else f.regime.eq(regime).to_numpy())
                    for sample,valid in [('all_endpoint',f.return_valid.to_numpy()),('purchasable_complete_path',target)]:
                        g=f.loc[chosen&valid]
                        summaries.append(dict(setting_id=sid,name=name,horizon=h,period=period,regime=regime,sample=sample,
                            candidates=int(chosen.sum()),purchase_infeasible=int((chosen&~f.purchase_feasible.to_numpy()).sum()),
                            insufficient_future=int((chosen&f.horizon_date.isna().to_numpy()).sum()),
                            invalid_endpoint=int((chosen&~f.return_valid.to_numpy()&f.horizon_date.notna().to_numpy()).sum()),
                            invalid_path=int((chosen&f.return_valid.to_numpy()&~f.path_valid.to_numpy()).sum()),**stats(g)))
                    for seed in range(20):
                        m=chosen&target&complete[:,seed]
                        series.append(dict(setting_id=sid,horizon=h,period=period,regime=regime,seed=seed,pairs=int(m.sum()),
                            entry_dates=f.loc[m,'entry_date'].nunique(),target_return=day_average(dates[m],returns[m]),
                            control_return=day_average(dates[m],cr[m,seed]),excess_control=day_average(dates[m],returns[m]-cr[m,seed])))
                    last=pd.DataFrame(series[-20:]);any_pair=chosen&target&complete.any(axis=1)
                    matched.append(dict(setting_id=sid,name=name,horizon=h,period=period,regime=regime,
                        target_candidates=int((chosen&target).sum()),paired_candidates=int(any_pair.sum()),entry_dates=f.loc[any_pair,'entry_date'].nunique(),
                        unmatched_features_or_pool=int((chosen&target&~f.matched.to_numpy()).sum()),
                        matched_but_no_valid_future=int((chosen&target&f.matched.to_numpy()&~complete.any(axis=1)).sum()),
                        valid_seeds=int(last.excess_control.notna().sum()),mean_seed_excess=last.excess_control.mean(),
                        min_seed_excess=last.excess_control.min(),max_seed_excess=last.excess_control.max(),
                        positive_seeds=int(last.excess_control.gt(0).sum()),mean_seed_target=last.target_return.mean(),mean_seed_control=last.control_return.mean(),
                        insufficient_sample=bool(any_pair.sum()<30 or f.loc[any_pair,'entry_date'].nunique()<20)))
            print('局面診断',h,name,flush=True)
        del f,c,cr,cq,cf,complete;gc.collect()
    for name,rows in [('regime_signal_summary',summaries),('regime_matched_series',series),('regime_matched_summary',matched)]:
        pd.DataFrame(rows).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')


def run():
    started=time.perf_counter();state,sources=initialize()
    ticks=pd.read_csv(DIAG/'tickers.csv').ticker.tolist();source_days=pd.DatetimeIndex(pd.read_csv(DIAG/'days.csv',parse_dates=['date']).date)
    masks=np.load(DIAG/'arrays/masks.npy',mmap_mode='r')
    prepared=read_pickle(PREPARED);calendar=prepared[3];topix=prepared[1]['1306.T'].Close.reindex(calendar)
    regimes=market_regimes(topix,source_days);regimes.to_csv(OUTPUT/'market_regimes.csv',float_format='%.17g');del prepared;gc.collect()
    market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    if len(market)!=3641 or not days.equals(source_days):raise ValueError('対象/日付不一致')
    rows=[];funds=[];annual=[];monthly=[];downs=[];regressions=[]
    (OUTPUT/'daily_liquidation').mkdir(exist_ok=True)
    for period,(lo,hi) in PERIODS.items():
        local_days=days[(days>=lo)&(days<=hi)];cfg=configuration(local_days)
        base=compile_context(market,flags,slice_actions(actions,days,local_days),local_days,ANTI_310)
        fund,fr,fa=benchmark_rows(period,local_days,nav,OUTPUT);funds.append(fr);annual.extend(fa)
        funddown=drawdown_periods(fund);funddown.insert(0,'case_id',period+'--all_country');downs.append(funddown)
        ends=fund.resample('ME').last();ret=ends.pct_change();ret.iloc[0]=ends.iloc[0]/1e6-1
        monthly.extend(dict(period=period,setting_id='all_country',month=d,nav=ends.loc[d],monthly_return=v) for d,v in ret.items())
        for sid,name,j in SETTINGS:
            ctx=entry_context(base,masks,ticks,source_days,j);case_id=period+'--'+sid;reused=sid==ANTI_310
            path=ROOT/sources[sources.period.eq(period)].iloc[0].source if reused else OUTPUT/'cases'/case_id
            marker=path/'completed.json'
            if reused:
                if ctx.candidates!=base.candidates:raise ValueError('元診断の現行候補と運用キャッシュ不一致')
                result=load_case(path);regression=run_whole_share_backtest(ctx,cfg,'B')
                regressions.append(dict(period=period,tables=assert_financial_tables_equal(regression,result)));del regression
            elif marker.exists():
                verify_files(path,json.loads(marker.read_text(encoding='utf-8'))['hashes']);result=load_case(path)
            else:
                result=run_whole_share_backtest(ctx,cfg,'B');save_case(path,result);result=load_case(path)
                write_json(marker,dict(status='computed_review_pending',hashes={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='completed.json'}))
            # 原票のconfig.strategyは共通の現行Anti。入口IDは別のmanifestへ明示。
            if not reused:write_json(path/'entry_identity.json',dict(setting_id=sid,mask_index=j,exit_signal=ANTI_310))
            curve=liquidation_curve(result['daily'],result['events'],result['tax_events'],result['config'])
            curve.to_csv(OUTPUT/'daily_liquidation'/f'{case_id}.csv',float_format='%.17g')
            risk=curve_metrics(curve.nav,1e6);metrics=result['metrics'];daily=result['daily']
            row=dict(setting_id=sid,name=name,period=period,case_id=case_id,source=str(path.relative_to(ROOT)),reused=reused,**metrics,
                liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],
                average_invested_ratio=float((daily.market_value/daily.nav).mean()),purchases=int(result['events'].kind.eq('buy').sum()),
                excess_yen=metrics['liquidation_nav']-fund.iloc[-1],quality_status='確認可能' if metrics['price_comparable'] else '参考値')
            rows.append(row)
            annual.extend(dict(**v,period=period,setting_id=sid) for v in annual_rows(case_id,curve,daily.nav,1e6))
            ends=curve.nav.resample('ME').last();ret=ends.pct_change();ret.iloc[0]=ends.iloc[0]/1e6-1
            monthly.extend(dict(period=period,setting_id=sid,month=d,nav=ends.loc[d],monthly_return=v) for d,v in ret.items())
            down=drawdown_periods(curve.nav);down.insert(0,'case_id',case_id);downs.append(down)
            print('運用完了',len(rows),'/16',period,name,round(row['liquidation_nav']),flush=True)
            del result,ctx,curve;gc.collect()
        del base;gc.collect()
    summary=pd.DataFrame(rows);ranking=pd.concat([summary,pd.DataFrame(funds)],ignore_index=True).sort_values(['period','liquidation_nav'],ascending=[True,False])
    ranking['rank']=ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    for name,frame in [('all_conditions',summary),('ranking_with_all_country',ranking),('annual_wealth',pd.DataFrame(annual)),('monthly_returns',pd.DataFrame(monthly)),('drawdown_periods',pd.concat(downs,ignore_index=True))]:
        frame.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'regression_checks.json',regressions)
    del market,flags,actions,masks;gc.collect()
    diagnostic_regimes(regimes,days)
    state.update(status='calculated_review_pending',seconds=time.perf_counter()-started,new_cases=12,reused_cases=4)
    state['hashes']={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name not in ('run.json','completion.json') and 'code' not in p.relative_to(OUTPUT).parts}
    write_json(OUTPUT/'run.json',state)
    print('16比較と市場局面診断の計算保存完了。独立照合待ち。',flush=True)

if __name__=='__main__':run()
