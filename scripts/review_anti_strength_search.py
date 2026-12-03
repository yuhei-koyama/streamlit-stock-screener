"""内部強度の原価格・学習分位点・全会計・全注文を独立照合する。"""
from pathlib import Path
from dataclasses import replace,asdict
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_anti_strength_search import OUTPUT,BASELINE,CACHE,PREPARED,PERIODS,ANTI_310,BASE_ID,metadata,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_and_swing_capital import configuration
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.review_cash_allocation import replay,checked
from scripts.run_cash_allocation_search import audit_exits
from scripts.finalize_cash_allocation_search import admission_audit
from scripts.review_all_country_downturn import vector_drawdowns
from scripts.run_concentration_market_risk import trade_economics
from stock_screener.whole_share_backtest import compile_context
from stock_screener.and_swing import slice_actions
from stock_screener.exploratory_data import digest

F=('reversal','prior_trend','pullback_depth')


def rolling(x,n):
    out=np.full(len(x),np.nan)
    if len(x)>=n:out[n-1:]=np.lib.stride_tricks.sliding_window_view(x,n).mean(axis=1)
    return out


def direct_features(raw,grid,events):
    c=raw.Close.to_numpy(float).copy();c[~np.isfinite(c)]=np.nan
    fast=rolling(c,3)-rolling(c,10);slow=rolling(fast,16);slopes=np.r_[np.nan,np.diff(fast)]
    bars=raw.reindex(grid)[['Open','High','Low','Close','Volume']].to_numpy(float);good=np.isfinite(bars).all(axis=1)&(bars>0).all(axis=1);bars[~good]=np.nan
    atr=np.full(len(grid),np.nan);seed=[];last=None
    for t in range(len(grid)):
        if not good[t]:seed=[];last=None;continue
        prev=bars[t-1,3] if t else np.nan
        tr=float(np.nanmax([bars[t,1]-bars[t,2],abs(bars[t,1]-prev),abs(bars[t,2]-prev)]))
        if last is None:
            seed.append(tr)
            if len(seed)==14:last=sum(seed)/14;atr[t]=last
        else:last=(13*last+tr)/14;atr[t]=last
    mapped=np.full(len(raw),np.nan);i=grid.get_indexer(raw.index);yes=i>=0;mapped[yes]=atr[i[yes]]
    result=np.full((len(events),3),np.nan)
    for j,r in enumerate(events.itertuples()):
        t=raw.index.get_loc(r.signal_date);n=int(r.pullback_bars);k=t-n-1
        if n<3 or k<0 or not np.isfinite(slopes[k+1:t]).all() or not np.all(slopes[k+1:t]<1e-11) or slopes[k]<-1e-11 or slopes[t]<=-1e-11:
            raise ArithmeticError('原価格の押し戻り本数・反転時点不一致')
        if mapped[t]>0 and np.isfinite(slopes[t]):result[j,0]=(fast[t]-fast[t-1])/mapped[t]
        if k>=3 and mapped[k]>0 and np.isfinite([slow[k],slow[k-3]]).all():result[j,1]=(slow[k]-slow[k-3])/mapped[k]
        if mapped[t-1]>0 and np.isfinite([fast[k],fast[t-1]]).all():result[j,2]=(fast[k]-fast[t-1])/mapped[t-1]
    np.testing.assert_allclose(result,events[list(F)].to_numpy(float),rtol=1e-9,atol=1e-10,equal_nan=True)
    return result.size


def qlinear(values,q):
    a=sorted(float(x) for x in values if np.isfinite(x));where=(len(a)-1)*q;lo=int(np.floor(where));hi=int(np.ceil(where))
    return a[lo]+(a[hi]-a[lo])*(where-lo)


def selected_events(events,r):
    m=np.ones(len(events),bool)
    for term in r['terms']:
        x=events[F[term['feature']]].to_numpy(float)
        m &= np.isfinite(x)&((x<=term['value']) if term['side']=='le' else (x>=term['value']))
    return events.loc[m]


def manual_combinations(singles,summary):
    train=summary[summary.period=='2019_2021'];winners=[]
    for feature in range(3):
        eligible={r['setting_id'] for r in singles if r['terms'][0]['feature']==feature}
        rows=[r for r in train.to_dict('records') if r['setting_id'] in eligible and r['purchases']>=50]
        if rows:winners.append(min(rows,key=lambda r:(-r['liquidation_nav'],-r['liquidation_max_drawdown'],r['setting_id']))['setting_id'])
    pairs=[]
    for i in range(len(winners)):
        for j in range(i+1,len(winners)):pairs.append('__AND__'.join(sorted([winners[i],winners[j]])))
    return pairs


def manual_selection(summary):
    train=summary[summary.period=='2019_2021'];valid=summary[summary.period=='2022_2023'];b=train[train.setting_id==BASE_ID].iloc[0]
    shortlist=sorted(r['setting_id'] for r in train.to_dict('records') if r['setting_id']!=BASE_ID and r['purchases']>=50 and r['liquidation_nav']>b.liquidation_nav and r['excess_yen']>0)
    b=valid[valid.setting_id==BASE_ID].iloc[0]
    candidates=[r for r in valid.to_dict('records') if r['setting_id'] in shortlist and r['purchases']>=50 and r['liquidation_nav']>b.liquidation_nav and r['excess_yen']>0]
    finalists=sorted(candidates,key=lambda r:(-r['liquidation_nav'],-r['liquidation_max_drawdown'],r['setting_id']))[:3]
    return shortlist,[r['setting_id'] for r in finalists]


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_review_pending':raise ValueError('計算保存待ち')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    paths=[Path(__file__),*[ROOT/'scripts'/n for n in ('review_cash_allocation.py','run_cash_allocation_search.py','finalize_cash_allocation_search.py','review_all_country_downturn.py',
        'run_concentration_market_risk.py','review_and_swing_capital.py','review_whole_share_comparison.py')]]
    snapshot={str(p.relative_to(ROOT)):digest(p) for p in paths}
    for n in snapshot:
        p=OUTPUT/'review-code'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,p)
    ticks,days=metadata();events=pd.read_parquet(OUTPUT/'feature_events.parquet');single=json.loads((OUTPUT/'single-rules.json').read_text(encoding='utf-8'));rules=json.loads((OUTPUT/'all-rules.json').read_text(encoding='utf-8'))
    prepared=read_pickle(PREPARED);prices=prepared[1];grid=prepared[3];grid=grid[(grid>='2017-01-01')&(grid<='2025-12-30')]
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle');feature_checks=0
    for i,ticker in enumerate(ticks):
        g=events[events.stock_index==i]
        buy=flags[ticker].reindex(days);expected=np.flatnonzero((buy.ready.eq(True)&buy.buy_signal.eq(True)).to_numpy())
        np.testing.assert_array_equal(g.signal_session,expected)
        if not g.ticker.eq(ticker).all():raise ValueError('特徴の銘柄対応不一致')
        np.testing.assert_array_equal(g.signal_date.to_numpy(),days.to_numpy()[expected])
        if len(g):feature_checks+=direct_features(prices[ticker].loc[grid[0]:grid[-1]],grid,g)
        if (i+1)%500==0:print('内部強度の原価格照合',i+1,'/',len(ticks),flush=True)
    train=events[events.signal_date.between('2019-01-04','2021-12-30')];quantile_checks=0
    for r in single:
        t=r['terms'][0];expected=qlinear(train[F[t['feature']]].to_numpy(),t['quantile']);checked(t['value'],expected);quantile_checks+=1
    summary=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip');monthly=pd.read_csv(OUTPUT/'monthly_returns.csv',parse_dates=['month'],float_precision='round_trip')
    downs=pd.read_csv(OUTPUT/'drawdown_periods.csv',float_precision='round_trip')
    combo=json.loads((OUTPUT/'combination-freeze.json').read_text(encoding='utf-8'))
    if [r['setting_id'] for r in combo['rules']]!=manual_combinations(single,summary):raise ArithmeticError('学習組合せ選定不一致')
    lookup={r['setting_id']:r for r in single}
    for r in combo['rules']:
        if r['terms']!=sum([lookup[p]['terms'] for p in r['parents']],[]):raise ArithmeticError('AND条件が親と異なる')
    if rules!=single+combo['rules'] or len(summary)!=(len(rules)+1)*4:raise ArithmeticError('条件数/定義が不一致')
    selection=json.loads((OUTPUT/'staged-selection.json').read_text(encoding='utf-8'));short,selected=manual_selection(summary)
    if short!=selection['shortlist'] or selected!=selection['selected']:raise ArithmeticError('段階別選定不一致')
    featurefreeze=json.loads((OUTPUT/'features.json').read_text(encoding='utf-8'))
    if not pd.Timestamp(featurefreeze['frozen_at'])<pd.Timestamp(combo['frozen_at'])<pd.Timestamp(selection['frozen_at']):raise ArithmeticError('特徴・組合せ・選定の固定順不一致')
    del prepared,prices;gc.collect()
    market,actions,full_days,nav=read_pickle(BASELINE/'nominal.pickle');checks=[];recoveries=[];pairs=[];bridges=[];admission_cache={}
    for folder in ('admission_checks','purchase_audits','trade_comparisons'):(OUTPUT/folder).mkdir(exist_ok=True)
    definitions=[dict(setting_id=BASE_ID,terms=[]),*rules]
    for period,(lo,hi) in PERIODS.items():
        local=days[(days>=lo)&(days<=hi)];base=compile_context(market,flags,slice_actions(actions,days,local),local,ANTI_310);cfg=asdict(configuration(local))
        fund=nav.reindex(local)/nav.loc[local[0]]*1e6;savedfund=pd.read_csv(OUTPUT/'benchmarks'/f'{period}.csv',index_col=0,parse_dates=True,float_precision='round_trip').nav;checked(fund,savedfund)
        fundrow=ranking[(ranking.period==period)&(ranking.setting_id=='all_country')].iloc[0]
        checked([fundrow.liquidation_nav,fundrow.liquidation_cagr,fundrow.liquidation_max_drawdown],[fund.iloc[-1],(fund.iloc[-1]/1e6)**(365.2425/(local[-1]-local[0]).days)-1,(fund/fund.cummax()-1).min()])
        baseline_economics=baseline_daily=baseline_curve=baseline_row=None
        for r in definitions:
            sid=r['setting_id'];row=summary[(summary.period==period)&(summary.setting_id==sid)].iloc[0]
            if sid==BASE_ID:ctx=base
            else:
                e=selected_events(events,r);ids=local.get_indexer(e.signal_date);candidates={}
                for index,ticker in zip(ids,e.ticker):
                    if index>=0:candidates.setdefault(int(index),[]).append(ticker)
                ctx=replace(base,candidates={k:sorted(v) for k,v in candidates.items()})
                for k,v in ctx.candidates.items():
                    if not set(v).issubset(base.candidates.get(k,())):raise ArithmeticError('現行以外の購入候補')
            result=load_case(ROOT/row.source)
            for key in ('start','end','initial_cash','purchase_budget','commission','slippage','initial_stop','tax_rate'):
                if result['config'][key]!=cfg[key]:raise ArithmeticError('固定運用設定不一致 '+key)
            if result['config']['strategy']!=ANTI_310 or result['config']['exit_policy']!='B':raise ArithmeticError('出口/戦略の変更')
            curve,held,buys,audit=replay(result,ctx);audit.update(audit_exits(result,ctx,market,actions,full_days,flags))
            saved=pd.read_csv(OUTPUT/'daily_liquidation'/f'{row.case_id}.csv',index_col=0,parse_dates=True,float_precision='round_trip');checked(curve.nav,saved.nav)
            held_bydate={d:set(g.ticker) for d,g in held.groupby('date')} if len(held) else {}
            orders={local[k+1]:[dict(signal_date=local[k],effective_from=local[k+1],ticker=t) for t in v if t not in held_bydate.get(local[k],set())] for k,v in ctx.candidates.items() if k+1<len(local)}
            admissions=admission_audit(result,orders,market,actions,full_days,admission_cache)
            admissions.to_csv(OUTPUT/'admission_checks'/f'{row.case_id}.csv.gz',index=False,float_format='%.17g');buys.to_csv(OUTPUT/'purchase_audits'/f'{row.case_id}.csv',index=False,float_format='%.17g')
            cagr=(curve.nav.iloc[-1]/1e6)**(365.2425/(local[-1]-local[0]).days)-1;dd=(curve.nav/curve.nav.cummax()-1).min()
            checked([row.liquidation_nav,row.liquidation_cagr,row.liquidation_max_drawdown,row.average_invested_ratio,row.purchases,row.excess_yen],
                    [curve.nav.iloc[-1],cagr,dd,(result['daily'].market_value/result['daily'].nav).mean(),len(buys),curve.nav.iloc[-1]-fund.iloc[-1]])
            for frequency,data,col in [('YE',annual,'annual_return'),('ME',monthly,'monthly_return')]:
                g=data[(data.period==period)&(data.setting_id==sid)];end=curve.nav.resample(frequency).last().to_numpy()
                checked(g[col],end/np.r_[1e6,end[:-1]]-1);checked(g.liquidation_nav if frequency=='YE' else g.nav,end)
            ddrows=vector_drawdowns(curve.nav);saveddd=downs[downs.case_id==row.case_id]
            if len(ddrows)!=len(saveddd):raise ArithmeticError('DD件数不一致')
            for a,b in zip(ddrows,saveddd.itertuples()):
                if (a['peak'],a['trough'],a['end'],a['recovered'])!=(pd.Timestamp(b.peak_date),pd.Timestamp(b.trough_date),pd.Timestamp(b.end_date),b.recovered):raise ArithmeticError('DD日付不一致')
                checked([a['drawdown'],a['sessions']],[b.max_drawdown,b.trading_sessions])
            worst=min(ddrows,key=lambda x:x['drawdown']) if ddrows else None
            recoveries.append(dict(case_id=row.case_id,period=period,setting_id=sid,max_dd_sessions=worst['sessions'] if worst else 0,recovered=worst['recovered'] if worst else True,
                longest_dd_sessions=max([d['sessions'] for d in ddrows],default=0),maximum_position_weight=float((held.market_value/held.date.map(result['daily'].nav)).max()) if len(held) else 0))
            economics=trade_economics(result);checked(economics.sum()-result['daily'].tax_liability.iloc[-1],result['daily'].nav.iloc[-1]-1e6)
            if sid==BASE_ID:baseline_economics=economics;baseline_daily=result['daily'];baseline_curve=curve;baseline_row=row
            else:
                join=pd.concat([baseline_economics.rename('baseline_pnl'),economics.rename('new_pnl')],axis=1)
                join['group']=np.where(join.baseline_pnl.isna(),'new',np.where(join.new_pnl.isna(),'omitted','common'));join['difference']=join.new_pnl.fillna(0)-join.baseline_pnl.fillna(0)
                join.to_csv(OUTPUT/'trade_comparisons'/f'{row.case_id}.csv.gz',float_format='%.17g')
                taxes=result['daily'].tax_liability.iloc[-1]-baseline_daily.tax_liability.iloc[-1];cost=curve.sell_cost.iloc[-1]-baseline_curve.sell_cost.iloc[-1]
                terminal_tax=curve.hypothetical_incremental_tax.iloc[-1]-baseline_curve.hypothetical_incremental_tax.iloc[-1];difference=row.liquidation_nav-baseline_row.liquidation_nav
                checked(join.difference.sum()-taxes-cost-terminal_tax,difference)
                pairs.append(dict(period=period,setting_id=sid,wealth_difference=difference,drawdown_difference=row.liquidation_max_drawdown-baseline_row.liquidation_max_drawdown))
                bridges.append(dict(case_id=row.case_id,period=period,setting_id=sid,economic_difference=join.difference.sum(),tax_difference=taxes,terminal_cost_difference=cost,terminal_tax_difference=terminal_tax,wealth_difference=difference,
                    common_purchases=int(join.group.eq('common').sum()),new_purchases=int(join.group.eq('new').sum()),omitted_purchases=int(join.group.eq('omitted').sum()),
                    missed_profits=join.loc[join.group.eq('omitted'),'baseline_pnl'].clip(lower=0).sum(),avoided_losses=-join.loc[join.group.eq('omitted'),'baseline_pnl'].clip(upper=0).sum()))
            checks.append(dict(case_id=row.case_id,**audit,admission_checks=len(admissions),candidate_checks=sum(map(len,ctx.candidates.values()))))
            print('課税後原票・全注文照合',len(checks),'/',len(summary),period,sid,flush=True)
        del base;gc.collect()
    for period,g in ranking.groupby('period'):checked(g['rank'],g.liquidation_nav.rank(ascending=False,method='min'))
    for name,rows in [('accounting_checks',checks),('recovery_summary',recoveries),('paired_comparisons',pairs),('wealth_bridges',bridges)]:pd.DataFrame(rows).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'independent-review.json',dict(status='passed',cases=len(checks),feature_values=feature_checks,thresholds=quantile_checks,
        daily_sessions=sum(r['daily_sessions'] for r in checks),buy_checks=sum(r['buy_checks'] for r in checks),admission_checks=sum(r['admission_checks'] for r in checks),
        candidate_checks=sum(r['candidate_checks'] for r in checks),seconds=time.perf_counter()-started,code=snapshot))
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state);print('内部強度の全特徴・課税後原票・注文・選定の独立照合成功',flush=True)


if __name__=='__main__':run()
