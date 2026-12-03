"""保存した局面集計・全区間・銘柄寄与を、日付位置と別式から照合する。"""
from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.analyze_all_country_downturn import OUTPUT,load_inputs,read,write_json,checked,NAMES
from stock_screener.exploratory_data import digest
from stock_screener.trading_calendar import trading_day_mask,POLICY_2026


def verify(root,hashes):
    for name,value in hashes.items():
        if digest(root/name)!=value:raise ValueError('固定ファイル不一致 '+name)


def vector_drawdowns(nav):
    x=nav.to_numpy(float);high=np.maximum.accumulate(x);below=x<high
    starts=np.flatnonzero(below&~np.r_[False,below[:-1]])
    ends=np.flatnonzero(below&~np.r_[below[1:],False])
    rows=[]
    for lo,hi in zip(starts,ends):
        peak=lo-1;trough=lo+int(np.argmin(x[lo:hi+1]));recovered=hi+1<len(x);end=hi+1 if recovered else hi
        rows.append(dict(peak=nav.index[peak],trough=nav.index[trough],end=nav.index[end],recovered=recovered,
                         drawdown=x[trough]/x[peak]-1,sessions=end-peak))
    return rows


def review():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_and_accounting_checked':raise ValueError('集計未完了または最終確認済み')
    verify(ROOT,state['identity']['inputs']);verify(ROOT,state['identity']['code']);verify(OUTPUT/'code',state['identity']['code']);verify(OUTPUT,state['hashes'])
    levels,cases,_,_=load_inputs()
    monthly=read(OUTPUT/'monthly_returns.csv');windows=read(OUTPUT/'rolling_windows.csv');results=read(OUTPUT/'interval_results.csv')
    regimes=read(OUTPUT/'monthly_regimes.csv');sens=read(OUTPUT/'sensitivity.csv');availability=read(OUTPUT/'availability.csv')
    roll_summary=read(OUTPUT/'rolling_summary.csv');episodes=read(OUTPUT/'fund_drawdown_episodes.csv')
    stocks=read(OUTPUT/'stock_contributions.csv');bridges=read(OUTPUT/'wealth_bridges.csv');trades=read(OUTPUT/'trade_contributions.csv')
    counts=dict(month_rows=0,rolling_windows=0,intervals=0,sensitivity_rows=0,wealth_bridges=0,stock_contributions=0,regime_rows=0)
    for dataset,level in levels.items():
        m=monthly[monthly.dataset.eq(dataset)]
        prior=None
        for r in m.itertuples():
            period=pd.Period(r.month);actual=level.loc[str(period)]
            expected=pd.date_range(period.start_time,period.end_time.normalize());expected=expected[trading_day_mask(expected,POLICY_2026)]
            complete=prior is not None and actual.index.equals(expected)
            if bool(r.complete)!=complete or bool(r.full_end)!=(actual.index[-1]==expected[-1]):raise ArithmeticError('不完全月の判定不一致')
            begin=prior if prior is not None else actual.index[0];end=actual.index[-1]
            if r.start!=begin or r.end!=end:raise ArithmeticError('月次端点不一致')
            for name in level:checked(getattr(r,name),level.at[end,name]/level.at[begin,name]-1)
            prior=end;counts['month_rows']+=1
        for name in level:checked(np.prod(1+m[name]),level[name].iloc[-1]/level[name].iloc[0])
        ends=m.loc[m.full_end,'end'].tolist();w=windows[windows.dataset.eq(dataset)]
        for length in [12,24,36]:
            g=w[w.months.eq(length)].sort_values('end')
            if len(g)!=max(0,len(ends)-length):raise ArithmeticError('全長期窓の欠落')
            for n,r in enumerate(g.itertuples()):
                begin,end=ends[n],ends[n+length]
                returned=level.at[end,'all_country']/level.at[begin,'all_country']-1
                annual=np.expm1(np.log1p(returned)*12/length)
                category='loss' if returned<0 else 'stagnant' if annual<=.05 else 'other'
                if r.start!=begin or r.end!=end or r.category!=category:raise ArithmeticError('長期窓の定義不一致')
                checked([r.market_return,r.market_cagr],[returned,annual]);counts['rolling_windows']+=1
        expected=[r for r in vector_drawdowns(level.all_country) if r['drawdown']<=-.05]
        saved=episodes[episodes.dataset.eq(dataset)]
        if len(expected)!=len(saved):raise ArithmeticError('5%以上下落の期間数不一致')
        for e,r in zip(expected,saved.itertuples()):
            if e['peak']!=pd.Timestamp(r.peak_date) or e['trough']!=pd.Timestamp(r.trough_date) or e['end']!=pd.Timestamp(r.end_date) or e['recovered']!=r.recovered:raise ArithmeticError('下落期間日付不一致')
            checked(e['drawdown'],r.max_drawdown)
        full=m[m.complete]
        for sid in NAMES:
            for r in regimes[regimes.dataset.eq(dataset)&regimes.setting_id.eq(sid)].itertuples():
                if r.regime=='all':g=full
                elif r.regime=='down':g=full[full.all_country<0]
                elif r.regime=='deep_down':g=full[full.all_country<=-.05]
                elif r.regime=='up_or_flat':g=full[full.all_country>=0]
                else:
                    parts=r.regime.split('_');fs=parts[2]=='True';ts=parts[-1]=='True'
                    g=full[(full.all_country.lt(0)==fs)&(full.topix.lt(0)==ts)]
                x=g[sid].to_numpy();y=g.all_country.to_numpy()
                expected=[len(x),np.mean(x>0) if len(x) else np.nan,np.mean(x>y) if len(x) else np.nan,
                          np.mean(x) if len(x) else np.nan,np.median(x) if len(x) else np.nan,np.min(x) if len(x) else np.nan,
                          np.mean(y) if len(y) else np.nan,np.mean(x-y) if len(x) else np.nan]
                checked([r.observations,r.positive_rate,r.beat_rate,r.mean_return,r.median_return,r.worst_return,r.mean_fund,r.mean_excess],expected);counts['regime_rows']+=1
            for r in sens[sens.dataset.eq(dataset)&sens.setting_id.eq(sid)].itertuples():
                g=full if r.regime=='all' else full[full.all_country<0] if r.regime=='down' else full[full.all_country<=-.05] if r.regime=='deep_down' else full[full.all_country>=0]
                x=g[sid].to_numpy();y=g[r.reference].to_numpy();corr=beta=np.nan
                if len(x)>=3 and np.var(x)>1e-24 and np.var(y)>1e-24:
                    covariance=np.cov(x,y,ddof=1);corr=np.corrcoef(x,y)[0,1];beta=covariance[0,1]/covariance[1,1]
                capture=x.mean()/y.mean() if len(x) and abs(y.mean())>1e-15 else np.nan
                checked([r.observations,r.correlation,r.beta,r.capture],[len(x),corr,beta,capture]);counts['sensitivity_rows']+=1
    for r in results.itertuples():
        level=levels[r.dataset];start,end=r.start,r.end;nav=level[r.setting_id];segment=nav.loc[start:end].to_numpy()
        returned=segment[-1]/segment[0]-1;fund=level.at[end,'all_country']/level.at[start,'all_country']-1;topix=level.at[end,'topix']/level.at[start,'topix']-1
        dd=np.min(segment/np.maximum.accumulate(segment)-1)
        checked([r.strategy_return,r.fund_return,r.topix_return,r.excess_fund,r.excess_topix,r.wealth_change,r.max_drawdown],
                [returned,fund,topix,returned-fund,returned-topix,segment[-1]-segment[0],dd])
        case=cases[(r.dataset,r.setting_id)];q=case['quality_impacts'];inside=q[q.date.gt(start)&q.date.le(end)]
        checked([r.quality_rows,r.quality_tickers],[len(inside),inside.ticker.nunique()])
        if bool(r.strategy_positive)!=(returned>0) or bool(r.beats_fund)!=(returned>fund):raise ArithmeticError('絶対利益と相対超過の判定不一致')
        counts['intervals']+=1
    for r in bridges.itertuples():
        case=cases[(r.dataset,r.setting_id)];ev=case['events'];e=ev[ev.date.gt(r.start)&ev.date.le(r.end)];hold=case['holdings']
        begin=hold[hold.date.eq(r.start)].groupby('ticker').market_value.sum();end=hold[hold.date.eq(r.end)].groupby('ticker').market_value.sum()
        flows=e.groupby('ticker').amount.sum();expected=end.subtract(begin,fill_value=0).add(flows,fill_value=0).fillna(0)
        saved=stocks[stocks.interval_id.eq(r.interval_id)].set_index('ticker')
        compared=pd.concat([expected.rename('expected'),saved.contribution.rename('saved')],axis=1).fillna(0)
        checked(compared.expected,compared.saved)
        checked(saved.price_pnl-saved.slippage+saved.dividend_net,saved.contribution)
        daily=case['daily'];curve=case['curve']
        tax=daily.at[r.end,'tax_liability']-daily.at[r.start,'tax_liability']
        extra=curve.at[r.end,'hypothetical_incremental_tax']-curve.at[r.start,'hypothetical_incremental_tax']
        cost=curve.at[r.end,'sell_cost']-curve.at[r.start,'sell_cost']
        change=curve.at[r.end,'nav']-curve.at[r.start,'nav']
        checked([r.economic_contribution,r.realized_tax_change,r.hypothetical_tax_change,r.liquidation_cost_change,r.wealth_change],
                [expected.sum(),tax,extra,cost,change]);checked(expected.sum()-tax-extra-cost,change)
        bytrade=trades[trades.interval_id.eq(r.interval_id)].groupby('ticker').contribution.sum()
        checked(saved.contribution.sort_index(),bytrade.sort_index())
        counts['wealth_bridges']+=1;counts['stock_contributions']+=len(saved)
    for r in roll_summary.itertuples():
        group=results[(results.dataset==r.dataset)&(results.setting_id==r.setting_id)&(results.kind=='rolling')&results.months.eq(r.months)&results.category.eq(r.category)]
        expected=[len(group),group.strategy_return.gt(0).mean() if len(group) else np.nan,group.excess_fund.gt(0).mean() if len(group) else np.nan,
                  group.strategy_return.mean(),group.strategy_return.median(),group.strategy_return.min()]
        checked([r.observations,r.positive_rate,r.beat_rate,r.mean_return,r.median_return,r.worst_return],expected)
    for r in availability.itertuples():
        group=windows[(windows.dataset==r.dataset)&windows.months.eq(r.months)&windows.category.eq(r.category)]
        checked(r.observations,len(group));last=None;number=0
        for x in group.sort_values('start').itertuples():
            if last is None or x.start>last:number+=1;last=x.end
            else:last=max(last,x.end)
        checked(r.overlapping_spells,number)
    write_json(OUTPUT/'independent-review.json',dict(status='passed',**counts,seconds=time.perf_counter()-started,
        code_sha256=digest(Path(__file__)),environment='local'))
    target=OUTPUT/'review-code/scripts'/Path(__file__).name;target.parent.mkdir(parents=True,exist_ok=True);shutil_copy=__import__('shutil').copy2;shutil_copy(Path(__file__),target)
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state)
    print('全区間・局面分類・相関・銘柄寄与・資産差の独立照合完了',flush=True)


if __name__=='__main__':review()
