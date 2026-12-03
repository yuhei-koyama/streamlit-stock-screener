"""承認済み4原票を参照し、オルカン低迷時の成績をローカルで追加解析する。"""
from pathlib import Path
import json
import shutil
import sys
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from stock_screener.downturn_analysis import monthly_intervals,rolling_intervals,risk,sensitivity,merged_spells,attribution
from stock_screener.finite_capital import drawdown_periods
from stock_screener.capital_tax import settlement_sessions
from stock_screener.trading_calendar import trading_day_mask,POLICY_2026
from stock_screener.exploratory_data import digest

OUTPUT=ROOT/'artifacts/all-country-downturn-20261122-01'
DATASETS={
 'main':dict(root=ROOT/'artifacts/holding-rotation-20261120-01',period='2019_2025',
             reference=ROOT/'artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01/signals_1306.T.csv'),
 'supplement':dict(root=ROOT/'artifacts/unseen-2026-swing-20261120-01',period='2026_0105_0918',
                   reference=ROOT/'artifacts/swing-matched-20261115-02/prepared/1306.T.csv')}
NAMES=dict(baseline='従来版',rotation_60='60営業日入替え版')


def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def read(path,index=False):
    f=pd.read_csv(path,index_col=0 if index else None,float_precision='round_trip')
    if index:f.index=pd.to_datetime(f.index)
    else:
        for c in ['date','trade_date','settlement_date','start','end','entry_date','exit_date']:
            if c in f:f[c]=pd.to_datetime(f[c])
    return f
def checked(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-5,equal_nan=True):raise ArithmeticError('原票会計と不一致 '+str((a,b)))


def load_inputs():
    hashes={};cases={};levels={};meta=[]
    def record(path,expected=None):
        value=digest(path)
        if expected is not None and value!=expected:raise ValueError('元の完了証跡と不一致 '+str(path))
        hashes[path.relative_to(ROOT).as_posix()]=value
        return value
    def lookup(hashes,name):return {k.replace('\\','/'):v for k,v in hashes.items()}.get(str(name).replace('\\','/'))
    for dataset,info in DATASETS.items():
        parent=info['root'];proof=json.loads((parent/'completion.json').read_text(encoding='utf-8'))
        if proof['status']!='completed_and_reviewed':raise ValueError('参照結果の最終照合未完了')
        record(parent/'completion.json')
        p=parent/'all_conditions.csv';record(p,lookup(proof['hashes'],p.relative_to(parent).as_posix()));summary=read(p)
        if dataset=='main':summary=summary[summary.period.eq(info['period'])]
        fundpath=parent/'benchmarks'/(info['period']+'.csv');record(fundpath,lookup(proof['hashes'],fundpath.relative_to(parent).as_posix()))
        fund=read(fundpath,True).nav
        ref=info['reference'];record(ref);reference=read(ref,True).Close.reindex(fund.index)
        if not np.isfinite(reference).all() or reference.le(0).any():raise ValueError('保存済み1306参照価格が不足')
        expected=pd.date_range(fund.index[0],fund.index[-1]);expected=expected[trading_day_mask(expected,POLICY_2026)]
        if not fund.index.equals(expected):raise ValueError('期待営業日と元曲線が不一致')
        level=pd.DataFrame(dict(all_country=fund,topix=reference/reference.iloc[0]*1e6))
        for sid in NAMES:
            r=summary[summary.setting_id.eq(sid)].iloc[0];case=ROOT/Path(str(r.source).replace('\\','/'))
            marker=case/'completed.json';record(marker);saved=json.loads(marker.read_text(encoding='utf-8'))
            source={}
            for name in ['daily.csv','events.csv','tax_events.csv','quality_impacts.csv','config.json','metrics.json']:
                path=case/name;record(path,lookup(saved['hashes'],name))
                source[name[:-4] if name.endswith('.csv') else name[:-5]]=json.loads(path.read_text(encoding='utf-8')) if name.endswith('.json') else read(path,name=='daily.csv')
            curvepath=parent/'daily_liquidation'/(r.case_id+'.csv');record(curvepath,lookup(proof['hashes'],curvepath.relative_to(parent).as_posix()))
            holdpath=parent/'holdings'/(r.case_id+'.csv.gz');record(holdpath,lookup(proof['hashes'],holdpath.relative_to(parent).as_posix()))
            source.update(curve=read(curvepath,True),holdings=read(holdpath),dataset=dataset,sid=sid)
            if not source['curve'].index.equals(fund.index) or not source['daily'].index.equals(fund.index):raise ValueError('日付の整合性不足')
            cfg=source['config']
            if any(cfg[k]!=v for k,v in dict(initial_cash=1_000_000,purchase_budget=100_000,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315,exit_policy='B',strategy='lbr_anti_310_adaptation_v1').items()):raise ValueError('固定条件の不一致')
            if cfg.get('rotation_min_sessions')!=(60 if sid=='rotation_60' else None):raise ValueError('入替え設定の不一致')
            checked(source['curve'].nav.iloc[-1],r.liquidation_nav)
            source['holding_values']={d:g.set_index('trade_id').market_value.to_dict() for d,g in source['holdings'].groupby('date')}
            cases[(dataset,sid)]=source;level[sid]=source['curve'].nav
            meta.append(dict(dataset=dataset,setting_id=sid,start=fund.index[0],end=fund.index[-1],source=str(case.relative_to(ROOT)),
                             price_comparable=bool(r.price_comparable),quality_status='参考値',initial_cash=1_000_000,final_nav=r.liquidation_nav))
        levels[dataset]=level
    record(ROOT/'data/screener/calendar.json')
    return levels,cases,hashes,meta


def verify_accounting(case):
    daily=case['daily'];curve=case['curve'];tax=case['tax_events'];events=case['events'];hold=case['holdings'];cfg=case['config']
    dates=daily.index;cash=pd.Series(0.,index=dates)
    cash=cash.add(events.groupby('date').amount.sum().reindex(dates,fill_value=0),fill_value=0)
    cash-=tax.assign(reserve=tax.tax_change.clip(lower=0)).groupby('trade_date').reserve.sum().reindex(dates,fill_value=0)
    refunds=tax[tax.tax_change.lt(0)].copy()
    cash+=(-refunds.groupby('settlement_date').tax_change.sum()).reindex(dates,fill_value=0)
    checked(cash.cumsum()+cfg['initial_cash'],daily.cash)
    mv=hold.groupby('date').market_value.sum().reindex(dates,fill_value=0)
    basis=hold.groupby('date').basis.sum().reindex(dates,fill_value=0)
    checked(mv,daily.market_value);checked(basis,curve.open_cost_basis)
    sessions=settlement_sessions();extra=[];receivables=[];liability=[]
    for date in dates:
        past=tax[tax.trade_date.le(date)]
        receivables.append(float(-refunds.loc[refunds.trade_date.le(date)&refunds.settlement_date.gt(date),'tax_change'].sum()))
        year=sessions[sessions.get_loc(date)+(3 if date<pd.Timestamp('2019-07-16') else 2)].year
        gains=past.groupby('tax_year').realized_pnl.sum()
        liability.append(float(gains.clip(lower=0).sum()*cfg['tax_rate']))
        cost=mv.at[date]*cfg['slippage'];realized=float(gains.get(year,0.))
        extra.append((max(realized+mv.at[date]-cost-basis.at[date],0)-max(realized,0))*cfg['tax_rate'])
    checked(receivables,daily.receivables);checked(liability,daily.tax_liability)
    checked(daily.cash+mv+daily.receivables,daily.nav)
    checked(mv*cfg['slippage'],curve.sell_cost);checked(extra,curve.hypothetical_incremental_tax)
    checked(daily.nav-curve.sell_cost-np.array(extra),curve.nav)
    return dict(dataset=case['dataset'],setting_id=case['sid'],days=len(dates),events=len(events),tax_events=len(tax),holdings=len(hold),passed=True)


def interval_row(case,levels,start,end):
    sid=case['sid'];curve=case['curve'];daily=case['daily'];local=curve.nav.loc[start:end]
    returned=float(local.iloc[-1]/local.iloc[0]-1);fund=float(levels.at[end,'all_country']/levels.at[start,'all_country']-1);topix=float(levels.at[end,'topix']/levels.at[start,'topix']-1)
    own=curve.nav/curve.nav.cummax()-1;quality=case['quality_impacts'];q=quality[quality.date.gt(start)&quality.date.le(end)]
    ev=case['events'];buys=ev[ev.date.gt(start)&ev.date.le(end)&ev.kind.eq('buy')];sells=ev[ev.date.gt(start)&ev.date.le(end)&ev.kind.eq('sell')]
    data=daily.loc[start:end]
    return dict(strategy_return=returned,fund_return=fund,topix_return=topix,excess_fund=returned-fund,excess_topix=returned-topix,
                strategy_positive=returned>0,beats_fund=returned>fund,beats_topix=returned>topix,
                start_nav=float(local.iloc[0]),end_nav=float(local.iloc[-1]),wealth_change=float(local.iloc[-1]-local.iloc[0]),
                **risk(local),global_dd_start=float(own.loc[start]),global_dd_end=float(own.loc[end]),
                average_invested_ratio=float((data.market_value/data.nav).mean()),average_cash_ratio=float((data.cash/data.nav).mean()),
                purchases=len(buys),sales=len(sells),quality_rows=len(q),quality_tickers=q.ticker.nunique(),
                stale_days=int(data.stale_positions.gt(0).sum()),quality_status='参考値')


def decompose(case,start,end):
    events=case['events'];ev=events[events.date.gt(start)&events.date.le(end)]
    table=attribution(case['holding_values'].get(start,{}),case['holding_values'].get(end,{}),ev)
    daily,curve=case['daily'],case['curve']
    tax=float(daily.at[end,'tax_liability']-daily.at[start,'tax_liability'])
    extra=float(curve.at[end,'hypothetical_incremental_tax']-curve.at[start,'hypothetical_incremental_tax'])
    cost=float(curve.at[end,'sell_cost']-curve.at[start,'sell_cost'])
    change=float(curve.at[end,'nav']-curve.at[start,'nav']);economic=float(table.contribution.sum())
    checked(economic-tax-extra-cost,change)
    checked(table.price_pnl.sum()-table.slippage.sum()+table.dividend_net.sum(),economic)
    return table,dict(economic_contribution=economic,realized_tax_change=tax,hypothetical_tax_change=extra,
                      liquidation_cost_change=cost,wealth_change=change,passed=True)


def stats(frame):
    if frame.empty:return dict(observations=0,positive_rate=np.nan,beat_rate=np.nan,mean_return=np.nan,median_return=np.nan,worst_return=np.nan,mean_fund=np.nan,mean_excess=np.nan)
    return dict(observations=len(frame),positive_rate=float(frame.strategy_return.gt(0).mean()),beat_rate=float(frame.excess_fund.gt(0).mean()),
                mean_return=float(frame.strategy_return.mean()),median_return=float(frame.strategy_return.median()),worst_return=float(frame.strategy_return.min()),
                mean_fund=float(frame.fund_return.mean()),mean_excess=float(frame.excess_fund.mean()))


def run():
    started=time.perf_counter();levels,cases,input_hashes,metadata=load_inputs()
    code=[Path(__file__),ROOT/'stock_screener/downturn_analysis.py',ROOT/'tests/test_downturn_analysis.py',ROOT/'docs/specs/all-country-downturn-v1.md',
          ROOT/'stock_screener/capital_tax.py',ROOT/'stock_screener/trading_calendar.py',ROOT/'stock_screener/finite_capital.py']
    identity=dict(inputs=input_hashes,code={p.relative_to(ROOT).as_posix():digest(p) for p in code},
                  datasets=metadata,environment='local',approval='call_f2b19caecda74139ab23916ee7954f64',
                  runtime=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__))
    identity=json.loads(json.dumps(identity,default=str));OUTPUT.mkdir(exist_ok=True)
    marker=OUTPUT/'run.json'
    if marker.exists():
        prior=json.loads(marker.read_text(encoding='utf-8'))
        if prior['identity']!=identity or (OUTPUT/'completion.json').exists():raise ValueError('変更または完了済み。別保存先が必要')
    state=dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(marker,state);write_json(OUTPUT/'input-manifest.json',dict(files=input_hashes,policy='原本は参照。元の価格/大容量キャッシュ/入力原票を複製しない。'))
    write_json(OUTPUT/'approval.json',dict(call=identity['approval'],answers=['2方式・主期間と2026年補足を採用','この定義と評価項目を採用','今回はローカルでの実施を承認'],
        execution='local',reason='利用者の明示選択・正確性/整合性優先。環境比較に費用をかけず選定を省略する追加指示を適用。',new_downloads=0,new_backtests=0))
    for relative in identity['code']:
        target=OUTPUT/'code'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    pd.DataFrame(metadata).to_csv(OUTPUT/'source_cases.csv',index=False,float_format='%.17g')
    accounting=[verify_accounting(c) for c in cases.values()];pd.DataFrame(accounting).to_csv(OUTPUT/'accounting_checks.csv',index=False)
    month_rows=[];rolling_rows=[];episodes=[];measurements=[];regimes=[];sensitivities=[];stock_rows=[];bridges=[];attributed=set();availability=[];case_dd=[]
    def evaluate(dataset,kind,label,start,end,decomposition=False,**extra):
        key=(dataset,str(start.date()),str(end.date()))
        for sid in NAMES:
            case=cases[(dataset,sid)];common=dict(dataset=dataset,setting_id=sid,kind=kind,label=label,start=start,end=end,**extra)
            measurements.append(dict(**common,**interval_row(case,levels[dataset],start,end)))
            if decomposition and (*key,sid) not in attributed:
                table,bridge=decompose(case,start,end);interval_id=f'{dataset}_{start.date()}_{end.date()}_{sid}'
                for r in table.to_dict('records'):stock_rows.append(dict(interval_id=interval_id,dataset=dataset,setting_id=sid,start=start,end=end,**r))
                bridges.append(dict(interval_id=interval_id,dataset=dataset,setting_id=sid,start=start,end=end,**bridge));attributed.add((*key,sid))
    for dataset,level in levels.items():
        months=monthly_intervals(level);month_rows.append(months.assign(dataset=dataset))
        for r in months.itertuples():
            category='down' if r.all_country<0 else 'up_or_flat'
            evaluate(dataset,'month',r.month,r.start,r.end,decomposition=r.complete and r.all_country<0,
                     complete=r.complete,category=category,deep_down=r.all_country<=-.05)
        windows=rolling_intervals(level,months);rolling_rows.append(windows.assign(dataset=dataset))
        for length in (12,24,36):
            for category in ['loss','stagnant']:
                group=windows[windows.months.eq(length)&windows.category.eq(category)]
                availability.append(dict(dataset=dataset,months=length,category=category,observations=len(group),
                                         overlapping_spells=len(merged_spells(group)),history_sufficient=len(windows[windows.months.eq(length)])>0,
                                         status='観測あり' if len(group) else '該当区間なし' if len(windows[windows.months.eq(length)]) else '履歴不足'))
        for r in windows.itertuples():evaluate(dataset,'rolling',f'{r.months}m',r.start,r.end,decomposition=r.category!='other',months=r.months,category=r.category,market_cagr=r.market_cagr)
        declines=drawdown_periods(level.all_country);declines=declines[declines.max_drawdown.le(-.05)]
        for n,r in enumerate(declines.itertuples()):
            episodes.append(dict(dataset=dataset,episode=n,**r._asdict()))
            evaluate(dataset,'drawdown_trough',str(n),r.peak_date,r.trough_date,True,recovered=bool(r.recovered),fund_max_drawdown=r.max_drawdown)
            evaluate(dataset,'drawdown_end',str(n),r.peak_date,r.end_date,True,recovered=bool(r.recovered),fund_max_drawdown=r.max_drawdown)
        full=months[months.complete]
        for sid in NAMES:
            dd=drawdown_periods(level[sid]);dd.insert(0,'setting_id',sid);dd.insert(0,'dataset',dataset);case_dd.append(dd)
            for regime,mask in [('all',np.ones(len(full),bool)),('down',full.all_country.lt(0)),('deep_down',full.all_country.le(-.05)),('up_or_flat',full.all_country.ge(0))]:
                group=full.loc[mask];f=pd.DataFrame(dict(strategy_return=group[sid],fund_return=group.all_country,excess_fund=group[sid]-group.all_country))
                regimes.append(dict(dataset=dataset,setting_id=sid,regime=regime,**stats(f)))
                for reference in ['all_country','topix']:sensitivities.append(dict(dataset=dataset,setting_id=sid,regime=regime,reference=reference,**sensitivity(group[sid],group[reference])))
            for fs in [False,True]:
                for ts in [False,True]:
                    group=full[(full.all_country.lt(0)==fs)&(full.topix.lt(0)==ts)]
                    f=pd.DataFrame(dict(strategy_return=group[sid],fund_return=group.all_country,excess_fund=group[sid]-group.all_country))
                    regimes.append(dict(dataset=dataset,setting_id=sid,regime=f'fund_down_{fs}_topix_down_{ts}',**stats(f)))
        print('集計完了',dataset,flush=True)
    measurements=pd.DataFrame(measurements)
    rolling_summary=[]
    for row in availability:
        for sid in NAMES:
            g=measurements[(measurements.dataset==row['dataset'])&(measurements.setting_id==sid)&(measurements.kind=='rolling')&measurements.months.eq(row['months'])&measurements.category.eq(row['category'])]
            rolling_summary.append(dict(**row,setting_id=sid,**{k:v for k,v in stats(g).items() if k!='observations'}))
    for name,frame in [('monthly_returns',pd.concat(month_rows,ignore_index=True)),('rolling_windows',pd.concat(rolling_rows,ignore_index=True)),
                        ('fund_drawdown_episodes',pd.DataFrame(episodes)),('interval_results',measurements),('monthly_regimes',pd.DataFrame(regimes)),
                        ('sensitivity',pd.DataFrame(sensitivities)),('rolling_summary',pd.DataFrame(rolling_summary)),('availability',pd.DataFrame(availability)),
                        ('trade_contributions',pd.DataFrame(stock_rows)),('wealth_bridges',pd.DataFrame(bridges)),('strategy_drawdown_periods',pd.concat(case_dd,ignore_index=True))]:
        frame.to_csv(OUTPUT/(name+'.csv'),index=False,float_format='%.17g')
    stocks=pd.DataFrame(stock_rows).groupby(['interval_id','dataset','setting_id','start','end','ticker'],as_index=False)[['price_pnl','slippage','dividend_gross','dividend_withheld','dividend_net','contribution']].sum()
    stocks.to_csv(OUTPUT/'stock_contributions.csv',index=False,float_format='%.17g')
    state.update(status='calculated_and_accounting_checked',seconds=time.perf_counter()-started,new_downloads=0,new_backtests=0,
                 hashes={p.name:digest(p) for p in OUTPUT.glob('*.csv')})
    write_json(marker,state);print('月次・長期・下落期間・原票会計・銘柄寄与の保存完了',flush=True)


if __name__=='__main__':run()
