"""NTT1銘柄を保存入力から抽出し、承認済み8条件と買持ちを計算する。"""
from pathlib import Path
from dataclasses import asdict
import gc,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_after_tax_search import read_pickle
from stock_screener.range_pilot import range_features,simulate,settings,RangeSetting
from stock_screener.exploratory_data import digest
from stock_screener.backtest import _validate_execution
from stock_screener.trading_calendar import trading_day_mask,POLICY_2026
from stock_screener.finite_capital import drawdown_periods
from scripts.evaluate_whole_share_conditions import curve_metrics
from scripts.review_whole_share_comparison import read_table

OUTPUT=ROOT/'artifacts/ntt-range-pilot-20261123-01'
NOMINAL=ROOT/'artifacts/whole-share-million-20261117-03/nominal.pickle'
SOURCE=ROOT/'artifacts/after-tax-strategy-search-20261115-01/prepared.pickle'
SPEC=ROOT/'docs/specs/ntt-range-pilot-v1.md'


def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def verify(base,hashes):
    for name,value in hashes.items():
        if digest(base/name)!=value:raise ValueError('固定ファイル変更 '+name)
def load_case(path):
    result={p.stem:read_table(p,index=p.stem in ('daily','liquidation')) for p in path.glob('*.csv')}
    result.update({n:json.loads((path/(n+'.json')).read_text(encoding='utf-8')) for n in ['metrics','config']})
    return result
def save_case(path,result):
    path.mkdir(parents=True,exist_ok=True)
    for name,value in result.items():
        if isinstance(value,pd.DataFrame):value.to_csv(path/(name+'.csv'),index=name in ('daily','liquidation'),float_format='%.17g')
        else:write_json(path/(name+'.json'),value)


def prepare():
    paths=[NOMINAL,NOMINAL.with_suffix('.json'),SOURCE,SOURCE.with_suffix('.json'),ROOT/'data/screener/calendar.json']
    code=[Path(__file__),SPEC,ROOT/'stock_screener/range_pilot.py',ROOT/'tests/test_range_pilot.py',
          *[ROOT/'stock_screener'/n for n in ['capital_tax.py','cash_allocation.py','ratchet.py','finite_capital.py','trading_calendar.py','backtest.py','exploratory_data.py']],
          *[ROOT/'scripts'/n for n in ['run_after_tax_search.py','evaluate_whole_share_conditions.py','review_whole_share_comparison.py']]]
    identity=dict(inputs={p.relative_to(ROOT).as_posix():digest(p) for p in paths},code={p.relative_to(ROOT).as_posix():digest(p) for p in code},
                  settings=[asdict(s) for s in settings()],environment='local',runtime=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__))
    proofpath=OUTPUT/'preparation.json'
    if proofpath.exists():
        proof=json.loads(proofpath.read_text(encoding='utf-8'))
        if proof['identity']!=identity:raise ValueError('入力/コード/条件変更。新しい保存先が必要')
        verify(OUTPUT,proof['hashes']);return proof
    if OUTPUT.exists():raise ValueError('未完の既存保存先。上書きしない')
    OUTPUT.mkdir(parents=True)
    previous=ROOT/'artifacts/signal-quality-diagnosis-20261121-02/preparation.json'
    old=json.loads(previous.read_text(encoding='utf-8'))['identity']['inputs']
    old={k.replace('\\','/'):v for k,v in old.items()}
    for path in [NOMINAL,SOURCE]:
        if identity['inputs'][path.relative_to(ROOT).as_posix()]!=old[path.relative_to(ROOT).as_posix()]:raise ValueError('既存検証とデータが異なる')
    market,all_actions,days,fund=read_pickle(NOMINAL);native=market['9432.T'].copy();actions=all_actions['9432.T'].copy()
    del market,all_actions;gc.collect()
    prepared=read_pickle(SOURCE);signal=prepared[1]['9432.T'].loc['2017-01-01':'2025-12-30'].copy()
    del prepared;gc.collect()
    warm=pd.date_range('2017-01-04',days[-1]);warm=warm[trading_day_mask(warm,POLICY_2026)]
    if not signal.index.equals(warm) or not native.index.equals(days):raise ValueError('期待日付や指標準備の欠損')
    _validate_execution(native)
    required=native[['Open','High','Low','Close','Volume']]
    if not np.isfinite(required).all().all() or not required.gt(0).all().all() or not native.CanBuy.eq(True).all() or not native.CanSell.eq(True).all():
        raise ValueError('NTT入力の品質確認が必要。補正や除外は未実施')
    f=range_features(signal).reindex(days);check=[]
    for i,(ratio,dividend) in actions.items():
        if ratio not in (1.,2.,25.) or dividend<0:raise ValueError('未確認のNTT企業行動')
        if ratio!=1 and i>0:
            real=native.Close.iloc[i]*ratio/native.Close.iloc[i-1]-1;adjusted=signal.Close.loc[days[i]]/signal.Close.loc[days[i-1]]-1
            if abs(real-adjusted)>1e-4:raise ValueError('分割前後の価格単位不整合')
            check.append(dict(date=days[i],ratio=ratio,native_return_with_split=real,adjusted_return=adjusted))
    fund=fund.reindex(days)
    if fund.isna().any() or fund.le(0).any():raise ValueError('オルカン価格不足')
    directory=OUTPUT/'input';directory.mkdir()
    native.to_csv(directory/'native.csv',index_label='date',float_format='%.17g')
    signal.to_csv(directory/'signal_prices.csv',index_label='date',float_format='%.17g')
    f.to_csv(directory/'features.csv',index_label='date',float_format='%.17g')
    fund.to_csv(directory/'all_country.csv',index_label='date',header=['nav'],float_format='%.17g')
    pd.DataFrame([dict(session=i,date=days[i],ratio=r,dividend=d) for i,(r,d) in actions.items()]).to_csv(directory/'actions.csv',index=False,float_format='%.17g')
    pd.DataFrame(check).to_csv(OUTPUT/'split_checks.csv',index=False,float_format='%.17g')
    for name in identity['code']:
        target=OUTPUT/'code'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    write_json(OUTPUT/'approval.json',dict(call='call_baef20e0e12349c9b85963f3344cd533',answers=['まずNTTの小規模検証を採用','このレンジ・売買条件8通りを採用','この範囲で実装・試算・照合・保存を承認する'],
               range_cases=8,buy_hold_cases=1,initial_cash=1_000_000,environment='local',new_downloads=0,ui_changes=0))
    proof=dict(status='prepared_and_checked',identity=identity,ticker='9432.T',days=len(days),
               hashes={p.relative_to(OUTPUT).as_posix():digest(p) for p in directory.iterdir()})
    write_json(proofpath,proof);return proof


def inputs():
    directory=OUTPUT/'input'
    native=pd.read_csv(directory/'native.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    feature=pd.read_csv(directory/'features.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    fund=pd.read_csv(directory/'all_country.csv',index_col=0,parse_dates=True,float_precision='round_trip').nav
    a=pd.read_csv(directory/'actions.csv',float_precision='round_trip');actions={int(r.session):(float(r.ratio),float(r.dividend)) for r in a.itertuples()}
    return native,feature,actions,fund


def run():
    started=time.perf_counter();proof=prepare();verify(ROOT,proof['identity']['code']);verify(OUTPUT/'code',proof['identity']['code'])
    if (OUTPUT/'completion.json').exists():raise ValueError('完了済み。保存結果を参照')
    native,f,actions,fund=inputs();rows=[];annual=[];monthly=[];downs=[];reasons=[]
    state=dict(status='running',approval='call_baef20e0e12349c9b85963f3344cd533',preparation_sha256=digest(OUTPUT/'preparation.json'),environment='local')
    write_json(OUTPUT/'run.json',state)
    (OUTPUT/'curves').mkdir(exist_ok=True)
    for setting in [*settings(),RangeSetting(buy_hold=True)]:
        sid=setting.id;path=OUTPUT/'cases'/sid;marker=path/'completed.json'
        if marker.exists():verify(path,json.loads(marker.read_text(encoding='utf-8'))['hashes']);result=load_case(path)
        else:
            result=simulate(native,f,actions,setting);save_case(path,result)
            write_json(marker,dict(status='calculated',hashes={p.name:digest(p) for p in path.iterdir() if p.is_file()}))
            result=load_case(path)
        curve=result['liquidation'].nav;metrics=result['metrics'];events=result['events']
        rows.append(dict(setting_id=sid,**asdict(setting),**metrics,quality_status='価格確認可能・会計等の近似あり' if metrics['price_comparable'] else '参考値・品質影響あり',
                         range_days=int(f.range_pass.sum()),zone_days=int(f.entry_zone.sum()),rebound_days=int((f.entry_zone&f.rebound).sum()),
                         order_count=len(result['orders']),rejections=len(result['rejections'])))
        curve.to_csv(OUTPUT/'curves'/(sid+'.csv'),index_label='date',header=['nav'],float_format='%.17g')
        dd=drawdown_periods(curve);dd.insert(0,'setting_id',sid);downs.append(dd)
        for freq,destination,label in [('YE',annual,'year'),('ME',monthly,'month')]:
            ends=curve.resample(freq).last();ret=ends.pct_change();ret.iloc[0]=ends.iloc[0]/1e6-1
            destination.extend(dict(setting_id=sid,**{label:str(date.year) if label=='year' else str(date.to_period('M'))},nav=float(ends.loc[date]),period_return=float(v)) for date,v in ret.items())
        for reason,g in result['trades'].groupby('exit_reason'):
            reasons.append(dict(setting_id=sid,reason=reason,trades=len(g),net_pnl_before_capital_tax=g.net_pnl.sum(),mean_return=g.net_return.mean(),
                                negative_pnl=g.net_pnl.clip(upper=0).sum(),mean_holding_sessions=g.holding_sessions.mean()))
        if setting.buy_hold:
            buys=events[events.kind.eq('buy')]
            if len(buys)!=1:raise ValueError('買持ちの初回購入を確認できない')
            anchor=pd.Timestamp(buys.iloc[0].date)
        print('試算完了',sid,flush=True)
    references={'all_country':fund/fund.iloc[0]*1e6,'all_country_matched':fund/fund.loc[anchor]*1e6,'cash':pd.Series(1e6,index=fund.index)}
    references['all_country_matched'].loc[fund.index<anchor]=1e6
    for sid,curve in references.items():
        risk=curve_metrics(curve,1e6)
        rows.append(dict(setting_id=sid,buy_hold=False,liquidation_nav=float(curve.iloc[-1]),liquidation_return=float(curve.iloc[-1]/1e6-1),
                         liquidation_cagr=risk['cagr'],liquidation_max_drawdown=risk['max_drawdown'],trade_count=0,purchases=0,quality_status='非課税相当参考' if sid!='cash' else '現金利息0'))
        curve.to_csv(OUTPUT/'curves'/(sid+'.csv'),index_label='date',header=['nav'],float_format='%.17g')
        dd=drawdown_periods(curve);dd.insert(0,'setting_id',sid);downs.append(dd)
        for freq,destination,label in [('YE',annual,'year'),('ME',monthly,'month')]:
            ends=curve.resample(freq).last();ret=ends.pct_change();ret.iloc[0]=ends.iloc[0]/1e6-1
            destination.extend(dict(setting_id=sid,**{label:str(date.year) if label=='year' else str(date.to_period('M'))},nav=float(ends.loc[date]),period_return=float(v)) for date,v in ret.items())
    summary=pd.DataFrame(rows);benchmark=float(summary[summary.setting_id.eq('all_country')].iloc[0].liquidation_nav)
    bh=float(summary[summary.setting_id.eq('buy_hold')].iloc[0].liquidation_nav)
    summary['excess_all_country_yen']=summary.liquidation_nav-benchmark;summary['excess_buy_hold_yen']=summary.liquidation_nav-bh
    summary['wealth_rank']=summary.liquidation_nav.rank(ascending=False,method='min').astype(int)
    summary=summary.sort_values('liquidation_nav',ascending=False)
    pairs=[]
    for target in [.5,.8]:
        for stop in [.05,.08]:
            a=summary[summary.setting_id.eq(RangeSetting(False,target,stop).id)].iloc[0]
            b=summary[summary.setting_id.eq(RangeSetting(True,target,stop).id)].iloc[0]
            pairs.append(dict(target_fraction=target,initial_stop=stop,without_confirmation=a.setting_id,with_confirmation=b.setting_id,
                              wealth_difference=b.liquidation_nav-a.liquidation_nav,dd_difference=b.liquidation_max_drawdown-a.liquidation_max_drawdown,
                              trades_without=a.trade_count,trades_with=b.trade_count))
    for name,table in [('summary',summary),('annual_wealth',pd.DataFrame(annual)),('monthly_returns',pd.DataFrame(monthly)),
                        ('drawdown_periods',pd.concat(downs,ignore_index=True)),('exit_reasons',pd.DataFrame(reasons)),('confirmation_pairs',pd.DataFrame(pairs))]:
        table.to_csv(OUTPUT/(name+'.csv'),index=False,float_format='%.17g')
    write_json(OUTPUT/'benchmark_dates.json',dict(primary_all_country=str(fund.index[0].date()),ntt_buy_hold_first_fill=str(anchor.date()),matched_all_country=str(anchor.date())))
    state.update(status='calculated',seconds=time.perf_counter()-started,new_downloads=0,range_cases=8,buy_hold_cases=1,
                 hashes={p.relative_to(OUTPUT).as_posix():digest(p) for p in [*OUTPUT.glob('*.csv'),*OUTPUT.joinpath('curves').glob('*.csv'),OUTPUT/'benchmark_dates.json']})
    write_json(OUTPUT/'run.json',state);print('8条件＋買持ち＋参照系列を保存',flush=True)


if __name__=='__main__':run()
