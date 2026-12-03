"""NTT原価格から全注文・全出口を再構成し、別会計で日次資産を照合する。"""
from pathlib import Path
import math,json,shutil,sys,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_ntt_range_pilot import OUTPUT,inputs,load_case,verify,write_json
from stock_screener.capital_tax import settlement_sessions
from stock_screener.exploratory_data import digest
from scripts.evaluate_whole_share_conditions import liquidation_curve,verify_curve,curve_metrics


def check(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-5,equal_nan=True):raise ArithmeticError('レンジ独立照合不一致 '+str((a,b)))


def audit_features(feature):
    p=pd.read_csv(OUTPUT/'input/signal_prices.csv',index_col=0,parse_dates=True,float_precision='round_trip')
    a=p[['Open','High','Low','Close','Volume']].to_numpy(float);dates=p.index
    for date,row in feature.iterrows():
        i=dates.get_loc(date);u=np.max(a[i-60:i,1]);l=np.min(a[i-60:i,2])
        slope=np.mean(a[i-20:i,3])/np.mean(a[i-40:i-20,3])-1;width=u/l-1
        regime=.08<=width<=.30 and abs(slope)<=.03
        zone=regime and l<=a[i,3]<=l+.2*(u-l);rebound=a[i,3]>a[i-1,1]
        check([row.lower,row.upper,row.width,row.sma20_change],[l,u,width,slope])
        if row.range_pass!=regime or row.entry_zone!=zone or row.rebound!=rebound or not row.ready:raise ArithmeticError('レンジ候補の数式不一致')
    return len(feature)


def exit_path(native,features,actions,cfg,buy,last):
    days=native.index;entry=days.get_loc(buy.date);signal=pd.Timestamp(buy.signal_date);ratio=actions.get(entry,(1.,0))[0]
    scale=native.at[signal,'Close']/features.at[signal,'adjusted_close']/ratio
    lower=features.at[signal,'lower']*scale;upper=features.at[signal,'upper']*scale
    target=lower+cfg['target_fraction']*(upper-lower);stop=buy.price*(1-cfg['initial_stop']);q=buy.quantity
    pending=None;trigger=pd.NaT;pending_ambiguous=False
    if cfg['buy_hold']:return None
    for i in range(entry,days.get_loc(last)+1):
        date=days[i];r=native.loc[date]
        if i>entry:
            split=actions.get(i,(1.,0))[0];q*=split;lower/=split;target/=split;stop/=split
        values=r[['Open','High','Low','Close','Volume']].to_numpy(float)
        usable=bool(np.isfinite(values).all() and (values>0).all() and r.CanSell==True)
        reason=None;base=np.nan;slip=True;ambiguous=False
        if i>entry and usable:
            if pending and (q%100 or pending.startswith('S_next_open_')):reason=pending;base=r.Open
            elif q%100==0:
                if r.Open<=stop:reason='gap_stop';base=r.Open
                elif r.Open>=target:reason='take_profit';base=target;slip=False
                elif pending:reason=pending;base=r.Open
        if usable and reason is None:
            if r.Open<=stop:hit='gap_stop';price=r.Open;use_slip=True
            elif r.Open>=target:hit='take_profit';price=target;use_slip=False
            elif r.Low<=stop:hit='stop';price=stop;use_slip=True;ambiguous=r.High>=target
            elif r.High>=target:hit='take_profit';price=target;use_slip=False
            else:hit=None
            if hit:
                if q%100:
                    if pending is None:pending='S_next_open_'+hit;trigger=date;pending_ambiguous=bool(ambiguous)
                else:reason=hit;base=price;slip=use_slip
        if reason:
            return dict(date=date,reason=reason,price=float(base)*(1-cfg['slippage']) if slip else float(base),
                        trigger=trigger,ambiguous=bool(ambiguous or pending_ambiguous))
        if pending is None:
            if np.isfinite(r.Close) and r.Close<lower:pending='range_break';trigger=date
            elif i-entry>=60:pending='time_limit';trigger=date
    return None


def review_case(result,native,feature,actions):
    cfg=result['config'];days=native.index;events=result['events'];taxes=result['tax_events'];daily=result['daily'];hold=result['holdings']
    grouped={d:g for d,g in events.groupby('date')};taxrows=taxes.to_dict('records') if len(taxes) else [];tax_index=0
    cash=cfg['initial_cash'];q=0;basis=0.;mark=0.;key=None;net_div=0.;gains={};tax_by_year={};refunds=[];costs=0.;sessions=settlement_sessions()
    holdings={d:g for d,g in hold.groupby('date')} if len(hold) else {}
    for i,date in enumerate(days):
        r=native.loc[date];cash+=sum(v for due,v in refunds if due<=date);refunds=[(due,v) for due,v in refunds if due>date]
        expected_split,expected_div=actions.get(i,(1.,0));before=q
        for e in grouped.get(date,pd.DataFrame()).itertuples():
            if e.kind=='split':
                check([e.ratio,e.quantity_before,e.quantity_after],[expected_split,q,q*expected_split]);q=int(q*expected_split);mark/=expected_split
            elif e.kind=='dividend':
                if not before:raise ArithmeticError('当日購入株へ配当を誤計上')
                gross=q*expected_div;amount=gross*(1-cfg['tax_rate']);check([e.gross,e.withheld,e.amount],[gross,gross-amount,amount]);cash+=amount;net_div+=amount
            elif e.kind=='buy':
                if q:raise ArithmeticError('重複購入')
                if pd.Timestamp(e.signal_date)!=days[i-1]:raise ArithmeticError('翌寄付購入でない')
                expected_price=r.Open*(1+cfg['slippage']);check([e.price,e.amount,e.basis],[expected_price,-e.quantity*expected_price,e.quantity*expected_price])
                q=int(e.quantity);basis=e.basis;cash+=e.amount;mark=r.Open;key=e.trade_id;net_div=0.;costs+=q*(e.price-e.base_price)
            elif e.kind=='sell':
                check([e.quantity,e.basis,e.amount],[q,basis,q*e.price]);gain=e.amount-basis
                lag=3 if date<pd.Timestamp('2019-07-16') else 2;due=sessions[sessions.get_loc(date)+lag];year=due.year
                gains[year]=gains.get(year,0.)+gain;new=max(gains[year],0.)*cfg['tax_rate'];delta=new-tax_by_year.get(year,0.);tax_by_year[year]=new
                saved=taxrows[tax_index];tax_index+=1
                if saved['trade_id']!=key or pd.Timestamp(saved['settlement_date'])!=due:raise ArithmeticError('税のID/受渡日不一致')
                check([saved['realized_pnl'],saved['tax_change']],[gain,delta])
                if delta<0:refunds.append((due,-delta))
                cash+=e.amount-max(delta,0);costs+=q*(e.base_price-e.price)
                t=result['trades'][result['trades'].trade_id.eq(key)].iloc[0];check(t.net_pnl,gain+net_div)
                q=0;basis=0.;key=None;net_div=0.
            else:raise ArithmeticError('未確認の金融イベント '+e.kind)
        if q:
            if np.isfinite(r.Close):mark=r.Close
            h=holdings.get(date)
            if h is None or len(h)!=1:raise ArithmeticError('保有明細欠落')
            check([h.iloc[0].quantity,h.iloc[0].basis,h.iloc[0].market_value],[q,basis,q*mark])
        elif date in holdings:raise ArithmeticError('余分な保有記録')
        value=q*mark;receivable=sum(v for _,v in refunds)
        check(daily.loc[date,['cash','market_value','receivables','nav','positions','tax_liability','costs']].to_numpy(float),
              [cash,value,receivable,cash+value+receivable,int(q>0),sum(tax_by_year.values()),costs])
    if tax_index!=len(taxrows):raise ArithmeticError('税の未照合')
    curve=liquidation_curve(daily,events,taxes,cfg);verify_curve(curve,daily,events,cfg)
    check(curve.nav,result['liquidation'].nav);check(curve.nav.iloc[-1],result['metrics']['liquidation_nav'])
    check(curve.open_cost_basis,result['liquidation'].open_cost_basis)
    buys=events[events.kind.eq('buy')];buys_bydate={r.date:r for r in buys.itertuples()}
    reject={r.date:r for r in result['rejections'].itertuples()} if len(result['rejections']) else {}
    expected_dates=[]
    for i,date in enumerate(days[:-1]):
        if daily.at[date,'positions']:continue
        wanted=not buys.date.le(date).any() if cfg['buy_hold'] else bool(feature.at[date,'entry_zone'] and (not cfg['confirmation'] or feature.at[date,'rebound']))
        if wanted:expected_dates.append(date)
    order=result['orders'];saved_dates=list(order.signal_date) if len(order) else []
    if expected_dates!=saved_dates:raise ArithmeticError('引けでの注文生成漏れ/余分な注文')
    for o in order.itertuples():
        i=days.get_loc(o.signal_date);date=days[i+1];raw=native.loc[date];ratio=actions.get(i+1,(1.,0))[0]
        budget=daily.at[o.signal_date,'cash'];reference=native.at[o.signal_date,'Close']/ratio*(1+cfg['slippage'])
        whole=math.floor(budget/reference)
        if whole*reference>budget:whole-=1
        quantity=whole//100*100 if whole>=100 else max(whole,0)
        check([o.budget,o.reference_price,o.quantity],[budget,reference,quantity])
        expected_reason=None;price=raw.Open*(1+cfg['slippage'])
        raw_values=raw[['Open','High','Low','Close','Volume']].to_numpy(float)
        if not (np.isfinite(raw_values).all() and (raw_values>0).all() and raw.CanBuy==True):expected_reason='not_tradable'
        elif quantity==0:expected_reason='below_one_share_budget'
        elif quantity*price>budget+1e-8:expected_reason='open_price_exceeds_order_budget'
        elif not cfg['buy_hold']:
            factor=native.at[o.signal_date,'Close']/feature.at[o.signal_date,'adjusted_close'];lower=feature.at[o.signal_date,'lower']*factor;upper=feature.at[o.signal_date,'upper']*factor
            target=lower+cfg['target_fraction']*(upper-lower);check([o.lower,o.upper,o.target],[lower,upper,target])
            if raw.Open<lower/ratio:expected_reason='open_below_fixed_lower'
            elif price>=target/ratio:expected_reason='open_at_or_above_target'
        if expected_reason:
            if date not in reject or date in buys_bydate or reject[date].reason!=expected_reason:raise ArithmeticError('購入見送りの不一致')
        else:
            if date not in buys_bydate or date in reject:raise ArithmeticError('購入注文の欠落')
            check(buys_bydate[date].quantity,quantity)
    checked_exits=0
    for buy in buys.itertuples():
        closed=result['trades'][result['trades'].trade_id.eq(buy.trade_id)]
        last=closed.iloc[0].exit_date if len(closed) else days[-1]
        expected=exit_path(native,feature,actions,cfg,buy,last)
        if len(closed):
            actual=closed.iloc[0]
            if expected is None or actual.exit_date!=expected['date'] or actual.exit_reason!=expected['reason']:raise ArithmeticError('最初の約定可能出口と不一致')
            check(actual.exit_price,expected['price'])
            if not (pd.isna(actual.trigger_date) and pd.isna(expected['trigger'])) and actual.trigger_date!=expected['trigger']:raise ArithmeticError('翌営業日予約の起点不一致')
            if bool(actual.ambiguous_oco)!=expected['ambiguous']:raise ArithmeticError('日足順序不明の区分不一致')
            checked_exits+=1
        elif expected is not None:raise ArithmeticError('決済すべき保有が残る')
    return dict(days=len(days),events=len(events),orders=len(order),purchases=len(buys),exits=checked_exits,passed=True)


def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));prep=json.loads((OUTPUT/'preparation.json').read_text(encoding='utf-8'))
    if state['status']!='calculated':raise ValueError('計算未完了または照合済み')
    verify(ROOT,prep['identity']['inputs']);verify(ROOT,prep['identity']['code']);verify(OUTPUT/'code',prep['identity']['code']);verify(OUTPUT,prep['hashes']);verify(OUTPUT,state['hashes'])
    native,feature,actions,fund=inputs();feature_checks=audit_features(feature)
    summary=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip');annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip');monthly=pd.read_csv(OUTPUT/'monthly_returns.csv',float_precision='round_trip')
    checks=[]
    for path in sorted((OUTPUT/'cases').iterdir()):
        verify(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes']);r=load_case(path)
        cfg=r['config']
        if cfg['initial_cash']!=1e6 or cfg['commission']!=0 or cfg['slippage']!=.0005 or cfg['tax_rate']!=.20315 or cfg['cap_100']!=False:raise ArithmeticError('承認済み費用/資金条件と不一致')
        result=review_case(r,native,feature,actions);checks.append(dict(setting_id=path.name,**result))
        saved=summary[summary.setting_id.eq(path.name)].iloc[0];risk=curve_metrics(r['liquidation'].nav,1e6)
        check([saved.liquidation_nav,saved.liquidation_cagr,saved.liquidation_max_drawdown],[r['liquidation'].nav.iloc[-1],risk['cagr'],risk['max_drawdown']])
        print('独立会計・注文・出口照合',path.name,flush=True)
    for row in summary.itertuples():
        curve=pd.read_csv(OUTPUT/'curves'/(row.setting_id+'.csv'),index_col=0,parse_dates=True,float_precision='round_trip').nav
        a=annual[annual.setting_id.eq(row.setting_id)].sort_values('year');m=monthly[monthly.setting_id.eq(row.setting_id)].sort_values('month')
        check(a.nav,curve.resample('YE').last());check(m.nav,curve.resample('ME').last());check([np.prod(1+a.period_return)*1e6,np.prod(1+m.period_return)*1e6],[row.liquidation_nav]*2)
    dates=json.loads((OUTPUT/'benchmark_dates.json').read_text(encoding='utf-8'));anchor=pd.Timestamp(dates['matched_all_country'])
    primary=pd.read_csv(OUTPUT/'curves/all_country.csv',index_col=0,parse_dates=True,float_precision='round_trip').nav
    matched=pd.read_csv(OUTPUT/'curves/all_country_matched.csv',index_col=0,parse_dates=True,float_precision='round_trip').nav
    check(primary,fund/fund.iloc[0]*1e6);expected=fund/fund.loc[anchor]*1e6;expected.loc[fund.index<anchor]=1e6;check(matched,expected)
    old=pd.read_csv(ROOT/'artifacts/holding-rotation-20261120-01/benchmarks/2019_2025.csv',index_col=0,parse_dates=True,float_precision='round_trip').nav;check(primary,old)
    pd.DataFrame(checks).to_csv(OUTPUT/'independent_checks.csv',index=False)
    write_json(OUTPUT/'independent-review.json',dict(status='passed',feature_rows=feature_checks,cases=len(checks),
               days=sum(c['days'] for c in checks),orders=sum(c['orders'] for c in checks),purchases=sum(c['purchases'] for c in checks),
               exits=sum(c['exits'] for c in checks),annual_rows=len(annual),monthly_rows=len(monthly),seconds=time.perf_counter()-started,code_sha256=digest(Path(__file__))))
    target=OUTPUT/'review-code/scripts'/Path(__file__).name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),target)
    state['status']='reviewed_report_pending';write_json(OUTPUT/'run.json',state);print('NTT全9原票の独立照合完了',flush=True)


if __name__=='__main__':run()
