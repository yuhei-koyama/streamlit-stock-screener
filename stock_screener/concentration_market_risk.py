"""承認済み集中上限と市場条件の設定・独立会計照合。"""
import math
import numpy as np
import pandas as pd
from .capital_tax import settlement_sessions


def settings():
    return [dict(setting_id=f'cap_{int(cap*100) if cap else 0}_ma_{ma}',
        cap=cap,ma=ma,name=f'集中{int(cap*100)}%' + (f'・市場{ma}日線' if ma else '') if cap else f'市場{ma}日線')
        for cap,ma in [(0.15,0),(.2,0),(None,20),(None,200),(.15,20),(.15,200),(.2,20),(.2,200)]]


def market_gate(reference,days,length):
    source=reference.reindex(days)
    valid=source.where(np.isfinite(source)&source.gt(0))
    mean=valid.rolling(length,min_periods=length).mean()
    return pd.DataFrame(dict(close=valid,average=mean,allowed=valid.ge(mean)&mean.notna()),index=days)


def checked(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-5,equal_nan=True):
        raise ArithmeticError(f'独立会計の不一致: {a!r} / {b!r}')


def replay(result,context):
    """部分売却を含めて原価格・現金・比例原価・税を別計算する。"""
    cfg=result['config']; rate=cfg['tax_rate']; slip=cfg['slippage']
    grouped={d:g.to_dict('records') for d,g in result['events'].groupby('date')}
    positions={}; refunds=[]; annual_pnl={}; annual_tax={}; cash=cfg['initial_cash']
    tax_records=result['tax_events'].to_dict('records'); ti=0
    sessions=settlement_sessions(); curves=[]; holdings=[]; checks=[]

    def account_tax(date,pnl,key):
        nonlocal ti
        lag=3 if date<pd.Timestamp('2019-07-16') else 2
        due=sessions[sessions.get_loc(date)+lag]; year=due.year
        annual_pnl[year]=annual_pnl.get(year,0)+pnl
        liability=max(annual_pnl[year],0)*rate
        change=liability-annual_tax.get(year,0); annual_tax[year]=liability
        saved=tax_records[ti]; ti+=1
        if saved['trade_id']!=key or pd.Timestamp(saved['settlement_date'])!=due:
            raise ArithmeticError('部分売却の税ID・受渡日が不一致')
        checked([saved['realized_pnl'],saved['tax_change']],[pnl,change])
        if change<0: refunds.append((due,-change))
        return max(change,0)

    for i,date in enumerate(context.days):
        cash+=sum(v for d,v in refunds if d<=date)
        refunds=[(d,v) for d,v in refunds if d>date]
        for e in grouped.get(date,[]):
            key,ticker,kind=e['trade_id'],e['ticker'],e['kind']; raw=context.prices[ticker][i]
            if kind=='buy':
                if key in positions: raise ArithmeticError('重複購入')
                signal=pd.Timestamp(e['signal_date']); si=context.days.get_loc(signal)
                if si+1!=i or ticker not in context.candidates.get(si,[]):
                    raise ArithmeticError('購入候補・翌営業日が不一致')
                split=context.actions[ticker].get(i,(1,0))[0]
                q=min(100,math.floor(cfg['purchase_budget']/(context.prices[ticker][si,3]/split*(1+slip))))
                checked(q,e['quantity']); price=raw[0]*(1+slip); amount=q*price
                checked([price,-amount],[e['price'],e['amount']])
                if amount>cfg['purchase_budget']+1e-6 or cash<cfg['purchase_budget']-1e-6:
                    raise ArithmeticError('購入枠・余力を超過')
                cash-=amount; positions[key]=dict(ticker=ticker,q=q,basis=amount,mark=raw[0])
            elif kind=='split':
                pos=positions[key]; ratio=context.actions[ticker][i][0]
                checked([pos['q'],ratio],[e['quantity_before'],e['ratio']])
                pos['q']=math.floor(pos['q']*ratio+1e-8); pos['mark']/=ratio
                checked(pos['q'],e['quantity_after'])
            elif kind=='dividend':
                pos=positions[key]; per=context.actions[ticker].get(i,(1,0))[1]
                gross=pos['q']*per
                checked([gross,gross*rate,gross*(1-rate)],[e['gross'],e['withheld'],e['amount']])
                cash+=gross*(1-rate)
            elif kind in ('sell','partial_sell','fraction_cash'):
                pos=positions[key]
                if kind=='fraction_cash':
                    split_event=next(x for x in grouped[date] if x['kind']=='split' and x['trade_id']==key)
                    exact=split_event['quantity_before']*split_event['ratio']
                    q=exact-pos['q']; basis=pos['basis']*q/exact
                    base=raw[0] if np.isfinite(raw[0]) else pos['mark']
                    realization=key+':fraction'
                else:
                    q=e['quantity']; basis=pos['basis']*q/pos['q']; base=e['base_price']
                    realization=e['realization_id'] if kind=='partial_sell' else key
                    if kind=='partial_sell':
                        checked(base,raw[0])
                        if not 0<q<pos['q'] or int(q)!=q:
                            raise ArithmeticError('部分売却株数が不正')
                    else: checked(q,pos['q'])
                price=base*(1-slip) if e.get('apply_slippage',True) is not False else base
                # fraction_cashのapply_slippageは空欄でも常に成行費用を使う。
                if kind=='fraction_cash': price=base*(1-slip)
                proceeds=q*price
                checked([basis,price,proceeds],[e['basis'],e['price'],e['amount']])
                cash+=proceeds-account_tax(date,proceeds-basis,realization)
                pos['basis']-=basis
                if kind!='fraction_cash': pos['q']-=q
                if kind=='sell': positions.pop(key)
            elif kind=='empty_position':
                checked([positions[key]['q'],positions[key]['basis']],[0,0]); positions.pop(key)
            else: raise ArithmeticError('未知の会計イベント '+kind)
        value=0
        for key,pos in positions.items():
            close=context.prices[pos['ticker']][i,3]
            if np.isfinite(close): pos['mark']=close
            mv=pos['q']*pos['mark']; value+=mv
            holdings.append(dict(date=date,trade_id=key,ticker=pos['ticker'],quantity=pos['q'],
                basis=pos['basis'],mark=pos['mark'],market_value=mv))
        receivable=sum(v for d,v in refunds); nav=cash+value+receivable
        observed=result['daily'].loc[date]
        checked([cash,value,receivable,nav,sum(annual_tax.values()),len(positions)],
            observed[['cash','market_value','receivables','nav','tax_liability','positions']].to_numpy(float))
        basis=sum(p['basis'] for p in positions.values()); year=sessions[sessions.get_loc(date)+ (3 if date<pd.Timestamp('2019-07-16') else 2)].year
        pnl=annual_pnl.get(year,0); sell_cost=value*slip
        extra=(max(pnl+value-sell_cost-basis,0)-max(pnl,0))*rate
        curves.append(dict(date=date,nav=nav-sell_cost-extra,open_cost_basis=basis,
            sell_cost=sell_cost,hypothetical_incremental_tax=extra))
        checks.append(dict(date=date,nav_error=nav-observed.nav))
    if ti!=len(tax_records): raise ArithmeticError('税原票の未照合')
    curve=pd.DataFrame(curves).set_index('date')
    checked(curve.nav.iloc[-1],result['metrics']['liquidation_nav'])
    if len(positions)!=len(result['positions']): raise ArithmeticError('期末保有数不一致')
    for row in result['positions'].itertuples():
        p=positions[row.trade_id]; checked([p['q'],p['basis']],[row.quantity,row.entry_cost])
    return curve,pd.DataFrame(holdings),pd.DataFrame(checks)
