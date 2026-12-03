"""資金配分の原票を独立した現金・税・株数算式へ照合する。"""
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from stock_screener.capital_tax import settlement_sessions


def checked(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-5,equal_nan=True):
        raise ArithmeticError(f'配分原票の独立照合不一致 {a!r} / {b!r}')


def replay(result,context):
    cfg=result['config']; plan=cfg.get('allocation_plan'); days=context.days
    cash=cfg['initial_cash']; positions={}; refunds=[]; pnl={}; taxes={}; curve=[]; holdings=[]; logs=[]
    groups={d:g.to_dict('records') for d,g in result['events'].groupby('date')}
    records=result['tax_events'].to_dict('records'); ti=0; sessions=settlement_sessions(); navs={}
    actual_orders=result.get('planned_orders',pd.DataFrame())
    orders={d:g.to_dict('records') for d,g in actual_orders.groupby('signal_date')} if len(actual_orders) else {}
    order_checks=0
    cooldown=cfg.get('reentry_cooldown');until={}
    reasons=result['trades'].set_index('trade_id').exit_reason.to_dict() if len(result['trades']) else {}

    def tax(date,gain,key):
        nonlocal ti
        due=sessions[sessions.get_loc(date)+(3 if date<pd.Timestamp('2019-07-16') else 2)]
        year=due.year; pnl[year]=pnl.get(year,0)+gain
        value=max(pnl[year],0)*cfg['tax_rate']; change=value-taxes.get(year,0); taxes[year]=value
        saved=records[ti]; ti+=1
        if saved['trade_id']!=key or pd.Timestamp(saved['settlement_date'])!=due: raise ArithmeticError('税ID・受渡日不一致')
        checked([gain,change],[saved['realized_pnl'],saved['tax_change']])
        if change<0: refunds.append((due,-change))
        return max(change,0)

    def budget_quantity(signal,ticker,session):
        budget=(plan['fixed_budget'] if plan['mode']=='fixed' else navs[signal]*plan['nav_fraction']) if plan else cfg['purchase_budget']
        si=days.get_loc(signal)
        factor=context.actions[ticker].get(session,(1.,0.))[0]
        reference=context.prices[ticker][si,3]/factor*(1+cfg['slippage'])
        if not np.isfinite(reference) or reference<=0 or not np.isfinite(budget) or budget<=0: return budget,0,reference
        q=math.floor(budget/reference)
        if q*reference>budget: q-=1
        q=min(100,q) if not plan or plan['cap_100'] else 100*(q//100) if q>=100 else q
        return budget,q,reference

    for session,date in enumerate(days):
        cash+=sum(v for due,v in refunds if due<=date); refunds=[(due,v) for due,v in refunds if due>date]
        for event in groups.get(date,[]):
            kind=event['kind']; key=event['trade_id']; ticker=event['ticker']; raw=context.prices[ticker][session]
            if kind=='buy':
                signal=pd.Timestamp(event['signal_date'])
                if days.get_loc(signal)+1!=session or ticker not in context.candidates.get(session-1,[]):
                    raise ArithmeticError('翌営業日の候補でない購入')
                budget,q,reference=budget_quantity(signal,ticker,session)
                price=raw[0]*(1+cfg['slippage']); cost=q*price
                checked([q,price,-cost],[event['quantity'],event['price'],event['amount']])
                if cost>budget+1e-6 or cash<budget-1e-6: raise ArithmeticError('予算・現金条件超過')
                if plan:
                    checked([budget,navs[signal]],[event['order_budget'],event['order_signal_nav']])
                    checked(context.candidates[session-1].index(ticker)+1,event['order_priority'])
                cash-=cost; positions[key]=dict(ticker=ticker,q=q,basis=cost,mark=raw[0])
                logs.append(dict(date=date,ticker=ticker,trade_id=key,quantity=q,budget=budget,
                    quantity_to_daily_volume=q/raw[4] if raw[4]>0 else np.nan))
            elif kind=='split':
                p=positions[key]; ratio=context.actions[ticker][session][0]
                checked([p['q'],ratio],[event['quantity_before'],event['ratio']])
                exact=p['q']*ratio; p['q']=math.floor(exact+1e-8); p['mark']/=ratio
                p['fraction']=(exact-p['q'],exact)
                checked(p['q'],event['quantity_after'])
            elif kind=='fraction_cash':
                p=positions[key]; fraction,exact=p['fraction']; basis=p['basis']*fraction/exact
                base=raw[0] if np.isfinite(raw[0]) else p['mark']
                amount=fraction*base*(1-cfg['slippage'])
                checked([basis,amount],[event['basis'],event['amount']])
                cash+=amount-tax(date,amount-basis,key+':fraction'); p['basis']-=basis
            elif kind=='dividend':
                p=positions[key]; per=context.actions[ticker].get(session,(1.,0))[1]
                gross=p['q']*per; net=gross*(1-cfg['tax_rate'])
                checked([gross,net],[event['gross'],event['amount']]); cash+=net
            elif kind=='sell':
                p=positions[key]; amount=p['q']*event['price']
                checked([p['q'],p['basis'],amount],[event['quantity'],event['basis'],event['amount']])
                cash+=amount-tax(date,amount-p['basis'],key); positions.pop(key)
                if cooldown and (cooldown['mode']=='all_exits' or reasons[key] in ('stop','gap_stop','S_next_open_stop','S_next_open_gap_stop')):
                    until[ticker]=session+cooldown['wait_sessions']
            elif kind=='empty_position':
                checked([positions[key]['q'],positions[key]['basis']],[0,0]); positions.pop(key)
            else: raise ArithmeticError('今回の対象外のイベント '+kind)
        value=0
        for key,p in positions.items():
            close=context.prices[p['ticker']][session,3]
            if np.isfinite(close): p['mark']=close
            mv=p['q']*p['mark']; value+=mv
            holdings.append(dict(date=date,trade_id=key,ticker=p['ticker'],quantity=p['q'],basis=p['basis'],market_value=mv))
        receivable=sum(v for due,v in refunds); nav=cash+value+receivable; navs[date]=nav
        observed=result['daily'].loc[date]
        checked([cash,value,receivable,nav,sum(taxes.values()),len(positions)],observed[['cash','market_value','receivables','nav','tax_liability','positions']].to_numpy(float))
        year=sessions[sessions.get_loc(date)+(3 if date<pd.Timestamp('2019-07-16') else 2)].year
        basis=sum(p['basis'] for p in positions.values()); realized=pnl.get(year,0.)
        cost=value*cfg['slippage']; extra=(max(realized+value-cost-basis,0)-max(realized,0))*cfg['tax_rate']
        curve.append(dict(date=date,nav=nav-cost-extra,open_cost_basis=basis,sell_cost=cost,hypothetical_incremental_tax=extra))
        if plan and session+1<len(days):
            expected=[t for t in context.candidates.get(session,[]) if t not in {p['ticker'] for p in positions.values()}]
            if cooldown: expected=[t for t in expected if session>=until.get(t,-1)]
            actual=orders.get(date,[])
            if [x['ticker'] for x in actual]!=expected: raise ArithmeticError('計画注文の候補・順序が不一致')
            for order in actual:
                budget,q,reference=budget_quantity(date,order['ticker'],session+1)
                checked([budget,q,reference,nav],[order['budget'],order['quantity'],order['reference_price'],order['signal_nav']])
                if pd.Timestamp(order['effective_from'])!=days[session+1]: raise ArithmeticError('注文適用日不一致')
                order_checks+=1
    if ti!=len(records): raise ArithmeticError('税の未照合')
    curve=pd.DataFrame(curve).set_index('date')
    checked(curve.nav.iloc[-1],result['metrics']['liquidation_nav'])
    return curve,pd.DataFrame(holdings),pd.DataFrame(logs),dict(daily_sessions=len(days),buy_checks=len(logs),planned_order_checks=order_checks)
