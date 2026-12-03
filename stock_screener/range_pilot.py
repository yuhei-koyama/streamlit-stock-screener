"""既存検索を変えずにNTTの固定レンジ8条件と買持ちを検証する。"""
from dataclasses import dataclass,asdict
import math
import numpy as np
import pandas as pd
from .capital_tax import CapitalTaxLedger,settlement_sessions
from .cash_allocation import allocation_quantity
from .finite_capital import PriceRow
from .ratchet import price_exit
from .backtest import performance


@dataclass(frozen=True)
class RangeSetting:
    confirmation:bool=True
    target_fraction:float=.5
    initial_stop:float=.05
    buy_hold:bool=False

    def __post_init__(self):
        if type(self.confirmation)is not bool or type(self.buy_hold)is not bool or self.target_fraction not in (.5,.8) or self.initial_stop not in (.05,.08):
            raise ValueError('承認済みのレンジ条件だけを指定する')

    @property
    def id(self):
        return 'buy_hold' if self.buy_hold else f'confirm_{int(self.confirmation)}_target_{int(self.target_fraction*100)}_stop_{int(self.initial_stop*100)}'


def settings():return [RangeSetting(c,t,s) for c in (False,True) for t in (.5,.8) for s in (.05,.08)]


def range_features(frame):
    x=frame[['Open','High','Low','Close','Volume']].astype(float).copy()
    valid=np.isfinite(x.to_numpy()).all(axis=1)&x.gt(0).all(axis=1).to_numpy()
    x.loc[~valid,:]=np.nan
    upper=x.High.shift(1).rolling(60,min_periods=60).max()
    lower=x.Low.shift(1).rolling(60,min_periods=60).min()
    ma=x.Close.rolling(20,min_periods=20).mean()
    slope=ma.shift(1)/ma.shift(21)-1
    width=upper/lower-1
    ready=upper.notna()&lower.gt(0)&slope.notna()&x.Close.notna()
    regime=ready&width.between(.08,.30,inclusive='both')&slope.abs().le(.03)
    zone=regime&x.Close.ge(lower)&x.Close.le(lower+.2*(upper-lower))
    return pd.DataFrame(dict(adjusted_close=x.Close,lower=lower,upper=upper,width=width,sma20_change=slope,
                             ready=ready,range_pass=regime,entry_zone=zone,rebound=x.Close.gt(x.High.shift(1))),index=x.index)


def simulate(native,features,actions,setting,initial_cash=1_000_000.,slippage=.0005,tax_rate=.20315):
    days=native.index;f=features.reindex(days)
    if not days.is_unique or not days.is_monotonic_increasing or len(days)<2:raise ValueError('評価日付が不正')
    cash=initial_cash;pos=None;order=None;bought_once=False;costs=0.
    ledger=CapitalTaxLedger(tax_rate,settlement_sessions())
    events=[];trades=[];daily=[];holdings=[];orders=[];rejections=[];updates=[];impacts=[];liquidation=[]
    cfg=dict(start=str(days[0].date()),end=str(days[-1].date()),initial_cash=initial_cash,commission=0.,slippage=slippage,
             tax_rate=tax_rate,**asdict(setting),ticker='9432.T',budget='signal_close_available_cash',cap_100=False,time_limit_sessions=60)

    def sell(i,base,reason,apply_slippage=True,ambiguous=False):
        nonlocal cash,pos,costs
        date=days[i];p=pos;price=base*(1-slippage) if apply_slippage else base;amount=p['quantity']*price
        basis=p['entry_cost'];gain=amount-basis;cash+=amount-ledger.sell(date,gain,p['trade_id'])
        slip=p['quantity']*(base-price);costs+=slip
        events.append(dict(date=date,kind='sell',ticker='9432.T',trade_id=p['trade_id'],quantity=p['quantity'],price=price,base_price=base,
                           amount=amount,basis=basis,apply_slippage=apply_slippage))
        pnl=gain+p['net_dividends']
        trades.append(dict(trade_id=p['trade_id'],ticker='9432.T',signal_date=p['signal_date'],entry_date=p['entry_date'],exit_date=date,
                           entry_price=p['entry_fill_price'],exit_price=price,entry_quantity=p['entry_quantity'],quantity=p['quantity'],entry_cost=basis,
                           capital_pnl=gain,net_dividends=p['net_dividends'],net_pnl=pnl,net_return=pnl/basis,holding_sessions=i-p['entry_session'],
                           exit_reason=reason,trigger_date=p.get('trigger_date'),ambiguous_oco=bool(ambiguous or p.get('pending_ambiguous',False)),
                           costs=p['entry_costs']+slip,initial_order_type=p['initial_order_type']))
        pos=None

    for i,date in enumerate(days):
        row=native.loc[date];values=row[['Open','High','Low','Close','Volume']].to_numpy(float)
        valid=bool(np.isfinite(values).all() and (values>0).all())
        buyable=valid and bool(row.CanBuy==True);sellable=valid and bool(row.CanSell==True)
        price_row=PriceRow(*values,buyable,sellable)
        cash+=ledger.release(date)
        ratio,dividend=actions.get(i,(1.,0.))
        if pos is not None:
            if ratio!=1:
                before=pos['quantity'];after=before*ratio
                if abs(after-round(after))>1e-8:raise ValueError('NTTで未承認の分割端数処理が必要')
                pos['quantity']=int(round(after))
                for key in ['entry_price','mark','lower','upper','stop','target']:
                    if key in pos and pos[key] is not None:pos[key]/=ratio
                events.append(dict(date=date,kind='split',ticker='9432.T',trade_id=pos['trade_id'],quantity_before=before,quantity_after=pos['quantity'],ratio=ratio,amount=0.))
            if dividend:
                gross=pos['quantity']*dividend;net=gross*(1-tax_rate);cash+=net;pos['net_dividends']+=net
                events.append(dict(date=date,kind='dividend',ticker='9432.T',trade_id=pos['trade_id'],quantity=pos['quantity'],price=dividend,gross=gross,withheld=gross-net,amount=net))
        if pos is not None and sellable and not setting.buy_hold:
            if pos['pending_exit'] and (pos['quantity']%100 or pos['pending_exit'].startswith('S_next_open_')):
                sell(i,float(row.Open),pos['pending_exit'])
            elif not pos['quantity']%100:
                fill=price_exit(pos,price_row)
                if fill:sell(i,fill.base_price,fill.reason,fill.apply_slippage,fill.ambiguous)
                elif pos['pending_exit']:sell(i,float(row.Open),pos['pending_exit'])
        if order is not None:
            reason=None;quantity=order['quantity'];fill_price=float(row.Open)*(1+slippage)
            lower=order['lower']/ratio if order['lower'] is not None else None
            upper=order['upper']/ratio if order['upper'] is not None else None
            target=order['target']/ratio if order['target'] is not None else None
            if not buyable:reason='not_tradable'
            elif quantity==0:reason='below_one_share_budget'
            elif quantity*fill_price>order['budget']+1e-8 or quantity*fill_price>cash+1e-8:reason='open_price_exceeds_order_budget'
            elif not setting.buy_hold and float(row.Open)<lower:reason='open_below_fixed_lower'
            elif not setting.buy_hold and fill_price>=target:reason='open_at_or_above_target'
            if reason:
                rejections.append(dict(date=date,signal_date=order['signal_date'],reason=reason,quantity=quantity,budget=order['budget']))
            else:
                amount=quantity*fill_price;slip=quantity*(fill_price-float(row.Open));cash-=amount;costs+=slip;bought_once=True
                pos=dict(trade_id=f'9432.T:{date.date()}',signal_date=order['signal_date'],entry_date=date,entry_session=i,
                         entry_fill_price=fill_price,entry_price=fill_price,entry_quantity=quantity,quantity=quantity,entry_cost=amount,
                         entry_costs=slip,initial_order_type='S' if quantity%100 else 'lot',net_dividends=0.,
                         mark=float(row.Open),mark_date=date,lower=lower,upper=upper,target=target,
                         stop=fill_price*(1-setting.initial_stop),pending_exit=None)
                events.append(dict(date=date,kind='buy',ticker='9432.T',trade_id=pos['trade_id'],signal_date=order['signal_date'],
                                   quantity=quantity,price=fill_price,base_price=float(row.Open),amount=-amount,basis=amount,
                                   order_type=pos['initial_order_type'],order_budget=order['budget']))
                updates.append(dict(date=date,event='entry',effective_from=date,lower=lower,upper=upper,target=target,stop=pos['stop'],trade_id=pos['trade_id']))
            order=None
        if pos is not None:
            if not sellable:impacts.append(dict(date=date,ticker='9432.T',trade_id=pos['trade_id'],reason='held_price_or_volume_gap'))
            elif not setting.buy_hold:
                fill=price_exit(pos,price_row,include_intraday=True)
                if fill:
                    if pos['quantity']%100:
                        if not pos['pending_exit']:
                            pos.update(pending_exit='S_next_open_'+fill.reason,trigger_date=date,pending_ambiguous=fill.ambiguous)
                            updates.append(dict(date=date,event=pos['pending_exit'],effective_from=days[i+1] if i+1<len(days) else pd.NaT,trade_id=pos['trade_id'],stop=pos['stop'],target=pos['target']))
                    else:sell(i,fill.base_price,fill.reason,fill.apply_slippage,fill.ambiguous)
        if pos is not None:
            if np.isfinite(row.Close) and row.Close>0:pos.update(mark=float(row.Close),mark_date=date)
            if not setting.buy_hold and not pos['pending_exit']:
                reason='range_break' if np.isfinite(row.Close) and row.Close<pos['lower'] else 'time_limit' if i-pos['entry_session']>=60 else None
                if reason:
                    pos.update(pending_exit=reason,trigger_date=date)
                    updates.append(dict(date=date,event=reason,effective_from=days[i+1] if i+1<len(days) else pd.NaT,trade_id=pos['trade_id'],lower=pos['lower'],stop=pos['stop'],target=pos['target']))
        if pos is None and i+1<len(days):
            match=(not bought_once) if setting.buy_hold else bool(f.at[date,'entry_zone'] and (not setting.confirmation or f.at[date,'rebound']))
            if match:
                next_ratio=actions.get(i+1,(1.,0.))[0];reference=float(row.Close)/next_ratio*(1+slippage)
                quantity=allocation_quantity(reference,cash,False)
                unit=float(row.Close)/float(f.at[date,'adjusted_close']) if not setting.buy_hold else 1.
                lower=float(f.at[date,'lower'])*unit if not setting.buy_hold else None
                upper=float(f.at[date,'upper'])*unit if not setting.buy_hold else None
                target=lower+setting.target_fraction*(upper-lower) if not setting.buy_hold else None
                order=dict(signal_date=date,effective_from=days[i+1],quantity=quantity,budget=cash,reference_price=reference,lower=lower,upper=upper,target=target)
                orders.append(order.copy())
        value=pos['quantity']*pos['mark'] if pos else 0.;basis=pos['entry_cost'] if pos else 0.
        if cash < -1e-6:raise ArithmeticError('現金が負')
        nav=cash+value+ledger.receivable;cost=value*slippage;year=ledger.settlement_date(date).year;realized=ledger.realized_by_year.get(year,0.)
        extra=(max(realized+value-cost-basis,0)-max(realized,0))*tax_rate
        daily.append(dict(date=date,cash=cash,market_value=value,receivables=ledger.receivable,nav=nav,positions=int(pos is not None),
                          costs=costs,tax_liability=ledger.liability,stale_positions=int(pos is not None and pos['mark_date']<date)))
        liquidation.append(dict(date=date,nav=nav-cost-extra,open_cost_basis=basis,sell_cost=cost,hypothetical_incremental_tax=extra))
        if pos:holdings.append(dict(date=date,trade_id=pos['trade_id'],quantity=pos['quantity'],basis=basis,market_value=value,mark=pos['mark'],lower=pos['lower'],upper=pos['upper'],stop=pos['stop'],target=pos['target']))
    daily=pd.DataFrame(daily).set_index('date');curve=pd.DataFrame(liquidation).set_index('date')
    columns=['ticker','trade_id','entry_date','exit_date','net_pnl','net_return','holding_sessions','exit_reason']
    trades=pd.DataFrame(trades) if trades else pd.DataFrame(columns=columns)
    metrics=performance(daily,trades,initial_cash);final=float(curve.nav.iloc[-1]);years=(days[-1]-days[0]).days/365.2425
    available=pos is None or bool(sellable and pos['mark_date']==days[-1])
    metrics.update(liquidation_nav=final,liquidation_return=final/initial_cash-1,liquidation_cagr=(final/initial_cash)**(1/years)-1,
                   liquidation_max_drawdown=float((curve.nav/curve.nav.cummax()-1).min()),total_capital_tax=ledger.liability+curve.hypothetical_incremental_tax.iloc[-1],
                   terminal_sale_cost=float(curve.sell_cost.iloc[-1]),terminal_available=available,held_gap_events=len(impacts),price_comparable=bool(available and not impacts),
                   average_invested_ratio=float((daily.market_value/daily.nav).mean()),purchases=sum(e['kind']=='buy' for e in events),
                   net_dividends=sum(e['amount'] for e in events if e['kind']=='dividend'),
                   lot_purchases=sum(e['kind']=='buy' and e['order_type']=='lot' for e in events),s_purchases=sum(e['kind']=='buy' and e['order_type']=='S' for e in events))
    event_columns=['date','kind','ticker','trade_id','quantity','price','base_price','amount','basis','gross','withheld']
    ev=pd.DataFrame(events).reindex(columns=list(dict.fromkeys(event_columns+[k for e in events for k in e])))
    return dict(daily=daily,liquidation=curve,trades=trades,events=ev,tax_events=pd.DataFrame(ledger.events),
                positions=pd.DataFrame([pos]) if pos else pd.DataFrame(),holdings=pd.DataFrame(holdings),orders=pd.DataFrame(orders),
                rejections=pd.DataFrame(rejections),order_updates=pd.DataFrame(updates),quality_impacts=pd.DataFrame(impacts),config=cfg,metrics=metrics)
