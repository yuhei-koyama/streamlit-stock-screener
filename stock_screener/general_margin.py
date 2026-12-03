"""一般信用買いと現物S株の研究用会計。実注文・過去制度の完全再現ではない。"""
from dataclasses import dataclass, asdict
import math

import numpy as np
import pandas as pd

from .capital_tax import CapitalTaxLedger, settlement_sessions
from .finite_capital import PriceRow
from .ratchet import price_exit
from .whole_share_backtest import purchase_quantity


class MarginInputReviewRequired(ValueError):
    """不明な権利処理を黙って補間せず、入力確認を要求する。"""


@dataclass(frozen=True)
class GeneralMarginConfig:
    mode: str = 'hybrid'
    max_exposure: float = 1.
    initial_cash: float = 1_000_000.
    purchase_budget: float = 100_000.
    slippage: float = .0005
    initial_stop: float = .08
    tax_rate: float = .20315
    interest_rate: float = .028
    initial_margin: float = .31
    maintenance_margin: float = .20
    minimum_collateral: float = 300_000.
    dividend_factor: float | None = None

    def __post_init__(self):
        if self.mode not in ('hybrid','credit_only'):
            raise ValueError('hybrid／credit_onlyを指定してください')
        for key in ('max_exposure','initial_cash','purchase_budget','minimum_collateral'):
            value=getattr(self,key)
            if isinstance(value,bool) or not math.isfinite(value) or value<=0:
                raise ValueError('正の有限値が必要: '+key)
        for key in ('slippage','tax_rate','interest_rate'):
            value=getattr(self,key)
            if isinstance(value,bool) or not math.isfinite(value) or not 0<=value<1:
                raise ValueError('0以上1未満が必要: '+key)
        if not 0<self.initial_stop<1 or not 0<self.maintenance_margin<self.initial_margin<=1:
            raise ValueError('損切り・保証金率が不正')
        if self.dividend_factor is not None and (isinstance(self.dividend_factor,bool)
                or not math.isfinite(self.dividend_factor) or not 0<self.dividend_factor<=1):
            raise ValueError('配当調整金率が不正')


def credit_expenses(position,date,config,sessions=None):
    """当日返済を仮定した受渡日両端の金利と、応当日経過後の管理費。"""
    sessions=settlement_sessions() if sessions is None else sessions
    def due(day):
        day=pd.Timestamp(day); i=sessions.get_indexer([day])[0]
        lag=3 if day<pd.Timestamp('2019-07-16') else 2
        if i<0 or i+lag>=len(sessions): raise ValueError('受渡カレンダー不足')
        return sessions[i+lag]
    first,last=due(position['entry_date']),due(date)
    days=(last-first).days+1
    if days<1: raise ValueError('受渡日が逆転')
    interest=position['principal']*config.interest_rate*days/365
    # 「応当日を経過」を暦日で判定し、休日分は次の評価日に反映する近似。
    management=0.
    for n in range(1,(pd.Timestamp(date).year-position['entry_date'].year)*12+14):
        anniversary=position['entry_date']+pd.DateOffset(months=n)
        if pd.Timestamp(date)<=anniversary: break
        history=position.get('quantity_history',[(position['entry_date'],position['quantity'])])
        q=next(q for d,q in reversed(history) if d<=anniversary)
        management+=min(1100.,max(110.,q*.11))
    return dict(interest=interest,management=management,rights=position.get('rights_cost',0.),
                interest_days=days,total=interest+management+position.get('rights_cost',0.))


def simulate_general_margin(context,config,*,repayment_deadlines=None,entry_blocks=None,cache_expenses=True):
    """Anti3/10・B固定。事前登録したイベント以外に6か月返済は設けない。"""
    if context.strategy!='lbr_anti_310_adaptation_v1':
        raise ValueError('今回の対象はAnti 3/10だけです')
    if config.dividend_factor is None:
        raise MarginInputReviewRequired('本試算前に配当落調整金率を明示してください')
    deadlines={t:{pd.Timestamp(d) for d in ds} for t,ds in (repayment_deadlines or {}).items()}
    blocks={t:{pd.Timestamp(d) for d in ds} for t,ds in (entry_blocks or {}).items()}
    days=context.days; sessions=settlement_sessions()
    tax=CapitalTaxLedger(config.tax_rate,sessions)
    cash=config.initial_cash; positions={}; buy_orders=[]
    events=[]; trades=[]; rejected=[]; daily=[]; margin_calls=[]; holdings=[]; quality=[]
    liquidating=False; bankrupt=False
    expense_cache={}

    def expenses(position,date):
        if not cache_expenses:
            return credit_expenses(position,date,config,sessions)
        key=(position['trade_id'],date)
        if key not in expense_cache:
            expense_cache[key]=credit_expenses(position,date,config,sessions)
        return expense_cache[key]

    def row(ticker,i):
        return PriceRow(*context.prices[ticker][i],bool(context.tradable[ticker][i]),bool(context.tradable[ticker][i]))

    def snapshot(i,opening=False):
        cash_mv=credit_mv=principal=costs=0.
        for t,p in positions.items():
            r=row(t,i)
            mark=r.Open if opening and r.CanSell else p['mark']
            value=p['quantity']*mark
            if p['account']=='credit':
                credit_mv+=value; principal+=p['principal']; costs+=expenses(p,days[i])['total']
            else: cash_mv+=value
        credit_pnl=credit_mv-principal
        collateral=cash+min(credit_pnl,0)-costs
        nav=cash+cash_mv+credit_pnl+tax.receivable-costs
        return dict(nav=nav,cash_market_value=cash_mv,credit_market_value=credit_mv,principal=principal,
            accrued_expenses=costs,collateral=collateral,gross_exposure=cash_mv+credit_mv,
            margin_ratio=collateral/principal if principal else np.nan)

    def record(date,kind,p,amount=0.,**extra):
        events.append(dict(date=date,kind=kind,ticker=p['ticker'],trade_id=p['trade_id'],
            account=p['account'],amount=amount,**extra))

    def sell(ticker,i,base,reason):
        nonlocal cash
        date=days[i]; p=positions[ticker]; proceeds=p['quantity']*base*(1-config.slippage)
        costs=expenses(p,date) if p['account']=='credit' else dict(interest=0.,management=0.,rights=0.,total=0.)
        principal=p['principal'] if p['account']=='credit' else 0.
        gain=proceeds-p['entry_cost']-costs['total']
        taxable=gain+(p['adjustment_received'] if p['account']=='credit' else 0.)
        reserve=tax.sell(date,taxable,p['trade_id'])
        cash+=proceeds-principal-costs['total']-reserve
        record(date,'sell',p,proceeds-principal-costs['total']-reserve,quantity=p['quantity'],
            base_price=base,price=base*(1-config.slippage),proceeds=proceeds,principal=principal,
            taxable_pnl=taxable,tax_reserved=reserve,**costs)
        trades.append(dict(ticker=ticker,trade_id=p['trade_id'],account=p['account'],
            entry_date=p['entry_date'],exit_date=date,quantity=p['quantity'],exit_reason=reason,
            trigger_date=p.get('trigger_date'),capital_pnl=gain,taxable_pnl=taxable,
            economic_pnl=gain+p['adjustment_received']+p['cash_dividends']+p.get('fraction_pnl',0.),**costs))
        positions.pop(ticker)

    def hypothetical_liquidation(i,s):
        year=tax.settlement_date(days[i]).year
        realized=tax.realized_by_year.get(year,0.)
        potential=0.; sale_cost=0.
        for p in positions.values():
            proceeds=p['quantity']*p['mark']*(1-config.slippage)
            expense=expenses(p,days[i])['total'] if p['account']=='credit' else 0.
            potential+=proceeds-p['entry_cost']-expense+(p['adjustment_received'] if p['account']=='credit' else 0.)
            sale_cost+=p['quantity']*p['mark']*config.slippage
        extra=(max(realized+potential,0)-max(realized,0))*config.tax_rate
        # 未払信用費用は既にNAVで控除済み。ここで二重に引かない。
        return s['nav']-sale_cost-extra,extra,sale_cost

    for i,date in enumerate(days):
        # 株数・権利費用が変わる企業行動より前に破棄し、日をまたいで流用しない。
        expense_cache.clear()
        refund=tax.release(date); cash+=refund
        if refund: events.append(dict(date=date,kind='tax_refund',amount=refund))
        for t,p in list(positions.items()):
            ratio,dividend=context.actions.get(t,{}).get(i,(1.,0.))
            if ratio!=1:
                exact=p['quantity']*ratio; whole=math.floor(exact+1e-8)
                if p['account']=='credit' and (ratio<1 or abs(ratio-round(ratio))>1e-10 or whole%100):
                    raise MarginInputReviewRequired(f'信用の非標準企業行動に返済期限の登録が必要: {t} {date.date()} {ratio}')
                p['quantity']=whole
                p['quantity_history'].append((date,whole))
                for key in ('stop','mark','entry_price'): p[key]/=ratio
                record(date,'split',p,ratio=ratio,quantity=whole)
                fraction=exact-whole
                if fraction>1e-8:
                    r=row(t,i); base=r.Open if math.isfinite(r.Open) else p['mark']
                    basis=p['entry_cost']*fraction/exact; proceeds=fraction*base*(1-config.slippage)
                    reserve=tax.sell(date,proceeds-basis,p['trade_id']+':fraction')
                    cash+=proceeds-reserve; p['entry_cost']-=basis
                    p['fraction_pnl']=p.get('fraction_pnl',0.)+proceeds-basis
                    record(date,'fraction_cash',p,proceeds-reserve,quantity=fraction,basis=basis,tax_reserved=reserve)
                    quality.append(dict(date=date,ticker=t,reason='cash_fraction_approximation'))
            if dividend:
                gross=p['quantity']*dividend
                if p['account']=='credit':
                    amount=gross*config.dividend_factor; p['adjustment_received']+=amount
                    p['rights_cost']+=55*p['quantity']/100
                    record(date,'credit_dividend_adjustment',p,amount,gross=gross,factor=config.dividend_factor)
                else:
                    amount=gross*(1-config.tax_rate); p['cash_dividends']+=amount
                    record(date,'cash_dividend',p,amount,gross=gross)
                cash+=amount
            if not p['quantity']:
                record(date,'empty_position',p)
                positions.pop(t)
        # 先に前日予約・寄付のストップ。日中高安を寄付の保証金判定へ混ぜない。
        for t,p in list(positions.items()):
            r=row(t,i)
            if not r.CanSell: continue
            if liquidating: sell(t,i,float(r.Open),'margin_call'); continue
            if p['pending_exit'] and (p['account']=='cash_s' or p['pending_exit'].startswith('S_next_open_')):
                sell(t,i,float(r.Open),p['pending_exit']); continue
            if p['account']=='credit':
                fill=price_exit(p,r)
                if fill: sell(t,i,fill.base_price,fill.reason)
                elif p['pending_exit']: sell(t,i,float(r.Open),p['pending_exit'])
        if liquidating and not positions:
            liquidating=False
            # 清算完了日には買い直さず、次の新しい引けシグナルから再開。
            buy_orders=[]
        for t,signal,q in buy_orders:
            r=row(t,i); reason=None; account='credit' if q==100 else 'cash_s'
            price=r.Open*(1+config.slippage); notional=q*price
            if bankrupt or liquidating: reason='liquidation_or_insolvency'
            elif t in positions: reason='duplicate_position'
            elif not r.CanBuy: reason='not_tradable'
            elif q<=0: reason='below_one_share'
            elif notional>config.purchase_budget+1e-8: reason='open_exceeds_budget'
            elif account=='cash_s' and config.mode=='credit_only': reason='cash_s_excluded'
            elif account=='credit' and date in blocks.get(t,set()): reason='registered_entry_block'
            elif account=='credit' and date in deadlines.get(t,set()): reason='repayment_deadline'
            if reason is None:
                s=snapshot(i,opening=True)
                if account=='credit':
                    # 当日返済でも1日分金利が発生するため、受入余力で確保する。
                    fee=notional*config.interest_rate/365
                    pro_nav=s['nav']-q*(price-r.Open)-fee
                    pro_collateral=s['collateral']-q*(price-r.Open)-fee
                    total_principal=s['principal']+notional
                else:
                    pro_nav=s['nav']-q*(price-r.Open)
                    pro_collateral=s['collateral']-notional
                    total_principal=s['principal']
                if s['gross_exposure']+q*r.Open>config.max_exposure*pro_nav+1e-8:
                    reason='gross_exposure_limit'
                elif account=='cash_s' and cash<notional-1e-8:
                    reason='cash_shortage'
                elif total_principal and pro_collateral<max(config.minimum_collateral,config.initial_margin*total_principal)-1e-8:
                    reason='initial_collateral_shortage'
            if reason:
                rejected.append(dict(date=date,ticker=t,signal_date=signal,quantity=q,reason=reason)); continue
            p=dict(ticker=t,trade_id=f'{t}:{date.date()}',account=account,quantity=q,
                entry_date=date,entry_price=price,entry_cost=notional,principal=notional if account=='credit' else 0.,
                stop=price*(1-config.initial_stop),mark=float(r.Open),mark_date=date,
                pending_exit=None,adjustment_received=0.,cash_dividends=0.,rights_cost=0.)
            p['quantity_history']=[(date,q)]
            positions[t]=p
            delta=-notional if account=='cash_s' else 0.; cash+=delta
            record(date,'buy',p,delta,signal_date=signal,quantity=q,price=price,base_price=r.Open,principal=p['principal'])
        buy_orders=[]
        for t,p in list(positions.items()):
            r=row(t,i)
            if r.CanSell:
                fill=price_exit(p,r,include_intraday=True)
                if fill:
                    if p['account']=='credit': sell(t,i,fill.base_price,fill.reason); continue
                    if not p['pending_exit']: p.update(pending_exit='S_next_open_'+fill.reason,trigger_date=date)
            else: quality.append(dict(date=date,ticker=t,reason='held_price_or_volume_gap'))
            if math.isfinite(r.Close): p.update(mark=float(r.Close),mark_date=date)
            if p['account']=='credit' and date in deadlines.get(t,set()):
                if not r.CanSell:
                    raise MarginInputReviewRequired(f'登録返済期限に有効価格なし: {t} {date.date()}')
                sell(t,i,float(r.Close),'registered_repayment_deadline'); continue
            ready,sell_signal,_=context.decisions[t]
            if ready[i] and sell_signal[i] and not p['pending_exit']:
                p.update(pending_exit='opposite_signal',trigger_date=date)
        s=snapshot(i)
        if s['nav']<=0: bankrupt=True
        breach=bool(s['principal'] and s['collateral']<max(config.minimum_collateral,config.maintenance_margin*s['principal'])-1e-8)
        if (breach or bankrupt) and positions and not liquidating:
            liquidating=True
            margin_calls.append(dict(date=date,collateral=s['collateral'],principal=s['principal'],nav=s['nav'],
                                     reason='insolvent' if bankrupt else 'maintenance_breach'))
        liquidation_nav,extra,sale_cost=hypothetical_liquidation(i,s)
        daily.append(dict(date=date,cash=cash,refund_receivable=tax.receivable,**s,
            liquidation_nav=liquidation_nav,hypothetical_incremental_tax=extra,hypothetical_sale_cost=sale_cost,
            positions=len(positions),liquidating=liquidating,bankrupt=bankrupt))
        holdings.extend(dict(date=date,**p) for p in positions.values())
        if not liquidating and not bankrupt and i+1<len(days):
            for t in context.candidates.get(i,[]):
                if t in positions: continue
                next_split=context.actions.get(t,{}).get(i+1,(1.,0.))[0]
                q=purchase_quantity(context.prices[t][i,3]/next_split*(1+config.slippage),config.purchase_budget)
                buy_orders.append((t,date,q))
    daily=pd.DataFrame(daily).set_index('date')
    return dict(config=asdict(config),daily=daily,events=pd.DataFrame(events),trades=pd.DataFrame(trades),
        positions=pd.DataFrame(positions.values()),holdings=pd.DataFrame(holdings),
        rejections=pd.DataFrame(rejected),margin_calls=pd.DataFrame(margin_calls),
        quality_impacts=pd.DataFrame(quality),tax_events=pd.DataFrame(tax.events),
        status='incomplete_liquidation' if liquidating else 'insolvent' if bankrupt else 'completed_reference')
