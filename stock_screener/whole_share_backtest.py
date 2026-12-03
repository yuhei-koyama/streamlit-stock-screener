"""100株とS株を併用する、名目価格・整数株の独立検証用会計。"""
from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd

from .backtest import _exit_at_close, performance
from .capital_tax import CapitalTaxLedger, settlement_sessions
from .finite_capital import Decision, PriceRow
from .ratchet import (initialize_ratchet, price_exit, update_ratchet, update_breakeven,
                      update_profit_trailing, update_early_protection, update_atr_protection)
from .volatility import wilder_atr


@dataclass
class WholeShareContext:
    days: pd.DatetimeIndex
    prices: dict
    tradable: dict
    actions: dict
    decisions: dict
    candidates: dict
    strategy: str
    trailing_atr: dict | None = None


def compile_trailing_atr(execution, actions, days):
    """過去からの分割だけで単位を接続し、無効日は14本の準備をやり直す。"""
    result = {}
    for ticker, frame in execution.items():
        frame = frame.reindex(days)
        values = frame[['Open','High','Low','Close','Volume']].to_numpy(float)
        valid = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1) & frame.CanBuy.eq(True).to_numpy(bool)
        ratios = np.ones(len(days))
        for session, (ratio, _) in actions[ticker].items():
            ratios[session] = ratio
        factor = pd.Series(ratios.cumprod(), index=days)
        prices = frame[['High','Low','Close']].mul(factor, axis=0).where(pd.Series(valid,index=days), axis=0)
        result[ticker] = (wilder_atr(prices,14)/factor).to_numpy(float)
    return result


def compile_context(execution, flags, actions, days, strategy):
    """検算済み入力を同じ日付配列へ揃え、20条件で共用する。"""
    prices, tradable, decisions, candidates = {}, {}, {}, {}
    for ticker, source in execution.items():
        frame = source.reindex(days)
        values = frame[['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(float)
        valid = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
        prices[ticker] = values
        tradable[ticker] = valid & frame.CanBuy.eq(True).to_numpy(bool)
        decision = flags[ticker].reindex(days)
        ready = decision.ready.eq(True).to_numpy(bool)
        sell = decision.sell_signal.eq(True).to_numpy(bool)
        rsi = decision.rsi.to_numpy(float) if 'rsi' in decision else np.full(len(days), np.nan)
        decisions[ticker] = (ready, sell, rsi)
        for session in np.flatnonzero(ready & decision.buy_signal.eq(True).to_numpy(bool)):
            candidates.setdefault(int(session), []).append(ticker)
    return WholeShareContext(days, prices, tradable, actions, decisions,
                             {s: sorted(v) for s, v in candidates.items()}, strategy)


def purchase_quantity(price, budget):
    """最初の購入は100株を上限とし、単元未満は整数株に切り捨てる。"""
    if not math.isfinite(price) or price <= 0 or not math.isfinite(budget) or budget <= 0:
        return 0
    quantity = min(100, math.floor(budget / price))
    # 除算の境界の丸めでも予算を超えない。
    if quantity * price > budget:
        quantity -= 1
    return max(quantity, 0)


def run_whole_share_backtest(context, config, policy, *, fixed_profit=None, fixed_profit_with_signal=False,
                            concentration_limit=None, allocation_plan=None, reentry_cooldown=None, rotation_min_sessions=None):
    """S株の到達判定は引け、実際の売却は次の売却可能な寄付。"""
    if policy not in ('A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'):
        raise ValueError('出口の指定が不正です')
    if policy == 'J':
        if (fixed_profit is None or isinstance(fixed_profit, bool) or not math.isfinite(fixed_profit) or fixed_profit <= 0
                or type(fixed_profit_with_signal) is not bool):
            raise ValueError('固定利確には正の利確幅と売却シグナル併用の真偽値が必要です')
    elif fixed_profit is not None or fixed_profit_with_signal:
        raise ValueError('固定利確パラメーターは専用の出口Jで指定してください')
    if concentration_limit is not None and (policy != 'B' or isinstance(concentration_limit, bool)
            or not math.isfinite(concentration_limit) or not 0 < concentration_limit < 1):
        raise ValueError('時価集中上限は出口Bで0より大きく1未満を指定します')
    if allocation_plan is not None:
        from .cash_allocation import AllocationPlan, allocation_quantity
        if (not isinstance(allocation_plan,AllocationPlan) or policy!='B' or concentration_limit is not None
                or context.strategy!='lbr_anti_310_adaptation_v1'):
            raise ValueError('資金配分の今回の対象はAnti 3/10・B単独です')
    if config.commission != 0 or config.allocation is not None or config.atr_multiple is not None:
        raise ValueError('今回の承認範囲は手数料0・固定購入枠です')
    if reentry_cooldown is not None:
        from .reentry_cooldown import ReentryCooldown
        if (not isinstance(reentry_cooldown,ReentryCooldown) or policy!='B' or context.strategy!='lbr_anti_310_adaptation_v1'
                or concentration_limit is not None or allocation_plan is None or allocation_plan.mode!='fixed'
                or allocation_plan.fixed_budget!=100_000 or not allocation_plan.cap_100):
            raise ValueError('今回の待機はAnti 3/10 B・固定10万円最大100株だけです')
    if rotation_min_sessions is not None:
        from .holding_rotation import choose_rotation
        if (type(rotation_min_sessions) is not int or rotation_min_sessions not in (20,40,60) or policy!='B'
                or context.strategy!='lbr_anti_310_adaptation_v1' or concentration_limit is not None or reentry_cooldown is not None
                or allocation_plan is None or allocation_plan.mode!='fixed' or allocation_plan.fixed_budget!=100_000 or not allocation_plan.cap_100):
            raise ValueError('入替えはAnti 3/10 B・固定10万円最大100株・20/40/60営業日です')
    if policy == 'I' and (context.trailing_atr is None or set(context.trailing_atr) != set(context.prices)
                          or any(len(v) != len(context.days) for v in context.trailing_atr.values())):
        raise ValueError('ATR追随には同じ対象・営業日のATR入力が必要です')
    days = context.days
    tax = CapitalTaxLedger(config.tax_rate, settlement_sessions())
    cash = float(config.initial_cash)
    positions, buys = {}, []
    trades, events, dividends, updates, daily, rejected, impacts = [], [], [], [], [], [], []
    costs = 0.
    trim_orders = []
    planned_orders = []
    cooldown_until={};cooldown_updates=[];cooldown_skips=[]
    rotation_orders=[];rotation_decisions=[];rotation_executions=[]

    def event(date, kind, pos, **values):
        events.append(dict(date=date, kind=kind, ticker=pos['ticker'],
                           trade_id=pos['trade_id'], **values))

    def row_at(ticker, session):
        values = context.prices[ticker][session]
        valid = bool(context.tradable[ticker][session])
        return PriceRow(*values, valid, valid)

    def record_order(pos, session, kind):
        effective = session if kind == 'entry' else min(session + 1, len(days) - 1)
        effective_date = pd.NaT if policy == 'J' and kind != 'entry' and session + 1 >= len(days) else days[effective]
        order = dict(date=days[session], effective_from=effective_date,
            ticker=pos['ticker'], trade_id=pos['trade_id'], event=kind,
            stop=pos['stop'], target=pos.get('target'), ratchet_step=pos.get('ratchet_step'))
        if policy in ('H','I'):
            order.update(protection_date=pos.get('protection_date'),
                protection_active=pos.get('protection_active',False),
                trailing_highest_close=pos.get('trailing_highest_close'),
                trailing_atr=pos.get('latest_trailing_atr'))
        updates.append(order)

    def sell(ticker, session, base, reason, apply_slippage=True, ambiguous=False):
        nonlocal cash, costs
        date = days[session]
        pos = positions.pop(ticker)
        if concentration_limit is not None and pos.get('pending_trim'):
            trim_orders.append(dict(**pos['pending_trim'], date=date, ticker=ticker,
                trade_id=pos['trade_id'], status='cancelled_full_exit', reason=reason))
        price = base * (1 - config.slippage) if apply_slippage else base
        proceeds = pos['quantity'] * price
        capital_pnl = proceeds - pos['entry_cost']
        cash += proceeds - tax.sell(date, capital_pnl, pos['trade_id'])
        slip = pos['quantity'] * (base - price)
        costs += slip
        event(date, 'sell', pos, quantity=pos['quantity'], price=price, base_price=base,
              apply_slippage=apply_slippage, amount=proceeds, basis=pos['entry_cost'])
        net_pnl = capital_pnl + pos['net_dividends'] + pos['fraction_net_pnl']
        trade = dict(ticker=ticker, trade_id=pos['trade_id'], signal_date=pos['signal_date'],
            entry_date=pos['entry_date'], exit_date=date, entry_price=pos['entry_fill_price'],
            adjusted_entry_price=pos['entry_price'], exit_price=price, entry_quantity=pos['entry_quantity'],
            quantity=pos['quantity'], entry_cost=pos['original_entry_cost'], remaining_basis=pos['entry_cost'],
            proceeds=proceeds, capital_pnl=capital_pnl, net_pnl=net_pnl,
            net_return=net_pnl / pos['original_entry_cost'], net_dividends=pos['net_dividends'],
            fraction_net_pnl=pos['fraction_net_pnl'], initial_order_type=pos['initial_order_type'],
            exit_order_type='S' if pos['quantity'] % 100 else 'lot', exit_reason=reason,
            trigger_date=pos.get('trigger_date'), ambiguous_oco=ambiguous,
            costs=pos['entry_costs'] + slip, holding_sessions=session - pos['entry_session'])
        if policy in ('H','I'):
            trade.update(protection_date=pos.get('protection_date'),
                protection_session=pos.get('protection_session'),
                sessions_after_protection=session-pos['protection_session'] if 'protection_session' in pos else None,
                activation_changed_stop=pos.get('activation_changed_stop'))
        trades.append(trade)
        if rotation_min_sessions is not None and 'rotation_signal_date' in pos:
            rotation_executions.append(dict(signal_date=pos['rotation_signal_date'],date=date,ticker=ticker,
                trade_id=pos['trade_id'],reason=reason,quantity=pos['quantity'],proceeds=proceeds,cash_after=cash))
        if reentry_cooldown is not None and reentry_cooldown.applies(reason):
            resume=session+reentry_cooldown.wait_sessions
            record=dict(date=date,ticker=ticker,trade_id=pos['trade_id'],exit_reason=reason,
                resume_session=resume,resume_signal_date=days[resume] if resume<len(days) else pd.NaT,
                earliest_buy_date=days[resume+1] if resume+1<len(days) else pd.NaT)
            cooldown_until[ticker]=record;cooldown_updates.append(record)

    def trim(ticker, session):
        """前日引けに固定した株数だけを寄付で売る。取得原価等は比例配分。"""
        nonlocal cash, costs
        pos = positions[ticker]
        order = pos.pop('pending_trim')
        quantity = min(int(order['quantity']), pos['quantity'])
        if quantity <= 0:
            trim_orders.append(dict(**order, date=days[session], ticker=ticker,
                trade_id=pos['trade_id'], status='cancelled_zero_quantity'))
            return
        base = float(row_at(ticker, session).Open)
        trim_orders.append(dict(**{**order, 'quantity':quantity}, date=days[session],ticker=ticker,
            trade_id=pos['trade_id'],status='executed',base_price=base))
        if quantity == pos['quantity']:
            sell(ticker,session,base,'concentration_trim')
            return
        portion = quantity / pos['quantity']
        basis = pos['entry_cost'] * portion
        original = pos['original_entry_cost'] * portion
        dividends_part = pos['net_dividends'] * portion
        fraction_part = pos['fraction_net_pnl'] * portion
        entry_costs = pos['entry_costs'] * portion
        price = base * (1-config.slippage)
        proceeds = quantity*price
        slip = quantity*(base-price)
        realization_id = pos['trade_id'] + ':partial:' + str(days[session].date())
        cash += proceeds-tax.sell(days[session],proceeds-basis,realization_id)
        costs += slip
        event(days[session],'partial_sell',pos,quantity=quantity,price=price,base_price=base,
            apply_slippage=True,amount=proceeds,basis=basis,realization_id=realization_id,
            signal_date=order['signal_date'])
        net_pnl = proceeds-basis+dividends_part+fraction_part
        trades.append(dict(ticker=ticker,trade_id=pos['trade_id'],realization_id=realization_id,
            signal_date=pos['signal_date'],entry_date=pos['entry_date'],exit_date=days[session],
            entry_price=pos['entry_fill_price'],adjusted_entry_price=pos['entry_price'],exit_price=price,
            entry_quantity=pos['entry_quantity'],quantity=quantity,entry_cost=original,
            remaining_basis=basis,proceeds=proceeds,capital_pnl=proceeds-basis,net_pnl=net_pnl,
            net_return=net_pnl/original,net_dividends=dividends_part,fraction_net_pnl=fraction_part,
            initial_order_type=pos['initial_order_type'],exit_order_type='S' if quantity%100 else 'lot',
            exit_reason='concentration_trim',trigger_date=order['signal_date'],ambiguous_oco=False,
            costs=entry_costs+slip,holding_sessions=session-pos['entry_session']))
        pos['quantity'] -= quantity
        for key in ('entry_cost','original_entry_cost','entry_costs','net_dividends','fraction_net_pnl'):
            pos[key] *= 1-portion

    for session, date in enumerate(days):
        cash += tax.release(date)
        # 企業行動は価格の有無にかかわらず、前日保有に適用する。
        for ticker, pos in list(positions.items()):
            split, dividend = context.actions.get(ticker, {}).get(session, (1., 0.))
            if split != 1:
                old_quantity = pos['quantity']
                exact = old_quantity * split
                whole = math.floor(exact + 1e-8)
                fraction = max(exact - whole, 0.)
                for name in ('entry_price', 'peak', 'stop', 'mark', 'target', 'initial_risk', 'initial_stop_price', 'trailing_highest_close', 'protection_stop', 'latest_trailing_atr'):
                    if name in pos:
                        pos[name] /= split
                pos['quantity'] = whole
                if concentration_limit is not None and pos.get('pending_trim'):
                    pos['pending_trim']['quantity'] = min(whole, math.floor(pos['pending_trim']['quantity']*split+1e-8))
                event(date, 'split', pos, ratio=split, quantity_before=old_quantity,
                      quantity_after=whole, fraction=fraction)
                if fraction > 1e-8:
                    row = row_at(ticker, session)
                    base = float(row.Open) if math.isfinite(row.Open) else pos['mark']
                    price = base * (1 - config.slippage)
                    basis = pos['entry_cost'] * fraction / exact
                    amount = fraction * price
                    pnl = amount - basis
                    cash += amount - tax.sell(date, pnl, pos['trade_id'] + ':fraction')
                    pos['entry_cost'] -= basis
                    pos['fraction_net_pnl'] += pnl
                    costs += fraction * (base - price)
                    event(date, 'fraction_cash', pos, quantity=fraction, price=price, base_price=base,
                          amount=amount, basis=basis)
                    impacts.append(dict(date=date, ticker=ticker, trade_id=pos['trade_id'],
                                        reason='fraction_cash_in_lieu_approximation'))
            if dividend:
                gross = pos['quantity'] * dividend
                withheld = gross * config.tax_rate
                net = gross - withheld
                cash += net
                pos['net_dividends'] += net
                dividends.append(dict(date=date, ticker=ticker, trade_id=pos['trade_id'],
                    quantity=pos['quantity'], dividend_per_share=dividend,
                    gross=gross, withheld=withheld, net=net))
                event(date, 'dividend', pos, quantity=pos['quantity'], price=dividend,
                      amount=net, gross=gross, withheld=withheld)
            if not pos['quantity']:
                event(date, 'empty_position', pos, amount=0.)
                positions.pop(ticker)

        # 前日までのS株売却予約と、単元株の寄付約定を先に処理する。
        for ticker, pos in list(positions.items()):
            row = row_at(ticker, session)
            if not row.CanSell:
                continue
            if pos['pending_exit'] and (pos['quantity'] % 100 or pos['pending_exit'].startswith('S_next_open_')):
                sell(ticker, session, float(row.Open), pos['pending_exit'])
            elif pos['quantity'] % 100:
                continue
            else:
                fill = price_exit(pos, row)
                if fill is not None:
                    sell(ticker, session, fill.base_price, fill.reason, fill.apply_slippage, fill.ambiguous)
                elif pos['pending_exit']:
                    sell(ticker, session, float(row.Open), pos['pending_exit'])
        if concentration_limit is not None:
            for ticker,pos in list(positions.items()):
                if pos.get('pending_trim') and row_at(ticker,session).CanSell:
                    trim(ticker,session)
        for order in buys:
            ticker, signal_date, quantity = order[:3]
            budget = order[3] if allocation_plan is not None else config.purchase_budget
            row = row_at(ticker, session)
            reason = None
            if ticker in positions:
                reason = 'duplicate_position'
            elif not row.CanBuy:
                reason = 'not_tradable'
            elif cash + 1e-8 < budget:
                reason = 'insufficient_cash'
            price = row.Open * (1 + config.slippage)
            if reason is None and not quantity:
                reason = 'below_one_share_budget'
            if reason is None and quantity * price > budget + 1e-8:
                reason = 'open_price_exceeds_order_budget'
            if reason:
                rejected.append(dict(date=date, ticker=ticker, signal_date=signal_date, reason=reason,
                    **(dict(order_budget=budget,order_priority=order[5]) if allocation_plan is not None else {})))
                continue
            amount = quantity * price
            slip = quantity * (price - row.Open)
            cash -= amount
            costs += slip
            pos = dict(ticker=ticker, trade_id=f'{ticker}:{date.date()}', signal_date=signal_date,
                entry_date=date, entry_session=session, entry_fill_price=price, entry_price=price,
                entry_quantity=quantity, quantity=quantity, entry_cost=amount, original_entry_cost=amount,
                entry_costs=slip, peak=price, stop=price * (1 - config.initial_stop),
                pending_exit=None, mark=float(row.Open), mark_date=date,
                net_dividends=0., fraction_net_pnl=0., initial_order_type='lot' if quantity % 100 == 0 else 'S')
            if policy == 'J':
                pos['target'] = price * (1 + fixed_profit)
            if policy == 'F':
                initialize_ratchet(pos, config.initial_stop, config.progressive_step,
                                   profit_multiple=config.initial_profit / config.progressive_step)
            elif policy in ('C', 'D'):
                initialize_ratchet(pos, config.initial_stop, config.ratchet_reference_stop)
            positions[ticker] = pos
            event(date, 'buy', pos, quantity=quantity, price=price, base_price=float(row.Open),
                  amount=-amount, basis=amount, order_type=pos['initial_order_type'], signal_date=signal_date,
                  **(dict(order_budget=budget,order_signal_nav=order[4],order_priority=order[5]) if allocation_plan is not None else {}))
            record_order(pos, session, 'entry')
        buys = []
        for ticker, pos in list(positions.items()):
            row = row_at(ticker, session)
            if row.CanSell:
                fill = price_exit(pos, row, include_intraday=True)
                if fill is not None:
                    if pos['quantity'] % 100:
                        if not pos['pending_exit']:
                            pos['pending_exit'] = 'S_next_open_' + fill.reason
                            pos['trigger_date'] = date
                            record_order(pos, session, pos['pending_exit'])
                    else:
                        sell(ticker, session, fill.base_price, fill.reason, fill.apply_slippage, fill.ambiguous)
                        continue
            else:
                impacts.append(dict(date=date, ticker=ticker, trade_id=pos['trade_id'],
                                    reason='held_price_or_volume_gap'))
            if math.isfinite(row.Close):
                pos.update(mark=float(row.Close), mark_date=date)
            ready, sell_signal, rsi = context.decisions[ticker]
            decision = Decision(bool(ready[session]), bool(sell_signal[session]), float(rsi[session]))
            old_stop = pos['stop']
            close_policy = 'B' if policy == 'G' and config.trailing_with_b else policy
            if policy == 'J':
                close_policy = 'J'
            if policy == 'H' or (policy == 'I' and config.atr_trailing_with_b):
                close_policy = 'B'
            reason = _exit_at_close(pos, row, decision, session, context.strategy, close_policy,
                                    time_exit_enabled=False)
            if policy == 'J' and fixed_profit_with_signal and decision.ready and decision.sell_signal:
                reason = 'opposite_signal'
            if reason and not pos['pending_exit']:
                pos['pending_exit'] = reason
                pos['trigger_date'] = date
            changed = pos['stop'] != old_stop
            if policy in ('C', 'D', 'F') and row.CanSell:
                changed |= update_ratchet(pos, float(row.Close), policy)
            if policy == 'E' and row.CanSell:
                changed |= update_breakeven(pos, float(row.Close), config.breakeven_trigger,
                                           config.commission, config.slippage)
            if policy == 'G' and row.CanSell:
                changed |= update_profit_trailing(pos, float(row.Close), config.trailing_distance,
                                                config.commission, config.slippage)
            was_active = 'protection_date' in pos
            before_protection = pos['stop']
            if policy == 'H' and row.CanSell:
                changed |= update_early_protection(pos,float(row.Close),config.early_trigger,
                    config.early_floor,config.commission,config.slippage)
            if policy == 'I' and row.CanSell:
                atr = float(context.trailing_atr[ticker][session])
                pos['latest_trailing_atr'] = atr
                if not math.isfinite(atr) or atr <= 0:
                    impacts.append(dict(date=date,ticker=ticker,trade_id=pos['trade_id'],reason='trailing_atr_unavailable'))
                changed |= update_atr_protection(pos,float(row.Close),atr,config.atr_trailing_trigger,
                    config.atr_trailing_multiple,config.commission,config.slippage)
            activated = policy in ('H','I') and pos.get('protection_active',False) and not was_active
            if activated:
                pos.update(protection_date=date,protection_session=session,protection_stop=pos['stop'],
                           activation_changed_stop=pos['stop'] > before_protection)
            if (changed or activated) and (policy not in ('E','F','G','H','I') or session + 1 < len(days)):
                record_order(pos, session, 'protection_activate' if activated else 'update')
        if rotation_min_sessions is not None and session+1<len(days):
            selected,decision=choose_rotation(positions,context,session,cash,config.purchase_budget,config.slippage,rotation_min_sessions)
            rotation_decisions.append(decision)
            if selected is not None:
                pos=positions[selected];close=context.prices[selected][session,3];value=pos['quantity']*close
                pos.update(pending_exit='rotation',trigger_date=date,rotation_signal_date=date)
                rotation_orders.append(dict(signal_date=date,effective_from=days[session+1],ticker=selected,trade_id=pos['trade_id'],
                    quantity=pos['quantity'],basis=pos['entry_cost'],close=close,market_value=value,cash=cash,
                    loss_ratio=value/pos['entry_cost']-1,estimated_proceeds=value*(1-config.slippage),holding_sessions=session-pos['entry_session']))
        if allocation_plan is not None:
            order_nav=cash+sum(p['quantity']*p['mark'] for p in positions.values())+tax.receivable
            order_budget=allocation_plan.budget_for(order_nav)
        for priority,ticker in enumerate(context.candidates.get(session, []),1):
            if ticker in positions:
                continue
            if session + 1 < len(days):
                block=cooldown_until.get(ticker)
                if reentry_cooldown is not None and block is not None and session<block['resume_session']:
                    cooldown_skips.append(dict(signal_date=date,effective_from=days[session+1],ticker=ticker,
                        sold_date=block['date'],sold_trade_id=block['trade_id'],exit_reason=block['exit_reason'],
                        resume_session=block['resume_session'],remaining_sessions=block['resume_session']-session))
                    continue
                close = context.prices[ticker][session, 3]
                next_split = context.actions.get(ticker, {}).get(session + 1, (1., 0.))[0]
                reference=close / next_split * (1 + config.slippage)
                if allocation_plan is None:
                    quantity = purchase_quantity(reference, config.purchase_budget)
                    buys.append((ticker, date, quantity))
                else:
                    quantity=allocation_quantity(reference,order_budget,allocation_plan.cap_100)
                    buys.append((ticker,date,quantity,order_budget,order_nav,priority))
                    planned_orders.append(dict(signal_date=date,effective_from=days[session+1],ticker=ticker,
                        quantity=quantity,budget=order_budget,signal_nav=order_nav,priority=priority,
                        reference_price=reference))
        value = sum(p['quantity'] * p['mark'] for p in positions.values())
        if concentration_limit is not None:
            signal_nav = cash+value+tax.receivable
            for ticker,pos in positions.items():
                if pos['pending_exit']:
                    if pos.get('pending_trim'):
                        trim_orders.append(dict(**pos.pop('pending_trim'),date=date,ticker=ticker,
                            trade_id=pos['trade_id'],status='cancelled_full_exit_signal'))
                    continue
                if pos.get('pending_trim') or not row_at(ticker,session).CanSell:
                    continue
                excess = pos['quantity']*pos['mark']-concentration_limit*signal_nav
                if excess > 1e-8:
                    quantity = min(pos['quantity'],math.ceil(excess/pos['mark']-1e-12))
                    order = dict(quantity=quantity,signal_date=date,signal_close=pos['mark'],
                        signal_nav=signal_nav,signal_quantity=pos['quantity'],limit=concentration_limit)
                    pos['pending_trim'] = order
                    trim_orders.append(dict(**order,date=date,ticker=ticker,
                        trade_id=pos['trade_id'],status='scheduled' if session+1<len(days) else 'terminal_pending'))
        if cash < -1e-6:
            raise ArithmeticError('現金残高が負です')
        daily.append(dict(date=date, cash=cash, market_value=value, receivables=tax.receivable,
            nav=cash + value + tax.receivable, positions=len(positions), costs=costs,
            tax_liability=tax.liability, stale_positions=sum(p['mark_date'] < date for p in positions.values())))

    daily = pd.DataFrame(daily).set_index('date')
    held = pd.DataFrame([{**p, 'market_value': p['quantity'] * p['mark'],
        'stale_mark': p['mark_date'] < days[-1]} for p in positions.values()])
    trades = pd.DataFrame(trades)
    metrics = performance(daily, trades, config.initial_cash)
    terminal_tax = CapitalTaxLedger(config.tax_rate, settlement_sessions())
    for e in tax.events:
        terminal_tax.sell(e['trade_date'], e['realized_pnl'], e['trade_id'])
    terminal_rows, terminal_cost = [], 0.
    for pos in positions.values():
        base = pos['mark']
        proceeds = pos['quantity'] * base * (1 - config.slippage)
        terminal_tax.sell(days[-1], proceeds - pos['entry_cost'], pos['trade_id'] + ':terminal')
        terminal_cost += pos['quantity'] * base * config.slippage
        terminal_rows.append(dict(ticker=pos['ticker'], trade_id=pos['trade_id'],
            quantity=pos['quantity'], price=base * (1 - config.slippage), proceeds=proceeds,
            basis=pos['entry_cost'], tradable=bool(context.tradable[pos['ticker']][-1]),
            stale_mark=pos['mark_date'] < days[-1]))
    final = daily.nav.iloc[-1] - terminal_cost - (terminal_tax.liability - tax.liability)
    years = (days[-1] - days[0]).days / 365.2425
    terminal_available = all(r['tradable'] and not r['stale_mark'] for r in terminal_rows)
    metrics.update(liquidation_nav=float(final), liquidation_return=float(final / config.initial_cash - 1),
        liquidation_cagr=float((final / config.initial_cash) ** (1 / years) - 1),
        total_capital_tax=terminal_tax.liability,
        dividend_withholding=sum(d['withheld'] for d in dividends),
        net_dividends=sum(d['net'] for d in dividends), terminal_sale_cost=terminal_cost,
        terminal_available=terminal_available, held_gap_events=sum(r['reason'] == 'held_price_or_volume_gap' for r in impacts),
        fraction_cash_events=sum(r['reason'] == 'fraction_cash_in_lieu_approximation' for r in impacts),
        lot_purchases=sum(e['kind'] == 'buy' and e['order_type'] == 'lot' for e in events),
        s_purchases=sum(e['kind'] == 'buy' and e['order_type'] == 'S' for e in events))
    metrics['price_comparable'] = terminal_available and not metrics['held_gap_events'] and not metrics['fraction_cash_events']
    saved_config = {**asdict(config), 'strategy': context.strategy, 'exit_policy': policy}
    if policy == 'J':
        saved_config.update(fixed_profit=fixed_profit, fixed_profit_with_signal=fixed_profit_with_signal)
    if concentration_limit is not None:
        saved_config['concentration_limit'] = concentration_limit
    if allocation_plan is not None:
        saved_config['allocation_plan']=asdict(allocation_plan)
    if reentry_cooldown is not None:
        saved_config['reentry_cooldown']=asdict(reentry_cooldown)
    if rotation_min_sessions is not None:
        saved_config['rotation_min_sessions']=rotation_min_sessions
    result = dict(daily=daily, trades=trades, positions=held, events=pd.DataFrame(events),
        dividends=pd.DataFrame(dividends), order_updates=pd.DataFrame(updates),
        rejections=pd.DataFrame(rejected), quality_impacts=pd.DataFrame(impacts),
        tax_events=pd.DataFrame(tax.events), terminal_sales=pd.DataFrame(terminal_rows),
        terminal_tax_events=pd.DataFrame(terminal_tax.events), metrics=metrics,
        config=saved_config)
    if concentration_limit is not None:
        result['trim_orders'] = pd.DataFrame(trim_orders)
    if allocation_plan is not None:
        result['planned_orders']=pd.DataFrame(planned_orders)
    if reentry_cooldown is not None:
        result['cooldown_updates']=pd.DataFrame(cooldown_updates)
        result['cooldown_skips']=pd.DataFrame(cooldown_skips)
    if rotation_min_sessions is not None:
        result['rotation_orders']=pd.DataFrame(rotation_orders)
        result['rotation_decisions']=pd.DataFrame(rotation_decisions)
        result['rotation_executions']=pd.DataFrame(rotation_executions)
    return result
