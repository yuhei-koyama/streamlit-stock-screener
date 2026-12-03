"""余力不足時に、長期保有の評価損銘柄から新規候補へ資金を回す仮説。"""
def rotation_settings():
    return [dict(setting_id='baseline',name='入替えなし',minimum=None),
        *[dict(setting_id=f'rotation_{n}',name=f'{n}営業日以上の評価損を入替え',minimum=n) for n in [20,40,60]]]

def choose_rotation(positions,context,session,cash,budget,slippage,minimum):
    signals=set(context.candidates.get(session,[]));new=signals-set(positions)
    pending=sum(bool(p['pending_exit']) for p in positions.values());choices=[]
    if cash<budget and new and not pending:
        for ticker,p in positions.items():
            close=context.prices[ticker][session,3];ready=bool(context.decisions[ticker][0][session])
            age=session-p['entry_session'];value=p['quantity']*close
            if (context.tradable[ticker][session] and ready and ticker not in signals and age>=minimum
                    and p['entry_cost']>0 and value<p['entry_cost'] and cash+value*(1-slippage)>=budget):
                choices.append((value/p['entry_cost']-1,ticker))
    chosen=min(choices)[1] if choices else None
    return chosen,dict(signal_date=context.days[session],cash=cash,new_candidates=len(new),pending_exits=pending,
        eligible=len(choices),selected=chosen)
