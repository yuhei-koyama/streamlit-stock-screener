"""全実購入を寄付価格・当時の現金と保証金・登録期限へ照合する。"""
from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.review_general_margin_backtest import OUTPUT,PREPARATION,BASELINE,load,checked
from scripts.run_after_tax_search import read_pickle
from scripts.review_whole_share_comparison import read_table
from stock_screener.general_margin import GeneralMarginConfig,credit_expenses
from stock_screener.capital_tax import settlement_sessions


def run():
    started=time.perf_counter()
    market,actions,all_days,_=read_pickle(BASELINE/'nominal.pickle')
    sessions=settlement_sessions()
    candidates=read_table(PREPARATION/'repayment_deadline_candidates.csv')
    deadlines={}; blocks={}
    for r in candidates.itertuples():
        first=pd.Timestamp(r.hypothetical_deadline); last=pd.Timestamp(r.action_date)
        if pd.isna(first): continue
        deadlines.setdefault(r.ticker,set()).add(first)
        blocks.setdefault(r.ticker,set()).update(all_days[(all_days>=first)&(all_days<=last)])
    summary=pd.read_csv(OUTPUT/'summary.csv'); audits=[]; expiry_count=0
    for case in summary.itertuples():
        r=load(OUTPUT/'cases'/case.case_id); cfg=GeneralMarginConfig(**r['config'])
        cash=cfg.initial_cash; receivable=0.; positions={}
        tax=r['tax_events'].set_index('trade_id')
        sale_reasons=r['trades'].set_index('trade_id').exit_reason
        for date,group in r['events'].groupby('date',sort=True):
            fee_cache={}; opening_cache={}
            def expenses(p):
                if p['account']!='credit': return 0.
                key=p['trade_id']
                if key not in fee_cache: fee_cache[key]=credit_expenses(p,date,cfg,sessions)['total']
                return fee_cache[key]
            # 原価格の引けマークはイベントがない営業日も更新する必要がある。
            for p in positions.values():
                f=market[p['ticker']]; j=f.index.searchsorted(date)-1
                while j>=0 and not np.isfinite(f['Close'].iat[j]): j-=1
                if j>=0: p['mark']=f['Close'].iat[j]
            for e in group.to_dict('records'):
                kind=e['kind']
                if kind=='tax_refund':
                    cash+=e['amount']; receivable-=e['amount']; continue
                key,t=e['trade_id'],e['ticker']
                if kind=='buy':
                    raw_open=market[t].at[date,'Open']; q=e['quantity']; amount=q*e['price']
                    cash_mv=credit_mv=principal=fees=0.
                    for p in positions.values():
                        f=market[p['ticker']]
                        if p['ticker'] not in opening_cache:
                            if date in f.index:
                                vals=f.loc[date,['Open','High','Low','Close','Volume']].to_numpy(float)
                                valid=np.isfinite(vals).all() and (vals>0).all() and bool(f.at[date,'CanBuy'])
                            else: valid=False
                            opening_cache[p['ticker']]=(valid,f.at[date,'Open'] if valid else np.nan)
                        valid,op=opening_cache[p['ticker']]
                        mark=op if valid else p['mark']
                        value=p['quantity']*mark
                        if p['account']=='credit':
                            credit_mv+=value; principal+=p['principal']; fees+=expenses(p)
                        else: cash_mv+=value
                    nav=cash+cash_mv+credit_mv-principal+receivable-fees
                    collateral=cash+min(credit_mv-principal,0)-fees
                    if e['account']=='credit':
                        if date in blocks.get(t,set()) or date in deadlines.get(t,set()):
                            raise ArithmeticError('仮期限・停止期間に信用買い')
                        fee=amount*cfg.interest_rate/365
                        pro_nav=nav-q*(e['price']-raw_open)-fee
                        pro_collateral=collateral-q*(e['price']-raw_open)-fee
                        principal+=amount
                    else:
                        pro_nav=nav-q*(e['price']-raw_open)
                        pro_collateral=collateral-amount
                        if cash<amount-1e-6: raise ArithmeticError('S株の現金不足')
                    gross=cash_mv+credit_mv+q*raw_open
                    if gross>cfg.max_exposure*pro_nav+1e-5: raise ArithmeticError('購入時の倍率超過')
                    required=max(cfg.minimum_collateral,cfg.initial_margin*principal) if principal else 0
                    if principal and pro_collateral<required-1e-5: raise ArithmeticError('購入時の保証金不足')
                    audits.append(dict(case_id=case.case_id,date=date,trade_id=key,account=e['account'],
                        after_purchase_gross=gross,after_purchase_nav=pro_nav,admission_limit=cfg.max_exposure,
                        after_purchase_collateral=pro_collateral,required_collateral=required))
                    positions[key]=dict(trade_id=key,ticker=t,account=e['account'],quantity=q,
                        entry_date=date,principal=e['principal'],mark=raw_open,rights_cost=0.,quantity_history=[(date,q)])
                    cash+=e['amount']
                elif kind=='split':
                    p=positions[key]; p['quantity']=e['quantity']; p['mark']/=e['ratio']
                    p['quantity_history'].append((date,e['quantity']))
                elif kind in ['credit_dividend_adjustment','cash_dividend']:
                    if kind=='credit_dividend_adjustment': positions[key]['rights_cost']+=55*positions[key]['quantity']/100
                    cash+=e['amount']
                elif kind in ['sell','fraction_cash']:
                    if kind=='sell':
                        if sale_reasons.loc[key]=='registered_repayment_deadline':
                            if date not in deadlines.get(t,set()): raise ArithmeticError('未登録の期限決済')
                            expiry_count+=1
                        positions.pop(key); tax_key=key
                    else: tax_key=key+':fraction'
                    receivable+=tax.loc[tax_key,'refund_receivable']
                    cash+=e['amount']
                elif kind=='empty_position': positions.pop(key)
                else: raise ArithmeticError('未知イベント '+kind)
            checked([cash,receivable],r['daily'].loc[date,['cash','refund_receivable']].to_numpy(float))
        print('注文検算',case.case_id,flush=True)
    pd.DataFrame(audits).to_csv(OUTPUT/'purchase_admission_checks.csv',index=False,float_format='%.17g')
    proof=dict(status='passed',purchase_checks=len(audits),registered_expiry_checks=expiry_count,
        seconds=time.perf_counter()-started,all_prices_at_open=True)
    (OUTPUT/'order-review.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(proof,ensure_ascii=False),flush=True)


if __name__=='__main__': run()
