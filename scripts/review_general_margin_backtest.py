"""一般信用原票を元価格・別税台帳・別費用計算から再生し照合する。"""
from pathlib import Path
import calendar
import json
import sys
import time

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_general_margin_backtest import PREPARATION,BASELINE,CACHE
from scripts.run_after_tax_search import read_pickle
from scripts.review_whole_share_comparison import read_table
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.capital_tax import settlement_sessions
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest

OUTPUT=REPO/'artifacts/general-margin-backtest-20261120-02'


def checked(a,b):
    if not np.allclose(a,b,rtol=1e-10,atol=1e-5,equal_nan=True):
        raise ArithmeticError(f'信用原票独立照合の不一致 {a!r} / {b!r}')


def load(path):
    r={p.stem:read_table(p,index=p.stem=='daily') for p in path.glob('*.csv')}
    r['config']=json.loads((path/'config.json').read_text(encoding='utf-8'))
    return r


def audit_case(result,market,actions,full_days,flags):
    cfg=result['config']; days=result['daily'].index; positions={}; cash=cfg['initial_cash']
    settlement=settlement_sessions(); due={d:settlement[settlement.get_loc(d)+(3 if d<pd.Timestamp('2019-07-16') else 2)] for d in days}
    grouped={d:g.to_dict('records') for d,g in result['events'].groupby('date')} if len(result['events']) else {}
    trades=result['trades'].set_index('trade_id') if len(result['trades']) else pd.DataFrame()
    tax_rows=result['tax_events'].to_dict('records') if len(result['tax_events']) else []
    ys={}; taxes={}; refunds=[]; ti=0; buy_count=sell_count=fee_count=0; quality=[]; out=[]
    action_dates={t:{full_days[i]:v for i,v in records.items()} for t,records in actions.items()}

    def tax_change(date,pnl,key):
        nonlocal ti
        year=due[date].year; ys[year]=ys.get(year,0.)+pnl
        target=max(ys[year],0)*cfg['tax_rate']; change=target-taxes.get(year,0); taxes[year]=target
        original=tax_rows[ti]; ti+=1
        if original['trade_id']!=key or original['settlement_date']!=due[date]:
            raise ArithmeticError('税台帳の実現ID・受渡日が不一致')
        checked([pnl,change],[original['realized_pnl'],original['tax_change']])
        if change<0: refunds.append((due[date],-change))
        return max(change,0)

    expense_cache={}
    def expense(p,date):
        key=(p['trade_id'],date)
        if key in expense_cache: return expense_cache[key]
        if p['account']!='credit': return (0.,0.,0.)
        n=(due[date]-due[p['entry_date']]).days+1
        interest=p['debt']*cfg['interest_rate']*n/365
        management=0.
        # pandasの暦月加算を使わない独立な月末応当日の計算。
        for k in range(1,1+(date.year-p['entry_date'].year)*12+date.month-p['entry_date'].month):
            ym=p['entry_date'].year*12+p['entry_date'].month-1+k
            y,m=divmod(ym,12); m+=1
            anniversary=pd.Timestamp(y,m,min(p['entry_date'].day,calendar.monthrange(y,m)[1]))
            if anniversary>=date: continue
            q=next(q for d,q in reversed(p['history']) if d<=anniversary)
            management+=min(1100,max(110,q*.11))
        result=(interest,management,p['rights'])
        expense_cache[key]=result
        return result

    for i,date in enumerate(days):
        released=sum(v for d,v in refunds if d<=date); refunds=[(d,v) for d,v in refunds if d>date]
        cash+=released
        for e in grouped.get(date,[]):
            kind=e['kind']
            if kind=='tax_refund': checked(e['amount'],released); continue
            key,t=e['trade_id'],e['ticker']; f=market[t]
            if kind=='buy':
                signal=pd.Timestamp(e['signal_date']); index=days.get_loc(signal)
                if index+1!=i or not bool(flags[t].at[signal,'ready']) or not bool(flags[t].at[signal,'buy_signal']):
                    raise ArithmeticError('買いシグナルと翌営業日が不一致')
                split=action_dates[t].get(date,(1,0))[0]
                reference=f.at[signal,'Close']/split*1.0005
                q=min(100,int(cfg['purchase_budget']//reference))
                price=f.at[date,'Open']*1.0005
                checked([q,price],[e['quantity'],e['price']])
                account='credit' if q==100 else 'cash_s'
                if account!=e['account'] or (cfg['mode']=='credit_only' and account!='credit'):
                    raise ArithmeticError('信用・S株区分不一致')
                basis=q*price
                if basis>cfg['purchase_budget']+1e-6: raise ArithmeticError('10万円購入枠超過')
                delta=0 if account=='credit' else -basis
                checked(delta,e['amount']); cash+=delta
                positions[key]=dict(trade_id=key,ticker=t,q=q,basis=basis,debt=basis if account=='credit' else 0,
                    account=account,entry_date=date,entry_price=price,mark=f.at[date,'Open'],mark_date=date,
                    adj=0.,div=0.,rights=0.,history=[(date,q)])
                buy_count+=1
            elif kind=='split':
                p=positions[key]; ratio=action_dates[t][date][0]
                exact=p['q']*ratio; whole=int(np.floor(exact+1e-8))
                if p['account']=='credit' and (ratio<1 or abs(ratio-round(ratio))>1e-10 or whole%100):
                    raise ArithmeticError('非標準信用行動を継続している')
                checked([ratio,whole],[e['ratio'],e['quantity']])
                p.update(q=whole,mark=p['mark']/ratio,entry_price=p['entry_price']/ratio)
                p['history'].append((date,whole)); p['fraction']=(exact-whole,exact)
            elif kind=='fraction_cash':
                p=positions[key]; fraction,exact=p['fraction']
                basis=p['basis']*fraction/exact
                base=f.at[date,'Open'] if date in f.index and np.isfinite(f.at[date,'Open']) else p['mark']
                proceeds=fraction*base*.9995
                reserve=tax_change(date,proceeds-basis,key+':fraction')
                checked([fraction,basis,proceeds-reserve],[e['quantity'],e['basis'],e['amount']])
                p['basis']-=basis; cash+=proceeds-reserve
            elif kind in ('credit_dividend_adjustment','cash_dividend'):
                p=positions[key]; gross=p['q']*action_dates[t][date][1]
                amount=gross*(cfg['dividend_factor'] if p['account']=='credit' else 1-cfg['tax_rate'])
                checked([gross,amount],[e['gross'],e['amount']]); cash+=amount
                if p['account']=='credit': p['adj']+=amount; p['rights']+=55*p['q']/100
                else: p['div']+=amount
            elif kind=='sell':
                p=positions[key]; reason=trades.loc[key,'exit_reason']; bar=f.loc[date]
                if reason in ['opposite_signal','margin_call'] or str(reason).startswith('S_next_open_'):
                    base=bar.Open
                    if reason=='opposite_signal':
                        trigger=pd.Timestamp(trades.loc[key,'trigger_date'])
                        if not bool(flags[t].at[trigger,'ready']) or not bool(flags[t].at[trigger,'sell_signal']):
                            raise ArithmeticError('Anti反対シグナルが不成立')
                    if reason!='margin_call':
                        trigger=pd.Timestamp(trades.loc[key,'trigger_date'])
                        possible=[]
                        for d in days[(days>trigger)&(days<=date)]:
                            if d not in f.index: continue
                            vals=f.loc[d,['Open','High','Low','Close','Volume']].to_numpy(float)
                            if np.isfinite(vals).all() and (vals>0).all() and bool(f.at[d,'CanBuy']): possible.append(d)
                        if not possible or possible[0]!=date: raise ArithmeticError('翌売却可能な寄付ではない')
                        if str(reason).startswith('S_next_open_'):
                            factor=float(np.prod([ratio for d,(ratio,_) in action_dates[t].items() if trigger<d<=date]))
                            stop=p['entry_price']*.92*factor
                            trigger_bar=f.loc[trigger]
                            if min(trigger_bar.Open,trigger_bar.Low)>stop+1e-5:
                                raise ArithmeticError('S株のストップ予約は未到達')
                elif reason=='registered_repayment_deadline': base=bar.Close
                elif reason in ['stop','gap_stop']:
                    stop=p['entry_price']*.92
                    if min(bar.Open,bar.Low)>stop+1e-5: raise ArithmeticError('ストップ未到達')
                    base=bar.Open if bar.Open<=stop else stop
                else: raise ArithmeticError('未知の売却理由 '+str(reason))
                fees=expense(p,date); total=sum(fees); proceeds=p['q']*base*.9995
                taxable=proceeds-p['basis']-total+p['adj']
                reserve=tax_change(date,taxable,key)
                delta=proceeds-p['debt']-total-reserve
                checked([p['q'],base,proceeds,p['debt'],total,*fees,taxable,reserve,delta],
                    [e['quantity'],e['base_price'],e['proceeds'],e['principal'],e['total'],e['interest'],e['management'],e['rights'],e['taxable_pnl'],e['tax_reserved'],e['amount']])
                cash+=delta; positions.pop(key); sell_count+=1; fee_count+=p['account']=='credit'
            elif kind=='empty_position':
                checked(positions[key]['q'],0); positions.pop(key)
            else: raise ArithmeticError('未知イベント '+kind)
        cash_mv=credit_mv=debt=cost=potential=0.; sale_cost=0.
        for key,p in positions.items():
            f=market[p['ticker']]
            close=f.at[date,'Close'] if date in f.index else np.nan
            if np.isfinite(close): p['mark']=close; p['mark_date']=date
            value=p['q']*p['mark']; fees=sum(expense(p,date)); cost+=fees; debt+=p['debt']
            if p['account']=='credit': credit_mv+=value
            else: cash_mv+=value
            potential+=value*.9995-p['basis']-fees+p['adj']; sale_cost+=value*.0005
            valid=date in f.index and np.isfinite(f.loc[date,['Open','High','Low','Close','Volume']].to_numpy(float)).all() and (f.loc[date,['Open','High','Low','Close','Volume']].to_numpy(float)>0).all() and bool(f.at[date,'CanBuy'])
            if not valid: quality.append(dict(date=date,trade_id=key,ticker=p['ticker'],reason='held_invalid_or_zero_volume',market_value=value))
        receivable=sum(v for d,v in refunds); nav=cash+cash_mv+credit_mv-debt+receivable-cost
        collateral=cash+min(credit_mv-debt,0)-cost
        year=due[date].year; realized=ys.get(year,0)
        extra=(max(realized+potential,0)-max(realized,0))*cfg['tax_rate']
        row=result['daily'].loc[date]
        checked([cash,cash_mv,credit_mv,debt,cost,collateral,nav,receivable,nav-sale_cost-extra],
                row[['cash','cash_market_value','credit_market_value','principal','accrued_expenses','collateral','nav','refund_receivable','liquidation_nav']].to_numpy(float))
        if debt and collateral<max(cfg['minimum_collateral'],cfg['maintenance_margin']*debt)-1e-8 and not bool(row.liquidating):
            raise ArithmeticError('追証基準なのに清算予約がない')
        out.append(dict(date=date,nav_error=nav-row.nav,liquidation_error=nav-sale_cost-extra-row.liquidation_nav))
    if ti!=len(tax_rows): raise ArithmeticError('税原票に未照合がある')
    return pd.DataFrame(out),pd.DataFrame(quality),dict(buys=buy_count,sells=sell_count,credit_expenses_checked=fee_count)


def run():
    started=time.perf_counter()
    info=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if digest(REPO/'scripts/run_general_margin_backtest.py')!=info['runner_sha256']:
        raise ValueError('計算時のCLIと異なる')
    state=json.loads((PREPARATION/'run.json').read_text(encoding='utf-8'))
    verify_files(REPO,state['identity']['inputs']); verify_files(REPO,state['identity']['code'])
    market,actions,days,_=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    summary=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip'); checks=[]; qualities=[]
    if len(summary)!=48: raise ValueError('48ケースが揃っていない')
    for row in summary.itertuples():
        if row.status=='blocked_input_review': continue
        path=OUTPUT/'cases'/row.case_id
        verify_files(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes'])
        result=load(path)
        audited,quality,counts=audit_case(result,market,actions,days,flags)
        quality.insert(0,'case_id',row.case_id)
        qualities.append(quality)
        final=result['daily'].liquidation_nav.iloc[-1]
        checked(final,row.liquidation_nav)
        checks.append(dict(case_id=row.case_id,days=len(audited),max_nav_error=audited.nav_error.abs().max(),
            max_liquidation_error=audited.liquidation_error.abs().max(),quality_held_rows=len(quality),**counts))
        print('照合',len(checks),'/48',row.case_id,flush=True)
    pd.DataFrame(checks).to_csv(OUTPUT/'independent_accounting_checks.csv',index=False,float_format='%.17g')
    if qualities: pd.concat(qualities,ignore_index=True).to_csv(OUTPUT/'held_quality_rows.csv',index=False,float_format='%.17g')
    result=dict(status='independent_accounting_reviewed',cases=len(checks),blocked=int(summary.status.eq('blocked_input_review').sum()),
        seconds=time.perf_counter()-started,code_sha256=digest(Path(__file__)))
    (OUTPUT/'independent-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__': run()
