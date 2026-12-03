"""入替え対象を日次保有と原価格・原指標から独立再構成する。"""
from pathlib import Path
import json,sys,time
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.review_cash_allocation import checked
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.review_whole_share_comparison import read_table
from scripts.evaluate_whole_share_conditions import curve_metrics
from stock_screener.finite_capital import drawdown_periods

def audit_rotation(result,context,held):
    minimum=result['config'].get('rotation_min_sessions')
    if minimum is None:return [],dict(rotation_orders=0,rotation_executions=0,sale_only=0)
    days=context.days;cfg=result['config'];orders=result['rotation_orders'];decisions=result['rotation_decisions'];executions=result['rotation_executions']
    buys=result['events'].query("kind=='buy'");entry={r.trade_id:r for r in buys.itertuples()}
    daily={d:g for d,g in held.groupby('date')};pending={};stops={};expected_orders=[]
    if len(decisions)!=len(days)-1:raise ArithmeticError('入替え日次判断の欠落')
    for i,date in enumerate(days):
        h=daily.get(date,pd.DataFrame());ids=set(h.trade_id) if len(h) else set()
        pending={k:v for k,v in pending.items() if k in ids};stops={k:v for k,v in stops.items() if k in ids}
        signals=set(context.candidates.get(i,[]));holdings=set(h.ticker) if len(h) else set()
        for p in h.itertuples():
            e=entry[p.trade_id];t=p.ticker
            if p.trade_id not in stops:stops[p.trade_id]=e.price*.92
            elif date>e.date:stops[p.trade_id]/=context.actions[t].get(i,(1.,0))[0]
            if p.trade_id not in pending:
                raw=context.prices[t][i];ready,sell,_=context.decisions[t]
                if p.quantity%100 and context.tradable[t][i] and raw[2]<=stops[p.trade_id]:pending[p.trade_id]='normal'
                elif ready[i] and sell[i]:pending[p.trade_id]='normal'
        if i+1==len(days):continue
        cash=result['daily'].at[date,'cash'];new=signals-holdings;eligible=[]
        if cash<cfg['purchase_budget'] and new and not pending:
            for p in h.itertuples():
                t=p.ticker;close=context.prices[t][i,3];mv=p.quantity*close;age=i-days.get_loc(entry[p.trade_id].date)
                if (context.tradable[t][i] and context.decisions[t][0][i] and t not in signals and age>=minimum
                        and p.basis>0 and mv<p.basis and cash+mv*(1-cfg['slippage'])>=cfg['purchase_budget']):
                    eligible.append((mv/p.basis-1,t,p.trade_id,p.quantity,p.basis,close,mv,age))
        chosen=min(eligible) if eligible else None;saved=decisions.iloc[i]
        checked([cash,len(new),len(pending),len(eligible)],[saved.cash,saved.new_candidates,saved.pending_exits,saved.eligible])
        actual=None if pd.isna(saved.selected) else saved.selected
        if actual!=(chosen[1] if chosen else None):raise ArithmeticError('独立した入替え対象と不一致')
        if chosen:
            ratio,t,key,q,basis,close,mv,age=chosen;expected_orders.append((date,t,key))
            record=orders.iloc[len(expected_orders)-1]
            checked([q,basis,close,mv,ratio,cash,mv*(1-cfg['slippage']),age],
                [record.quantity,record.basis,record.close,record.market_value,record.loss_ratio,record.cash,record.estimated_proceeds,record.holding_sessions])
            if pd.Timestamp(record.effective_from)!=days[i+1]:raise ArithmeticError('入替え予約適用日不一致')
            pending[key]='rotation'
    if [(r.signal_date,r.ticker,r.trade_id) for r in orders.itertuples()]!=expected_orders:raise ArithmeticError('予約の全件不一致')
    all_trades=result['trades'];empty=set(result['events'].query("kind=='empty_position'").trade_id)
    outcome=[];execution_by_id={r.trade_id:r for r in executions.itertuples()};trade_by_id=all_trades.set_index('trade_id').to_dict('index') if len(all_trades) else {}
    for order in orders.itertuples():
        start=days.get_loc(order.signal_date);eligible=np.flatnonzero(context.tradable[order.ticker]&(days>order.signal_date))
        if order.trade_id not in execution_by_id:
            if len(eligible) and order.trade_id not in empty:raise ArithmeticError('売却可能な入替えが未実行')
            outcome.append(dict(signal_date=order.signal_date,trade_id=order.trade_id,ticker=order.ticker,status='corporate_cancelled' if order.trade_id in empty else 'terminal_pending',same_day_buys=0));continue
        r=execution_by_id[order.trade_id];date=pd.Timestamp(r.date)
        if not len(eligible) or date!=days[eligible[0]]:raise ArithmeticError('最初の売却可能寄付でない')
        trade=trade_by_id[order.trade_id];checked(trade['exit_price'],context.prices[order.ticker][eligible[0],0]*(1-cfg['slippage']))
        checked([trade['quantity'],trade['proceeds']],[r.quantity,r.proceeds])
        if pd.Timestamp(trade['trigger_date'])!=order.signal_date or pd.Timestamp(r.signal_date)!=order.signal_date:raise ArithmeticError('売却予約日不一致')
        count=int(buys.date.eq(date).sum())
        outcome.append(dict(signal_date=order.signal_date,trade_id=order.trade_id,ticker=order.ticker,execution_date=date,
            status='executed',exit_reason=trade['exit_reason'],same_day_buys=count,sale_only=count==0,cash_after=r.cash_after))
    if len(executions)!=sum(o['status']=='executed' for o in outcome):raise ArithmeticError('実行件数不一致')
    return outcome,dict(rotation_orders=len(orders),rotation_executions=len(executions),sale_only=sum(o.get('sale_only',False) for o in outcome))

def run():
    from scripts.run_holding_rotation import OUTPUT,write_json
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_and_accounting_checked':raise ValueError('計算未完了')
    verify_files(REPO,state['identity']['inputs']);verify_files(REPO,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code'])
    s=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');rank=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip');monthly=read_table(OUTPUT/'monthly_returns.csv');down=read_table(OUTPUT/'drawdown_periods.csv')
    if (len(s),len(rank),len(annual),len(monthly))!=(16,20,70,840):raise ArithmeticError('集計件数不一致')
    checks=[]
    for r in s.itertuples():
        path=REPO/r.source;verify_files(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes'])
        curve=read_table(OUTPUT/'daily_liquidation'/f'{r.case_id}.csv',index=True);risk=curve_metrics(curve.nav,1e6)
        checked([curve.nav.iloc[-1],risk['cagr'],risk['max_drawdown']],[r.liquidation_nav,r.liquidation_cagr,r.liquidation_max_drawdown])
        ys=annual[annual.period.eq(r.period)&annual.setting_id.eq(r.setting_id)].sort_values('year');ms=monthly[monthly.period.eq(r.period)&monthly.setting_id.eq(r.setting_id)].sort_values('month')
        checked(ys.liquidation_nav,curve.nav.resample('YE').last());checked(ms.nav,curve.nav.resample('ME').last())
        checked([1e6*np.prod(1+ys.annual_return),1e6*np.prod(1+ms.monthly_return)],[r.liquidation_nav]*2)
        expected=drawdown_periods(curve.nav);saved=down[down.case_id.eq(r.case_id)].drop(columns='case_id').reset_index(drop=True)
        for c in ['peak_date','trough_date','recovery_date','end_date']:saved[c]=pd.to_datetime(saved[c])
        pd.testing.assert_frame_equal(expected,saved,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-8);checks.append(dict(case_id=r.case_id,passed=True))
    for period,g in rank.groupby('period'):
        checked(g['rank'],g.liquidation_nav.rank(ascending=False,method='min'));fund=read_table(OUTPUT/'benchmarks'/f'{period}.csv',index=True).nav
        for r in s[s.period.eq(period)].itertuples():checked(r.excess_yen,r.liquidation_nav-fund.iloc[-1])
        ys=annual[annual.period.eq(period)&annual.setting_id.eq('all_country')].sort_values('year');ms=monthly[monthly.period.eq(period)&monthly.setting_id.eq('all_country')].sort_values('month')
        checked(ys.liquidation_nav,fund.resample('YE').last());checked(ms.nav,fund.resample('ME').last())
    pd.DataFrame(checks).to_csv(OUTPUT/'aggregation_checks.csv',index=False)
    text=['# 保有入替え16比較','',
        '承認call_5cf90269358d45639f5523fc56125fa3。新規12・入替えなし4再利用。Anti 3/10 B8・コード順・待機なし、初期100万円・固定10万円・最大100株／S株、手数料0%・スリッページ0.05%、既存課税配当近似。新価格取得なし。',
        '', '|期間|条件|課税後清算額|年率|最大DD|オルカン差|予約|約定|売却だけ|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rank.itertuples():
        isfund=r.setting_id=='all_country';diff='—' if isfund else f'{r.excess_yen:+,.0f}円'
        a=b=c='—'
        if not isfund:a=str(int(r.rotation_orders));b=str(int(r.rotation_executions));c=str(int(r.sale_only))
        text.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{diff}|{a}|{b}|{c}|')
    text+=['','## 解釈と保存','',
        '仕様書specification.mdに確定した引けの条件だけで予約する。1日最大1銘柄。売却代金は実受払確認後に買付へ反映し、保留代金や将来還付を使用しない。入替え後同日購入があっても、その利益全体を入替えに帰属させない。売却だけは約定当日に通常の買付がなかった件数。期末未約定や企業行動による取消は別区分。',
        '株式は期末保有の清算税費用後、オルカンは同額非課税相当で当時のNISA枠を再現しない。独立3区間は現金100万円・保有税予約0へ戻す。年別月別・最大DDと回復は日次清算評価。保有中品質・生存者バイアス・同期間探索・S株や配当日の近似を継承する参考値。',
        'trade_comparison/とmissed_and_avoided.csvは元取引との税配賦前の経済損益比較で、最終資産差とは区別する。全日次会計・注文採否・入替え対象と全判断日・寄付実行・年次月次とDD回復を照合した。',
        'all_conditions.csv16、ranking_with_all_country.csv20、annual_wealth.csv70、monthly_returns.csv840、drawdown_periods.csv、paired_comparisons.csv、missed_and_avoided.csv、rotation_outcomes.csv。cases/新規12、source列に基準4。各ケースrotation_decisions.csv・rotation_orders.csv・rotation_executions.csvに全条件判断・予約・実約定。daily_liquidation/・holdings/・purchase_audits/・admission_checks/・trade_comparison/、会計集計証跡・固定入力コードと完了証跡を保存。',
        '⑤未使用期間の確認は後続の具体化と開始承認を要する。今回⑤の運用試算や価格取得はしていない。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    write_json(OUTPUT/'independent-review.json',dict(status='passed',cases=16,annual=70,monthly=840))
    state['status']='reviewed_findings_pending';write_json(OUTPUT/'run.json',state);print('16比較の最終集計照合完了',flush=True)

if __name__=='__main__':run()
