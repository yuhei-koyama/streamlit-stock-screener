"""入替えの資産差を共通・新規・見送りと税費用に接続する。"""
from pathlib import Path
import sys
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_holding_rotation import OUTPUT,write_json
from scripts.run_exit_ef_comparison import load_case
from scripts.run_concentration_market_risk import trade_economics
from scripts.review_cash_allocation import checked
from stock_screener.exploratory_data import digest

def run():
    s=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');bridges=[];sales=[];only=[];checks=[];stocks=[]
    for period,g in s.groupby('period'):
        base=g[g.setting_id.eq('baseline')].iloc[0];old=load_case(REPO/base.source);a=trade_economics(old)
        for r in g[g.setting_id.ne('baseline')].itertuples():
            result=load_case(REPO/r.source);b=trade_economics(result)
            joined=pd.concat([a.rename('old'),b.rename('new')],axis=1)
            common=joined.dropna();new=joined[joined.old.isna()];omitted=joined[joined.new.isna()]
            common_change=(common.new-common.old).sum();new_pnl=new.new.sum();omitted_effect=-omitted.old.sum()
            economic=common_change+new_pnl+omitted_effect;tax=r.total_capital_tax-base.total_capital_tax;cost=r.terminal_sale_cost-base.terminal_sale_cost
            checked(economic-tax-cost,r.liquidation_nav-base.liquidation_nav)
            ticker=joined.index.to_series().str.split(':').str[0]
            stock_delta=(joined.new.fillna(0)-joined.old.fillna(0)).groupby(ticker).sum()
            checked(stock_delta.sum(),economic)
            stocks.extend(dict(case_id=r.case_id,ticker=t,economic_pnl_difference=v) for t,v in stock_delta.items())
            bridges.append(dict(case_id=r.case_id,common_change=common_change,new_purchase_pnl=new_pnl,omitted_purchase_effect=omitted_effect,
                economic_difference=economic,tax_difference=tax,terminal_cost_difference=cost,wealth_difference=r.liquidation_nav-base.liquidation_nav,checked=True))
            for e in result['rotation_executions'].itertuples():
                sales.append(dict(case_id=r.case_id,trade_id=e.trade_id,ticker=e.ticker,date=e.date,reason=e.reason,
                    actual_economic_pnl=b.get(e.trade_id),baseline_economic_pnl=a.get(e.trade_id),common_purchase=e.trade_id in a.index))
            outcomes=pd.read_csv(OUTPUT/'rotation_outcomes.csv');bad=outcomes[outcomes.case_id.eq(r.case_id)&outcomes.sale_only.eq(True)]
            for o in bad.itertuples():
                date=pd.Timestamp(o.execution_date);reject=result['rejections'];group=reject[reject.date.eq(date)]
                only.append(dict(case_id=r.case_id,date=date,ticker=o.ticker,cash_after_sale=o.cash_after,
                    rejections=len(group),insufficient_cash=int(group.reason.eq('insufficient_cash').sum()),not_tradable=int(group.reason.eq('not_tradable').sum()),
                    no_same_day_buys=True))
            checks.append(dict(case_id=r.case_id,decision_days=len(result['rotation_decisions']),reservations=len(result['rotation_orders']),executions=len(result['rotation_executions'])))
    for name,frame in [('wealth_difference_bridge',pd.DataFrame(bridges)),('rotation_trade_comparison',pd.DataFrame(sales)),('sale_only_details',pd.DataFrame(only)),('rotation_checks',pd.DataFrame(checks)),('stock_contribution_difference',pd.DataFrame(stocks))]:frame.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'effects-review.json',dict(status='passed',wealth_bridges=len(bridges),decision_days=sum(r['decision_days'] for r in checks),rotation_executions=len(sales),sale_only_cases=len(only),code_sha256=digest(Path(__file__))))
    (OUTPUT/'code/scripts'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('12資産差の会計接続・入替え明細照合完了',flush=True)

if __name__=='__main__':run()
