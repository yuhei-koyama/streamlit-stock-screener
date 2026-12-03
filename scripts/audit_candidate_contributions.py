"""銘柄別損益と利益集中を、現金フローと課税後清算額へ接続する。"""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_candidate_priority_search import OUTPUT,write_json
from scripts.run_exit_ef_comparison import load_case
from scripts.review_cash_allocation import checked
from stock_screener.exploratory_data import digest

def run():
    s=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip')
    concentration=pd.read_csv(OUTPUT/'contribution_concentration.csv',float_precision='round_trip')
    bridges=[]
    for r in s.itertuples():
        result=load_case(REPO/r.source);flows={}
        for e in result['events'].itertuples():
            if e.kind in ['buy','sell','fraction_cash','dividend']:flows[e.ticker]=flows.get(e.ticker,0.)+e.amount
        for h in result['positions'].itertuples():flows[h.ticker]=flows.get(h.ticker,0.)+h.market_value
        saved=pd.read_csv(OUTPUT/'trade_contributions'/f'{r.case_id}.csv',index_col=0,float_precision='round_trip').iloc[:,0]
        direct=pd.Series(flows).reindex(saved.index);checked(direct,saved)
        if set(flows)!=set(saved.index):raise ArithmeticError('銘柄寄与の集合不一致')
        checked(direct.sum()-r.total_capital_tax-r.terminal_sale_cost,r.liquidation_nav-1e6)
        positive=direct.clip(lower=0).sort_values(ascending=False);total=positive.sum()
        c=concentration[concentration.case_id.eq(r.case_id)].iloc[0]
        checked([positive.iloc[0]/total,positive.head(3).sum()/total],[c.top1_profit_share,c.top3_profit_share])
        if direct.idxmax()!=c.top_ticker:raise ArithmeticError('首位寄与銘柄不一致')
        checked(direct.max(),c.top_pnl)
        bridges.append(dict(case_id=r.case_id,economic_pnl=direct.sum(),capital_tax=r.total_capital_tax,
            terminal_cost=r.terminal_sale_cost,aftertax_gain=r.liquidation_nav-1e6,checked=True))
    pd.DataFrame(bridges).to_csv(OUTPUT/'contribution_wealth_bridge.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'contribution-review.json',dict(status='passed',cases=len(bridges),code_sha256=digest(Path(__file__))))
    target=OUTPUT/'code/scripts'/Path(__file__).name;target.write_bytes(Path(__file__).read_bytes())
    print('銘柄寄与・利益集中・課税後清算92接続成功',flush=True)

if __name__=='__main__':run()
