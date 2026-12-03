"""待機見送りの従来採否と資産差の税費用接続を照合する。"""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_reentry_cooldown import OUTPUT,write_json
from scripts.run_exit_ef_comparison import load_case
from scripts.run_fixed_profit_capital import assert_financial_tables_equal
from scripts.run_concentration_market_risk import trade_economics
from scripts.review_cash_allocation import checked
from stock_screener.exploratory_data import digest

def run():
    s=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');proof=[];blocked=[];parities=[]
    for period,g in s.groupby('period'):
        base=g[g.setting_id.eq('baseline')].iloc[0];old=load_case(REPO/base.source);old_econ=trade_economics(old)
        old_buys={(r.date,r.ticker) for r in old['events'].query("kind=='buy'").itertuples()}
        old_reject={(r.date,r.ticker):r.reason for r in old['rejections'].itertuples()}
        for r in g[g.setting_id.ne('baseline')].itertuples():
            result=load_case(REPO/r.source);econ=trade_economics(result)
            joined=pd.concat([old_econ.rename('old'),econ.rename('new')],axis=1).fillna(0.)
            economic=float((joined.new-joined.old).sum());tax=float(r.total_capital_tax-base.total_capital_tax);cost=float(r.terminal_sale_cost-base.terminal_sale_cost)
            checked(economic-tax-cost,r.liquidation_nav-base.liquidation_nav)
            proof.append(dict(case_id=r.case_id,economic_pnl_difference=economic,tax_difference=tax,terminal_cost_difference=cost,wealth_difference=r.liquidation_nav-base.liquidation_nav,checked=True))
            for b in result['cooldown_skips'].itertuples():
                key=(b.effective_from,b.ticker)
                previous='buy' if key in old_buys else old_reject.get(key,'前回は保有中等で注文なし')
                blocked.append(dict(case_id=r.case_id,signal_date=b.signal_date,effective_from=b.effective_from,ticker=b.ticker,baseline_disposition=previous))
            if np.isclose(r.liquidation_nav,base.liquidation_nav,rtol=0,atol=1e-6):
                names=['daily','trades','positions','events','dividends','tax_events','terminal_sales','terminal_tax_events','order_updates']
                normalized={n:result[n].reindex(columns=old[n].columns) for n in names}
                tables=assert_financial_tables_equal(normalized,old)
                parities.append(dict(case_id=r.case_id,tables=tables))
    pd.DataFrame(proof).to_csv(OUTPUT/'wealth_difference_bridge.csv',index=False,float_format='%.17g')
    pd.DataFrame(blocked).to_csv(OUTPUT/'cooldown_baseline_disposition.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'unchanged_financial_tables.json',parities)
    write_json(OUTPUT/'effects-review.json',dict(status='passed',wealth_bridges=len(proof),blocked_signal_comparisons=len(blocked),identical_financial_cases=len(parities),code_sha256=digest(Path(__file__))))
    target=OUTPUT/'code/scripts'/Path(__file__).name;target.write_bytes(Path(__file__).read_bytes())
    print('24資産差接続・待機見送りの従来採否・不変金融表を確認',flush=True)

if __name__=='__main__':run()
