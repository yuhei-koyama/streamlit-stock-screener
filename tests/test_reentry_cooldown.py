import unittest
import pandas as pd
from test_general_margin import inputs
from stock_screener.reentry_cooldown import ReentryCooldown,cooldown_settings
from stock_screener.cash_allocation import AllocationPlan
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import FiniteCapitalConfig
from scripts.review_cash_allocation import replay
from scripts.review_reentry_cooldown import audit_cooldown
from stock_screener.capital_tax import settlement_sessions

def run_data(price=400.,reason='opposite',mode='all_exits',wait=3):
    days=settlement_sessions();d=days[days>='2021-01-04'][:20];m,f,a,d=inputs({'A':price},days=d)
    f['A'].buy_signal=True
    if reason=='opposite':f['A'].loc[d[2],'sell_signal']=True
    else:m['A'].loc[d[2],'Low']=price*.8
    ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
    cfg=FiniteCapitalConfig(initial_cash=1e6,purchase_budget=1e5,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
    r=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=AllocationPlan(),reentry_cooldown=ReentryCooldown(wait,mode))
    curve,held,buys,checks=replay(r,ctx)
    audit_cooldown(r,ctx,held)
    return r,ctx

class CooldownTests(unittest.TestCase):
    def test_six_new_settings(self):self.assertEqual(len(cooldown_settings()),7)
    def test_exit_day_zero_and_boundary(self):
        for wait in [3,5,10]:
            r,c=run_data(wait=wait);u=r['cooldown_updates'].iloc[0]
            sale=c.days.get_loc(u.date);buys=r['events'].query("kind=='buy'")
            self.assertEqual(buys.date.iloc[1],c.days[sale+wait+1])
            self.assertEqual(u.resume_signal_date,c.days[sale+wait])
            self.assertEqual(len(r['cooldown_skips']),wait)
    def test_stop_only_does_not_delay_opposite(self):
        r,c=run_data(mode='stops_only');self.assertTrue(r['cooldown_updates'].empty)
        self.assertEqual(r['events'].query("kind=='buy'").date.iloc[1],c.days[4])
    def test_s_share_uses_actual_sale_day(self):
        r,c=run_data(price=2000.,reason='stop',mode='stops_only')
        t=r['trades'].iloc[0];u=r['cooldown_updates'].iloc[0]
        self.assertEqual(t.trigger_date,c.days[2]);self.assertEqual(u.date,c.days[3])
        self.assertEqual(r['events'].query("kind=='buy'").date.iloc[1],c.days[7])
    def test_lot_stop_uses_same_day_sale(self):
        r,c=run_data(reason='stop',mode='stops_only');self.assertEqual(r['cooldown_updates'].date.iloc[0],c.days[2])
    def test_invalid_wait_and_mode(self):
        for args in [(0,'all_exits'),(True,'all_exits'),(3,'loss')]:
            with self.assertRaises(ValueError):ReentryCooldown(*args)

if __name__=='__main__':unittest.main()
