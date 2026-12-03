import unittest
import pandas as pd
from test_general_margin import inputs
from stock_screener.capital_tax import settlement_sessions
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.cash_allocation import AllocationPlan
from stock_screener.finite_capital import FiniteCapitalConfig
from scripts.review_cash_allocation import replay
from scripts.review_holding_rotation import audit_rotation
from scripts.finalize_cash_allocation_search import admission_audit

def data(minimum=20):
    calendar=settlement_sessions();d=calendar[calendar>='2021-01-04'][:85]
    m,f,a,d=inputs({'A':400.,'B':600.},days=d)
    f['B'].buy_signal=False;f['B'].loc[d[minimum+1],'buy_signal']=True
    m['A'].loc[d[2]:,['Open','High','Low','Close']]=380.
    return m,f,a,d

def execute(parts,minimum=20,initial=110_000.):
    m,f,a,d=parts;ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
    cfg=FiniteCapitalConfig(initial_cash=initial,purchase_budget=1e5,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
    r=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=AllocationPlan(),rotation_min_sessions=minimum)
    curve,held,buys,checks=replay(r,ctx);outcomes,audit=audit_rotation(r,ctx,held)
    planned={date:g.to_dict('records') for date,g in r['planned_orders'].groupby('effective_from')}
    admission_audit(r,planned,m,a,d)
    return r,ctx,outcomes

class RotationTests(unittest.TestCase):
    def test_age_boundary_and_actual_cash_reuse(self):
        for n in [20,40,60]:
            parts=data(n);r,c,o=execute(parts,n)
            self.assertEqual(r['rotation_orders'].signal_date.iloc[0],c.days[n+1])
            self.assertEqual(r['trades'].exit_date.iloc[0],c.days[n+2])
            self.assertEqual(r['events'].query("kind=='buy'").ticker.tolist(),['A','B'])
            self.assertEqual(o[0]['same_day_buys'],1)
    def test_existing_exit_has_priority(self):
        parts=data();parts[1]['A'].loc[parts[3][21],'sell_signal']=True
        r,c,o=execute(parts);self.assertTrue(r['rotation_orders'].empty);self.assertEqual(r['trades'].exit_reason.iloc[0],'opposite_signal')
    def test_cash_not_insufficient_no_rotation(self):
        r,c,o=execute(data(),initial=200_000.);self.assertTrue(r['rotation_orders'].empty)
    def test_still_buy_signal_not_rotated(self):
        parts=data();parts[1]['A'].loc[parts[3][21],'buy_signal']=True
        r,c,o=execute(parts);self.assertTrue(r['rotation_orders'].empty)
    def test_single_sale_cannot_fund_full_budget(self):
        r,c,o=execute(data(),initial=100_000.);self.assertTrue(r['rotation_orders'].empty)
    def test_open_gap_can_leave_sale_only(self):
        parts=data();parts[0]['B'].loc[parts[3][22]:,['Open','High','Low','Close']]=3000.
        r,c,o=execute(parts);self.assertTrue(o[0]['sale_only'])
        self.assertTrue(r['rejections'].reason.eq('open_price_exceeds_order_budget').any())
    def test_untradable_sale_carries_to_first_valid_open(self):
        parts=data();d=parts[3];parts[0]['A'].loc[d[22],'CanBuy']=False
        parts[1]['B'].loc[d[22],'buy_signal']=True
        r,c,o=execute(parts);self.assertEqual(o[0]['execution_date'],d[23]);self.assertEqual(len(r['rotation_orders']),1)
    def test_gap_stop_prioritizes_over_rotation(self):
        parts=data();d=parts[3];parts[0]['A'].loc[d[22]:,['Open','High','Low','Close']]=350.
        r,c,o=execute(parts);self.assertEqual(r['trades'].exit_reason.iloc[0],'gap_stop');self.assertEqual(o[0]['exit_reason'],'gap_stop')
    def test_s_share_rotation_and_existing_stop_priority(self):
        for hit_stop in [False,True]:
            parts=data();m,f,a,d=parts
            m['A'].loc[d[:2],['Open','High','Low','Close']]=2000.
            m['A'].loc[d[2]:,['Open','High','Low','Close']]=1900.
            if hit_stop:m['A'].loc[d[21],'Low']=1800.
            r,c,o=execute(parts)
            if hit_stop:
                self.assertTrue(r['rotation_orders'].empty);self.assertEqual(r['trades'].exit_reason.iloc[0],'S_next_open_stop')
            else:
                self.assertEqual(r['trades'].exit_order_type.iloc[0],'S');self.assertEqual(o[0]['execution_date'],d[22])
    def test_worst_loss_chosen_from_multiple_eligible_holdings(self):
        parts=data();m,f,a,d=parts
        m['C']=m['B'].copy();f['C']=f['B'].copy();a['C']={}
        f['B'].buy_signal=False;f['B'].loc[d[0],'buy_signal']=True
        m['B'].loc[d[2]:,['Open','High','Low','Close']]=580.
        r,c,o=execute(parts,initial=180_000.)
        self.assertEqual(r['rotation_orders'].ticker.iloc[0],'A')

if __name__=='__main__':unittest.main()
