import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
from stock_screener.cash_allocation import AllocationPlan,allocation_quantity,allocation_settings,momentum_scores,rank_candidates
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import FiniteCapitalConfig
from test_general_margin import inputs


def execute(data,plan,initial=1_000_000.,candidates=None):
    m,f,a,d=data
    ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
    if candidates is not None: ctx=replace(ctx,candidates=candidates)
    cfg=FiniteCapitalConfig(initial_cash=initial,purchase_budget=100_000,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
    return run_whole_share_backtest(ctx,cfg,'B',allocation_plan=plan)


class AllocationTests(unittest.TestCase):
    def test_plan_has_12_settings(self):
        s=allocation_settings()
        self.assertEqual(len(s),12)
        self.assertEqual(len({x['setting_id'] for x in s}),12)

    def test_whole_lots_and_s_shares_are_not_mixed(self):
        self.assertEqual(allocation_quantity(500,100_000,False),200)
        self.assertEqual(allocation_quantity(600,100_000,False),100)
        self.assertEqual(allocation_quantity(2000,100_000,False),50)
        self.assertEqual(allocation_quantity(500,100_000,True),100)
        self.assertEqual(allocation_quantity(np.nan,100_000,False),0)

    def test_uncapped_entry_is_lot_and_initial_stop_intraday(self):
        data=inputs(); d=data[3]; data[0]['A'].loc[d[2],'Low']=400.
        r=execute(data,AllocationPlan(cap_100=False))
        t=r['trades'].iloc[0]
        self.assertEqual(t.entry_quantity,100) # 200株はスリッページ込みで枠を超え、100株へ切下げ。
        self.assertEqual(t.exit_order_type,'lot')
        self.assertEqual(t.exit_date,d[2])
        data=inputs({'A':400.}); data[0]['A'].loc[data[3][2],'Low']=300
        r=execute(data,AllocationPlan(cap_100=False))
        self.assertEqual(r['trades'].entry_quantity.iloc[0],200)
        self.assertEqual(r['trades'].exit_reason.iloc[0],'stop')

    def test_dynamic_budget_is_signal_close_nav_not_next_open(self):
        data=inputs({'A':500.,'B':1000.}); m,f,a,d=data
        f['B'].buy_signal=False; f['B'].loc[d[2],'buy_signal']=True
        m['A'].loc[d[2]:,['Open','High','Low','Close']]=1000
        r=execute(data,AllocationPlan(mode='nav_fraction'))
        order=r['planned_orders'].query("ticker=='B'").iloc[0]
        self.assertEqual(order.signal_date,d[2])
        self.assertAlmostEqual(order.budget,r['daily'].at[d[2],'nav']*.1)
        self.assertAlmostEqual(order.quantity,100)
        m['B'].loc[d[3]:,['Open','High','Low','Close']]=2000
        changed=execute(data,AllocationPlan(mode='nav_fraction'))
        old=r['planned_orders'].query("ticker=='B'").iloc[0]
        new=changed['planned_orders'].query("ticker=='B'").iloc[0]
        self.assertEqual(old.quantity,new.quantity); self.assertEqual(old.budget,new.budget)
        self.assertTrue(changed['rejections'].reason.eq('open_price_exceeds_order_budget').any())

    def test_cash_shortage_requires_full_budget_as_before(self):
        r=execute(inputs({'A':100.}),AllocationPlan(fixed_budget=200_000),initial=150_000)
        self.assertTrue(r['positions'].empty)
        self.assertEqual(r['rejections'].reason.iloc[0],'insufficient_cash')

    def test_actual_candidate_priority_controls_funding(self):
        data=inputs({'A':900.,'B':900.})
        a=execute(data,AllocationPlan(),initial=120_000)
        b=execute(data,AllocationPlan(),initial=120_000,candidates={0:['B','A']})
        self.assertEqual(a['positions'].ticker.iloc[0],'A')
        self.assertEqual(b['positions'].ticker.iloc[0],'B')

    def test_rank_missing_last_and_tie_by_code(self):
        ranked,details=rank_candidates({0:['C','B','A','D']},{'A':np.array([.2]),'B':np.array([.2]),'C':np.array([np.nan]),'D':np.array([-.1])})
        self.assertEqual(ranked[0],['A','B','D','C'])
        self.assertFalse(details.score_available.iloc[-1])

    def test_score_has_20_session_lag_and_no_future_prices(self):
        d=pd.bdate_range('2020-01-06',periods=25)
        prices={'A':pd.DataFrame({'Close':np.arange(100.,125.)},index=d)}
        s=momentum_scores(prices,d,d)['A']
        self.assertTrue(np.isnan(s[19])); self.assertAlmostEqual(s[20],.2)
        prices['A'].iloc[-1,0]=999.
        t=momentum_scores(prices,d,d)['A']
        np.testing.assert_equal(s[:-1],t[:-1])


if __name__=='__main__': unittest.main()
