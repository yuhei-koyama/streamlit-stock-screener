import unittest
import numpy as np
import pandas as pd
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import FiniteCapitalConfig
from stock_screener.concentration_market_risk import market_gate,settings,replay


class ConcentrationTests(unittest.TestCase):
    def fixture(self):
        d=pd.bdate_range('2021-01-04',periods=5)
        f=pd.DataFrame(dict(Open=500.,High=500.,Low=500.,Close=500.,Volume=1000.,CanBuy=True),index=d)
        f.loc[d[2]:,['Open','High','Low','Close']]=3000.
        flags=pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=d)
        flags.loc[d[0],'buy_signal']=True
        return d,f,flags,{}

    def execute(self,data,cap=.15):
        d,f,flags,a=data
        ctx=compile_context({'X':f},{'X':flags},{'X':a},d,'lbr_anti_310_adaptation_v1')
        cfg=FiniteCapitalConfig(initial_cash=1_000_000,purchase_budget=100_000,commission=0.,
            slippage=0.,initial_stop=.08,tax_rate=.20315)
        r=run_whole_share_backtest(ctx,cfg,'B',concentration_limit=cap)
        replay(r,ctx)
        return r

    def test_32_case_plan(self):
        self.assertEqual(len(settings()),8)
        self.assertEqual(len({x['setting_id'] for x in settings()}),8)

    def test_partial_is_next_open_with_proportional_basis(self):
        data=self.fixture(); d=data[0]; r=self.execute(data)
        p=r['events'].query("kind=='partial_sell'").iloc[0]
        self.assertEqual(p.date,d[3]); self.assertEqual(p.quantity,38)
        self.assertAlmostEqual(p.basis,19000.)
        self.assertTrue((r['trades'].exit_reason=='concentration_trim').all())
        self.assertAlmostEqual(r['positions'].entry_cost.iloc[0],r['positions'].quantity.iloc[0]*500)
        self.assertAlmostEqual(r['positions'].stop.iloc[0],460)

    def test_full_gap_stop_wins_over_queued_partial(self):
        data=self.fixture(); d,f,_,_=data
        f.loc[d[3]:,['Open','High','Low','Close']]=400.
        r=self.execute(data)
        self.assertFalse(r['events'].kind.eq('partial_sell').any())
        self.assertEqual(r['trades'].exit_reason.iloc[0],'gap_stop')
        self.assertTrue(r['trim_orders'].status.eq('cancelled_full_exit').any())

    def test_full_anti_signal_prevents_partial_queue(self):
        data=self.fixture(); data[2].loc[data[0][2],'sell_signal']=True
        r=self.execute(data)
        self.assertFalse(r['events'].kind.eq('partial_sell').any())
        self.assertEqual(r['trades'].exit_reason.iloc[0],'opposite_signal')

    def test_queued_quantity_scales_with_split(self):
        data=self.fixture(); d,f,_,a=data
        a[3]=(2.,0.); f.loc[d[3]:,['Open','High','Low','Close']]=1500.
        r=self.execute(data)
        p=r['events'].query("kind=='partial_sell'").iloc[0]
        self.assertEqual(p.quantity,76); self.assertAlmostEqual(p.basis,19000)
        self.assertAlmostEqual(r['positions'].stop.iloc[0],230)

    def test_untradable_open_carries_fixed_quantity(self):
        data=self.fixture(); d,f,_,_=data
        f.loc[d[3],'Volume']=0
        r=self.execute(data)
        p=r['events'].query("kind=='partial_sell'").iloc[0]
        self.assertEqual(p.date,d[4]); self.assertEqual(p.quantity,38)

    def test_future_open_does_not_change_previous_order(self):
        first=self.fixture(); second=self.fixture()
        second[1].loc[second[0][3]:,['Open','High','Low','Close']]=6000
        a,b=self.execute(first),self.execute(second)
        qa=a['trim_orders'].query("status=='scheduled'").iloc[0]
        qb=b['trim_orders'].query("status=='scheduled'").iloc[0]
        self.assertEqual(qa.quantity,qb.quantity)
        self.assertEqual(qa.signal_date,qb.signal_date)

    def test_distributed_dividends_are_not_counted_twice(self):
        data=self.fixture(); data[3][2]=(1.,10.)
        r=self.execute(data)
        self.assertAlmostEqual(r['trades'].net_dividends.sum()+r['positions'].net_dividends.sum(),
                               r['dividends'].net.sum())

    def test_last_close_schedules_without_terminal_execution(self):
        data=self.fixture(); f=data[1]; d=data[0]
        f.loc[d[2]:,['Open','High','Low','Close']]=500
        f.loc[d[-1],['High','Close']]=3000
        r=self.execute(data)
        self.assertTrue(r['trades'].empty)
        self.assertEqual(r['trim_orders'].status.iloc[0],'terminal_pending')

    def test_gate_uses_history_and_equality_is_allowed(self):
        d=pd.bdate_range('2021-01-04',periods=5)
        a=pd.Series([100.,100,100,90,500],index=d)
        gate=market_gate(a,d,3)
        self.assertFalse(gate.allowed.iloc[1]); self.assertTrue(gate.allowed.iloc[2])
        self.assertFalse(gate.allowed.iloc[3])
        changed=a.copy(); changed.iloc[-1]=1
        pd.testing.assert_frame_equal(gate.iloc[:-1],market_gate(changed,d,3).iloc[:-1])
        a.iloc[1]=np.nan
        self.assertFalse(market_gate(a,d,3).allowed.iloc[3])


if __name__=='__main__': unittest.main()
