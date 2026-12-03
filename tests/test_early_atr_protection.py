from dataclasses import asdict
import unittest

import numpy as np
import pandas as pd

from stock_screener.finite_capital import FiniteCapitalConfig
from stock_screener.ratchet import update_early_protection, update_atr_protection
from stock_screener.whole_share_backtest import compile_context, compile_trailing_atr, run_whole_share_backtest
from stock_screener.backtest_signals import STRATEGIES
from scripts.run_whole_share_comparison import verify_result
import test_whole_share_backtest


class EarlyATRTests(unittest.TestCase):
    def test_any_rise_is_strict_and_floor_modes_differ(self):
        for mode in ('entry','cost'):
            pos=dict(entry_price=100.,entry_cost=100.,quantity=1.,stop=92.)
            self.assertFalse(update_early_protection(pos,100.,0.,mode,0.,.0005))
            self.assertTrue(update_early_protection(pos,100.01,0.,mode,0.,.0005))
            expected=100. if mode=='entry' else 100./.9995
            self.assertAlmostEqual(pos['stop'],expected)
            self.assertFalse(update_early_protection(pos,99.,0.,mode,0.,.0005))
            self.assertAlmostEqual(pos['stop'],expected)

    def test_atr_missing_retains_stop_then_activates(self):
        pos=dict(entry_price=100.,entry_cost=100.,quantity=1.,stop=92.)
        self.assertFalse(update_atr_protection(pos,108.,np.nan,.08,2.,0.,0.))
        self.assertEqual(pos['stop'],92.)
        self.assertNotIn('protection_active',pos)
        self.assertTrue(update_atr_protection(pos,106.,2.,.08,2.,0.,0.))
        self.assertEqual(pos['stop'],104.)
        self.assertFalse(update_atr_protection(pos,105.,3.,.08,2.,0.,0.))
        self.assertEqual(pos['stop'],104.)

    def data(self,price=1000.):
        return test_whole_share_backtest.WholeShareTests().inputs(price=price)

    def run_case(self,data,policy,atr=None,**settings):
        execution,flags,actions,days=data
        ctx=compile_context(execution,flags,actions,days,STRATEGIES[0])
        if atr is not None:
            ctx.trailing_atr={'1111.T':np.asarray(atr,float)}
        cfg=FiniteCapitalConfig(start=str(days[0].date()),end=str(days[-1].date()),
            initial_cash=1_000_000,purchase_budget=100_000,commission=0.,slippage=0.,**settings)
        result=run_whole_share_backtest(ctx,cfg,policy)
        verify_result(result,ctx)
        return result

    def test_h_next_day_and_activation_date(self):
        data=self.data()
        frame,days=data[0]['1111.T'],data[3]
        frame.loc[days[1],['Open','High','Low','Close']]=[1000.,1010.,990.,1010.]
        frame.loc[days[2]:,['Open','High','Low','Close']]=990.
        result=self.run_case(data,'H',early_floor='entry')
        row=result['trades'].iloc[0]
        self.assertEqual(row.protection_date,days[1])
        self.assertEqual(row.exit_date,days[2])
        self.assertEqual(row.sessions_after_protection,1)
        self.assertEqual(row.exit_price,990.)

    def test_i_b_switch_and_next_day_application(self):
        data=self.data()
        frame,days=data[0]['1111.T'],data[3]
        frame.loc[days[1],['Open','High','Low','Close']]=[1000.,1080.,990.,1080.]
        frame.loc[days[2]:,['Open','High','Low','Close']]=1060.
        result=self.run_case(data,'I',atr=[np.nan,2.,2.,2.,2.],atr_trailing_multiple=2.)
        self.assertEqual(result['trades'].iloc[0].exit_date,days[2])
        self.assertEqual(result['trades'].iloc[0].exit_price,1060.)
        data=self.data()
        data[1]['1111.T'].loc[data[3][1],'sell_signal']=True
        self.assertTrue(self.run_case(data,'I',atr=np.ones(5)).get('trades').empty)
        self.assertEqual(self.run_case(data,'I',atr=np.ones(5),atr_trailing_with_b=True)['trades'].iloc[0].exit_reason,'opposite_signal')

    def test_s_share_keeps_next_open_delay(self):
        data=self.data(price=2000.)
        frame,days=data[0]['1111.T'],data[3]
        frame.loc[days[1],['Open','High','Low','Close']]=[2000.,2020.,1990.,2020.]
        frame.loc[days[2],['Open','High','Low','Close']]=[2020.,2020.,1990.,2000.]
        frame.loc[days[3]:,['Open','High','Low','Close']]=1900.
        row=self.run_case(data,'H',early_floor='entry')['trades'].iloc[0]
        self.assertEqual(row.trigger_date,days[2])
        self.assertEqual(row.exit_date,days[3])
        self.assertEqual(row.sessions_after_protection,2)

    def test_atr_split_units_gap_reset_and_future_invariance(self):
        days=pd.bdate_range('2021-01-04',periods=32)
        frame=pd.DataFrame(dict(Open=1000.,High=1020.,Low=980.,Close=1000.,Volume=1000.,CanBuy=True),index=days)
        frame.loc[days[13]:,['Open','High','Low','Close']]/=2
        actions={'1111.T':{13:(2.,0.)}}
        actual=compile_trailing_atr({'1111.T':frame},actions,days)['1111.T']
        self.assertTrue(np.isnan(actual[12]))
        self.assertEqual(actual[13],20.)
        frame.loc[days[14],'Volume']=0.
        reset=compile_trailing_atr({'1111.T':frame},actions,days)['1111.T']
        self.assertTrue(np.isnan(reset[27]))
        self.assertEqual(reset[28],20.)
        frame.loc[days[-1],'High']=5000.
        changed=compile_trailing_atr({'1111.T':frame},actions,days)['1111.T']
        np.testing.assert_equal(reset[:-1],changed[:-1])

    def test_i_requires_atr_and_invalid_settings_fail(self):
        with self.assertRaises(ValueError):
            self.run_case(self.data(),'I')
        for args in (dict(early_trigger=.03),dict(early_floor='unknown'),dict(atr_trailing_multiple=4.)):
            with self.assertRaises(ValueError):
                FiniteCapitalConfig(**args)


if __name__=='__main__':
    unittest.main()
