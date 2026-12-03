import unittest

import numpy as np
import pandas as pd

from stock_screener.and_swing import compose_and_flags,slice_actions,swing_settings,stop_followup
from stock_screener.linda_versions import ANTI_310
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import FiniteCapitalConfig
from scripts.run_whole_share_comparison import verify_result


class AndSwingTests(unittest.TestCase):
    def fixture(self,price=1000.):
        days = pd.date_range('2021-01-04',periods=5,freq='B')
        anti = pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=days)
        rsi = pd.DataFrame(dict(ready=True,buy_signal=False,rsi=5.),index=days)
        anti.loc[days[0],'buy_signal'] = rsi.loc[days[0],'buy_signal'] = True
        rsi.loc[days[2]:,'rsi'] = 60.
        anti.loc[days[3],'sell_signal'] = True
        prices = pd.DataFrame(dict(Open=price,High=price,Low=price,Close=price,Volume=1000.,CanBuy=True),index=days)
        return days,anti,rsi,prices

    def execute(self,mode,price=1000.,stop_day=False):
        days,a,r,p = self.fixture(price)
        if stop_day:
            p.loc[days[2],['Open','High','Low','Close']] = [price,price,price*.85,price*.95]
            p.loc[days[3]:,['Open','High','Low','Close']] = price*.9
        flags = compose_and_flags(a,r,ANTI_310,mode)
        strategy = flags.strategy_id.iloc[0]
        ctx = compile_context({'X':p},{'X':flags},{'X':{}},days,strategy)
        cfg = FiniteCapitalConfig(start=str(days[0].date()),end=str(days[-1].date()),
            initial_cash=1e6,purchase_budget=1e5,commission=0.,slippage=0.,initial_stop=.08,tax_rate=.20315)
        result = run_whole_share_backtest(ctx,cfg,'B')
        verify_result(result,ctx)
        return result,ctx

    def test_seven_settings(self):
        plan = swing_settings()
        self.assertEqual(len(plan),7)
        self.assertEqual(sum(x['kind']=='and' for x in plan),4)

    def test_exit_modes_wait_for_different_signals(self):
        first,ctx = self.execute('first_signal')
        anti,_ = self.execute('anti_only')
        self.assertEqual(first['trades'].exit_date.iloc[0],ctx.days[3])
        self.assertEqual(anti['trades'].exit_date.iloc[0],ctx.days[4])

    def test_buy_requires_both_ready_but_first_exit_can_use_one(self):
        _,a,r,_ = self.fixture()
        a.loc[a.index[2],'ready'] = False
        f = compose_and_flags(a,r,ANTI_310,'first_signal')
        g = compose_and_flags(a,r,ANTI_310,'anti_only')
        self.assertTrue(f.sell_signal.iloc[2])
        self.assertFalse(g.sell_signal.iloc[2])
        r.loc[r.index[0],'ready'] = False
        self.assertFalse(compose_and_flags(a,r,ANTI_310,'first_signal').buy_signal.iloc[0])

    def test_existing_lot_stop_precedes_close_signal(self):
        result,ctx = self.execute('first_signal',stop_day=True)
        self.assertEqual(result['trades'].exit_date.iloc[0],ctx.days[2])
        self.assertEqual(result['trades'].exit_reason.iloc[0],'stop')
        self.assertAlmostEqual(result['trades'].exit_price.iloc[0],920.)

    def test_s_stop_is_queued_before_rsi_exit_and_can_gap(self):
        result,ctx = self.execute('first_signal',price=2000.,stop_day=True)
        self.assertEqual(result['trades'].exit_date.iloc[0],ctx.days[3])
        self.assertEqual(result['trades'].trigger_date.iloc[0],ctx.days[2])
        self.assertIn('stop',result['trades'].exit_reason.iloc[0])
        self.assertAlmostEqual(result['trades'].exit_price.iloc[0],1800.)

    def test_actions_are_remapped_by_date_not_old_position(self):
        days,_,_,_ = self.fixture()
        events = {'X':{0:(1.,3.),3:(2.,1.),4:(1.,2.)}}
        self.assertEqual(slice_actions(events,days,days[2:]),{'X':{1:(2.,1.),2:(1.,2.)}})

    def test_flags_do_not_see_future_rows(self):
        _,a,r,_ = self.fixture()
        pd.testing.assert_frame_equal(compose_and_flags(a,r,ANTI_310,'first_signal').iloc[:3],
            compose_and_flags(a.iloc[:3],r.iloc[:3],ANTI_310,'first_signal'))

    def test_stop_followup_is_censored_at_period_end(self):
        result,ctx = self.execute('first_signal',stop_day=True)
        rows = stop_followup(result,ctx,(1,20))
        self.assertEqual(rows.quality.tolist(),['complete_path','future_period_short'])
        self.assertAlmostEqual(rows.forward_return.iloc[0],900/920-1)


if __name__=='__main__':
    unittest.main()
