import unittest

import pandas as pd

from stock_screener.backtest_signals import STRATEGIES
from stock_screener.fixed_profit import fixed_profit_settings
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import FiniteCapitalConfig
from scripts.run_whole_share_comparison import verify_result


class FixedProfitTests(unittest.TestCase):
    def fixture(self,price=1000.):
        days = pd.bdate_range('2021-01-04',periods=5)
        f = pd.DataFrame(dict(Open=price,High=price,Low=price,Close=price,Volume=1000.,CanBuy=True),index=days)
        flags = pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=days)
        flags.loc[days[0],'buy_signal'] = True
        return days,f,flags

    def execute(self,f,flags,profit=.08,with_signal=False,actions=None):
        days = f.index
        ctx = compile_context({'X':f},{'X':flags},{'X':actions or {}},days,STRATEGIES[1])
        cfg = FiniteCapitalConfig(start=str(days[0].date()),end=str(days[-1].date()),initial_cash=1_000_000,
            purchase_budget=100_000,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
        result = run_whole_share_backtest(ctx,cfg,'J',fixed_profit=profit,fixed_profit_with_signal=with_signal)
        verify_result(result,ctx)
        return result

    def test_plan_has_18_and_correct_profit_levels(self):
        plan = fixed_profit_settings()
        self.assertEqual(len(plan),18)
        self.assertEqual({r['profit'] for r in plan},{.08,.16,.24})

    def test_lot_target_fill_is_fixed_price_without_market_slippage(self):
        d,f,s = self.fixture(price=500.)
        f.loc[d[2],:] = [550.,560.,540.,555.,1000.,True]
        r = self.execute(f,s)
        t = r['trades'].iloc[0]
        self.assertEqual(t.exit_date,d[2])
        self.assertAlmostEqual(t.exit_price,500*1.0005*1.08)
        self.assertFalse(r['events'].query("kind=='sell'").apply_slippage.iloc[0])

    def test_s_target_is_next_open_and_can_sell_below_target(self):
        d,f,s = self.fixture(price=2000.)
        f.loc[d[2],['Open','High','Low','Close']] = [2000.,2200.,1950.,2100.]
        f.loc[d[3]:,['Open','High','Low','Close']] = 1900.
        r = self.execute(f,s)
        t = r['trades'].iloc[0]
        self.assertEqual(t.exit_date,d[3])
        self.assertEqual(t.trigger_date,d[2])
        self.assertEqual(t.exit_reason,'S_next_open_take_profit')
        self.assertAlmostEqual(t.exit_price,1900*.9995)

    def test_both_touched_intraday_prioritizes_stop(self):
        d,f,s = self.fixture(price=500.)
        f.loc[d[2],['Open','High','Low','Close']] = [500.,550.,440.,500.]
        t = self.execute(f,s)['trades'].iloc[0]
        self.assertEqual(t.exit_reason,'stop')
        self.assertTrue(t.ambiguous_oco)

    def test_opening_target_executes_before_later_low_stop(self):
        d,f,s = self.fixture(price=500.)
        f.loc[d[2],['Open','High','Low','Close']] = [550.,560.,440.,500.]
        t = self.execute(f,s)['trades'].iloc[0]
        self.assertEqual(t.exit_reason,'take_profit')

    def test_s_both_touch_queues_stop(self):
        d,f,s = self.fixture(price=2000.)
        f.loc[d[2],['Open','High','Low','Close']] = [2000.,2200.,1700.,2000.]
        t = self.execute(f,s)['trades'].iloc[0]
        self.assertEqual(t.exit_reason,'S_next_open_stop')
        self.assertEqual(t.exit_date,d[3])

    def test_anti_exit_is_optional_and_target_never_ratchets(self):
        d,f,s = self.fixture(price=500.)
        s.loc[d[2],'sell_signal'] = True
        f.loc[d[2]:,['Open','High','Low','Close']] = 520.
        only = self.execute(f,s,profit=.24)
        both = self.execute(f,s,profit=.24,with_signal=True)
        self.assertTrue(only['trades'].empty)
        self.assertEqual(both['trades'].exit_date.iloc[0],d[3])
        self.assertEqual(len(only['order_updates']),1)
        self.assertAlmostEqual(only['positions'].target.iloc[0],500*1.0005*1.24)
        self.assertAlmostEqual(only['positions'].stop.iloc[0],500*1.0005*.92)

    def test_split_adjusts_target_without_profit_ratchet(self):
        d,f,s = self.fixture(price=500.)
        f.loc[d[2]:,['Open','High','Low','Close']] = 250.
        f.loc[d[3],['Open','High','Low','Close']] = [250.,280.,245.,270.]
        r = self.execute(f,s,profit=.08,actions={2:(2.,0.)})
        self.assertEqual(r['trades'].quantity.iloc[0],200)
        self.assertAlmostEqual(r['trades'].exit_price.iloc[0],500*1.0005*1.08/2)

    def test_terminal_s_target_stays_held_without_next_effective_date(self):
        d,f,s = self.fixture(price=2000.)
        f.loc[d[-1],['Open','High','Low','Close']] = [2000.,2200.,1950.,2100.]
        r = self.execute(f,s)
        self.assertTrue(r['trades'].empty)
        self.assertEqual(len(r['positions']),1)
        self.assertTrue(pd.isna(r['order_updates'].effective_from.iloc[-1]))

    def test_fixed_policy_never_inherits_strategy_trailing(self):
        d,f,s = self.fixture(price=500.)
        f.loc[d[2],['Open','High','Low','Close']] = [500.,600.,495.,550.]
        ctx = compile_context({'X':f},{'X':s},{'X':{}},d,'minervini_screen_v1')
        cfg = FiniteCapitalConfig(start=str(d[0].date()),end=str(d[-1].date()),initial_cash=1_000_000,
            purchase_budget=100_000,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
        r = run_whole_share_backtest(ctx,cfg,'J',fixed_profit=.24,fixed_profit_with_signal=True)
        self.assertTrue(r['trades'].empty)
        self.assertAlmostEqual(r['positions'].stop.iloc[0],500*1.0005*.92)

    def test_old_policy_rejects_accidental_fixed_target_parameter(self):
        d,f,s = self.fixture()
        ctx = compile_context({'X':f},{'X':s},{'X':{}},d,STRATEGIES[1])
        cfg = FiniteCapitalConfig(commission=0.)
        with self.assertRaises(ValueError):
            run_whole_share_backtest(ctx,cfg,'B',fixed_profit=.08)
        with self.assertRaises(ValueError):
            run_whole_share_backtest(ctx,cfg,'J')
        with self.assertRaises(ValueError):
            run_whole_share_backtest(ctx,cfg,'J',fixed_profit=True)


if __name__=='__main__':
    unittest.main()
