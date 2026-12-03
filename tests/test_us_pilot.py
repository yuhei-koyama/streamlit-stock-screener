"""円ドル会計、整数株、分割、注文の先読みを検算する。"""
import unittest
import numpy as np
import pandas as pd

from stock_screener.backtest_signals import STRATEGIES, MINERVINI
from stock_screener.us_pilot import USConfig, USCapitalTaxLedger, us_sessions, run_case, review_case
from stock_screener.whole_share_backtest import compile_context
from stock_screener.capital_tax import settlement_sessions


class USSmallPilotTests(unittest.TestCase):
    def inputs(self, strategy=STRATEGIES[0]):
        days = pd.DatetimeIndex(['2019-01-04','2019-01-07','2019-01-08','2019-01-09','2019-01-10'])
        frame = pd.DataFrame(dict(Open=100.,High=100.,Low=100.,Close=100.,Volume=1000.,CanBuy=True),index=days)
        flags = pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=days)
        flags.loc[days[0],'buy_signal'] = True
        ctx = compile_context({'X':frame},{'X':flags},{'X':{}},days,strategy)
        return ctx,pd.Series(100.,index=days)

    def zero_cost(self, **kw):
        return USConfig(**dict(dict(slip=0.,commission=0.,fx_spread=0.),**kw))

    def test_us_calendar_exception_and_new_year(self):
        days = us_sessions('2017-01-01','2025-12-31')
        for d in ['2018-12-05','2025-01-09','2022-06-20','2023-04-07']:
            self.assertNotIn(pd.Timestamp(d),days)
        for d in ['2021-12-31','2021-06-18','2025-11-28']:
            self.assertIn(pd.Timestamp(d),days)
        self.assertEqual(len(days[(days.year==2020)]),253)
        self.assertEqual(len(days[(days.year==2024)]),252)

    def test_foreign_trade_on_japan_holiday_settles(self):
        ledger = USCapitalTaxLedger(.20315,settlement_sessions())
        self.assertEqual(ledger.settlement_date('2024-01-08'),pd.Timestamp('2024-01-11'))
        self.assertEqual(ledger.settlement_date('2024-12-27'),pd.Timestamp('2025-01-07'))

    def test_fee_cap_and_integer_budget(self):
        c = USConfig()
        q = c.quantity(100.,150.)
        self.assertEqual(q,6)
        self.assertLessEqual(c.money(q,100.,150.,True)[1],c.budget)
        self.assertGreater(c.money(q+1,100.,150.,True)[1],c.budget)
        self.assertAlmostEqual(c.money(1000,100.,150.,True)[2],22*150.25)

    def test_one_share_stop_executes_same_day_not_s_delay(self):
        ctx,fx = self.inputs()
        ctx.prices['X'][2] = [100.,100.,90.,95.,1000.]
        c = self.zero_cost()
        result = run_case(ctx,fx,c)
        self.assertEqual(result['trades'].exit_date.iloc[0],ctx.days[2])
        self.assertAlmostEqual(result['trades'].proceeds_jpy.iloc[0],92_000.)
        self.assertEqual(result['events'].query("kind=='buy'").quantity.iloc[0],10)
        self.assertEqual(review_case(result,ctx,fx,c)['status'],'passed')

    def test_split_and_dividend_use_native_units(self):
        ctx,fx = self.inputs()
        ctx.actions['X'][2] = (2.,1.)
        ctx.prices['X'][2:,:4] = 50.
        c = self.zero_cost()
        result = run_case(ctx,fx,c)
        self.assertEqual(result['positions'].quantity.iloc[0],20)
        self.assertAlmostEqual(result['daily'].market_value.iloc[-1],100_000.)
        self.assertAlmostEqual(result['events'].query("kind=='dividend'").amount_jpy.iloc[0],20*100*.9*.79685)
        review_case(result,ctx,fx,c)

    def test_fx_gain_is_taxed_in_jpy_and_no_price_stop(self):
        ctx,fx = self.inputs()
        fx.iloc[2:] = 120.
        c = self.zero_cost()
        result = run_case(ctx,fx,c)
        self.assertTrue(result['trades'].empty)
        self.assertAlmostEqual(result['daily'].liquidation_nav.iloc[-1],1_000_000+20_000*.79685)
        review_case(result,ctx,fx,c)

    def test_signal_share_quantity_cannot_see_next_open(self):
        ctx,fx = self.inputs()
        ctx.prices['X'][1] = [120.,120.,120.,120.,1000.]
        c = self.zero_cost()
        result = run_case(ctx,fx,c)
        self.assertTrue(result['trades'].empty)
        self.assertEqual(result['rejections'].reason.iloc[0],'open_exceeds_budget')
        self.assertEqual(result['daily'].nav.iloc[-1],1_000_000.)

    def test_trailing_update_applies_next_session(self):
        ctx,fx = self.inputs(MINERVINI)
        ctx.prices['X'][1] = [100.,120.,99.,115.,1000.]
        ctx.prices['X'][2] = [105.,105.,105.,105.,1000.]
        c = self.zero_cost()
        result = run_case(ctx,fx,c)
        self.assertEqual(result['trades'].exit_date.iloc[0],ctx.days[2])
        self.assertAlmostEqual(result['trades'].proceeds_jpy.iloc[0],105_000.)
        self.assertEqual(result['order_updates'].effective_from.iloc[1],ctx.days[2])
        review_case(result,ctx,fx,c)

    def test_review_detects_tampered_cash(self):
        ctx,fx = self.inputs()
        c = self.zero_cost()
        result = run_case(ctx,fx,c)
        result['daily'].loc[ctx.days[-1],'cash'] += 1
        with self.assertRaises(AssertionError):
            review_case(result,ctx,fx,c)


if __name__ == '__main__':
    unittest.main()
