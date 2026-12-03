import unittest
import numpy as np
import pandas as pd
from stock_screener.capital_assumptions import CAPITALS,methods,configuration,benchmark
from test_cash_allocation import execute
from test_general_margin import inputs


class CapitalTests(unittest.TestCase):
    def test_all_fund_levels_have_same_return_and_matching_initial_amount(self):
        days=pd.bdate_range('2020-01-06',periods=4);nav=pd.Series([100,90,105,120],index=days)
        for initial in CAPITALS:
            curve=benchmark(nav,days,initial);self.assertEqual(curve.iloc[0],initial);self.assertAlmostEqual(curve.iloc[-1]/initial-1,.2)
            np.testing.assert_allclose(curve/initial,[1.,.9,1.05,1.2])

    def test_fund_missing_date_is_not_filled(self):
        days=pd.bdate_range('2020-01-06',periods=4);nav=pd.Series([100,120],index=[days[0],days[-1]])
        with self.assertRaises(ValueError):benchmark(nav,days,1_000_000)

    def test_only_approved_cash_and_fixed_trade_rules(self):
        days=pd.bdate_range('2020-01-06',periods=4)
        for initial in CAPITALS:
            c=configuration(days,initial);self.assertEqual(c.initial_cash,initial);self.assertEqual(c.purchase_budget,100_000)
            self.assertEqual((c.commission,c.slippage,c.initial_stop,c.tax_rate),(0.,.0005,.08,.20315))
        with self.assertRaises(ValueError):configuration(days,2_000_000)

    def test_fixed_quantity_does_not_grow_with_capital(self):
        data=inputs({'A':400.});a=execute(data,methods()[0]['plan'],1_000_000);b=execute(data,methods()[0]['plan'],3_000_000)
        self.assertEqual(a['events'].query("kind=='buy'").quantity.iloc[0],100)
        self.assertEqual(b['events'].query("kind=='buy'").quantity.iloc[0],100)

    def test_dynamic_cap_stays_100_despite_larger_budget(self):
        data=inputs({'A':400.});r=execute(data,methods()[1]['plan'],3_000_000)
        buy=r['events'].query("kind=='buy'").iloc[0];self.assertEqual(buy.quantity,100)
        self.assertEqual(buy.order_budget,300_000)

    def test_uncapped_plan_can_buy_more_lots_without_borrowing(self):
        data=inputs({'A':400.});small=execute(data,methods()[2]['plan'],1_000_000);large=execute(data,methods()[2]['plan'],3_000_000)
        self.assertEqual(small['events'].query("kind=='buy'").quantity.iloc[0],200)
        self.assertEqual(large['events'].query("kind=='buy'").quantity.iloc[0],700)
        self.assertTrue(large['daily'].cash.ge(-1e-6).all())


if __name__=='__main__':unittest.main()
