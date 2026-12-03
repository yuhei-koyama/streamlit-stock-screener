import unittest

import pandas as pd

from scripts.run_and_swing_capital import liquidation_checked,configuration
from stock_screener.and_swing import compose_and_flags
from stock_screener.linda_versions import ANTI_310
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest


class AndCapitalTests(unittest.TestCase):
    def test_no_candidates_keeps_cash_and_liquidation_equal(self):
        days = pd.bdate_range('2021-01-04',periods=5)
        prices = pd.DataFrame(dict(Open=1000.,High=1000.,Low=1000.,Close=1000.,Volume=1000.,CanBuy=True),index=days)
        anti = pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=days)
        rsi = pd.DataFrame(dict(ready=True,buy_signal=False,rsi=50.),index=days)
        flags = compose_and_flags(anti,rsi,ANTI_310,'first_signal')
        ctx = compile_context({'X':prices},{'X':flags},{'X':{}},days,flags.strategy_id.iloc[0])
        result = run_whole_share_backtest(ctx,configuration(days),'B')
        curve = liquidation_checked(result)
        self.assertTrue(curve.nav.eq(1_000_000).all())

    def test_each_period_starts_from_same_cash_and_budget(self):
        a = configuration(pd.bdate_range('2021-01-04',periods=5))
        b = configuration(pd.bdate_range('2024-01-04',periods=5))
        self.assertEqual(a.initial_cash,b.initial_cash)
        self.assertEqual(a.purchase_budget,b.purchase_budget)
        self.assertEqual(a.commission,0.)
        self.assertEqual(a.initial_stop,.08)


if __name__=='__main__':
    unittest.main()
