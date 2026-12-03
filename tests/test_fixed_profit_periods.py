import unittest

import pandas as pd

from scripts.review_fixed_profit_capital import next_effective_date
from scripts.run_and_swing_capital import configuration
from scripts.run_whole_share_comparison import verify_result
from stock_screener.and_swing import slice_actions
from stock_screener.linda_versions import ANTI_310
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from scripts.run_fixed_profit_periods import canonical_identity


class FixedProfitPeriodTests(unittest.TestCase):
    def test_saved_identity_does_not_treat_tuple_as_a_different_period(self):
        self.assertEqual(canonical_identity({'period':('2022-01-04','2023-12-29')}),
                         canonical_identity({'period':['2022-01-04','2023-12-29']}))

    def test_no_effective_order_after_period_end_even_if_full_data_continues(self):
        full = pd.bdate_range('2021-01-04',periods=5)
        self.assertTrue(pd.isna(next_effective_date(full[2],False,full,full[2])))
        self.assertEqual(next_effective_date(full[1],False,full,full[2]),full[2])
        self.assertEqual(next_effective_date(full[2],True,full,full[2]),full[2])

    def test_independent_period_split_and_dividend_keep_original_date(self):
        full = pd.bdate_range('2021-01-04',periods=5)
        days = full[2:]
        prices = pd.DataFrame(dict(Open=500.,High=500.,Low=500.,Close=500.,Volume=1000.,CanBuy=True),index=full)
        prices.loc[full[4],['Open','High','Low','Close']] = [250.,280.,245.,270.]
        flags = pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=days)
        flags.loc[days[0],'buy_signal'] = True
        actions = slice_actions({'X':{4:(2.,1.)}},full,days)
        context = compile_context({'X':prices},{'X':flags},actions,days,ANTI_310)
        result = run_whole_share_backtest(context,configuration(days),'J',fixed_profit=.08)
        verify_result(result,context)
        self.assertEqual(result['trades'].exit_date.iloc[0],full[4])
        self.assertEqual(result['trades'].quantity.iloc[0],200)
        self.assertAlmostEqual(result['trades'].exit_price.iloc[0],500*1.0005*1.08/2)
        self.assertEqual(result['dividends'].gross.iloc[0],200.)


if __name__=='__main__':
    unittest.main()
