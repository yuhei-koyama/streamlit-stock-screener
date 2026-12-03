import unittest

from scripts.review_fixed_profit_capital import expected_price_exit


class FixedProfitReviewTests(unittest.TestCase):
    def test_opening_target_wins_before_later_daily_stop(self):
        self.assertEqual(expected_price_exit(111,120,80,92,108),('take_profit',108,False))
        self.assertEqual(expected_price_exit(90,120,80,92,108),('gap_stop',90,False))

    def test_intraday_unknown_order_uses_stop_and_records_both_touch(self):
        self.assertEqual(expected_price_exit(100,110,90,92,108),('stop',92,True))
        self.assertEqual(expected_price_exit(100,110,95,92,108),('take_profit',108,False))


if __name__=='__main__':
    unittest.main()
