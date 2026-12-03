import unittest
import numpy as np
import pandas as pd

from scripts.run_fixed_profit_capital import assert_financial_tables_equal


class FixedProfitCapitalTests(unittest.TestCase):
    def test_csv_date_and_empty_value_normalization_preserves_amount(self):
        a = pd.DataFrame(dict(mark_date=pd.to_datetime(['2025-12-30']),amount=[1234.567],pending=[None]))
        b = pd.DataFrame(dict(mark_date=['2025-12-30'],amount=[1234.567],pending=[np.nan]))
        self.assertEqual(assert_financial_tables_equal({'positions':a},{'positions':b}),{'positions':1})

    def test_real_financial_difference_is_not_normalized_away(self):
        a = pd.DataFrame(dict(mark_date=pd.to_datetime(['2025-12-30']),amount=[1234.567]))
        b = pd.DataFrame(dict(mark_date=['2025-12-30'],amount=[1235.567]))
        with self.assertRaises(AssertionError):
            assert_financial_tables_equal({'positions':a},{'positions':b})


if __name__=='__main__':
    unittest.main()
