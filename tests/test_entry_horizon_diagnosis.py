import unittest

import numpy as np
import pandas as pd

from scripts.run_entry_horizon_diagnosis import horizon_outcomes, verify_rows, SLIPPAGE


class EntryHorizonDiagnosisTests(unittest.TestCase):
    def inputs(self):
        days = pd.bdate_range('2021-01-04', periods=12)
        close = np.arange(100., 112.)
        prices = pd.DataFrame(dict(Open=close - .5, High=close + 1, Low=close - 1,
                                   Close=close, Volume=1000.), index=days)
        nav = pd.Series(np.arange(10000., 10120., 10.), index=days)
        return prices, days, nav

    def test_next_open_and_entry_day_zero_endpoint(self):
        prices, days, nav = self.inputs()
        result = horizon_outcomes(prices, days, nav, 2)
        first = result.iloc[0]
        self.assertEqual(first.entry_date, days[1])
        self.assertEqual(first.horizon_date, days[3])
        self.assertAlmostEqual(first.net_return, 103 * (1 - SLIPPAGE) / (100.5 * (1 + SLIPPAGE)) - 1)
        self.assertAlmostEqual(first.all_country_return, nav.iloc[3] / nav.iloc[1] - 1)
        self.assertAlmostEqual(first.close_aligned_return, 103 * (1 - SLIPPAGE) / (101 * (1 + SLIPPAGE)) - 1)

    def test_missing_middle_keeps_endpoint_return_and_flags_range(self):
        prices, days, nav = self.inputs()
        prices.iloc[2] = np.nan
        result = horizon_outcomes(prices, days, nav, 3)
        self.assertTrue(result.return_valid.iloc[0])
        self.assertFalse(result.path_valid.iloc[0])
        self.assertEqual(result.path_missing_rows.iloc[0], 1)

    def test_zero_volume_endpoints_and_right_censoring(self):
        prices, days, nav = self.inputs()
        prices.loc[days[1], 'Volume'] = 0
        result = horizon_outcomes(prices, days, nav, 2)
        self.assertEqual(result.status.iloc[0], 'entry_not_tradable')
        self.assertEqual(result.status.iloc[-1], 'insufficient_future')
        prices.loc[days[1], 'Volume'] = 1000
        prices.loc[days[3], 'Volume'] = 0
        result = horizon_outcomes(prices, days, nav, 2)
        self.assertEqual(result.status.iloc[0], 'exit_not_tradable')

    def test_direct_verifier_and_corruption_detection(self):
        prices, days, nav = self.inputs()
        result = horizon_outcomes(prices, days, nav, 2)
        result['ticker'] = '1111.T'
        self.assertEqual(verify_rows(result, {'1111.T': prices}, days, nav), len(days))
        result.loc[days[0], 'net_return'] += .001
        with self.assertRaises(AssertionError):
            verify_rows(result, {'1111.T': prices}, days, nav)


if __name__ == '__main__':
    unittest.main()
