import unittest

import pandas as pd

from scripts.compare_intraday_stops import choose_baseline, comparison_rows
from scripts.run_intraday_wide_stops import CASE_COUNT, WIDE_STOPS


class WideStopComparisonTests(unittest.TestCase):
    def base_rows(self):
        return pd.DataFrame([
            dict(initial_stop=.003, final_nav=10000010, evaluation_complete=True, rank_eligible=True),
            dict(initial_stop=.005, final_nav=10000020, evaluation_complete=True, rank_eligible=True),
            dict(initial_stop=.008, final_nav=11000000, evaluation_complete=True, rank_eligible=False),
            dict(initial_stop=.01, final_nav=12000000, evaluation_complete=False, rank_eligible=False),
        ]).assign(asset_class='etf', window='morning_0900_0930', strategy_id='example',
                  exit_policy='A', trade_count=10, total_return=.000002, max_drawdown=-.001,
                  stop_exit_count=2, losing_stop_exit_count=2, average_loss_amount=100,
                  evaluated_sessions=32)

    def test_approved_grid_has_336_unique_cases(self):
        self.assertEqual(CASE_COUNT, 336)
        self.assertEqual(WIDE_STOPS, (.015, .02, .03))

    def test_best_baseline_requires_observed_complete_traded_paths(self):
        selected = choose_baseline(self.base_rows())
        self.assertEqual(selected.initial_stop, .005)
        self.assertEqual(selected.final_nav, 10000020)

    def test_incomplete_paths_do_not_get_asset_difference(self):
        previous = self.base_rows()
        added = previous.iloc[:1].copy()
        added['initial_stop'] = .02
        added['evaluation_complete'] = False
        added['rank_eligible'] = False
        added['evaluated_sessions'] = 2
        row = comparison_rows(previous, added).iloc[0]
        self.assertEqual(row.comparison_status, 'incomplete_or_no_full_period_baseline')
        self.assertIsNone(row.asset_change_difference)

    def test_reference_and_observed_comparisons_are_distinct(self):
        previous = self.base_rows()
        added = previous.iloc[:1].copy()
        added['initial_stop'] = .02
        added['final_nav'] = 10000030
        row = comparison_rows(previous, added).iloc[0]
        self.assertEqual(row.comparison_status, 'comparable_observed_paths')
        self.assertEqual(row.asset_change_difference, 10)
        added['rank_eligible'] = False
        self.assertEqual(comparison_rows(previous, added).iloc[0].comparison_status, 'reference_missing_paths')


if __name__ == '__main__':
    unittest.main()
