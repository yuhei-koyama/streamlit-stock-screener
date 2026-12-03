import unittest

import pandas as pd

from scripts.review_domestic_entry_diagnosis import weighted_day_average,compare_ranking


class DomesticReviewTests(unittest.TestCase):
    def test_day_balancing_does_not_overweight_busy_days(self):
        rows = pd.DataFrame(dict(entry_date=pd.to_datetime(['2020-01-06','2020-01-06','2020-01-07']),
                                 excess_return=[.1,.3,.4]))
        self.assertAlmostEqual(weighted_day_average(rows,'excess_return'),.3)
        self.assertNotAlmostEqual(rows.excess_return.mean(),.3)
        self.assertTrue(pd.isna(weighted_day_average(rows.iloc[:0],'excess_return')))

    def test_rank_eligibility_needs_all_three_periods(self):
        periods = pd.DataFrame(dict(valid=[30,30,30],entry_dates=[20,20,20],
                                    day_balanced_excess=[.1,-.05,.02]))
        record = dict(eligible=True,worst_block_excess=-.05,positive_blocks=2)
        self.assertEqual(compare_ranking(record,periods),3)
        periods.loc[2,'entry_dates'] = 19
        with self.assertRaises(AssertionError):
            compare_ranking(record,periods)


if __name__=='__main__':
    unittest.main()
