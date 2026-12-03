import unittest
import numpy as np
import pandas as pd

from scripts.run_entry_combinations import merge_memberships,verify_memberships
from stock_screener.backtest_signals import STRATEGIES


class CombinationReviewTests(unittest.TestCase):
    def fixture(self):
        days = pd.bdate_range('2021-01-04',periods=2)
        rows = []
        for d,strategies in zip(days,[STRATEGIES[:2],STRATEGIES[:1]]):
            for s in strategies:
                for h in (21,63,126):
                    rows.append(dict(ticker='X',signal_date=d,horizon=h,family=s,net_return=.1))
        return pd.DataFrame(rows),days

    def test_both_signals_merge_to_one_financial_row(self):
        frame,days = self.fixture()
        rows,original = merge_memberships(frame)
        self.assertEqual(original,9)
        self.assertEqual(len(rows),6)
        self.assertEqual(set(rows.loc[rows.signal_date.eq(days[0]),'signal_mask']),{3})
        self.assertEqual(verify_memberships(rows,{'X':np.array([3,1],dtype=np.uint8)},days,['X']),2)

    def test_inconsistent_parent_financial_value_is_rejected(self):
        frame,_ = self.fixture()
        frame.loc[3,'net_return'] = .2
        with self.assertRaises(AssertionError):
            merge_memberships(frame)

    def test_missing_original_candidate_is_detected(self):
        frame,days = self.fixture()
        rows,_ = merge_memberships(frame)
        rows = rows[rows.signal_date.ne(days[1])]
        with self.assertRaises(AssertionError):
            verify_memberships(rows,{'X':np.array([3,1],dtype=np.uint8)},days,['X'])


if __name__=='__main__':
    unittest.main()
