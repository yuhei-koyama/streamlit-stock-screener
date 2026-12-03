import unittest
import numpy as np

from stock_screener.backtest_signals import STRATEGIES
from stock_screener.entry_combinations import combination_settings,membership_mask


class EntryCombinationTests(unittest.TestCase):
    def test_plan_covers_every_pair_in_both_modes(self):
        rows = combination_settings()
        self.assertEqual(len(rows),49)
        self.assertEqual(sum(r['mode']=='single' for r in rows),7)
        self.assertEqual(sum(r['mode']=='and' for r in rows),21)
        self.assertEqual(sum(r['mode']=='or' for r in rows),21)

    def test_all_128_daily_memberships_match_boolean_logic(self):
        states = np.arange(128,dtype=np.uint8)
        for setting in combination_settings():
            expected = []
            for value in states:
                a = bool(int(value)&(1<<STRATEGIES.index(setting['left'])))
                b = bool(int(value)&(1<<STRATEGIES.index(setting['right']))) if setting['right'] else False
                expected.append(a if setting['mode']=='single' else (a and b) if setting['mode']=='and' else (a or b))
            np.testing.assert_array_equal(membership_mask(states,setting),expected)

    def test_or_has_one_candidate_when_both_fire_and_works_with_one_ready(self):
        settings = combination_settings()
        pair = next(x for x in settings if x['mode']=='or')
        left = 1<<STRATEGIES.index(pair['left'])
        right = 1<<STRATEGIES.index(pair['right'])
        np.testing.assert_array_equal(membership_mask([left,right,left|right,0],pair),[True,True,True,False])
        pair = {**pair,'mode':'and'}
        np.testing.assert_array_equal(membership_mask([left,right,left|right,0],pair),[False,False,True,False])


if __name__=='__main__':
    unittest.main()
