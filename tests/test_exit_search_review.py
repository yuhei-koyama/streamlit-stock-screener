import unittest

import numpy as np

from scripts.run_exit_setting_search import configuration
from scripts.review_exit_setting_search import reference_levels
from dataclasses import asdict
from stock_screener.backtest_signals import MINERVINI
from stock_screener.linda_versions import TV


class ExitSearchReviewTests(unittest.TestCase):
    def test_g_remembers_highest_valid_close(self):
        cfg=asdict(configuration(trailing_distance=.08))
        stop,target,step=reference_levels(100.,np.array([108.,120.,112.]),np.array([110.,130.,115.]),cfg,'G',TV)
        self.assertAlmostEqual(stop,110.4)
        self.assertIsNone(target)
        self.assertIsNone(step)

    def test_g_uses_close_and_cost_floor(self):
        cfg=asdict(configuration(trailing_distance=.12))
        stop,_,_=reference_levels(100.,np.array([107.]),np.array([140.]),cfg,'G',TV)
        self.assertEqual(stop,92.)
        stop,_,_=reference_levels(100.,np.array([108.]),np.array([140.]),cfg,'G',TV)
        self.assertAlmostEqual(stop,100./.9995)

    def test_minervini_b_retains_high_trailing(self):
        cfg=asdict(configuration(trailing_distance=.12,trailing_with_b=True))
        stop,_,_=reference_levels(100.,np.array([107.]),np.array([120.]),cfg,'G',MINERVINI)
        self.assertEqual(stop,108.)

    def test_f_step_and_initial_target_are_independent(self):
        cfg=asdict(configuration(initial_profit=.48,progressive_step=.02))
        stop,target,step=reference_levels(100.,np.array([104.,102.]),np.array([105.,105.]),cfg,'F',TV)
        self.assertEqual((stop,target,step),(96.,152.,2))


if __name__=='__main__':
    unittest.main()
