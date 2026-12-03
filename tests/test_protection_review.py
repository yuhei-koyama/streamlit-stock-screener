import unittest

import numpy as np

from scripts.review_protection_comparison import independent_atr


class ProtectionReviewTests(unittest.TestCase):
    def test_atr_uses_fourteen_ranges_and_restarts_after_gap(self):
        high=np.full(31,1020.)
        low=np.full(31,980.)
        close=np.full(31,1000.)
        valid=np.ones(31,bool)
        atr=independent_atr(high,low,close,valid)
        self.assertTrue(np.isnan(atr[12]))
        self.assertEqual(atr[13],40.)
        valid[14]=False
        reset=independent_atr(high,low,close,valid)
        self.assertTrue(np.isnan(reset[27]))
        self.assertEqual(reset[28],40.)

    def test_atr_true_range_includes_gap(self):
        high=np.array([100.]*14+[120.])
        low=np.array([100.]*14+[119.])
        close=np.array([100.]*14+[120.])
        atr=independent_atr(high,low,close,np.ones(15,bool))
        self.assertEqual(atr[13],0.)
        self.assertAlmostEqual(atr[14],20./14)


if __name__=='__main__':
    unittest.main()
