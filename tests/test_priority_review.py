import unittest
import numpy as np
from scripts.review_candidate_priority_search import direct_rsi

class DirectRsiTests(unittest.TestCase):
    def test_known_wilder_seed_and_update(self):
        r=direct_rsi(np.array([100.,99.,98.,99.]))
        np.testing.assert_equal(r[:2],[np.nan,np.nan]);self.assertEqual(r[2],0.);self.assertEqual(r[3],50.)
    def test_gap_resets_warmup(self):
        r=direct_rsi(np.array([100.,99.,98.,np.nan,100.,101.,102.]))
        self.assertTrue(np.isnan(r[3:6]).all());self.assertEqual(r[6],100.)
    def test_flat_and_no_future_dependency(self):
        a=np.array([100.,100.,100.,101.,102.]);r=direct_rsi(a)
        self.assertEqual(r[2],50.);a[-1]=20.;s=direct_rsi(a);np.testing.assert_equal(r[:-1],s[:-1])

if __name__=='__main__':unittest.main()
