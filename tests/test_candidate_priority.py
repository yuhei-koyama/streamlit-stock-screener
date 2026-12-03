import unittest
import numpy as np
import pandas as pd
from stock_screener.candidate_priority import priority_settings,rank_priority,random_key,return5_values

class PriorityTests(unittest.TestCase):
    def test_settings_and_seeds(self):
        s=priority_settings(); self.assertEqual(len(s),23)
        self.assertEqual([v['seed'] for v in s if v['stage']==2],list(range(20)))
    def test_low_first_tie_and_missing_last(self):
        s=priority_settings()[1];d=pd.bdate_range('2020-01-06',periods=1)
        v={'A':np.array([3.]),'B':np.array([3.]),'C':np.array([np.nan]),'D':np.array([1.])}
        order,rows=rank_priority({0:['C','B','A','D']},d,s,v)
        self.assertEqual(order[0],['D','A','B','C']);self.assertIn('欠損',rows.reason.iloc[-1])
    def test_random_is_stable_across_period_slicing_and_input_order(self):
        d=pd.bdate_range('2020-01-06',periods=4);s=priority_settings()[3]
        a,_=rank_priority({2:['A','B','C','D']},d,s)
        b,_=rank_priority({0:['D','C','B','A']},d[2:],s)
        self.assertEqual(a[2],b[0]);self.assertNotEqual(random_key(0,d[0],'A'),random_key(1,d[0],'A'))
    def test_return_uses_5_sessions_and_no_future(self):
        d=pd.bdate_range('2020-01-06',periods=8);f=pd.DataFrame({'Close':np.arange(100.,108.)},index=d)
        a=return5_values({'A':f},d,d)['A'];self.assertAlmostEqual(a[5],.05);self.assertTrue(np.isnan(a[4]))
        f.iloc[-1,0]=500.;b=return5_values({'A':f},d,d)['A'];np.testing.assert_equal(a[:-1],b[:-1])

if __name__=='__main__':unittest.main()
