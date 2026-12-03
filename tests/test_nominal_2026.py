import unittest
import pandas as pd
from stock_screener.nominal_2026 import restore_nominal

class NominalTests(unittest.TestCase):
    def test_split_day_units_and_future_action_after_evaluation(self):
        d=pd.bdate_range('2026-01-05',periods=4)
        f=pd.DataFrame(dict(Open=100.,High=100.,Low=100.,Close=100.,Volume=200.,Dividends=0.,**{'Stock Splits':0.}),index=d)
        f.loc[d[2],'Stock Splits']=2.
        n,e,factor=restore_nominal(f,d[:2])
        self.assertEqual(n.Close.tolist(),[200.,200.]);self.assertEqual(n.Volume.tolist(),[100.,100.])
        n,e,factor=restore_nominal(f,d);self.assertEqual(n.Close.iloc[2],100.)
    def test_dividend_converted_to_event_share_unit(self):
        d=pd.bdate_range('2026-01-05',periods=4)
        f=pd.DataFrame(dict(Open=100.,High=100.,Low=100.,Close=100.,Volume=200.,Dividends=0.,**{'Stock Splits':0.}),index=d)
        f.loc[d[1],'Dividends']=2.;f.loc[d[3],'Stock Splits']=3.
        n,e,factor=restore_nominal(f,d);self.assertEqual(e[d[1]],(1.,6.));self.assertEqual(e[d[3]],(3.,0.))
    def test_missing_actions_are_not_silently_invented(self):
        with self.assertRaises(ValueError):restore_nominal(pd.DataFrame({'Close':[100.]}),pd.DatetimeIndex(['2026-01-05']))

if __name__=='__main__':unittest.main()
