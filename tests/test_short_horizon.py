import unittest
import numpy as np
import pandas as pd
from scripts.run_entry_horizon_diagnosis import horizon_outcomes
from stock_screener.short_horizon import HORIZONS,period_mask,peer_means,summarize


def sample():
    d=pd.bdate_range('2019-01-04',periods=20);c=np.arange(20.)+100
    f=pd.DataFrame(dict(Open=c,High=c+2,Low=c-2,Close=c+1,Volume=1000.,CanBuy=True,CanSell=True),index=d)
    return d,f,pd.Series(c*10,index=d)


class ShortHorizonTests(unittest.TestCase):
    def test_four_horizons_and_purchase_day_zero(self):
        self.assertEqual(HORIZONS,(1,3,5,10));d,f,b=sample()
        for h in HORIZONS:
            r=horizon_outcomes(f,d,b,h).iloc[0]
            self.assertEqual(r.entry_date,d[1]);self.assertEqual(r.horizon_date,d[1+h])
            self.assertAlmostEqual(r.net_return,f.Close.iloc[h+1]*.9995/(f.Open.iloc[1]*1.0005)-1)

    def test_last_sessions_have_no_future(self):
        d,f,b=sample();r=horizon_outcomes(f,d,b,3)
        self.assertTrue(r.horizon_date.iloc[-4:].isna().all());self.assertFalse(r.return_valid.iloc[-4:].any())

    def test_no_stop_or_profit_rule_added(self):
        d,f,b=sample();f.loc[d[2],'Low']=1.;f.loc[d[2],'High']=10000.
        r=horizon_outcomes(f,d,b,3).iloc[0]
        self.assertAlmostEqual(r.net_return,f.Close.iloc[4]*.9995/(f.Open.iloc[1]*1.0005)-1)
        self.assertLess(r.mae,-.9);self.assertGreater(r.mfe,10)

    def test_missing_and_zero_volume_are_path_not_endpoint_failures(self):
        d,f,b=sample();f.loc[d[2],'Volume']=0
        r=horizon_outcomes(f,d,b,3).iloc[0]
        self.assertTrue(r.return_valid);self.assertFalse(r.path_valid)
        f.loc[d[1],'CanBuy']=False;r=horizon_outcomes(f,d,b,3).iloc[0];self.assertFalse(r.return_valid)

    def test_period_does_not_use_future_year_end(self):
        f=pd.DataFrame(dict(entry_date=pd.to_datetime(['2021-12-29','2021-12-29','2022-01-04']),horizon_date=pd.to_datetime(['2021-12-30','2022-01-04','2022-01-05'])))
        self.assertEqual(period_mask(f,'2019_2021').tolist(),[True,False,False])

    def test_self_excluded_and_unmatched_cell_not_expanded(self):
        r=np.array([[.1],[.3],[.9]]);q=np.full((3,1),3,np.uint8);p=np.ones((3,1),bool);cells=np.array([[0],[0],[1]])
        mean,valid,pool=peer_means(r,q,p,p,cells)
        self.assertAlmostEqual(mean[0,0],.3);self.assertAlmostEqual(mean[1,0],.1);self.assertTrue(np.isnan(mean[2,0]))
        self.assertEqual(valid[:,0].tolist(),[1,1,0]);self.assertEqual(pool[:,0].tolist(),[1,1,0])

    def test_bad_future_reduces_available_peers_not_fixed_pool(self):
        r=np.array([[.1],[.3],[.9]]);q=np.array([[3],[1],[3]],np.uint8);p=np.ones((3,1),bool);cells=np.zeros((3,1),int)
        mean,valid,pool=peer_means(r,q,p,p,cells)
        self.assertAlmostEqual(mean[0,0],.9);self.assertEqual(valid[0,0],1);self.assertEqual(pool[0,0],2)

    def test_summary_equal_weights_dates_and_recovers_gross(self):
        d=pd.to_datetime(['2019-01-07','2019-01-07','2019-01-08'])
        f=pd.DataFrame(dict(entry_date=d,ticker=['A','B','A'],net_return=[0.,0.,.3],excess_fund=[0.,0.,.2],excess_topix=[0.,0.,.1],
            path_valid=True,mae=-.01,mfe=.1,peer_return=0.,peer_pool_size=2,peer_valid_size=2))
        s=summarize(f,np.ones(3,bool));self.assertAlmostEqual(s['day_return'],.15);self.assertAlmostEqual(s['mean_return'],.1)
        self.assertAlmostEqual(s['gross_return'],1.15*1.0005/.9995-1)

if __name__=='__main__':unittest.main()
