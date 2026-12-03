import unittest
import numpy as np
import pandas as pd
from stock_screener.rsi_short_search import parent_reference,fit_thresholds,mask_rule,ranked,rank_profile,choose_three,measure


class RsiShortTests(unittest.TestCase):
    def test_parent_is_same_day_and_excludes_self_and_bad_path(self):
        f=pd.DataFrame(dict(signal_session=[1,1,1,2],net_return=[.1,.3,.9,.5],return_valid=True,path_valid=[True,True,False,True],purchase_feasible=True))
        mean,count=parent_reference(f)
        self.assertAlmostEqual(mean[0],.3);self.assertAlmostEqual(mean[1],.1);self.assertTrue(np.isnan(mean[2]));self.assertTrue(np.isnan(mean[3]))
        self.assertEqual(count.tolist(),[1,1,2,0])

    def test_parent_mean_difference_for_all_candidates_is_zero(self):
        f=pd.DataFrame(dict(signal_session=[1,1,1],net_return=[.1,-.2,.4],return_valid=True,path_valid=True,purchase_feasible=True))
        mean,_=parent_reference(f);self.assertAlmostEqual(np.mean(f.net_return-mean),0.)

    def test_thresholds_use_only_rsi_feature_dates_not_future(self):
        e=pd.DataFrame(dict(signal_date=pd.to_datetime(['2019-01-04','2021-01-04','2024-01-04'])))
        f=np.arange(24.).reshape(3,8);known=np.ones(3,bool);q=fit_thresholds(f,known,e,'train')
        f[2]=1e10;np.testing.assert_array_equal(q,fit_thresholds(f,known,e,'train'))

    def test_inclusive_rule_and_missing_features(self):
        f=np.ones((3,8));f[1,0]=np.nan;f[2,0]=2
        r=dict(terms=[dict(feature=0,value=1.,side='le')]);self.assertEqual(mask_rule(f,r).tolist(),[True,False,False])

    def test_rank_is_horizon_specific_and_support_required(self):
        r=[dict(rule_id='a',horizon=5,eligible=True,day_excess_parent=.1,day_return=.2,valid=1000),
           dict(rule_id='b',horizon=1,eligible=True,day_excess_parent=.9,day_return=1.,valid=1000),
           dict(rule_id='c',horizon=5,eligible=False,day_excess_parent=.99,day_return=1.,valid=2)]
        self.assertEqual(ranked(r,5).rule_id.tolist(),['a'])

    def test_three_roles_keep_other_horizons_and_distinct_signal_sets(self):
        rows=[]
        for key,values in {'a':{1:.1,3:.1,5:.4,10:.1},'b':{1:.2,3:.2,5:.3,10:.2},'c':{1:.5,3:.05,5:.01,10:.02},'d':{1:.01,3:.01,5:.02,10:.01}}.items():
            rows.extend(dict(rule_id=key,horizon=h,eligible=True,day_excess_parent=v,day_return=v,valid=1000) for h,v in values.items())
        selection=choose_three(rows,{k:k for k in 'abcd'})
        self.assertEqual([r['rule_id'] for r in selection],['a','b','c'])
        self.assertEqual(selection[2]['selection_horizon'],1)
        selection=choose_three(rows,{'a':'same','b':'same','c':'c','d':'d'})
        self.assertEqual(len({{'a':'same','b':'same','c':'c','d':'d'}[r['rule_id']] for r in selection}),len(selection))

    def test_balance_uses_ranks_instead_of_long_horizon_magnitude(self):
        rows=[]
        for h in [1,3,5,10]:
            rows.extend(dict(rule_id=k,horizon=h,eligible=True,day_excess_parent=v,day_return=v,valid=1000) for k,v in [('a',.02),('b',.01)])
        p=rank_profile(rows);self.assertEqual(p['a'][1]['rank_percentile'],p['a'][10]['rank_percentile'])

if __name__=='__main__':unittest.main()
