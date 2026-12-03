import unittest
import numpy as np
import pandas as pd
from stock_screener.rsi_required_features import ready_mask,required_features,per_feature_quantiles
from stock_screener.rsi_short_search import mask_rule


class RequiredFeatureTests(unittest.TestCase):
    def test_unused_sma200_nan_keeps_volume_signal(self):
        x=np.ones((3,8));x[0,1]=np.nan;x[1,6]=np.nan
        rule=dict(terms=[dict(feature=6,side='ge',value=1.)])
        self.assertEqual(ready_mask(x,np.ones(3,bool),rule).tolist(),[True,False,True])

    def test_and_needs_only_both_used_columns(self):
        x=np.ones((3,8));x[0,0]=np.nan;x[1,6]=np.nan;x[2,7]=np.nan
        rule=dict(terms=[dict(feature=6,side='ge',value=1.),dict(feature=7,side='le',value=1.)])
        self.assertEqual(required_features(rule),[6,7])
        self.assertEqual(ready_mask(x,np.ones(3,bool),rule).tolist(),[True,False,False])

    def test_existing_eligibility_is_preserved(self):
        x=np.ones((2,8));rule=dict(terms=[dict(feature=0,side='le',value=1.)])
        self.assertEqual(ready_mask(x,np.array([True,False]),rule).tolist(),[True,False])

    def test_old_candidates_are_subset_without_changing_cutoff(self):
        x=np.ones((4,8));x[0,1]=np.nan;x[1,0]=2.;x[2,0]=np.nan
        rule=dict(terms=[dict(feature=0,side='le',value=1.)]);eligible=np.ones(4,bool)
        old=mask_rule(x,rule)&eligible&np.isfinite(x).all(axis=1)
        new=mask_rule(x,rule)&ready_mask(x,eligible,rule)
        self.assertFalse((old&~new).any());self.assertEqual(new.sum()-old.sum(),1)

    def test_each_quantile_has_its_own_population(self):
        x=np.ones((4,8));x[:,0]=[1,2,3,100];x[3,1]=np.nan
        e=pd.DataFrame(dict(signal_date=pd.to_datetime(['2019-01-04']*4)))
        q,count=per_feature_quantiles(x,np.ones(4,bool),e,'train')
        self.assertEqual(count[0],4);self.assertEqual(count[1],3)
        np.testing.assert_allclose(q[0],np.quantile([1,2,3,100],[.2,.4,.6,.8]))

    def test_future_does_not_change_training_thresholds(self):
        x=np.arange(24.).reshape(3,8);e=pd.DataFrame(dict(signal_date=pd.to_datetime(['2019-01-04','2020-01-06','2024-01-04'])))
        q,_=per_feature_quantiles(x,np.ones(3,bool),e,'train');x[2]=1e12
        np.testing.assert_array_equal(q,per_feature_quantiles(x,np.ones(3,bool),e,'train')[0])

    def test_no_imputation_or_in_place_mutation(self):
        x=np.ones((2,8));x[0,0]=np.nan;before=x.copy();r=dict(terms=[dict(feature=0,side='ge',value=0.)])
        ready_mask(x,np.ones(2,bool),r);np.testing.assert_array_equal(x,before)

    def test_duplicate_feature_terms_need_one_feature(self):
        r=dict(terms=[dict(feature=0,side='ge',value=0.),dict(feature=0,side='le',value=1.)])
        self.assertEqual(required_features(r),[0])

if __name__=='__main__':unittest.main()
