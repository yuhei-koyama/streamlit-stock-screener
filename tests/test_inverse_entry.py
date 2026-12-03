import unittest
import numpy as np
import pandas as pd
from stock_screener.inverse_entry import (entry_features,fit_thresholds,single_rules,rule_mask,scope_sessions,
    success_labels,make_outcomes,measure,rank_rows)


class InverseEntryTests(unittest.TestCase):
    def test_features_use_past_and_current_only(self):
        d=pd.bdate_range('2018-01-01',periods=300);c=np.arange(300.)+100
        f=pd.DataFrame(dict(Open=c,High=c+2,Low=c-2,Close=c,Volume=np.arange(300.)+1000),index=d)
        b=pd.Series(c*2,index=d);atr=pd.Series(.03,index=d)
        before=entry_features(f,b,atr);changed=f.copy();changed.iloc[250:,:]*=10
        pd.testing.assert_frame_equal(before.iloc[:250],entry_features(changed,b,atr).iloc[:250])
        self.assertAlmostEqual(before.distance_prior_high20.iloc[220],c[220]/(c[219]+2)-1)
        self.assertAlmostEqual(before.volume_ratio20.iloc[220],f.Volume.iloc[220]/f.Volume.iloc[200:220].mean())
        self.assertTrue(before.distance_sma200.iloc[:199].isna().all())

    def test_invalid_day_not_forward_filled(self):
        d=pd.bdate_range('2018-01-01',periods=240);f=pd.DataFrame(100.,index=d,columns=['Open','High','Low','Close','Volume'])
        f.loc[d[210],'Volume']=0
        out=entry_features(f,pd.Series(100.,index=d),pd.Series(.02,index=d))
        self.assertTrue(out.loc[d[210]].isna().all())
        self.assertTrue(out.loc[d[211],'distance_sma200']!=out.loc[d[211],'distance_sma200'])

    def test_labels_partition_and_eight_percent_inclusive(self):
        r=np.array([.1,.1,.1,-.1,0.]);b=np.array([.05,.05,.12,0.,0.]);mae=np.array([-.08,-.081,-.01,-.1,0.])
        labels=success_labels(r,b,mae)
        np.testing.assert_array_equal(labels[0],[True,False,False,False,False])
        np.testing.assert_array_equal(sum(x.astype(int) for x in labels),np.ones(5,int))
        self.assertTrue(labels[3][1]);self.assertTrue(labels[2][2]);self.assertTrue(labels[1][4])

    def test_thresholds_do_not_use_future_or_outcome(self):
        d=pd.to_datetime(['2019-01-04','2020-01-06','2022-01-04','2024-01-04'])
        f=np.arange(2*4*8,dtype=float).reshape(2,4,8);known=np.ones((2,4),bool)
        q=fit_thresholds(f,known,d,'train');changed=f.copy();changed[:,2:,:]=1e9
        np.testing.assert_array_equal(q,fit_thresholds(changed,known,d,'train'))
        self.assertFalse(np.array_equal(q,fit_thresholds(changed,known,d,'all')))

    def test_exact_64_rules_and_inclusive_bounds(self):
        rules=single_rules(np.zeros((8,4)));self.assertEqual(len(rules),64)
        self.assertEqual(len({r['rule_id'] for r in rules}),64)
        self.assertTrue(rule_mask(np.zeros((2,3,8)),rules[0]).all())

    def test_horizon_cannot_cross_period_end(self):
        d=pd.to_datetime(['2021-12-28','2021-12-29','2021-12-30','2022-01-04','2022-01-05'])
        np.testing.assert_array_equal(scope_sessions(d,1,'train'),[True,False,False,False,False])
        np.testing.assert_array_equal(scope_sessions(d,1,'validation'),[False,False,True,False,False])

    def test_controls_exclude_self_and_do_not_expand_cell(self):
        d=5;n=3;a=np.zeros((n,3,d,3));a[:,:,:,0]=np.array([.1,.3,.9])[:,None,None]
        a[:,:,:,1]=-.02;a[:,:,:,2]=.1
        q=np.full((n,3,d),3,np.uint8);f=np.ones((n,d),bool);cells=np.zeros((n,d),int);cells[2]=1
        b=pd.DataFrame({'all_country':np.arange(d)+100.,'topix':np.arange(d)+100.})
        out=make_outcomes(a,q,f,f,cells,b,0,1)
        self.assertAlmostEqual(out.peer_return[0,0],.3);self.assertAlmostEqual(out.peer_return[1,0],.1)
        self.assertTrue(np.isnan(out.peer_return[2,0]));self.assertEqual(out.peer_count[2,0],0)

    def test_measure_equal_weights_dates_and_classifies_failures(self):
        d=pd.bdate_range('2019-01-04',periods=5);n=2;a=np.zeros((n,3,5,3));a[:,:,:,0]=.1;a[:,:,:,1]=-.02;a[:,:,:,2]=.2
        q=np.full((n,3,5),3,np.uint8);known=np.ones((n,5),bool);cells=np.zeros((n,5),int)
        b=pd.DataFrame({'all_country':np.ones(5)*100.,'topix':np.ones(5)*100.})
        out=make_outcomes(a,q,known,known,cells,b,0,1)
        row=measure(known,known,d,out,1,'train','example')
        self.assertEqual(row['valid'],6);self.assertEqual(row['entry_dates'],3);self.assertEqual(row['success_rate'],1.)
        self.assertEqual(row['success_uplift'],0.);self.assertFalse(row['eligible'])

    def test_rank_support_before_score_and_deterministic_ties(self):
        rows=[dict(rule_id='b',eligible=True,success_uplift=.1,paired_excess_return=.02,valid=1000),
              dict(rule_id='a',eligible=True,success_uplift=.1,paired_excess_return=.02,valid=1000),
              dict(rule_id='c',eligible=False,success_uplift=.99,paired_excess_return=1.,valid=2)]
        self.assertEqual([r['rule_id'] for r in rank_rows(rows)],['a','b'])

if __name__=='__main__':unittest.main()
