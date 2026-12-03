"""Anti内部強度の時点・準備・学習限定・候補差替えを検算。"""
import unittest
import numpy as np
import pandas as pd
from types import SimpleNamespace
from stock_screener.anti_strength_search import features,single_rules,mask,combinations_from_train,select_staged


class StrengthTests(unittest.TestCase):
    def sample(self):
        index=pd.bdate_range('2017-01-02',periods=130)
        c=np.r_[np.linspace(80,110,100),np.linspace(110,100,10),np.linspace(100,120,20)]
        f=pd.DataFrame(dict(Open=c,High=c+2,Low=c-2,Close=c,Volume=1000),index=index)
        fast=f.Close.rolling(3).mean()-f.Close.rolling(10).mean();slope=fast.diff()
        buys=(slope>0)&(slope.shift(1)<0)&(slope.shift(2)<0)&(slope.shift(3)<0)
        return f,buys

    def test_features_only_on_original_signals(self):
        f,b=self.sample();v,n=features(f,b,f.index)
        self.assertFalse(np.isfinite(v[~b]).any());self.assertTrue(np.isfinite(v[b]).all());self.assertTrue((n[b]>=3).all())

    def test_feature_times_and_scale(self):
        f,b=self.sample();v,n=features(f,b,f.index);w,m=features(f*10,b,f.index)
        np.testing.assert_allclose(v,w,equal_nan=True,atol=1e-12);np.testing.assert_array_equal(n,m)
        self.assertTrue((v[b,0]>0).all());self.assertTrue((v[b,2]>0).all())

    def test_future_change_does_not_affect_prefix(self):
        f,b=self.sample();a,n=features(f.iloc[:120],b.iloc[:120],f.index[:120]);f.iloc[120:,:]*=10
        x,m=features(f,b,f.index);np.testing.assert_allclose(a,x[:120],equal_nan=True);np.testing.assert_array_equal(n,m[:120])

    def test_no_false_new_signal_on_bad_cache(self):
        f,b=self.sample();b[:]=False;b.iloc[90]=True
        with self.assertRaises(ValueError):features(f,b,f.index)

    def test_calendar_gap_preserves_original_lines_but_restarts_atr(self):
        f,b=self.sample();f=f.drop(f.index[104]);v,n=features(f,b,b.index,b.index)
        self.assertTrue((n[b]>=3).all())
        # 欠損から14営業日が揃わない反転では当日ATRを使う特徴は準備不可。
        target=np.flatnonzero(b.to_numpy())
        self.assertTrue(np.isnan(v[target[0],0]))

    def test_twelve_rules_and_linear_quantiles(self):
        x=np.column_stack([np.arange(100),np.arange(100)*2,np.arange(100)*3]).astype(float)
        rs=single_rules(x);self.assertEqual(len(rs),12);self.assertEqual(len({r['setting_id'] for r in rs}),12)
        self.assertAlmostEqual(rs[0]['terms'][0]['value'],33.)

    def test_only_used_feature_is_required(self):
        r=dict(terms=[dict(feature=0,side='ge',value=1.)]);x=np.array([[2,np.nan,np.nan],[np.nan,2,3]])
        np.testing.assert_array_equal(mask(x,r),[True,False])

    def test_and_requires_both_features(self):
        r=dict(terms=[dict(feature=0,side='ge',value=1.),dict(feature=1,side='le',value=2.)])
        np.testing.assert_array_equal(mask(np.array([[2,1,0],[2,np.nan,0],[0,1,0]]),r),[True,False,False])

    def test_combinations_support_and_tie_break(self):
        rs=single_rules(np.arange(300).reshape(100,3));train=pd.DataFrame([dict(setting_id=r['setting_id'],purchases=60,liquidation_nav=100,liquidation_max_drawdown=-.1) for r in rs])
        pairs=combinations_from_train(rs,train);self.assertEqual(len(pairs),3)
        self.assertTrue(all(len(r['terms'])==2 for r in pairs))
        train.loc[:,'purchases']=49;self.assertEqual(combinations_from_train(rs,train),[])

    def test_selection_ignores_continuous_and_assessment(self):
        rows=[]
        for p in ('2019_2021','2022_2023','2024_2025','2019_2025'):
            for s in ('base','new'):
                rows.append(dict(period=p,setting_id=s,purchases=100,liquidation_nav=100 if s=='base' else 120,excess_yen=1,liquidation_max_drawdown=-.1))
        f=pd.DataFrame(rows);a=select_staged(f,'base');f.loc[f.period.isin(['2024_2025','2019_2025']),'liquidation_nav']=0
        self.assertEqual(a,select_staged(f,'base'));self.assertEqual(a['selected'],['new'])

    def test_no_fund_excess_no_candidate(self):
        rows=[dict(period=p,setting_id=s,purchases=100,liquidation_nav=100 if s=='base' else 120,excess_yen=-1,liquidation_max_drawdown=-.1) for p in ('2019_2021','2022_2023') for s in ('base','new')]
        self.assertEqual(select_staged(pd.DataFrame(rows),'base')['selected'],[])


if __name__=='__main__':unittest.main()
