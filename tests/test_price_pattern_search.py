"""新しい価格形状シグナルの未来混入・判定範囲・選定の検算。"""
import unittest
import numpy as np
import pandas as pd
from stock_screener.price_pattern_search import features,signal,settings,select


class PatternTests(unittest.TestCase):
    def frame(self):
        idx=pd.bdate_range('2017-01-01',periods=300)
        c=np.linspace(90,120,300)
        return pd.DataFrame(dict(Open=c,High=c+2,Low=c-2,Close=c,Volume=np.ones(300)*1000),index=idx)

    def test_unique_24(self):
        s=settings();self.assertEqual(len(s),24);self.assertEqual(len({x['setting_id'] for x in s}),24)
        self.assertEqual([sum(x['family']==f for x in s) for f in 'ABC'],[8,8,8])

    def test_future_prices_never_change_past_signals(self):
        x=self.frame();ref=x.Close.copy();before=features(x.iloc[:260],ref.iloc[:260]);x.iloc[260:,:]*=4
        after=features(x,ref).iloc[:260]
        pd.testing.assert_frame_equal(before,after)
        for s in settings():
            for a,b in zip(signal(before,s),signal(after,s)):pd.testing.assert_series_equal(a,b)

    def test_unused_sma200_does_not_block_A_or_B(self):
        x=self.frame().iloc[:100];f=features(x,x.Close)
        for fam in 'AB':
            s=next(s for s in settings() if s['family']==fam)
            self.assertTrue(signal(f,s)[0].iloc[-1])
        self.assertFalse(signal(f,next(s for s in settings() if s['family']=='C'))[0].iloc[-1])

    def test_close_position_zero_range_unready(self):
        x=self.frame();x.iloc[-1,0:4]=120
        f=features(x,x.Close);s=next(s for s in settings() if s['family']=='B')
        self.assertFalse(signal(f,s)[0].iloc[-1])

    def test_prior_windows_exclude_today(self):
        x=self.frame();x.iloc[-1,x.columns.get_loc('High')]=10000
        f=features(x,x.Close)
        self.assertEqual(f.high20.iloc[-1],x.High.iloc[-21:-1].max())

    def test_touch_today_is_not_previous_touch(self):
        x=self.frame();f=features(x,x.Close)
        expected=(x.Low.le(x.Close.rolling(20).mean())&x.High.ge(x.Close.rolling(20).mean())).iloc[-4:-1].any()
        self.assertEqual(f.touch3.iloc[-1],float(expected))

    def test_missing_used_feature_blocks(self):
        x=self.frame();x.iloc[-2,x.columns.get_loc('Volume')]=np.nan;f=features(x,x.Close)
        s=next(s for s in settings() if s['family']=='A')
        self.assertFalse(signal(f,s)[0].iloc[-1])

    def test_relative_optional(self):
        x=self.frame();f=features(x,x.Close);f.loc[:,'relative20']=np.nan
        a=next(s for s in settings() if s['family']=='C' and not s['relative'])
        b=dict(a,relative=True)
        self.assertTrue(signal(f,a)[0].iloc[-1]);self.assertFalse(signal(f,b)[0].iloc[-1])

    def test_no_positive_excess_no_candidate(self):
        rows=[dict(setting_id='test',family='A',horizon=h,period=p,valid=1000,entry_dates=80,day_return=.01,day_excess_fund=-.001,mean_mae=-.05) for h in (5,10,21,63) for p in ('train','validation','assessment','all')]
        self.assertEqual(select(pd.DataFrame(rows))['selected'],[])

    def test_selection_never_uses_assessment(self):
        rows=[]
        for name in ('good','bad'):
            for p in ('train','validation','assessment','all'):
                rows.append(dict(setting_id=name,family='A',horizon=5,period=p,valid=1000,entry_dates=80,day_return=.1,day_excess_fund=.02 if name=='good' else .01,mean_mae=-.05))
        frame=pd.DataFrame(rows);original=select(frame)
        frame.loc[frame.period=='assessment','day_excess_fund']=100
        self.assertEqual(original,select(frame));self.assertEqual(original['selected'][0]['setting_id'],'good')

    def test_support_and_mae_tiebreak(self):
        rows=[dict(setting_id=n,family='A',horizon=5,period='all',valid=count,entry_dates=80,day_return=.1,day_excess_fund=.02,mean_mae=mae) for n,count,mae in [('small',499,-.01),('deep',1000,-.1),('shallow',1000,-.04)]]
        self.assertEqual(select(pd.DataFrame(rows),True)['selected'][0]['setting_id'],'shallow')


if __name__=='__main__':unittest.main()
