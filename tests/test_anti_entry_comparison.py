import unittest
from types import SimpleNamespace
from dataclasses import dataclass
import numpy as np
import pandas as pd
from stock_screener.anti_entry_comparison import market_regimes, entry_context, day_average, SETTINGS


@dataclass
class Context:
    days: object
    prices: object
    decisions: object
    candidates: object


class EntryComparisonTests(unittest.TestCase):
    def test_regime_is_causal_and_needs_220_sessions(self):
        d = pd.bdate_range('2020-01-01', periods=300)
        close = pd.Series(np.arange(300.)+100, index=d)
        result = market_regimes(close, d)
        self.assertTrue(result.regime.iloc[:219].eq('判定不可').all())
        self.assertTrue(result.regime.iloc[219:].eq('上昇').all())
        changed = close.copy(); changed.iloc[250:] = 1
        pd.testing.assert_frame_equal(result.iloc[:250], market_regimes(changed,d).iloc[:250])

    def test_falling_and_flat_are_distinct(self):
        d = pd.bdate_range('2020-01-01', periods=250)
        self.assertEqual(market_regimes(pd.Series(np.arange(350.,100.,-1),index=d),d).regime.iloc[-1], '下落')
        self.assertEqual(market_regimes(pd.Series(100.,index=d),d).regime.iloc[-1], 'その他')

    def test_current_day_price_used_but_not_future(self):
        d = pd.bdate_range('2020-01-01',periods=250)
        close=pd.Series(np.arange(250.)+100,index=d);close.iloc[-1]=1
        self.assertNotEqual(market_regimes(close,d).regime.iloc[-1], '上昇')

    def test_context_keeps_sell_and_prices_and_sorts_codes(self):
        d=pd.bdate_range('2020-01-01',periods=3)
        decisions={t:(np.ones(3,bool),np.array([False,True,False]),None) for t in ['B','A']}
        base=Context(d,{'B':None,'A':None},decisions,{0:['A']})
        masks=np.zeros((2,13,3),bool);masks[:,9,1]=True
        out=entry_context(base,masks,['B','A'],d,9)
        self.assertEqual(out.candidates,{1:['A','B']})
        self.assertIs(out.decisions,base.decisions);self.assertIs(out.prices,base.prices)
        self.assertEqual(base.candidates,{0:['A']})

    def test_not_ready_candidate_stops(self):
        d=pd.bdate_range('2020-01-01',periods=2)
        b=Context(d,{'A':None},{'A':(np.zeros(2,bool),None,None)},{})
        with self.assertRaises(ValueError):entry_context(b,np.ones((1,13,2),bool),['A'],d,9)

    def test_daily_equal_weight_differs_from_event_weight(self):
        d=pd.to_datetime(['2020-01-01','2020-01-01','2020-01-02'])
        self.assertAlmostEqual(day_average(d,[0.,0.,.3]),.15)

    def test_exact_four_saved_masks(self):
        self.assertEqual([s[2] for s in SETTINGS],[1,9,7,8])
        self.assertEqual(len({s[0] for s in SETTINGS}),4)

if __name__=='__main__':unittest.main()
