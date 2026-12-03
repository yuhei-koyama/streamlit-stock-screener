import unittest
import numpy as np
import pandas as pd
from stock_screener.downturn_analysis import monthly_intervals,rolling_intervals,sensitivity,merged_spells,attribution,risk
from stock_screener.trading_calendar import trading_day_mask,POLICY_2026


class DownturnTests(unittest.TestCase):
    def levels(self,start='2019-01-04',end='2022-02-28'):
        days=pd.date_range(start,end);days=days[trading_day_mask(days,POLICY_2026)]
        return pd.DataFrame({'all_country':np.linspace(100,110,len(days)),'baseline':np.linspace(100,120,len(days))},index=days)

    def test_first_and_last_partial_months_are_separate(self):
        x=self.levels('2026-01-05','2026-09-18');m=monthly_intervals(x)
        self.assertFalse(m.complete.iloc[0]);self.assertFalse(m.complete.iloc[-1])
        self.assertEqual(int(m.complete.sum()),7)
        self.assertTrue(rolling_intervals(x,m).empty)

    def test_months_compound_from_same_observed_endpoints(self):
        x=self.levels();m=monthly_intervals(x)
        self.assertAlmostEqual(np.prod(1+m.baseline),x.baseline.iloc[-1]/x.baseline.iloc[0])

    def test_all_rolling_windows_have_exact_length_and_no_reset(self):
        x=self.levels();m=monthly_intervals(x);r=rolling_intervals(x,m)
        for row in r.itertuples():
            self.assertEqual((row.end.to_period('M')-row.start.to_period('M')).n,row.months)
            self.assertAlmostEqual(row.market_return,x.at[row.end,'all_country']/x.at[row.start,'all_country']-1)
        self.assertTrue(set(r.months)=={12,24,36})

    def test_sensitivity_matches_known_linear_relationship(self):
        market=np.array([-.1,-.02,.03,.1]);s=sensitivity(2*market+.01,market)
        self.assertAlmostEqual(s['beta'],2);self.assertAlmostEqual(s['correlation'],1)
        self.assertTrue(sensitivity([.1,.2],[.1,.2])['small_sample'])
        self.assertTrue(np.isnan(sensitivity([1,1,1],[1,2,3])['correlation']))

    def test_positive_strategy_in_down_market_has_negative_capture(self):
        s=sensitivity([.02,.03,.04],[-.01,-.02,-.03])
        self.assertAlmostEqual(s['capture'],-1.5)
        self.assertAlmostEqual(s['correlation'],-1)

    def test_overlapping_windows_do_not_count_as_independent_spells(self):
        f=pd.DataFrame({'start':pd.to_datetime(['2020-01-01','2020-02-01','2022-01-01']),
                        'end':pd.to_datetime(['2020-12-31','2021-02-01','2022-02-01'])})
        self.assertEqual(len(merged_spells(f)),2)

    def test_attribution_separates_buy_sell_dividends_and_slippage(self):
        e=pd.DataFrame([dict(trade_id='A:1',kind='sell',quantity=10,base_price=12.,amount=119.,gross=np.nan,withheld=np.nan),
                        dict(trade_id='A:1',kind='dividend',quantity=10,base_price=np.nan,amount=8.,gross=10.,withheld=2.),
                        dict(trade_id='B:1',kind='buy',quantity=5,base_price=20.,amount=-101.,gross=np.nan,withheld=np.nan)])
        out=attribution({'A:1':100.},{'B:1':110.},e).set_index('trade_id')
        self.assertAlmostEqual(out.contribution.sum(),36.)
        self.assertAlmostEqual(out.slippage.sum(),2.)
        self.assertAlmostEqual(out.dividend_withheld.sum(),2.)

    def test_unrecovered_drawdown_is_not_reported_as_recovered(self):
        nav=pd.Series([100.,110.,90.,100.],index=pd.bdate_range('2020-01-06',periods=4))
        r=risk(nav);self.assertFalse(r['dd_recovered']);self.assertEqual(r['recovery_sessions'],2)
        self.assertAlmostEqual(r['max_drawdown'],90/110-1)


if __name__=='__main__':unittest.main()
