import unittest
import numpy as np
import pandas as pd
from scripts.analyze_concentration_market_evidence import risk_metrics,rolling_windows,trade_details


class EvidenceTests(unittest.TestCase):
    def test_drawdown_depth_duration_and_last_equal_peak(self):
        d=pd.bdate_range('2021-01-04',periods=7)
        nav=pd.Series([100.,110.,99.,110.,110.,100.,110.],index=d)
        r,e,_=risk_metrics(nav)
        self.assertAlmostEqual(r['max_drawdown'],-.1)
        self.assertAlmostEqual(r['ulcer_index'],np.sqrt((.1**2+(1-100/110)**2)/7))
        self.assertEqual(r['underwater_days'],2)
        self.assertEqual(e.peak_date.iloc[-1],d[4])
        self.assertEqual(e.trading_sessions.iloc[-1],2)

    def test_unrecovered_is_not_reported_as_recovered(self):
        d=pd.bdate_range('2021-01-04',periods=4)
        r,e,_=risk_metrics(pd.Series([100.,90.,95.,92.],index=d))
        self.assertFalse(r['longest_recovered'])
        self.assertEqual(r['longest_duration'],3)
        self.assertEqual(r['longest_recovered_duration'],0)

    def test_rolling_uses_complete_month_end_lags(self):
        d=pd.bdate_range('2019-01-01','2021-06-30')
        nav=pd.Series(np.arange(len(d))+1_000_000.,index=d)
        a,b=rolling_windows(nav,12),rolling_windows(nav,24)
        self.assertEqual(len(a),18); self.assertEqual(len(b),6)
        first=a.iloc[0]
        self.assertEqual(first.start,pd.Timestamp('2019-01-31'))
        self.assertEqual(first.end,pd.Timestamp('2020-01-31'))
        self.assertAlmostEqual(first.total_return,nav.loc[first.end]/nav.loc[first.start]-1)

    def test_trade_economics_includes_partial_and_terminal_value(self):
        d=pd.Timestamp('2021-01-04')
        e=pd.DataFrame([
            dict(kind='buy',trade_id='X:1',ticker='X',date=d,signal_date=d,quantity=2,amount=-100.),
            dict(kind='partial_sell',trade_id='X:1',ticker='X',date=d,signal_date=d,quantity=1,amount=60.),
            dict(kind='dividend',trade_id='X:1',ticker='X',date=d,signal_date=d,quantity=1,amount=2.)])
        r=dict(events=e,positions=pd.DataFrame([dict(trade_id='X:1',market_value=70.)]),
               tax_events=pd.DataFrame([dict(tax_change=2.)]),
               curve=pd.DataFrame([dict(nav=1_000_028.,sell_cost=1.,hypothetical_incremental_tax=1.)]))
        t=trade_details(r)
        self.assertAlmostEqual(t.economic_pnl.iloc[0],32.)


if __name__=='__main__': unittest.main()
