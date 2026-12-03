import unittest
import numpy as np
import pandas as pd

from scripts.review_and_swing_capital import check_scheduled_exit,check_stop
from tests import test_and_swing as core_tests
from stock_screener.and_swing import swing_settings


class AndSwingReviewTests(unittest.TestCase):
    def fixture(self):
        helper = core_tests.AndSwingTests()
        result,ctx = helper.execute('first_signal')
        days,anti,rsi,prices = helper.fixture()
        setting = next(x for x in swing_settings() if x['kind']=='and' and x['mode']=='first_signal')
        return result['trades'].iloc[0].to_dict(),setting,days,anti,rsi,prices

    def test_actual_first_signal_is_verified_against_original_rsi(self):
        t,s,d,a,r,_ = self.fixture()
        checked = check_scheduled_exit(t,s,d,np.ones(len(d),bool),a,r)
        self.assertEqual(checked['cause'],'rsi_recovery')

    def test_early_trigger_without_original_signal_is_rejected(self):
        t,s,d,a,r,_ = self.fixture()
        t['trigger_date'] = d[1]
        with self.assertRaises(AssertionError):
            check_scheduled_exit(t,s,d,np.ones(len(d),bool),a,r)

    def test_skipping_sellable_session_is_rejected(self):
        t,s,d,a,r,_ = self.fixture()
        t['exit_date'] = d[4]
        with self.assertRaises(AssertionError):
            check_scheduled_exit(t,s,d,np.ones(len(d),bool),a,r)

    def test_s_trigger_price_is_connected_across_next_day_split(self):
        d = pd.bdate_range('2021-01-04',periods=5)
        prices = pd.DataFrame(dict(Open=2000.,High=2000.,Low=2000.,Close=2000.),index=d)
        prices.loc[d[2],['Low','Close']] = [1700.,1900.]
        prices.loc[d[3],:] = 900.
        t = dict(trade_id='X',ticker='X',adjusted_entry_price=1000.,trigger_date=d[2],
                 exit_date=d[3],exit_reason='S_next_open_stop',exit_price=900.)
        result = check_stop(t,prices,d,np.ones(len(d),bool),{3:(2.,0.)},d,0.)
        self.assertEqual(result['stop_price_at_trigger'],1840.)


if __name__=='__main__':
    unittest.main()
