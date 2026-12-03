import unittest
import numpy as np
import pandas as pd
from stock_screener.range_pilot import range_features,simulate,RangeSetting,settings
from stock_screener.trading_calendar import trading_day_mask,POLICY_2026


class RangePilotTests(unittest.TestCase):
    def fixture(self,n=8):
        days=pd.date_range('2019-01-04','2020-01-31');days=days[trading_day_mask(days,POLICY_2026)][:n]
        native=pd.DataFrame(dict(Open=110.,High=111.,Low=109.,Close=110.,Volume=1000.,CanBuy=True,CanSell=True),index=days)
        feature=pd.DataFrame(dict(adjusted_close=110.,lower=100.,upper=130.,entry_zone=False,rebound=True),index=days)
        feature.iloc[0,feature.columns.get_loc('entry_zone')]=True
        return native,feature

    def test_exactly_eight_unique_settings(self):
        self.assertEqual(len(settings()),8);self.assertEqual(len({s.id for s in settings()}),8)

    def test_features_use_only_previous_range_and_causal_prices(self):
        rng=np.random.default_rng(8);n=250;close=110+rng.normal(0,1,n)
        f=pd.DataFrame(dict(Open=close,High=close+2,Low=close-2,Close=close,Volume=1000.),index=pd.bdate_range('2020-01-06',periods=n))
        full=range_features(f);prefix=range_features(f.iloc[:200])
        pd.testing.assert_frame_equal(full.iloc[:200],prefix)
        f.iloc[-1,f.columns.get_loc('High')]=9999
        changed=range_features(f)
        self.assertEqual(full.upper.iloc[-1],changed.upper.iloc[-1])

    def test_new_position_is_next_open_and_target_stays_fixed(self):
        p,f=self.fixture();p.iloc[2,p.columns.get_loc('High')]=125
        f.iloc[1:,f.columns.get_loc('upper')]=9999
        r=simulate(p,f,{},RangeSetting(False,.8,.05))
        t=r['trades'].iloc[0]
        self.assertEqual(t.entry_date,p.index[1]);self.assertEqual(t.exit_date,p.index[2])
        self.assertAlmostEqual(t.exit_price,124.)

    def test_intraday_ambiguous_bar_prioritizes_stop(self):
        p,f=self.fixture();p.iloc[1,p.columns.get_loc('High')]=130;p.iloc[1,p.columns.get_loc('Low')]=100
        r=simulate(p,f,{},RangeSetting(False,.8,.05));t=r['trades'].iloc[0]
        self.assertEqual(t.exit_reason,'stop');self.assertTrue(t.ambiguous_oco)
        self.assertAlmostEqual(t.exit_price,110*1.0005*.95*.9995)

    def test_open_profit_is_processed_before_later_intraday_stop(self):
        p,f=self.fixture();p.iloc[2,:4]=[125,130,90,110]
        r=simulate(p,f,{},RangeSetting(False,.8,.05));t=r['trades'].iloc[0]
        self.assertEqual(t.exit_reason,'take_profit');self.assertAlmostEqual(t.exit_price,124.)

    def test_gap_outside_range_cancels_without_resizing(self):
        p,f=self.fixture();p.iloc[1,:4]=[99,111,98,110]
        r=simulate(p,f,{},RangeSetting(False,.8,.05))
        self.assertEqual(r['metrics']['purchases'],0)
        self.assertEqual(r['rejections'].iloc[0].reason,'open_below_fixed_lower')

    def test_gap_over_budget_is_rejected(self):
        p,f=self.fixture();p.iloc[1,:4]=[120,121,119,120]
        r=simulate(p,f,{},RangeSetting(False,.8,.05))
        self.assertEqual(r['metrics']['purchases'],0)
        self.assertEqual(r['rejections'].iloc[0].reason,'open_price_exceeds_order_budget')

    def test_s_stock_target_is_next_open_not_same_day_target(self):
        p,f=self.fixture();p.iloc[1,p.columns.get_loc('High')]=125;p.iloc[2,:4]=[112,113,111,112]
        r=simulate(p,f,{},RangeSetting(False,.8,.05),initial_cash=10_000)
        t=r['trades'].iloc[0];self.assertEqual(t.initial_order_type,'S')
        self.assertEqual(t.exit_date,p.index[2]);self.assertEqual(t.exit_reason,'S_next_open_take_profit')
        self.assertAlmostEqual(t.exit_price,112*.9995)

    def test_split_and_dividend_apply_to_preexisting_holding(self):
        p,f=self.fixture();p.iloc[2:,:4]=[55,55.5,54.5,55]
        r=simulate(p,f,{2:(2.,3.)},RangeSetting(buy_hold=True))
        self.assertEqual(r['positions'].iloc[0].quantity,18000)
        dividend=r['events'][r['events'].kind.eq('dividend')].iloc[0]
        self.assertAlmostEqual(dividend.amount,18000*3*.79685)
        self.assertAlmostEqual(r['daily'].nav.iloc[2]-r['daily'].nav.iloc[1],dividend.amount)

    def test_split_updates_fixed_levels(self):
        p,f=self.fixture();p.iloc[2:,:4]=[55,55.5,54.5,55]
        r=simulate(p,f,{2:(2.,0.)},RangeSetting(False,.8,.05));pos=r['positions'].iloc[0]
        self.assertAlmostEqual(pos.lower,50.);self.assertAlmostEqual(pos.upper,65.)
        self.assertAlmostEqual(pos.target,62.);self.assertAlmostEqual(pos.stop,110*1.0005*.95/2)

    def test_time_limit_uses_entry_day_zero_and_next_open(self):
        p,f=self.fixture(66);r=simulate(p,f,{},RangeSetting(False,.8,.05));t=r['trades'].iloc[0]
        self.assertEqual(t.trigger_date,p.index[61]);self.assertEqual(t.exit_date,p.index[62]);self.assertEqual(t.exit_reason,'time_limit')

    def test_lower_break_schedules_sale_and_does_not_move_target(self):
        p,f=self.fixture();p.iloc[:,:4]=[105,106,104,105];f['adjusted_close']=105.
        p.iloc[2,:4]=[100,101,99,99.5]
        r=simulate(p,f,{},RangeSetting(False,.8,.08));t=r['trades'].iloc[0]
        self.assertEqual(t.exit_reason,'range_break');self.assertEqual(t.exit_date,p.index[3])

    def test_purchase_on_split_day_adjusts_order_once(self):
        p,f=self.fixture();p.iloc[1:,:4]=[55,55.5,54.5,55]
        r=simulate(p,f,{1:(2.,0.)},RangeSetting(False,.8,.05));pos=r['positions'].iloc[0]
        self.assertEqual(pos.quantity,18100);self.assertAlmostEqual(pos.target,62.)
        self.assertAlmostEqual(pos.entry_fill_price,55*1.0005)

    def test_new_purchase_does_not_receive_ex_date_dividend(self):
        p,f=self.fixture();r=simulate(p,f,{1:(1.,3.)},RangeSetting(buy_hold=True))
        self.assertEqual(r['metrics']['net_dividends'],0.)

    def test_buy_hold_does_not_use_range_or_time_exits(self):
        p,f=self.fixture(66);p.iloc[2:,:4]=[90,91,89,90]
        r=simulate(p,f,{},RangeSetting(buy_hold=True))
        self.assertEqual(r['metrics']['purchases'],1);self.assertTrue(r['trades'].empty);self.assertEqual(len(r['positions']),1)

    def test_future_suffix_does_not_change_daily_accounts(self):
        p,f=self.fixture(20);short=simulate(p.iloc[:10],f.iloc[:10],{},RangeSetting(False,.8,.05));full=simulate(p,f,{},RangeSetting(False,.8,.05))
        pd.testing.assert_frame_equal(short['daily'],full['daily'].iloc[:10])


if __name__=='__main__':unittest.main()
