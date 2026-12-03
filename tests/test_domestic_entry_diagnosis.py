import unittest

import numpy as np
import pandas as pd

from stock_screener.domestic_entry_diagnosis import (features, settings, variant_masks,
    purchase_feasibility, direct_verify, SLIPPAGE)
from scripts.run_entry_horizon_diagnosis import horizon_outcomes


class DomesticEntryTests(unittest.TestCase):
    def frame(self,n=300):
        days = pd.bdate_range('2020-01-06',periods=n)
        close = np.linspace(100.,160.,n)
        f = pd.DataFrame(dict(Open=close,High=close+1,Low=close-1,Close=close,Volume=1000.),index=days)
        return f,pd.Series(2e8,index=days),pd.Series(100.,index=days)

    def test_plan_has_28_unique_settings(self):
        rows = settings()
        self.assertEqual(len(rows),28)
        self.assertEqual(sum(r['variant']=='base' for r in rows),10)

    def test_relative_recovery_requires_outperformance_and_cross(self):
        f,t,b = self.frame()
        f.iloc[-2,:4] = [140.,141.,139.,140.]
        f.iloc[-1,:4] = [159.,162.,158.,161.]
        self.assertTrue(features(f,t,b).relative_pullback20.iloc[-1])
        b.iloc[-1] = 1000.
        self.assertFalse(features(f,t,b).relative_pullback20.iloc[-1])

    def test_contraction_uses_prior_window_and_volume(self):
        f,t,b = self.frame()
        f.iloc[-21:-6,:4] = [100.,120.,80.,100.]
        f.iloc[-6:-1,:4] = [100.,102.,98.,100.]
        f.iloc[-1] = [121.,124.,120.,123.,1600.]
        self.assertTrue(features(f,t,b).contraction_breakout20.iloc[-1])
        f.iloc[-1,f.columns.get_loc('Volume')] = 1499.
        self.assertFalse(features(f,t,b).contraction_breakout20.iloc[-1])

    def test_rebound_requires_previous_high_and_positive_body(self):
        f,t,b = self.frame()
        f.iloc[-7:-1,:4] = [[100.,101.,99.,100.],[98.,99.,97.,98.],[96.,97.,95.,96.],
                              [94.,95.,93.,94.],[92.,93.,91.,92.],[90.,91.,89.,90.]]
        f.iloc[-1,:4] = [90.,93.,89.,92.]
        self.assertTrue(features(f,t,b).rebound_after_drop5.iloc[-1])
        f.iloc[-1,f.columns.get_loc('Close')] = 91.
        self.assertFalse(features(f,t,b).rebound_after_drop5.iloc[-1])

    def test_prefix_causality_for_all_feature_columns(self):
        f,t,b = self.frame(400)
        f.iloc[350:,:4] *= 100
        pd.testing.assert_frame_equal(features(f,t,b).iloc[:320],features(f.iloc[:320],t.iloc[:320],b.iloc[:320]))

    def test_filters_are_nested_and_missing_resets_preparation(self):
        f,t,b = self.frame()
        out = features(f,t,b)
        masks = variant_masks(out)
        self.assertTrue((~masks['both'] | masks['trend']).all())
        self.assertTrue((~masks['both'] | masks['quality']).all())
        self.assertTrue(out.trend_pass.iloc[-1])
        f.iloc[-5,:] = np.nan
        self.assertFalse(features(f,t,b).quality_ready.iloc[-1])
        self.assertFalse(features(f,t,b).trend_ready.iloc[-1])

    def test_purchase_quantity_fixed_before_gap(self):
        f,_,_ = self.frame(8)
        f.loc[:,'Close'] = 1000.
        f.loc[:,'Open'] = 1100.
        f['CanBuy'] = True
        out = purchase_feasibility(f,{},f.index)
        self.assertEqual(out.quantity.iloc[0],99)
        self.assertFalse(out.purchase_feasible.iloc[0])
        self.assertEqual(out.purchase_status.iloc[0],'next_open_exceeds_budget')

    def test_next_day_split_used_for_quantity(self):
        f,_,_ = self.frame(8)
        f.loc[:,'Close'] = 2000.
        f.loc[:,'Open'] = 1000.
        f['CanBuy'] = True
        out = purchase_feasibility(f,{1:(2.,0.)},f.index)
        self.assertEqual(out.quantity.iloc[0],99)
        self.assertTrue(out.purchase_feasible.iloc[0])
        f['CanBuy'] = False
        self.assertFalse(purchase_feasibility(f,{},f.index).purchase_feasible.any())

    def test_last_session_has_no_next_order_and_verifier_agrees(self):
        from scripts.run_domestic_entry_diagnosis import check_purchase_rows
        f,_,_ = self.frame(8)
        f['CanBuy'] = True
        out = purchase_feasibility(f,{},f.index)
        out['signal_date'] = f.index
        self.assertEqual(out.quantity.iloc[-1],0)
        self.assertEqual(out.purchase_status.iloc[-1],'no_next_session')
        self.assertEqual(check_purchase_rows(out,f,{},f.index),8)

    def test_direct_endpoint_and_window_review_detects_corruption(self):
        f,_,_ = self.frame(160)
        nav = pd.Series(np.linspace(10000.,12000.,len(f)),index=f.index)
        row = pd.concat([horizon_outcomes(f,f.index,nav,h) for h in (21,63,126)],ignore_index=True)
        for h in (21,63,126):
            mask = row.horizon.eq(h)
            ref = nav.shift(-h-1)/nav.shift(-1)-1
            row.loc[mask,'topix_return'] = ref.to_numpy()
        row['excess_topix'] = row.net_return-row.topix_return
        self.assertEqual(direct_verify(row,f,f.index,nav,nav),len(row))
        row.loc[0,'mae'] -= .01
        with self.assertRaises(AssertionError):
            direct_verify(row,f,f.index,nav,nav)


if __name__=='__main__':
    unittest.main()
