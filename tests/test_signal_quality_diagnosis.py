import unittest
import numpy as np
import pandas as pd
from stock_screener.signal_quality_diagnosis import settings, extra_masks, day_cells, choose_controls
from stock_screener.linda_versions import ANTI_310, evaluate_version


class SignalQualityTests(unittest.TestCase):
    def frame(self):
        rng = np.random.default_rng(127)
        close = 100 * np.exp(np.cumsum(rng.normal(0, .03, 350)))
        return pd.DataFrame(dict(Open=close, High=close * 1.02, Low=close * .98,
                                 Close=close, Volume=rng.integers(1000, 10000, len(close))),
                            index=pd.bdate_range('2020-01-06', periods=len(close)))

    def test_13_settings_unique(self):
        self.assertEqual(len(settings()), 13)
        self.assertEqual(len({r['setting_id'] for r in settings()}), 13)

    def test_future_changes_cannot_change_past_signals(self):
        frame = self.frame()
        out = evaluate_version(frame, ANTI_310)
        base = out.ready & out.buy_signal
        full = extra_masks(frame, base)
        short = frame.iloc[:220]
        prefix = extra_masks(short, base.iloc[:220])
        np.testing.assert_array_equal(full[:, :220], prefix)
        frame.iloc[220:, :4] *= 20
        changed = extra_masks(frame, base)
        np.testing.assert_array_equal(changed[:, :220], prefix)

    def test_confirmation_requires_current_price_and_prior_volume(self):
        frame = self.frame().iloc[:35].copy()
        frame.loc[:, 'Volume'] = 1000
        frame.iloc[-1, frame.columns.get_loc('Volume')] = 1500
        frame.iloc[-1, frame.columns.get_loc('Close')] = frame.High.iloc[-2] + 1
        base = pd.Series(True, index=frame.index)
        masks = extra_masks(frame, base)
        self.assertTrue(masks[3:, -1].all())
        frame.iloc[-1, frame.columns.get_loc('Volume')] = 1499
        masks = extra_masks(frame, base)
        self.assertTrue(masks[3, -1])
        self.assertFalse(masks[4:, -1].any())

    def test_volume_warmup_is_not_filled(self):
        frame = self.frame().iloc[:20]
        masks = extra_masks(frame, pd.Series(True, index=frame.index))
        self.assertFalse(masks[4:].any())

    def test_prelisting_empty_prefix_has_no_signals(self):
        frame = self.frame().iloc[:0]
        base = pd.Series(False, index=pd.bdate_range('2019-01-04', periods=20))
        np.testing.assert_array_equal(extra_masks(frame, base), np.zeros((6, 20), bool))

    def test_tied_features_stay_together_and_bad_values_are_excluded(self):
        values = np.tile([100, 1e8, .03], (8, 1)).astype(float)
        values[-1, 1] = np.nan
        cells = day_cells(values, np.array([True] * 6 + [False, True]))
        self.assertEqual(len(set(cells[:6])), 1)
        np.testing.assert_array_equal(cells[6:], [-1, -1])

    def test_controls_are_reproducible_and_never_self(self):
        a = choose_controls([0, 1, 3, 4], 1, '1234.T', '2020-01-06')
        b = choose_controls([0, 1, 3, 4], 1, '1234.T', '2020-01-06')
        np.testing.assert_array_equal(a, b)
        self.assertFalse((a == 1).any())
        self.assertTrue(np.isin(a, [0, 3, 4]).all())

    def test_single_member_cell_remains_unmatched(self):
        np.testing.assert_array_equal(choose_controls([5], 5, '1234.T', '2020-01-06'), [-1] * 20)


if __name__ == '__main__':
    unittest.main()
