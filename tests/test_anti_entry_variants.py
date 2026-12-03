"""Anti買い3案の計算式と時点境界を検算する。"""

import unittest

import numpy as np
import pandas as pd

from stock_screener.anti import detect_anti_from_lines, evaluate_anti_310
from stock_screener.anti_entry_variants import entry_variants, variant_lines


class AntiEntryVariantTests(unittest.TestCase):
    def market(self, length=85):
        days = pd.bdate_range('2025-01-06', periods=length)
        day = np.arange(length)
        close = 90 + day / 2 + 4 * np.sin(day / 3) + 2 * np.sin(day / 1.9)
        prices = pd.DataFrame({'Close': close, 'High': close + 2}, index=days)
        reference = pd.Series(100 + day / 3 + 2 * np.sin(day / 6), index=days)
        baseline = pd.DataFrame({'ready': True, 'buy_signal': False, 'sell_signal': False}, index=days)
        return prices, reference, baseline, days

    def confirmation_sample(self, closes, highs, *, buy=(0,), sell=()):
        prices, reference, baseline, days = self.market(len(closes))
        prices['Close'], prices['High'] = closes, highs
        baseline.loc[days[list(buy)], 'buy_signal'] = True
        baseline.loc[days[list(sell)], 'sell_signal'] = True
        return prices, reference, baseline, days

    def test_ratio_formula_and_reuses_original_state_machine(self):
        prices, reference, baseline, days = self.market()
        close = 90 + np.linspace(0, 20, len(days)) + np.random.default_rng(5150).normal(size=len(days)).cumsum()
        prices['Close'], prices['High'] = close, close + 2
        expected_fast = prices.Close.rolling(3).mean() / prices.Close.rolling(10).mean() - 1
        expected_slow = expected_fast.rolling(16).mean()
        fast, slow = variant_lines(prices, reference)['ratio']
        pd.testing.assert_series_equal(fast, expected_fast, check_names=False)
        pd.testing.assert_series_equal(slow, expected_slow, check_names=False)
        expected = detect_anti_from_lines(expected_fast, expected_slow, strategy_id='expected',
                                          min_pullback_bars=3, allow_cross=True)
        result = entry_variants(prices, reference, baseline.iloc[31:], days)['ratio']
        self.assertTrue(expected.hook_long.any())
        np.testing.assert_array_equal(result.buy_signal, expected.hook_long.iloc[31:])
        self.assertTrue(result.ready.iloc[0])

    def test_relative_requires_same_date_and_has_no_fill_for_missing_reference(self):
        prices, reference, baseline, days = self.market()
        reference = reference.drop(days[29])
        reference.loc[days[58]] = 0
        aligned_reference = reference.reindex(days)
        relative = (prices.Close / aligned_reference.where(aligned_reference > 0)).to_frame('Close')
        expected = evaluate_anti_310(relative)
        result = entry_variants(prices, reference, baseline, days)['relative']
        np.testing.assert_array_equal(result.buy_signal, expected.hook_long)
        self.assertFalse(result.ready.iloc[29:55].any())
        self.assertTrue(result.ready.iloc[55])
        self.assertFalse(result.ready.iloc[58].item())

    def test_unobserved_stock_day_is_not_ready_without_inserting_an_observation(self):
        prices, reference, baseline, days = self.market()
        prices = prices.drop(days[29])
        result = entry_variants(prices, reference, baseline, days)
        for name in ('ratio', 'relative', 'confirmation'):
            with self.subTest(variant=name):
                self.assertFalse(result[name].ready.iloc[29].item())
                self.assertFalse(result[name].buy_signal.iloc[29].item())
                self.assertTrue(result[name].ready.iloc[30].item())

    def test_confirmation_is_strict_uses_exchange_day_three_and_emits_once(self):
        prices, reference, baseline, days = self.confirmation_sample(
            [100, 111, 110, 111, 115], [110, 114, 113, 114, 117],
        )
        prices = prices.drop(days[1])
        result = entry_variants(prices, reference, baseline, days)['confirmation']
        self.assertEqual(result.index[result.buy_signal].tolist(), [days[3]])
        self.assertFalse(result.ready.iloc[1].item())

    def test_expiry_counts_missing_sessions_and_rejects_invalid_origin_high(self):
        prices, reference, baseline, days = self.confirmation_sample(
            [100, 106, 107, 109, 115, 116, 117], [110, 107, 108, 110, np.inf, 118, 119], buy=(0, 4),
        )
        prices = prices.drop(days[[1, 2]])
        result = entry_variants(prices, reference, baseline, days)['confirmation']
        self.assertFalse(result.buy_signal.any())

    def test_pending_confirmation_has_priority_then_unconfirmed_new_buy_can_replace(self):
        for first_check, expected_day in [(111, 1), (107, 3)]:
            with self.subTest(first_check=first_check):
                prices, reference, baseline, days = self.confirmation_sample(
                    [100, first_check, 113, 117], [110, 116, 115, 118], buy=(0, 1),
                )
                result = entry_variants(prices, reference, baseline, days)['confirmation']
                self.assertEqual(result.index[result.buy_signal].tolist(), [days[expected_day]])

    def test_sell_wins_same_day_and_copies_unchanged_for_all_variants(self):
        prices, reference, baseline, days = self.confirmation_sample(
            [100, 111, 113, 115, 119], [110, 112, 114, 117, 120], buy=(0, 1, 3), sell=(1, 3),
        )
        result = entry_variants(prices, reference, baseline, days)
        self.assertFalse(result['confirmation'].buy_signal.any())
        for flags in result.values():
            pd.testing.assert_series_equal(flags.sell_signal, baseline.sell_signal)

    def test_future_price_changes_leave_all_prefix_flags_unchanged(self):
        prices, reference, baseline, days = self.market()
        baseline.loc[days[[29, 40, 57]], 'buy_signal'] = True
        cut = 52
        original = entry_variants(prices.iloc[:cut], reference.iloc[:cut], baseline.iloc[:cut], days[:cut])
        prices.iloc[cut:] *= 2
        reference.iloc[cut:] /= 3
        updated = entry_variants(prices, reference, baseline, days)
        for name, flags in original.items():
            pd.testing.assert_frame_equal(updated[name].iloc[:cut], flags)

    def test_empty_price_history_preserves_baseline_sell(self):
        prices, reference, baseline, days = self.market(5)
        baseline.loc[days[2], 'sell_signal'] = True
        result = entry_variants(prices.iloc[:0], reference, baseline, days)
        for flags in result.values():
            self.assertFalse(flags.ready.any())
            self.assertFalse(flags.buy_signal.any())
            pd.testing.assert_series_equal(flags.sell_signal, baseline.sell_signal)


if __name__ == '__main__':
    unittest.main()
