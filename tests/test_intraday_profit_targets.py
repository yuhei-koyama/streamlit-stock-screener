import unittest

from stock_screener.intraday import IntradayConfig, run_intraday_backtest
from stock_screener.linda_versions import TV
from stock_screener.ratchet import initialize_ratchet, update_ratchet
from tests.test_intraday import inputs


class ProfitTargetTests(unittest.TestCase):
    def test_wider_initial_target_keeps_ratchet_step_size(self):
        for policy in 'CD':
            position = dict(entry_price=100.)
            initialize_ratchet(position, .008, .005, profit_multiple=6)
            self.assertEqual(position['target'], 103.)
            update_ratchet(position, 100.6, policy)
            self.assertAlmostEqual(position['stop'], 99.7)
            self.assertEqual(position['target'], 103. if policy == 'C' else 103.5)

    def test_old_position_without_multiplier_uses_three_r(self):
        position = dict(entry_price=100., initial_risk=.5, ratchet_step=0, stop=99.5)
        update_ratchet(position, 100.6, 'D')
        self.assertEqual(position['target'], 102.)

    def test_wider_target_changes_price_exit_through_normal_entry(self):
        prices, flags, days, daily = inputs()
        flags['1111.T'].iloc[0, flags['1111.T'].columns.get_loc('buy_signal')] = True
        prices['1111.T'].iloc[1, prices['1111.T'].columns.get_loc('High')] = 102.
        configs = dict(start=str(days[0].date()), end=str(days[-1].date()),
            window='morning_0900_0930', commission=0, slippage=0)
        normal = run_intraday_backtest(prices, flags, TV, 'C', days, daily, IntradayConfig(**configs))
        wider = run_intraday_backtest(prices, flags, TV, 'C', days, daily, IntradayConfig(**configs, profit_multiple=6))
        self.assertEqual(normal.trades.iloc[0].exit_reason, 'take_profit')
        self.assertAlmostEqual(normal.trades.iloc[0].exit_price, 101.5)
        self.assertEqual(wider.trades.iloc[0].exit_reason, 'window_end')

    def test_invalid_target_multiple_is_rejected(self):
        for multiple in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                IntradayConfig('2026-09-24', '2026-09-24', profit_multiple=multiple)


if __name__ == '__main__':
    unittest.main()
