import unittest

import pandas as pd

from stock_screener.finite_capital import FiniteCapitalConfig
from stock_screener.linda_versions import TV
from stock_screener.ratchet import initialize_ratchet, update_ratchet
from stock_screener.screening_workspace import SearchSettings, exit_projection
from test_finite_capital import inputs, run
import test_whole_share_backtest


class ProgressiveExitTests(unittest.TestCase):
    def test_approved_levels_and_no_downward_update(self):
        pos = dict(entry_price=1000.)
        initialize_ratchet(pos, .08, .02, profit_multiple=.24/.02)
        self.assertEqual((pos['stop'], pos['target']), (920., 1240.))
        for close, stop, target in ((1020., 940., 1260.), (1040., 960., 1280.),
                                     (1080., 1000., 1320.), (1100., 1020., 1340.)):
            self.assertTrue(update_ratchet(pos, close, 'F'))
            self.assertEqual((pos['stop'], pos['target']), (stop, target))
        self.assertFalse(update_ratchet(pos, 1040., 'F'))
        self.assertEqual((pos['stop'], pos['target']), (1020., 1340.))

    def test_exact_boundary_and_multiple_steps(self):
        pos = dict(entry_price=123.45)
        initialize_ratchet(pos, .08, .01, profit_multiple=24.)
        boundary = pos['entry_price'] + 5 * pos['initial_risk']
        self.assertTrue(update_ratchet(pos, boundary, 'F'))
        self.assertEqual(pos['ratchet_step'], 5)
        self.assertFalse(update_ratchet(pos, boundary-1e-8, 'F'))
        self.assertEqual(pos['ratchet_step'], 5)

    def test_initial_profit_and_stop_are_independent_of_step(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        for step in (.01, .02, .04):
            result = run(execution, flags, days, policy='F', initial_stop=.05,
                         initial_profit=.18, progressive_step=step)
            order = result.order_updates.iloc[0]
            self.assertEqual(order.stop, 95.)
            self.assertEqual(order.target, 118.)
            self.assertEqual(order.initial_risk, 100.*step)

    def test_close_update_applies_next_session(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], ['Open', 'High', 'Low', 'Close']] = [100., 108., 93., 108.]
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 99.
        result = run(execution, flags, days, policy='F')
        trade = result.trades.iloc[0]
        self.assertEqual(trade.exit_date, days[2])
        self.assertEqual(trade.exit_price, 99.)
        self.assertEqual(trade.exit_reason, 'gap_stop')
        order = result.order_updates.query("event == 'update'").iloc[0]
        self.assertEqual(order.effective_from, days[2])
        self.assertEqual(order.stop, 100.)
        self.assertEqual(order.target, 132.)

    def test_existing_target_fills_before_close_update(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], ['Open', 'High', 'Low', 'Close']] = [100., 102., 99., 102.]
        execution['1111.T'].loc[days[2], ['Open', 'High', 'Low', 'Close']] = [102., 126., 102., 110.]
        result = run(execution, flags, days, policy='F')
        self.assertEqual(result.trades.iloc[0].exit_price, 126.)
        self.assertEqual(result.trades.iloc[0].exit_reason, 'take_profit')

    def test_opposite_signal_is_not_an_f_exit(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        flags['1111.T'].loc[days[1], 'sell_signal'] = True
        self.assertTrue(run(execution, flags, days, policy='F').trades.empty)
        self.assertEqual(run(execution, flags, days, policy='B').trades.iloc[0].exit_reason,
                         'opposite_signal')

    def test_untradable_day_does_not_raise_orders(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[2], ['High', 'Close', 'Volume']] = [108., 108., 0.]
        result = run(execution, flags, days, policy='F')
        self.assertTrue(result.order_updates.query("event == 'update'").empty)

    def test_s_share_touch_exits_next_open(self):
        helper = test_whole_share_backtest.WholeShareTests()
        data = helper.inputs(price=2000.)
        frame, days = data[0]['1111.T'], data[3]
        frame.loc[days[1], ['Open', 'High', 'Low', 'Close']] = [2000., 2160., 1990., 2160.]
        frame.loc[days[2], ['Open', 'High', 'Low', 'Close']] = [2100., 2120., 1990., 2050.]
        frame.loc[days[3]:, ['Open', 'High', 'Low', 'Close']] = 1900.
        result = helper.run_case(data, policy='F', initial_stop=.08)
        trade = result['trades'].iloc[0]
        self.assertEqual(trade.trigger_date, days[2])
        self.assertEqual(trade.exit_date, days[3])
        self.assertEqual(trade.exit_price, 1900.)

    def test_split_preserves_step_and_both_levels(self):
        helper = test_whole_share_backtest.WholeShareTests()
        data = helper.inputs(price=1000.)
        frame, days = data[0]['1111.T'], data[3]
        frame.loc[days[1], ['Open', 'High', 'Low', 'Close']] = [1000., 1040., 990., 1040.]
        data[2]['1111.T'][2] = (2., 0.)
        frame.loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 530.
        result = helper.run_case(data, policy='F', initial_stop=.08)
        order = result['order_updates'].query("event == 'update'").iloc[-1]
        self.assertEqual(order.stop, 490.)
        self.assertEqual(order.target, 650.)
        self.assertEqual(order.ratchet_step, 3)

    def test_projection_matches_finite_orders_and_old_settings_load(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], ['Open', 'High', 'Low', 'Close']] = [100., 104., 99., 104.]
        frame = execution['1111.T'].loc[days[1]:]
        pos, _, projection = exit_projection(100., frame.Close, None, 'F', .08, 1.,
            slippage=0., ohlc=frame, strategy_id=TV)
        result = run(execution, flags, days, policy='F')
        self.assertFalse(pos.get('closed', False))
        self.assertEqual(pos['stop'], result.positions.iloc[0].stop)
        self.assertEqual(pos['target'], result.positions.iloc[0].target)
        self.assertEqual(projection.stop.iloc[0], 96.)
        self.assertEqual(SearchSettings(**{'exit_policy': 'D'}).progressive_step, .02)

    def test_future_prices_do_not_change_prior_orders(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], ['High', 'Close']] = [104., 104.]
        before = run(execution, flags, days, policy='F').order_updates
        execution['1111.T'].loc[days[-1], ['Open', 'High', 'Low', 'Close']] = 500.
        after = run(execution, flags, days, policy='F').order_updates
        pd.testing.assert_frame_equal(before, after)

    def test_invalid_settings_are_rejected(self):
        for constructor in (FiniteCapitalConfig, SearchSettings):
            for field, value in (('progressive_step', .03), ('progressive_step', float('nan')),
                                  ('initial_profit', 0.), ('initial_profit', float('inf'))):
                with self.assertRaises(ValueError):
                    constructor(**{field: value})


if __name__ == '__main__':
    unittest.main()
