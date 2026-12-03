import unittest
from types import SimpleNamespace

import pandas as pd

from stock_screener.backtest import _exit_at_close
from stock_screener.backtest_signals import MINERVINI, RSI2
from stock_screener.finite_capital import FiniteCapitalConfig
from stock_screener.linda_versions import TV
from stock_screener.ratchet import update_breakeven
from stock_screener.screening_workspace import SearchSettings, exit_projection
from test_finite_capital import inputs, run
import test_whole_share_backtest


class BreakevenExitTests(unittest.TestCase):
    def test_threshold_fees_and_never_lower_stop(self):
        pos = dict(entry_price=100., entry_cost=101., quantity=1., stop=90.)
        self.assertFalse(update_breakeven(pos, 103.99, .04, .01, .005))
        self.assertTrue(update_breakeven(pos, 104., .04, .01, .005))
        self.assertAlmostEqual(pos['stop'] * .99 * .995, 101.)
        self.assertFalse(update_breakeven(pos, 110., .04, .01, .005))
        pos['stop'] = 120.
        self.assertFalse(update_breakeven(pos, 140., .04, .01, .005))
        self.assertEqual(pos['stop'], 120.)

    def test_eight_percent_and_invalid_settings(self):
        pos = dict(entry_price=100., entry_cost=100., quantity=1., stop=90.)
        self.assertFalse(update_breakeven(pos, 104., .08, 0., 0.))
        self.assertTrue(update_breakeven(pos, 108., .08, 0., 0.))
        self.assertEqual(SearchSettings(exit_policy='E').breakeven_trigger, .04)
        for constructor in (SearchSettings, FiniteCapitalConfig):
            for invalid in (0., .05, float('nan')):
                with self.assertRaises(ValueError):
                    constructor(breakeven_trigger=invalid)

    def test_strategy_b_sells_are_inherited(self):
        row = SimpleNamespace(High=120.)
        for strategy, signal, reason in (
            (TV, SimpleNamespace(ready=True, sell_signal=True), 'opposite_signal'),
            (RSI2, SimpleNamespace(ready=True, rsi=50.), 'rsi_recovery'),
            (MINERVINI, None, None),
        ):
            pos = dict(peak=100., stop=90., entry_session=0)
            self.assertEqual(_exit_at_close(pos, row, signal, 2, strategy, 'E', False), reason)
            if strategy == MINERVINI:
                self.assertEqual(pos['stop'], 108.)

    def test_finite_floor_starts_next_session_and_can_gap(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], ['Open', 'High', 'Low', 'Close']] = [100., 104., 99., 104.]
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 98.
        result = run(execution, flags, days, policy='E')
        trade = result.trades.iloc[0]
        self.assertEqual(trade.exit_date, days[2])
        self.assertEqual(trade.exit_reason, 'gap_stop')
        self.assertEqual(trade.exit_price, 98.)
        self.assertLess(trade.net_pnl, 0.)
        update = result.order_updates.query("event == 'update'").iloc[0]
        self.assertEqual(update.effective_from, days[2])
        self.assertEqual(update.stop, 100.)
        baseline = run(execution, flags, days, policy='B')
        self.assertTrue(baseline.trades.empty)

    def test_finite_uses_close_and_configurable_threshold(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], 'High'] = 110.
        self.assertTrue(run(execution, flags, days, policy='E').trades.empty)
        execution['1111.T'].loc[days[1], 'Close'] = 104.
        self.assertTrue(run(execution, flags, days, policy='E', breakeven_trigger=.08).trades.empty)

    def test_regular_lot_and_s_share_execution(self):
        helper = test_whole_share_backtest.WholeShareTests()
        for price, exit_index in ((1000., 3), (2000., 4)):
            data = helper.inputs(price=price)
            frame, days = data[0]['1111.T'], data[3]
            frame.loc[days[2], ['Open', 'High', 'Low', 'Close']] = [price, price*1.04, price*.99, price*1.04]
            frame.loc[days[3], ['Open', 'High', 'Low', 'Close']] = [price*1.02, price*1.02, price*.99, price]
            result = helper.run_case(data, policy='E')
            trade = result['trades'].iloc[0]
            self.assertEqual(trade.exit_date, days[exit_index])
            self.assertEqual(trade.exit_price, price)

    def test_protection_survives_split_and_dividend(self):
        helper = test_whole_share_backtest.WholeShareTests()
        data = helper.inputs(price=1000.)
        frame, days = data[0]['1111.T'], data[3]
        frame.loc[days[1], ['Open', 'High', 'Low', 'Close']] = [1000., 1040., 990., 1040.]
        data[2]['1111.T'][2] = (2., 5.)
        frame.loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 510.
        frame.loc[days[3], ['Open', 'High', 'Low', 'Close']] = [510., 510., 499., 505.]
        result = helper.run_case(data, policy='E')
        self.assertEqual(result['trades'].iloc[0].exit_price, 500.)
        self.assertEqual(result['trades'].iloc[0].quantity, 200)
        self.assertGreater(result['trades'].iloc[0].net_pnl, 0.)

    def test_projection_matches_next_session_stop(self):
        days = pd.date_range('2021-01-04', periods=2)
        ohlc = pd.DataFrame(dict(Open=[100., 101.], High=[104., 101.],
                                  Low=[99., 99.], Close=[104., 100.], Volume=1000.), index=days)
        pos, pnl, _ = exit_projection(100., ohlc.Close, None, 'E', .1, 1.,
                                      slippage=0., ohlc=ohlc, strategy_id=TV)
        self.assertTrue(pos['closed'])
        self.assertEqual(pos['exit_date'], '2021-01-05')
        self.assertEqual(pnl, 0.)


if __name__ == '__main__':
    unittest.main()
