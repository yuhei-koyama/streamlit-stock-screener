import unittest

import numpy as np
import pandas as pd

from stock_screener.search import rsi
from stock_screener.trade_diagnostics import (DiagnosticMarket, FEATURE_NAMES, candidate_diagnostics,
    entry_features, filter_diagnostics, forward_returns, trade_diagnostics)
from tests import test_whole_share_backtest as fixture


def context(data):
    execution, _, actions, days = data
    tickers = tuple(sorted(execution))
    quotes = np.array([execution[t][['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(float) for t in tickers])
    shape = quotes.shape[:2]
    steps = np.ones(shape)
    dividend = np.zeros(shape)
    for i, ticker in enumerate(tickers):
        for session, (split, amount) in actions[ticker].items():
            steps[i, session] = split
            dividend[i, session] = amount
    scale = np.cumprod(steps, axis=1)
    dividend = np.cumsum(dividend * scale * (1 - .20315), axis=1)
    features = np.ones((*shape, len(FEATURE_NAMES)))
    features[:, :, 0] = 2e9
    return DiagnosticMarket(tickers, days, quotes, np.isfinite(quotes).all(axis=2) & (quotes > 0).all(axis=2),
                            scale, steps, dividend, features, np.ones(len(days)) * 100)


class TradeDiagnosticTests(unittest.TestCase):
    def diagnostics(self, data, policy='A'):
        result = fixture.WholeShareTests().run_case(data, policy=policy, slippage=.0005)
        market = context(data)
        trades = trade_diagnostics(market, result['events'], result['trades'], result['positions'],
                                   result['terminal_sales'], result['order_updates'])
        return result, trades, market

    def test_trade_pnl_reconciles_splits_dividends_and_fraction_cash(self):
        data = fixture.WholeShareTests().inputs(price=3000.)
        data[2]['1111.T'][2] = (.5, 5.)
        data[0]['1111.T'].loc[data[3][2]:, ['Open', 'High', 'Low', 'Close']] = 6200.
        result, details, _ = self.diagnostics(data)
        self.assertAlmostEqual(details.pnl.sum() - result['metrics']['total_capital_tax'],
                               result['metrics']['liquidation_nav'] - 1_000_000)
        self.assertTrue(details.fractional_action.iloc[0])

    def test_exit_day_later_high_is_excluded_from_peak(self):
        data = fixture.WholeShareTests().inputs(price=500.)
        data[0]['1111.T'].loc[data[3][2], ['Open', 'High', 'Low', 'Close']] = [500., 10000., 400., 800.]
        _, details, _ = self.diagnostics(data)
        self.assertLess(details.peak_high_reference.iloc[0], 0.)
        self.assertEqual(details.positive_profit_given_back.iloc[0], 0.)

    def test_s_delay_uses_trigger_date_and_splits_units(self):
        data = fixture.WholeShareTests().inputs(price=2000.)
        data[0]['1111.T'].loc[data[3][2], ['Open', 'High', 'Low', 'Close']] = [2000., 2000., 1700., 1900.]
        data[0]['1111.T'].loc[data[3][3]:, ['Open', 'High', 'Low', 'Close']] = 1600.
        result, details, _ = self.diagnostics(data)
        self.assertTrue(details.s_price_exit.iloc[0])
        self.assertEqual(details.trigger_to_exit_sessions.iloc[0], 1)
        quantity = result['trades'].quantity.iloc[0]
        self.assertAlmostEqual(details.delay_close_reference_delta.iloc[0], (1600 - 1900) * .9995 * quantity)

    def test_forward_endpoint_is_fixed_and_missing_paths_are_flagged(self):
        data = fixture.WholeShareTests().inputs(price=100.)
        market = context(data)
        values, _, _ = forward_returns(market, [0], [3], 2)
        self.assertTrue(np.isnan(values[0]))
        market.valid[0, 2] = False
        market.__post_init__()
        values, _, valid = forward_returns(market, [0], [1], 2)
        self.assertFalse(valid[0])
        self.assertTrue(np.isnan(values[0]))

    def test_forward_split_and_net_dividend_units(self):
        data = fixture.WholeShareTests().inputs(price=100.)
        data[2]['1111.T'][2] = (2., 5.)
        data[0]['1111.T'].loc[data[3][2]:, ['Open', 'High', 'Low', 'Close']] = 50.
        values, _, _ = forward_returns(context(data), [0], [1], 2)
        expected = (2 * 50 * .9995 + 10 * (1 - .20315)) / (100 * 1.0005) - 1
        self.assertAlmostEqual(values[0], expected)

    def test_filters_show_both_removed_winners_and_losses(self):
        frame = pd.DataFrame(dict(turnover20=[1e7, 1e7, 2e9], above200=1., market_up=1.,
            relative20=0., ma20_gap=0., atr_rate=.02, entry_quantity=100., complete_path=True,
            pnl=[100., -50., 30.]))
        result = filter_diagnostics(frame)
        row = result[(result.rule.eq('売買代金10億円以上')) & result.quality.eq('all_reference')].iloc[0]
        self.assertEqual(row.removed_winners_profit, 100.)
        self.assertEqual(row.removed_losers_loss, 50.)
        self.assertEqual(row.standalone_reference_effect, -50.)

    def test_features_do_not_use_future_data(self):
        days = pd.bdate_range('2020-01-06', periods=260)
        close = pd.Series(np.linspace(100, 150, len(days)), index=days)
        frame = pd.DataFrame(dict(Open=close, High=close + 1, Low=close - 1, Close=close, Volume=10000.))
        before = entry_features(frame, pd.Series(1e9, index=days), close, rsi(close, 2))
        changed = frame.copy()
        changed.loc[days[230]:, ['Open', 'High', 'Low', 'Close']] *= 2
        after = entry_features(changed, pd.Series(1e9, index=days), close, rsi(changed.Close, 2))
        pd.testing.assert_frame_equal(before.iloc[:230], after.iloc[:230])

    def test_candidate_reconciliation_and_reference_quantity(self):
        data = fixture.WholeShareTests().inputs(price=2000.)
        result, _, market = self.diagnostics(data)
        frame = candidate_diagnostics(market, result['events'], result['rejections'])
        self.assertEqual(int(frame.executed.sum()), 1)
        self.assertEqual(frame.reference_quantity.iloc[0], result['positions'].entry_quantity.iloc[0])


if __name__ == '__main__':
    unittest.main()
