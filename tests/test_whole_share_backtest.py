import unittest

import numpy as np
import pandas as pd

from scripts.run_whole_share_comparison import verify_result
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.finite_capital import FiniteCapitalConfig
from stock_screener.whole_share_backtest import compile_context, purchase_quantity, run_whole_share_backtest


class WholeShareTests(unittest.TestCase):
    def inputs(self, price=1000., tickers=('1111.T',)):
        days = pd.DatetimeIndex(['2021-01-04', '2021-01-05', '2021-01-06', '2021-01-07', '2021-01-08'])
        execution, flags, actions = {}, {}, {}
        for ticker in tickers:
            execution[ticker] = pd.DataFrame(dict(Open=price, High=price, Low=price, Close=price,
                Volume=1000., CanBuy=True, CanSell=True), index=days)
            flags[ticker] = pd.DataFrame(dict(ready=True, buy_signal=False, sell_signal=False,
                                             strategy_id=STRATEGIES[0]), index=days)
            flags[ticker].loc[days[0], 'buy_signal'] = True
            actions[ticker] = {}
        return execution, flags, actions, days

    def run_case(self, data, policy='A', **kwargs):
        execution, flags, actions, days = data
        ctx = compile_context(execution, flags, actions, days, STRATEGIES[0])
        cfg = FiniteCapitalConfig(start=str(days[0].date()), end=str(days[-1].date()),
            **dict(dict(initial_cash=1_000_000, purchase_budget=100_000,
                        commission=0., slippage=0., initial_stop=.1, tax_rate=.20315), **kwargs))
        result = run_whole_share_backtest(ctx, cfg, policy)
        verify_result(result, ctx)
        return result

    def test_purchase_floor_and_one_lot_cap(self):
        self.assertEqual(purchase_quantity(500, 100_000), 100)
        self.assertEqual(purchase_quantity(1000, 100_000), 100)
        self.assertEqual(purchase_quantity(1000.5, 100_000), 99)
        self.assertEqual(purchase_quantity(100_001, 100_000), 0)
        self.assertEqual(purchase_quantity(np.nan, 100_000), 0)
        result = self.run_case(self.inputs(price=500.))
        self.assertEqual(result['positions'].quantity.iloc[0], 100)
        self.assertEqual(result['daily'].cash.iloc[-1], 950_000)
        self.assertEqual(result['order_updates'].effective_from.iloc[0], result['positions'].entry_date.iloc[0])

    def test_s_stop_waits_for_next_open(self):
        data = self.inputs(price=2000.)
        execution, _, _, days = data
        execution['1111.T'].loc[days[2], ['Open', 'High', 'Low', 'Close']] = [2000., 2000., 1700., 1900.]
        execution['1111.T'].loc[days[3]:, ['Open', 'High', 'Low', 'Close']] = 1600.
        result = self.run_case(data)
        trade = result['trades'].iloc[0]
        self.assertEqual(trade.entry_quantity, 50)
        self.assertEqual(trade.exit_date, days[3])
        self.assertEqual(trade.exit_price, 1600.)
        self.assertEqual(trade.trigger_date, days[2])
        self.assertEqual(result['daily'].positions.loc[days[2]], 1)

    def test_lot_stop_executes_intraday(self):
        data = self.inputs(price=1000.)
        execution, _, _, days = data
        execution['1111.T'].loc[days[2], ['Open', 'High', 'Low', 'Close']] = [1000., 1000., 800., 950.]
        result = self.run_case(data)
        trade = result['trades'].iloc[0]
        self.assertEqual(trade.exit_date, days[2])
        self.assertEqual(trade.exit_price, 900.)

    def test_dividend_and_split_do_not_duplicate_price_return(self):
        data = self.inputs(price=1000.)
        execution, _, actions, days = data
        actions['1111.T'][2] = (2., 5.)
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 500.
        result = self.run_case(data)
        self.assertEqual(result['positions'].quantity.iloc[0], 200)
        self.assertEqual(result['positions'].entry_cost.iloc[0], 100_000)
        self.assertEqual(result['dividends'].gross.iloc[0], 1000.)
        self.assertAlmostEqual(result['daily'].nav.iloc[-1], 1_000_796.85)
        self.assertAlmostEqual(result['metrics']['liquidation_nav'], 1_000_796.85)

    def test_entry_day_dividend_is_not_received(self):
        data = self.inputs()
        data[2]['1111.T'][1] = (1., 10.)
        result = self.run_case(data)
        self.assertTrue(result['dividends'].empty)

    def test_known_next_day_split_is_reflected_in_order_quantity(self):
        data = self.inputs(price=2500.)
        execution, _, actions, days = data
        actions['1111.T'][1] = (5., 0.)
        execution['1111.T'].loc[days[1]:, ['Open', 'High', 'Low', 'Close']] = 500.
        result = self.run_case(data)
        self.assertEqual(result['positions'].quantity.iloc[0], 100)
        self.assertEqual(result['positions'].entry_cost.iloc[0], 50_000)

    def test_fraction_cash_recorded_and_provisional(self):
        data = self.inputs(price=3000.)
        execution, _, actions, days = data
        actions['1111.T'][2] = (.5, 0.)
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 6000.
        result = self.run_case(data)
        self.assertEqual(result['positions'].quantity.iloc[0], 16)
        self.assertEqual(result['metrics']['fraction_cash_events'], 1)
        self.assertFalse(result['metrics']['price_comparable'])
        self.assertAlmostEqual(result['metrics']['liquidation_nav'], 1_000_000)

    def test_cash_priority_and_fixed_budget(self):
        data = self.inputs(price=2000., tickers=('3333.T', '2222.T', '1111.T'))
        result = self.run_case(data, initial_cash=250_000)
        self.assertEqual(result['positions'].ticker.tolist(), ['1111.T', '2222.T'])
        self.assertEqual(result['rejections'].reason.tolist(), ['insufficient_cash'])

    def test_s_sale_unavailable_carries_forward(self):
        data = self.inputs(price=2000.)
        execution, _, _, days = data
        execution['1111.T'].loc[days[2], ['Open', 'High', 'Low', 'Close']] = [2000., 2000., 1700., 1900.]
        execution['1111.T'].loc[days[3], 'Volume'] = 0
        execution['1111.T'].loc[days[4], ['Open', 'High', 'Low', 'Close']] = 1600.
        result = self.run_case(data)
        self.assertEqual(result['trades'].exit_date.iloc[0], days[4])
        self.assertEqual(result['metrics']['held_gap_events'], 1)

    def test_s_take_profit_queues_market_sale(self):
        data = self.inputs(price=2000.)
        execution, _, _, days = data
        execution['1111.T'].loc[days[2], ['Open', 'High', 'Low', 'Close']] = [2000., 2600., 2000., 2500.]
        execution['1111.T'].loc[days[3]:, ['Open', 'High', 'Low', 'Close']] = 2400.
        result = self.run_case(data, policy='C')
        trade = result['trades'].iloc[0]
        self.assertEqual(trade.exit_date, days[3])
        self.assertEqual(trade.exit_price, 2400.)
        self.assertTrue(trade.exit_reason.startswith('S_next_open_'))

    def test_quantity_uses_signal_close_and_gap_budget_is_recorded(self):
        data = self.inputs(price=2000.)
        execution, _, _, days = data
        execution['1111.T'].loc[days[1]:, ['Open', 'High', 'Low', 'Close']] = 2100.
        result = self.run_case(data)
        self.assertTrue(result['positions'].empty)
        self.assertEqual(result['rejections'].reason.iloc[0], 'open_price_exceeds_order_budget')
        self.assertEqual(result['daily'].nav.iloc[-1], 1_000_000.)

    def test_realized_gain_tax_and_same_year_loss_refund(self):
        data = self.inputs(price=1000., tickers=('1111.T', '2222.T'))
        execution, flags, _, days = data
        flags['1111.T'].loc[days[1], 'sell_signal'] = True
        flags['2222.T'].loc[days[0], 'buy_signal'] = False
        flags['2222.T'].loc[days[2], 'buy_signal'] = True
        flags['2222.T'].loc[days[3], 'sell_signal'] = True
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 1100.
        execution['2222.T'].loc[days[4], ['Open', 'High', 'Low', 'Close']] = 950.
        result = self.run_case(data, policy='B')
        self.assertAlmostEqual(result['metrics']['total_capital_tax'], 5000 * .20315)
        self.assertTrue(result['tax_events'].tax_change.lt(0).any())
        self.assertAlmostEqual(result['metrics']['liquidation_nav'], 1_000_000 + 5000 * (1 - .20315))

    def test_s_ratchet_update_is_effective_from_next_session(self):
        data = self.inputs(price=2000.)
        execution, _, _, days = data
        execution['1111.T'].loc[days[2], ['Open', 'High', 'Low', 'Close']] = [2000., 2250., 1900., 2200.]
        execution['1111.T'].loc[days[3], ['Open', 'High', 'Low', 'Close']] = [2200., 2200., 1900., 2100.]
        execution['1111.T'].loc[days[4], ['Open', 'High', 'Low', 'Close']] = 2050.
        result = self.run_case(data, policy='D')
        self.assertEqual(result['trades'].trigger_date.iloc[0], days[3])
        self.assertEqual(result['trades'].exit_date.iloc[0], days[4])

    def test_a_future_price_change_does_not_change_past_daily_state(self):
        original = self.inputs(price=2000.)
        changed = self.inputs(price=2000.)
        changed[0]['1111.T'].loc[changed[3][4], ['Open', 'High', 'Low', 'Close']] = 1600.
        left = self.run_case(original)
        right = self.run_case(changed)
        pd.testing.assert_frame_equal(left['daily'].iloc[:4], right['daily'].iloc[:4])


if __name__ == '__main__':
    unittest.main()
