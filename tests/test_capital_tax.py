import unittest

import pandas as pd

from stock_screener.capital_tax import CapitalTaxLedger, settlement_sessions
from stock_screener.finite_capital import FiniteCapitalConfig
from tests.test_finite_capital import inputs, run
from scripts.run_after_tax_preparation import indicators
from stock_screener.backtest_signals import STRATEGIES


class CapitalTaxTests(unittest.TestCase):
    def test_no_pre_listing_history_is_unready_for_every_strategy(self):
        frame = pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'],
                             index=pd.DatetimeIndex([]), dtype=float)
        for strategy in STRATEGIES:
            output = indicators(({'9999.T': frame}, frame.Close, strategy))['9999.T']
            self.assertTrue(output.empty)
            self.assertEqual(output.ready.dtype, bool)

    def ledger(self, rate=.20315):
        return CapitalTaxLedger(rate, settlement_sessions())

    def test_profit_loss_and_delayed_refund(self):
        ledger = self.ledger()
        self.assertAlmostEqual(ledger.sell('2021-01-04', 100, 'gain'), 20.315)
        self.assertEqual(ledger.sell('2021-01-05', -60, 'loss'), 0)
        self.assertAlmostEqual(ledger.liability, 8.126)
        self.assertAlmostEqual(ledger.receivable, 12.189)
        self.assertEqual(ledger.release(pd.Timestamp('2021-01-06')), 0)
        self.assertAlmostEqual(ledger.release(pd.Timestamp('2021-01-07')), 12.189)
        self.assertEqual(ledger.receivable, 0)

    def test_loss_cannot_refund_prior_year_tax(self):
        ledger = self.ledger()
        ledger.sell('2020-12-28', 100, 'old_gain')
        ledger.sell('2020-12-29', -100, 'next_year_loss')
        self.assertEqual([e['tax_year'] for e in ledger.events], [2020, 2021])
        self.assertAlmostEqual(ledger.liability, 20.315)
        self.assertEqual(ledger.receivable, 0)

    def test_negative_year_pnl_has_no_tax_and_no_carry(self):
        ledger = self.ledger()
        ledger.sell('2020-12-28', -100, 'loss')
        ledger.sell('2021-01-04', 100, 'gain')
        self.assertAlmostEqual(ledger.liability, 20.315)

    def test_settlement_transition_and_trading_only_halt(self):
        ledger = self.ledger()
        self.assertEqual(ledger.settlement_date('2019-07-12'), pd.Timestamp('2019-07-18'))
        self.assertEqual(ledger.settlement_date('2019-07-16'), pd.Timestamp('2019-07-18'))
        self.assertEqual(ledger.settlement_date('2020-09-29'), pd.Timestamp('2020-10-01'))
        self.assertEqual(ledger.settlement_date('2025-12-30'), pd.Timestamp('2026-01-06'))

    def test_same_day_gains_after_pending_refund(self):
        ledger = self.ledger()
        reserves = [ledger.sell('2021-01-04', pnl, str(i))
                    for i, pnl in enumerate((100, -100, 100))]
        self.assertAlmostEqual(sum(reserves), 40.63)
        self.assertAlmostEqual(ledger.liability, 20.315)
        self.assertAlmostEqual(ledger.receivable, 20.315)
        self.assertAlmostEqual(sum(reserves) - ledger.receivable, ledger.liability)

    def test_tax_reserve_restricts_same_open_purchase(self):
        execution, flags, days = inputs(('1111.T', '2222.T'), periods=4)
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        flags['1111.T'].loc[days[1], 'sell_signal'] = True
        flags['2222.T'].loc[days[1], 'buy_signal'] = True
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 110.
        untaxed = run(execution, flags, days, policy='B', purchase_budget=100.)
        taxed = run(execution, flags, days, policy='B', purchase_budget=100., tax_rate=.20315)
        self.assertAlmostEqual(taxed.daily.nav.iloc[-1], 107.9685)
        self.assertEqual(len(untaxed.positions), 1)
        self.assertAlmostEqual(taxed.daily.tax_liability.iloc[-1], 2.0315)
        execution, flags, days = inputs(('1111.T', '2222.T', '3333.T'), periods=4)
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        flags['1111.T'].loc[days[1], 'sell_signal'] = True
        flags['2222.T'].loc[days[1], 'buy_signal'] = True
        flags['3333.T'].loc[days[1], 'buy_signal'] = True
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 110.
        untaxed = run(execution, flags, days, policy='B', initial_cash=190.)
        taxed = run(execution, flags, days, policy='B', initial_cash=190., tax_rate=.20315)
        self.assertEqual(len(untaxed.positions), 2)
        self.assertEqual(len(taxed.positions), 1)
        self.assertEqual(taxed.rejections.iloc[-1].reason, 'insufficient_cash')
        self.assertAlmostEqual(taxed.contributions.total_pnl.sum(),
                               taxed.daily.nav.iloc[-1] - 190 + taxed.metrics['tax_liability'])

    def test_invalid_rate_and_missing_settlement_calendar(self):
        for rate in (-.1, 1, float('nan')):
            with self.assertRaises(ValueError):
                FiniteCapitalConfig(tax_rate=rate)
        with self.assertRaises(ValueError):
            self.ledger().settlement_date('2026-12-30')


if __name__ == '__main__':
    unittest.main()
