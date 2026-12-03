import unittest

import numpy as np
import pandas as pd

from stock_screener.finite_capital import FiniteCapitalConfig, run_finite_capital_backtest
from stock_screener.strategy_search import SearchSetting, basic_settings, features, search_flags
from stock_screener.volatility import wilder_atr
from tests.test_finite_capital import inputs, run


class StrategySearchTests(unittest.TestCase):
    def test_unique_48_settings(self):
        settings = basic_settings()
        self.assertEqual(len(settings), 48)
        self.assertEqual(len({s.id for s in settings}), 48)

    def test_atr_seed_wilder_and_gap_reset(self):
        days = pd.bdate_range('2021-01-04', periods=35)
        frame = pd.DataFrame(dict(Open=100., High=102., Low=98., Close=100.), index=days)
        series = wilder_atr(frame)
        self.assertTrue(series.iloc[:13].isna().all())
        self.assertEqual(series.iloc[13], 4)
        frame.iloc[14] = np.nan
        series = wilder_atr(frame)
        self.assertTrue(series.iloc[14:28].isna().all())
        self.assertEqual(series.iloc[28], 4)

    def test_features_and_signals_have_no_future_dependence(self):
        days = pd.bdate_range('2021-01-04', periods=400)
        close = np.linspace(100, 300, 400)
        frame = pd.DataFrame(dict(Open=close, High=close + 1, Low=close - 1,
                                 Close=close, Volume=10000000.), index=days)
        turnover = pd.Series(2e9, index=days)
        before = features(frame, turnover)
        changed = frame.copy()
        changed.iloc[350:, :4] *= 3
        after = features(changed, turnover)
        pd.testing.assert_frame_equal(before.iloc[:350], after.iloc[:350])
        for setting in basic_settings():
            pd.testing.assert_frame_equal(search_flags(before, setting, pd.Series(True, index=days)).iloc[:350],
                                          search_flags(after, setting, pd.Series(True, index=days)).iloc[:350])

    def flags(self, tickers=('1111.T', '2222.T')):
        execution, flags, days = inputs(tickers)
        for ticker, frame in flags.items():
            frame['strategy_id'] = 'after_tax_search_test'
            frame['atr'] = 2.
            frame['candidate_score'] = 1. if ticker == '2222.T' else .5
            frame['market_pass'] = True
            frame.loc[days[0], 'buy_signal'] = True
        return execution, flags, days

    def execute(self, execution, flags, days, **kwargs):
        cfg = FiniteCapitalConfig(start=str(days[0].date()), end=str(days[-1].date()),
            initial_cash=100., commission=0, slippage=0, allocation=.5,
            max_positions=1, atr_multiple=2, **kwargs)
        return run_finite_capital_backtest(execution, flags, 'after_tax_search_test', 'A',
                                          days, dict.fromkeys(execution, 'stock'), cfg)

    def test_rank_position_cap_and_dynamic_budget(self):
        execution, flags, days = self.flags()
        result = self.execute(execution, flags, days)
        self.assertEqual(result.positions.ticker.tolist(), ['2222.T'])
        self.assertEqual(result.positions.entry_cost.iloc[0], 50.)
        self.assertEqual(result.positions.stop.iloc[0], 96.)

    def test_atr_update_only_applies_next_day(self):
        execution, flags, days = self.flags(('1111.T',))
        execution['1111.T'].loc[days[1], ['Open', 'High', 'Low', 'Close']] = [100, 110, 99, 110]
        execution['1111.T'].loc[days[2], ['Open', 'High', 'Low', 'Close']] = [104, 108, 103, 107]
        result = self.execute(execution, flags, days)
        self.assertEqual(result.trades.exit_date.iloc[0], days[2])
        self.assertEqual(result.trades.exit_price.iloc[0], 104.)
        self.assertAlmostEqual(result.trades.net_pnl.iloc[0], 2.)

    def test_monthly_rotation_exit_and_market_filter(self):
        execution, flags, days = self.flags(('1111.T',))
        flags['1111.T']['market_pass'] = False
        result = self.execute(execution, flags, days, rebalance_monthly=True)
        self.assertTrue(result.positions.empty)
        self.assertIn('market_filter', result.rejections.reason.tolist())

    def test_invalid_atr_stop_does_not_spend_cash(self):
        execution, flags, days = self.flags(('1111.T',))
        flags['1111.T']['atr'] = 100.
        result = self.execute(execution, flags, days)
        self.assertEqual(result.daily.cash.iloc[-1], 100.)
        self.assertIn('invalid_initial_stop', result.rejections.reason.tolist())

    def test_month_end_rotation_sells_at_next_open_and_reuses_cash(self):
        execution, flags, _ = self.flags()
        days = pd.DatetimeIndex(['2021-01-28', '2021-01-29', '2021-02-01',
                                 '2021-02-02', '2021-02-03', '2021-02-04'])
        for ticker in execution:
            execution[ticker].index = days
            flags[ticker].index = days
            flags[ticker]['buy_signal'] = True
        flags['1111.T'].loc[days[1]:, 'candidate_score'] = 2.
        result = self.execute(execution, flags, days, rebalance_monthly=True)
        self.assertEqual(result.trades.ticker.tolist(), ['2222.T'])
        self.assertEqual(result.trades.exit_date.iloc[0], days[2])
        self.assertEqual(result.trades.exit_reason.iloc[0], 'monthly_rotation')
        self.assertEqual(result.positions.ticker.tolist(), ['1111.T'])
        self.assertEqual(result.positions.entry_date.iloc[0], days[2])


if __name__ == '__main__':
    unittest.main()
