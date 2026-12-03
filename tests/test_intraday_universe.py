import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import unittest

import pandas as pd

from scripts.run_intraday_universe import calculate_signals, checked_cache, save_cache, verify_result
from scripts.run_intraday_universe_parallel import execute_case, initialize_context
from stock_screener.exploratory_data import digest
from stock_screener.intraday import IntradayConfig, intraday_signals, run_intraday_backtest
from stock_screener.linda_versions import TV
from tests.test_intraday import inputs


class UniverseExecutionTests(unittest.TestCase):
    def test_parallel_case_matches_shared_execution(self):
        prices, flags, days, daily = inputs()
        ticker = '1111.T'
        flags[ticker].iloc[0, flags[ticker].columns.get_loc('buy_signal')] = True
        cfg = IntradayConfig(start=str(days[0].date()), end=str(days[-1].date()),
            window='morning_0900_0930', commission=0, initial_stop=.003)
        expected = run_intraday_backtest(prices, flags, TV, 'A', days, daily, cfg)
        context = (prices, flags, daily, {}, days, days, pd.Series(100., index=days),
                   daily[ticker].Close, [ticker])
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'context.pickle'
            save_cache(path, context)
            key = dict(asset_class='stock', window=cfg.window, strategy_id=TV, exit_policy='A', initial_stop=.003)
            target = Path(name) / 'case'
            with ProcessPoolExecutor(max_workers=1, initializer=initialize_context,
                                     initargs=(str(path), digest(path))) as executor:
                record = executor.submit(execute_case, key, str(target)).result()
            self.assertEqual(record['final_nav'], expected.metrics['final_nav'])
            self.assertTrue(record['accounting_passed'])
            actual = pd.read_csv(target / 'trades.csv', float_precision='round_trip')
            pd.testing.assert_frame_equal(actual[['quantity', 'net_pnl', 'costs']],
                                          expected.trades[['quantity', 'net_pnl', 'costs']])

    def test_parallel_and_cached_signals_match_shared_serial_calculation(self):
        prices, _, days, _ = inputs(('1111.T', '2222.T'))
        expected = intraday_signals(prices, TV, days)
        with tempfile.TemporaryDirectory() as name:
            for _ in range(2):
                actual = calculate_signals(Path(name), prices, {}, days, TV, workers=2)
                for ticker in prices:
                    pd.testing.assert_frame_equal(actual[ticker], expected[ticker])

    def test_removing_never_candidate_keeps_all_execution_and_accounting(self):
        prices, flags, days, daily = inputs(('1111.T', '2222.T', '3333.T'))
        flags['2222.T'].iloc[0, flags['2222.T'].columns.get_loc('buy_signal')] = True
        flags['3333.T'].iloc[0, flags['3333.T'].columns.get_loc('buy_signal')] = True
        for window in ('full_session', 'morning_0900_0930'):
            for policy in 'ABCD':
                cfg = IntradayConfig(start=str(days[0].date()), end=str(days[-1].date()),
                    window=window, initial_cash=100000, purchase_budget=100000, commission=0)
                full = run_intraday_backtest(prices, flags, TV, policy, days, daily, cfg)
                selected = ['2222.T', '3333.T']
                reduced = run_intraday_backtest({t: prices[t] for t in selected},
                    {t: flags[t] for t in selected}, TV, policy, days,
                    {t: daily[t] for t in selected}, cfg)
                for name in ('bars', 'daily', 'trades', 'positions', 'rejections', 'order_updates', 'quality_events'):
                    pd.testing.assert_frame_equal(getattr(full, name), getattr(reduced, name))
                self.assertEqual(full.metrics, reduced.metrics)
                verify_result(reduced, cfg)

    def test_incomplete_terminal_accounting_is_checked(self):
        prices, flags, days, daily = inputs()
        flags['1111.T'].iloc[0, flags['1111.T'].columns.get_loc('buy_signal')] = True
        daily['1111.T'].iloc[0, daily['1111.T'].columns.get_loc('Volume')] = 0
        cfg = IntradayConfig(start=str(days[0].date()), end=str(days[-1].date()), commission=0)
        result = run_intraday_backtest(prices, flags, TV, 'A', days, daily, cfg)
        check = verify_result(result, cfg)
        self.assertFalse(check['all_sessions_flat'])
        self.assertEqual(result.metrics['run_status'], 'incomplete_missing_terminal_price')

    def test_cached_batch_detects_tampering(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'signals.pickle'
            save_cache(path, {'ticker': '1111.T'})
            self.assertEqual(checked_cache(path), {'ticker': '1111.T'})
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                checked_cache(path)


if __name__ == '__main__':
    unittest.main()
