import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from stock_screener.linda_versions import ANTI_310
from stock_screener.morning_notification import (
    build_morning_preview,
    default_morning_settings,
    format_morning_preview,
    morning_decision_date,
)
from stock_screener.screening_workspace import scan_catalog, sessions


RUN_AT = '2026-11-04T08:00:00+09:00'
EXPECTED_DATE = pd.Timestamp('2026-11-02')


def catalog(*tickers):
    return pd.DataFrame([dict(ticker=ticker, name=f'検証銘柄{ticker}', asset_class='stock', lot_size=100)
                         for ticker in tickers])


def prices(volume=20_000_000., end='2026-11-02'):
    dates = sessions('2026-07-01', end)
    values = np.linspace(100., 200., len(dates))
    return pd.DataFrame(dict(Open=values, High=values + 1, Low=values - 1, Close=values,
                             **{'Adj Close': values}, Volume=volume), index=dates)


class MorningNotificationTests(unittest.TestCase):
    def test_closed_days_skip_prices(self):
        loader = Mock(side_effect=AssertionError('休場日に価格を読み込んだ'))
        for run_at in ('2026-11-03T08:00:00+09:00', '2026-11-07T08:00:00+09:00'):
            with self.subTest(run_at=run_at):
                preview = build_morning_preview(catalog('1111.T'), loader, run_at)
                self.assertEqual(preview['status'], 'closed')
                self.assertIsNone(preview['evaluation_date'])
                self.assertIsNone(preview['delivery_key'])
                self.assertIn('休場日', format_morning_preview(preview))
        loader.assert_not_called()

    def test_previous_session_uses_japanese_date_and_shared_calendar(self):
        self.assertEqual(morning_decision_date('2026-11-03T23:00:00+00:00'), EXPECTED_DATE)
        self.assertEqual(morning_decision_date('2026-11-09 08:00'), pd.Timestamp('2026-11-06'))
        loader = Mock(return_value={'1111.T': prices(end='2026-11-04')})
        preview = build_morning_preview(catalog('1111.T'), loader, RUN_AT)
        loader.assert_called_once_with(EXPECTED_DATE)
        self.assertEqual(preview['run_at'], RUN_AT)
        self.assertEqual(preview['evaluation_date'], '2026-11-02')

    def test_missing_stale_and_future_only_do_not_claim_no_signals(self):
        assets = catalog('1111.T', '2222.T')
        missing = build_morning_preview(assets, {}, RUN_AT)
        self.assertEqual(missing['status'], 'missing')
        self.assertEqual(missing['counts']['missing'], 2)
        data = {'1111.T': prices(end='2026-10-30'),
                '2222.T': prices(end='2026-11-04').loc['2026-11-04':]}
        stale = build_morning_preview(assets, data, RUN_AT)
        self.assertEqual(stale['status'], 'stale')
        self.assertEqual(stale['counts']['missing'], 1)
        self.assertEqual(stale['counts']['stale'], 1)
        self.assertEqual(stale['unavailable'][0]['latest_date'], '2026-10-30')
        self.assertIsNone(stale['unavailable'][1]['latest_date'])
        self.assertNotIn('0件', format_morning_preview(missing))
        self.assertNotIn('0件', format_morning_preview(stale))

    def test_no_signals_requires_resolved_scope(self):
        assets = catalog('1111.T', '2222.T')
        assets['market_start_date'] = ['2026-07-01', '2026-11-04']
        date_prices = {'1111.T': prices(), '2222.T': prices(end='2026-11-04')}
        zero = build_morning_preview(assets, date_prices, RUN_AT)
        self.assertEqual(zero['status'], 'ready')
        self.assertEqual(zero['counts']['not_yet_listed'], 1)
        self.assertEqual(zero['counts']['assessed'], 1)
        self.assertIn('買いシグナル 0件', format_morning_preview(zero))
        assets.loc[1, 'market_start_date'] = '2026-07-01'
        incomplete = build_morning_preview(assets, {'1111.T': prices()}, RUN_AT)
        self.assertEqual(incomplete['status'], 'partial')
        self.assertEqual(incomplete['counts']['unavailable'], 1)
        self.assertNotIn('0件', format_morning_preview(incomplete))

    def test_invalid_adjusted_close_and_zero_volume_cannot_displace_valid_candidates(self):
        assets = catalog('1111.T', '2222.T', '3333.T', '4444.T')
        data = {'1111.T': prices(), '2222.T': prices(100_000_000.),
                '3333.T': prices(100_000_000.), '4444.T': prices(100_000_000.)}
        data['2222.T'].loc[EXPECTED_DATE, 'Adj Close'] = np.nan
        data['3333.T'].loc[EXPECTED_DATE, 'Adj Close'] = -1
        data['4444.T'].loc[EXPECTED_DATE, 'Volume'] = 0
        settings = default_morning_settings()
        settings.maximum_candidates = 1

        def signal(frame, strategy, parameters, benchmark=None):
            self.assertEqual(strategy, ANTI_310)
            self.assertEqual(frame.index.max(), EXPECTED_DATE)
            return pd.DataFrame(dict(ready=True, buy_signal=True), index=frame.index)

        with patch('stock_screener.screening_workspace.evaluate_entry', side_effect=signal):
            preview = build_morning_preview(assets, data, RUN_AT, settings, max_hits=2)
        self.assertEqual(preview['status'], 'partial')
        self.assertEqual([row['ticker'] for row in preview['hits']], ['1111.T'])
        self.assertEqual(preview['counts']['unavailable'], 3)
        self.assertIn('調整終値', preview['unavailable'][0]['reason'])
        self.assertEqual(preview['unavailable_omitted'], 1)

    def test_current_strategy_and_turnover_order_match_screening(self):
        assets = catalog('1111.T', '2222.T', '3333.T')
        data = {'1111.T': prices(), '2222.T': prices(30_000_000.), '3333.T': prices(1.)}

        def signal(frame, strategy, parameters, benchmark=None):
            self.assertEqual(strategy, ANTI_310)
            return pd.DataFrame(dict(ready=True, buy_signal=True), index=frame.index)

        settings = default_morning_settings()
        with patch('stock_screener.screening_workspace.evaluate_entry', side_effect=signal):
            screen, _ = scan_catalog(assets, data, EXPECTED_DATE, settings)
            preview = build_morning_preview(assets, data, RUN_AT, max_hits=1)
        expected = screen.loc[screen['state'].eq('成立'), 'ticker'].tolist()
        self.assertEqual(expected, ['2222.T', '1111.T'])
        self.assertEqual(preview['status'], 'ready')
        self.assertEqual(preview['counts']['assessed'], 3)
        self.assertEqual(preview['counts']['hits'], len(expected))
        self.assertEqual([row['ticker'] for row in preview['hits']], expected[:1])
        self.assertEqual(preview['hits_omitted'], 1)
        self.assertIn('ほか 1件', format_morning_preview(preview))

    def test_delivery_key_is_stable_on_retries_and_scoped_to_settings_and_date(self):
        assets = catalog('1111.T', '2222.T')
        first = build_morning_preview(assets, {}, RUN_AT)
        retry = build_morning_preview(assets.iloc[::-1], {'1111.T': prices()},
                                      '2026-11-04T08:05:00+09:00', max_hits=1)
        changed = default_morning_settings()
        changed.minimum_turnover = 500_000_000
        self.assertEqual(first['delivery_key'], retry['delivery_key'])
        self.assertNotEqual(first['delivery_key'], build_morning_preview(assets, {}, RUN_AT, changed)['delivery_key'])
        self.assertNotEqual(first['delivery_key'], build_morning_preview(assets.iloc[:1], {}, RUN_AT)['delivery_key'])
        self.assertNotEqual(first['delivery_key'],
                            build_morning_preview(assets, {}, '2026-11-05 08:00')['delivery_key'])


if __name__ == '__main__':
    unittest.main()
