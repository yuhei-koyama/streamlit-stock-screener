import unittest

import numpy as np
import pandas as pd

from scripts.evaluate_whole_share_conditions import (
    add_ranks, dominance_pairs, liquidation_curve, neighborhood, overall_ranks, risk_score, verify_curve,
)
from tests import test_whole_share_backtest as fixture


class WholeShareEvaluationTests(unittest.TestCase):
    def test_liquidation_matches_split_dividend_fraction_terminal(self):
        helper = fixture.WholeShareTests()
        data = helper.inputs(price=3000.)
        execution, _, actions, days = data
        actions['1111.T'][2] = (.5, 5.)
        execution['1111.T'].loc[days[2]:, ['Open', 'High', 'Low', 'Close']] = 6500.
        result = helper.run_case(data)
        curve = liquidation_curve(result['daily'], result['events'], result['tax_events'], result['config'])
        verify_curve(curve, result['daily'], result['events'], result['config'])
        self.assertAlmostEqual(curve.nav.iloc[-1], result['metrics']['liquidation_nav'])

    def test_hypothetical_tax_uses_settlement_year_and_refund(self):
        days = pd.DatetimeIndex(['2025-12-24', '2025-12-25', '2025-12-26', '2025-12-29', '2025-12-30'])
        # 2025年に実現100、保有原価1000。含み損50の清算で同年だけ還付10が生じる。
        daily = pd.DataFrame(dict(nav=1030., market_value=950., tax_liability=20.), index=days)
        events = pd.DataFrame([
            dict(date=days[0], kind='buy', basis=1000., amount=-1000., trade_id='open'),
            dict(date=days[0], kind='buy', basis=100., amount=-100., trade_id='closed'),
            dict(date=days[0], kind='sell', basis=100., amount=200., trade_id='closed'),
        ])
        tax = pd.DataFrame([dict(trade_date=days[0], tax_year=2025, realized_pnl=100.)])
        cfg = dict(tax_rate=.2, commission=0., slippage=0.)
        curve = liquidation_curve(daily, events, tax, cfg)
        verify_curve(curve, daily, events, cfg)
        self.assertEqual(curve.hypothetical_incremental_tax.iloc[0], -10.)
        self.assertEqual(curve.settlement_year.iloc[-1], 2026)
        self.assertEqual(curve.hypothetical_incremental_tax.iloc[-1], 0.)
        self.assertEqual(curve.nav.iloc[0], 1040.)

    def test_risk_score_zero_and_negative_returns(self):
        values = risk_score([.1, 0., -.1, .1], [-.2, 0., -.2, 0.])
        np.testing.assert_allclose(values[:3], [.5, 0., -.5])
        self.assertEqual(values[3], np.inf)

    def test_worst_rank_then_average_then_wealth(self):
        frame = pd.DataFrame(dict(case_id=['a', 'b', 'c', 'd'],
            actual_score_rank=[1, 4, 4, 4], virtual_2016_2020_rank=[8, 4, 4, 4],
            virtual_2021_2025_rank=[1, 4, 3, 3], liquidation_nav=[200., 100., 110., 120.]))
        result = overall_ranks(frame)
        self.assertEqual(result.case_id.tolist(), ['d', 'c', 'b', 'a'])

    def test_ties_share_minimum_rank(self):
        frame = pd.DataFrame(dict(liquidation_nav=[100., 100., 90.],
            liquidation_max_drawdown=[-.2, -.2, -.3], liquidation_score=[.5, .5, .2]))
        ranked = add_ranks(frame)
        self.assertEqual(ranked.score_rank.tolist(), [1, 1, 3])

    def test_dominance_requires_no_worse_in_every_metric(self):
        frame = pd.DataFrame(dict(case_id=['a', 'b', 'c'], cagr=[.2, .1, .3], dd=[-.1, -.2, -.3]))
        pairs = dominance_pairs(frame, ['cagr', 'dd'])
        self.assertEqual(list(zip(pairs.better_case_id, pairs.worse_case_id)), [('a', 'b')])

    def test_numerical_noise_does_not_create_dominance(self):
        frame = pd.DataFrame(dict(case_id=['a', 'b'], cagr=[.1, .1 + 1e-13], dd=[-.2, -.2]))
        self.assertTrue(dominance_pairs(frame, ['cagr', 'dd']).empty)

    def test_neighbor_widths_use_adjacent_settings(self):
        frame = pd.DataFrame(dict(case_id=list('abcde'), strategy='x', exit_policy='A',
            stop_percent=[3, 5, 8, 10, 12], liquidation_cagr=[.1, .2, .3, .2, .1],
            liquidation_max_drawdown=[-.1, -.2, -.3, -.4, -.5], overall_rank=[5, 4, 1, 3, 2]))
        result = neighborhood(frame).set_index('case_id')
        self.assertEqual(result.loc['c', 'neighbor_stops'], '5% / 10%')
        self.assertEqual(result.loc['c', 'neighbor_worst_overall_rank'], 4)
        self.assertEqual(result.loc['a', 'neighbor_stops'], '5%')


if __name__ == '__main__':
    unittest.main()
