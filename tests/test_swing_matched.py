import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.run_swing_matched import tax_liquidation
import scripts.run_swing_matched as matched
from stock_screener.finite_capital import FiniteCapitalConfig, run_finite_capital_backtest
from stock_screener.linda_versions import TV
from stock_screener.trading_calendar import POLICY_2026, trading_day_mask
from tests.test_finite_capital import inputs


class MatchedSwingTests(unittest.TestCase):
    def test_zero_volume_terminal_holding_is_reference_tax_value(self):
        days = pd.date_range(matched.START, matched.END)
        days = days[trading_day_mask(days, POLICY_2026)]
        prices = pd.DataFrame(dict(Open=100., High=101., Low=99., Close=100.,
            Volume=1000., LotSize=1., Split=1., Dividend=0., DividendPayDate=pd.NaT), index=days)
        prices.loc[days[-1], 'Volume'] = 0
        flags = pd.DataFrame(dict(buy_signal=False, sell_signal=False, ready=True, strategy_id=TV), index=days)
        flags.loc[days[0], 'buy_signal'] = True
        context = ({'1111.T':prices}, {'1111.T':flags}, days, pd.Series(100., index=days), ['1111.T'])
        with tempfile.TemporaryDirectory() as name, patch.object(matched, 'CONTEXT', context):
            record = matched.execute_case(TV, 'A', .08, Path(name)/'case')
        self.assertEqual(record['unavailable_terminal_sale_positions'], 1)
        self.assertFalse(record['after_tax_comparable'])
        self.assertIsNone(record['after_tax_outperformed'])

    def test_2026_calendar_requires_explicit_policy_and_skips_silver_week(self):
        dates=pd.DatetimeIndex(['2026-09-21','2026-09-22','2026-09-23','2026-09-24','2026-09-25','2026-09-28'])
        self.assertEqual(trading_day_mask(dates,POLICY_2026).tolist(),[False,False,False,True,True,True])
        with self.assertRaises(ValueError): trading_day_mask(dates)

    def test_2026_normal_entry_uses_next_session(self):
        execution,flags,_=inputs(periods=3)
        days=pd.DatetimeIndex(['2026-09-24','2026-09-25','2026-09-28'])
        for frame in [*execution.values(),*flags.values()]: frame.index=days
        flags['1111.T'].loc[days[0],'buy_signal']=True
        cfg=FiniteCapitalConfig(start='2026-09-24',end='2026-09-28',initial_cash=200,purchase_budget=100,
                                commission=0,slippage=0,calendar_policy=POLICY_2026)
        result=run_finite_capital_backtest(execution,flags,TV,'A',days,{'1111.T':'stock'},cfg)
        self.assertEqual(result.positions.iloc[0].entry_date,days[1])
        self.assertEqual(result.metrics['final_nav'],200)

    def test_terminal_tax_nets_realized_and_unrealized_with_sale_cost(self):
        held=pd.DataFrame(dict(market_value=[120.],unrealized_pnl=[20.]))
        result=tax_liquidation(20,held,920,1000,.0005)
        self.assertAlmostEqual(result['liquidation_profit_before_tax'],39.94)
        self.assertAlmostEqual(result['estimated_tax'],39.94*.20315)
        result=tax_liquidation(-50,held,850,1000,.0005)
        self.assertEqual(result['estimated_tax'],0)


if __name__=='__main__': unittest.main()
