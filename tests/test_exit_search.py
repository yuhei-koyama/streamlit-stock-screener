import unittest
from pathlib import Path
import tempfile

import pandas as pd

from stock_screener.finite_capital import FiniteCapitalConfig
from stock_screener.ratchet import update_profit_trailing
from test_finite_capital import inputs, run
import test_whole_share_backtest
from scripts.run_exit_setting_search import PREVIOUS, label, metadata, neighborhood, plan, report, comparisons


class ProfitTrailingTests(unittest.TestCase):
    def test_activation_floor_peak_and_no_downward_change(self):
        pos = dict(entry_price=1000., entry_cost=1000., quantity=1., stop=920.)
        self.assertFalse(update_profit_trailing(pos, 1070., .08, 0., .0005))
        self.assertTrue(update_profit_trailing(pos, 1080., .08, 0., .0005))
        self.assertAlmostEqual(pos['stop'], 1000./.9995)
        self.assertTrue(update_profit_trailing(pos, 1200., .08, 0., .0005))
        self.assertEqual(pos['stop'], 1104.)
        self.assertFalse(update_profit_trailing(pos, 1120., .08, 0., .0005))
        self.assertEqual(pos['stop'], 1104.)
        self.assertEqual(pos['trailing_highest_close'], 1200.)

    def test_b_condition_switch(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        flags['1111.T'].loc[days[1], 'sell_signal'] = True
        self.assertTrue(run(execution, flags, days, policy='G').trades.empty)
        result = run(execution, flags, days, policy='G', trailing_with_b=True)
        self.assertEqual(result.trades.iloc[0].exit_reason, 'opposite_signal')
        self.assertEqual(result.trades.iloc[0].exit_date, days[2])

    def test_close_update_is_next_session(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], ['Open','High','Low','Close']] = [100.,108.,93.,108.]
        execution['1111.T'].loc[days[2]:, ['Open','High','Low','Close']] = 99.
        result = run(execution, flags, days, policy='G')
        self.assertEqual(result.trades.iloc[0].exit_date, days[2])
        self.assertEqual(result.trades.iloc[0].exit_price, 99.)
        update = result.order_updates.query("event == 'update'").iloc[0]
        self.assertEqual(update.effective_from, days[2])

    def test_high_without_close_does_not_activate(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], 'High'] = 120.
        result = run(execution, flags, days, policy='G')
        self.assertTrue(result.order_updates.query("event == 'update'").empty)

    def test_untradable_price_does_not_activate(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[2], ['High','Close','Volume']] = [120.,120.,0.]
        result = run(execution, flags, days, policy='G')
        self.assertTrue(result.order_updates.query("event == 'update'").empty)

    def test_s_share_repeats_existing_next_open_execution(self):
        helper = test_whole_share_backtest.WholeShareTests()
        data = helper.inputs(price=2000.)
        frame, days = data[0]['1111.T'], data[3]
        frame.loc[days[1], ['Open','High','Low','Close']] = [2000.,2160.,1990.,2160.]
        frame.loc[days[2], ['Open','High','Low','Close']] = [2100.,2120.,1990.,2050.]
        frame.loc[days[3]:, ['Open','High','Low','Close']] = 1900.
        result = helper.run_case(data, policy='G')
        self.assertEqual(result['trades'].iloc[0].trigger_date, days[2])
        self.assertEqual(result['trades'].iloc[0].exit_date, days[3])

    def test_split_adjusts_peak_and_activation_stays_active(self):
        helper = test_whole_share_backtest.WholeShareTests()
        data = helper.inputs(price=1000.)
        frame, days = data[0]['1111.T'], data[3]
        frame.loc[days[1], ['Open','High','Low','Close']] = [1000.,1080.,990.,1080.]
        data[2]['1111.T'][2] = (2., 0.)
        frame.loc[days[2]:, ['Open','High','Low','Close']] = 550.
        result = helper.run_case(data, policy='G', trailing_distance=.04)
        self.assertEqual(result['positions'].trailing_highest_close.iloc[0], 550.)
        self.assertEqual(result['positions'].stop.iloc[0], 528.)

    def test_extended_settings_and_validation(self):
        for trigger in (.12,.16):
            self.assertEqual(FiniteCapitalConfig(breakeven_trigger=trigger).breakeven_trigger, trigger)
        self.assertEqual(FiniteCapitalConfig(progressive_step=.08).progressive_step,.08)
        for values in (dict(trailing_with_b=1),dict(trailing_distance=.05)):
            with self.assertRaises(ValueError):
                FiniteCapitalConfig(**values)

    def test_f_eight_percent_matches_d(self):
        execution, flags, days = inputs()
        flags['1111.T'].loc[days[0], 'buy_signal'] = True
        execution['1111.T'].loc[days[1], ['High','Close']] = [108.,108.]
        d = run(execution,flags,days,policy='D')
        f = run(execution,flags,days,policy='F',progressive_step=.08)
        pd.testing.assert_frame_equal(d.daily,f.daily)
        pd.testing.assert_frame_equal(d.trades,f.trades)
        pd.testing.assert_frame_equal(d.order_updates,f.order_updates)


class ExitSearchPlanTests(unittest.TestCase):
    def frame(self):
        previous=pd.read_csv(PREVIOUS/'all_conditions.csv',float_precision='round_trip')
        cases=plan(previous)
        rows=[]
        for index,case in enumerate(cases):
            row=dict(case_id=case['case_id'],strategy=case['strategy'],exit_policy=case['exit_policy'],
                variant=case['variant'],liquidation_nav=1_000_000.+index,liquidation_cagr=.1,
                liquidation_max_drawdown=-.2,liquidation_score=.5,price_comparable=False,
                quality_status='参考値',beats_all_country=False,excess_yen=-1_000_000.,wealth_rank=index+1)
            rows.append(metadata(row,case))
        return pd.DataFrame(rows)

    def test_exact_grid_counts_and_neighborhood(self):
        frame=self.frame()
        self.assertEqual(len(frame),175)
        self.assertEqual(frame.reused.sum(),63)
        self.assertEqual(frame.family.value_counts().to_dict(),dict(F=84,G=42,E=28,A=7,B=7,C=7))
        self.assertEqual(len(comparisons(frame)),147)
        near=neighborhood(frame,2_000_000.)
        self.assertEqual(len(near),154)
        self.assertTrue(near.neighbor_count.between(1,4).all())

    def test_report_accepts_all_variants(self):
        frame=self.frame()
        for row in frame.itertuples():
            self.assertTrue(label(row))
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            report(root,frame,frame,comparisons(frame),neighborhood(frame,2_000_000.))
            self.assertIn('175条件',(root/'REPORT.md').read_text(encoding='utf-8'))
            self.assertEqual((root/'BY_ENTRY.md').read_text(encoding='utf-8').count('## '),7)


if __name__ == '__main__':
    unittest.main()
