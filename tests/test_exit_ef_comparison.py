from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from scripts.run_exit_ef_comparison import (
    annual_rows, case_label, configuration, paired_comparisons, report, validate_config, variants, verify_files,
)
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.exploratory_data import digest


class ExitEFComparisonTests(unittest.TestCase):
    def test_exact_35_new_and_28_reused_settings(self):
        settings = variants()
        self.assertEqual(len(STRATEGIES)*len(settings), 35)
        self.assertEqual(len(STRATEGIES)*4, 28)
        self.assertEqual(len({(p, v) for p, v, _ in settings}), 5)
        for policy, _, overrides in settings:
            cfg = configuration(**overrides)
            self.assertEqual(cfg.initial_stop,.08)
            self.assertEqual(cfg.initial_cash,1_000_000)
            self.assertEqual(cfg.initial_profit,.24)
            self.assertEqual(cfg.commission,0.)
            self.assertEqual(cfg.slippage,.0005)
            self.assertIn(policy,('E','F'))

    def test_baseline_missing_inactive_fields_is_compatible(self):
        config = asdict(configuration()) | dict(strategy=STRATEGIES[0], exit_policy='D')
        for name in ('breakeven_trigger','initial_profit','progressive_step'):
            config.pop(name)
        validate_config(config,STRATEGIES[0],'D',{})
        config['tax_rate']=0.
        with self.assertRaises(ValueError):
            validate_config(config,STRATEGIES[0],'D',{})

    def test_new_active_parameter_mismatch_fails(self):
        config = asdict(configuration(progressive_step=.01)) | dict(strategy=STRATEGIES[0],exit_policy='F')
        with self.assertRaises(ValueError):
            validate_config(config,STRATEGIES[0],'F',dict(progressive_step=.02))

    def test_existing_ef_config_without_later_trailing_fields(self):
        for policy in ('E','F'):
            config = asdict(configuration()) | dict(strategy=STRATEGIES[0],exit_policy=policy)
            config.pop('trailing_distance')
            config.pop('trailing_with_b')
            validate_config(config,STRATEGIES[0],policy,{})

    def test_comparisons_use_correct_entry_and_exit_baseline(self):
        rows=[]
        for strategy in STRATEGIES:
            for index,(policy,variant,_) in enumerate([(p,'baseline',{}) for p in 'ABCD']+variants()):
                rows.append(dict(strategy=strategy,exit_policy=policy,case_id=strategy+policy+variant,
                    liquidation_nav=1000.+index,liquidation_cagr=index*.01,
                    liquidation_max_drawdown=-.30+index*.01,trade_count=index,price_comparable=False))
        result=paired_comparisons(pd.DataFrame(rows))
        self.assertEqual(len(result),35)
        self.assertFalse(result.price_comparable.any())
        for row in result.itertuples():
            expected='B' if 'Etrigger' in row.case_id else 'D'
            self.assertEqual(row.baseline_case_id,row.strategy+expected+'baseline')
            self.assertGreater(row.wealth_difference,0.)

    def test_annual_return_starts_from_initial_cash(self):
        days=pd.DatetimeIndex(['2019-01-04','2019-12-30','2020-12-30'])
        nav=pd.Series([100.,120.,108.],index=days)
        rows=annual_rows('case',pd.DataFrame(dict(nav=nav)),nav,100.)
        self.assertEqual([r['year'] for r in rows],[2019,2020])
        self.assertAlmostEqual(rows[0]['annual_return'],.2)
        self.assertAlmostEqual(rows[1]['annual_return'],-.1)

    def test_saved_input_change_is_detected(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            path=root/'sample.txt'
            path.write_text('first',encoding='utf-8')
            hashes={path.name:digest(path)}
            verify_files(root,hashes)
            path.write_text('changed',encoding='utf-8')
            with self.assertRaises(ValueError):
                verify_files(root,hashes)

    def test_report_labels_indexed_rows(self):
        rows=[]
        for policy, variant, overrides in [('B','baseline',{}),('D','baseline',{})]+variants():
            rows.append(dict(case_id=STRATEGIES[0]+'-'+policy+'-'+variant,
                strategy=STRATEGIES[0], exit_policy=policy, variant=variant,
                breakeven_trigger=overrides.get('breakeven_trigger',float('nan')),
                progressive_step=overrides.get('progressive_step',float('nan')),
                liquidation_nav=200., liquidation_cagr=.1, liquidation_max_drawdown=-.2,
                trade_count=10, price_comparable=False, beats_all_country=False,
                wealth_rank=2, excess_yen=-100., quality_status='参考値'))
        frame=pd.DataFrame(rows)
        indexed=frame.set_index('case_id',drop=False).iloc[-1]
        self.assertIn('F刻み4%',case_label(indexed))
        with tempfile.TemporaryDirectory() as name:
            report(Path(name),frame,frame,paired_comparisons(frame),pd.Series([100.,300.]))
            self.assertIn('35比較',(Path(name)/'REPORT.md').read_text(encoding='utf-8'))


if __name__=='__main__':
    unittest.main()
