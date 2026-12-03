from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import pandas as pd

from scripts.run_protection_comparison import PREVIOUS,configuration,label,plan,report,validate_config
from stock_screener.protection_diagnostics import activation_diagnostics,matched_effects,post_exit_paths
from dataclasses import asdict


class ProtectionDiagnosticsTests(unittest.TestCase):
    def test_112_cases_and_report_labels(self):
        cases=plan()
        self.assertEqual(len(cases),112)
        self.assertEqual(sum(c['exit_policy']=='H' for c in cases),56)
        rows=pd.read_csv(PREVIOUS/'all_conditions.csv',float_precision='round_trip').assign(reused=True).to_dict('records')
        for case in cases:
            cfg=asdict(configuration(**case['settings'])) | dict(strategy=case['strategy'],exit_policy=case['exit_policy'])
            validate_config(cfg,case)
            row=dict(case_id=case['case_id'],strategy=case['strategy'],exit_policy=case['exit_policy'],
                liquidation_nav=1_000_000.,liquidation_cagr=0.,liquidation_max_drawdown=-.1,
                quality_status='参考値',reused=False,price_comparable=False,beats_all_country=False,wealth_rank=1)
            row.update(case['settings'])
            self.assertTrue(label(SimpleNamespace(**row)))
            rows.append(row)
        frame=pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as name:
            report(Path(name),frame,frame.head(25),pd.DataFrame())
            self.assertIn('287条件',(Path(name)/'REPORT.md').read_text(encoding='utf-8'))

    def test_activation_windows_handle_censored_holding(self):
        days=pd.bdate_range('2021-01-04',periods=6)
        trades=pd.DataFrame([dict(trade_id=str(end),protection_date=days[0],exit_date=days[end],
            exit_reason='stop',activation_changed_stop=True) for end in (1,3,5)])
        positions=pd.DataFrame([dict(trade_id='old',protection_date=days[1]),
                                dict(trade_id='late',protection_date=days[-1])])
        _,summary=activation_diagnostics(dict(trades=trades,positions=positions),days)
        self.assertEqual(summary['eligible_1d'],4)
        self.assertEqual(summary['exit_rate_1d'],.25)
        self.assertEqual(summary['eligible_3d'],4)
        self.assertEqual(summary['exit_rate_3d'],.5)
        self.assertEqual(summary['eligible_5d'],3)
        self.assertEqual(summary['exit_rate_5d'],1.)

    def test_matched_effects_cap_loss_and_profit_at_baseline(self):
        def result(returns,day):
            return dict(trades=pd.DataFrame([dict(trade_id=str(i),entry_price=100.,exit_date=pd.Timestamp(day),
                net_return=r) for i,r in enumerate(returns)]),positions=pd.DataFrame(),config=dict(slippage=0.,commission=0.))
        _,summary=matched_effects(result([.05,-.05],'2021-01-05'),result([-.10,.20],'2021-01-08'),'2021-01-08')
        self.assertAlmostEqual(summary['matched_avoided_loss_per_100k'],10_000.)
        self.assertAlmostEqual(summary['matched_missed_profit_per_100k'],20_000.)
        self.assertEqual(summary['matched_entries'],2)

    def test_forward_reference_splits_and_net_dividend(self):
        days=pd.bdate_range('2021-01-04',periods=22)
        prices=np.full((22,5),55.)
        ctx=SimpleNamespace(days=days,tradable={'x':np.ones(22,bool)},prices={'x':prices},
            actions={'x':{1:(2.,5.)}})
        result=dict(trades=pd.DataFrame([dict(trade_id='x',ticker='x',exit_date=days[0],
            protection_date=days[0],exit_reason='stop',exit_price=99.95)]),
            config=dict(slippage=.0005,tax_rate=.20315))
        path=post_exit_paths(result,ctx)
        expected=(110.*.9995+10.*(1-.20315))/99.95-1
        self.assertAlmostEqual(path.forward_return.iloc[0],expected)
        ctx.tradable['x'][5]=False
        self.assertEqual(post_exit_paths(result,ctx).quality.iloc[0],'price_or_volume_gap')


if __name__=='__main__':
    unittest.main()
