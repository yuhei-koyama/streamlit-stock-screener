import tempfile
from pathlib import Path
import unittest

from scripts.run_general_margin_backtest import validate_approval,reconcile
from scripts.run_and_swing_capital import save_case
from scripts.review_whole_share_comparison import read_table
from test_general_margin import inputs,execute


class MarginRunnerTests(unittest.TestCase):
    def test_full_run_requires_approval_and_explicit_assumptions(self):
        with self.assertRaises(ValueError): validate_approval({})
        with self.assertRaises(ValueError): validate_approval(dict(status='approved',approval_call='X',dividend_factors=[1.]))

    def test_24_or_48_case_factors_are_explicit(self):
        p=dict(status='approved',approval_call='X',dividend_factors=[.84685,1.],
               repayment_policy='candidate_deadlines',acknowledge_current_rules_proxy=True)
        self.assertEqual(validate_approval(p),[.84685,1.])
        p['dividend_factors']=[True]
        with self.assertRaises(ValueError): validate_approval(p)

    def test_saved_synthetic_cash_and_liability_are_reconciled(self):
        r=execute(inputs({'A':500.,'B':2000.}))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp); save_case(path,r)
            saved={k:read_table(path/f'{k}.csv',index=k=='daily') for k in ['events','daily','holdings']}
            saved['config']=r['config']
            self.assertLess(reconcile(saved),1e-5)
            saved['daily'].iloc[0,saved['daily'].columns.get_loc('cash')]+=100
            with self.assertRaises(ArithmeticError): reconcile(saved)


if __name__=='__main__': unittest.main()
