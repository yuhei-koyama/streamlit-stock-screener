import unittest
import pandas as pd
from test_general_margin import inputs,execute
from scripts.review_general_margin_backtest import audit_case


class IndependentMarginReviewTests(unittest.TestCase):
    def test_independent_tax_fees_and_stock_actions(self):
        data=inputs({'A':500.,'B':2000.}); m,f,a,d=data
        a['A'][2]=(2.,5.)
        m['A'].loc[d[2]:,['Open','High','Low','Close']]=250
        f['A'].loc[d[2],'sell_signal']=True
        f['B'].loc[d[3],'sell_signal']=True
        r=execute(data)
        checked,quality,counts=audit_case(r,m,a,d,f)
        self.assertEqual(len(checked),5)
        self.assertEqual(counts['buys'],2)
        self.assertEqual(counts['sells'],2)
        self.assertLess(checked.liquidation_error.abs().max(),1e-5)

    def test_independent_review_catches_modified_fee(self):
        data=inputs(); m,f,a,d=data; f['A'].loc[d[2],'sell_signal']=True
        r=execute(data)
        r['events'].loc[r['events'].kind.eq('sell'),'interest']+=1
        with self.assertRaises(ArithmeticError): audit_case(r,m,a,d,f)

    def test_cash_s_trigger_and_next_open_are_verified(self):
        data=inputs({'B':2000.}); m,f,a,d=data
        m['B'].loc[d[2],['Open','High','Low','Close']]=[2000,2000,1700,1900]
        m['B'].loc[d[3]:,['Open','High','Low','Close']]=1800
        r=execute(data)
        checked,quality,counts=audit_case(r,m,a,d,f)
        self.assertEqual(counts['sells'],1)
        self.assertEqual(r['trades'].exit_date.iloc[0],d[3])


if __name__=='__main__': unittest.main()
