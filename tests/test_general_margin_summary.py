import unittest
from test_general_margin import inputs,execute
from scripts.summarize_general_margin_backtest import economics


class MarginSummaryTests(unittest.TestCase):
    def test_open_credit_and_cash_are_connected_to_final_equity(self):
        result=execute(inputs({'A':500.,'B':2000.}))
        pnl,fees=economics(result,True)
        self.assertEqual(len(pnl),2)
        self.assertLess(pnl.sum(),0)
        self.assertGreater(fees['interest'],0)

    def test_closed_dividend_adjustment_and_credit_costs_not_double_counted(self):
        data=inputs({'A':500.,'B':2000.}); d=data[3]
        data[2]['A'][2]=(1.,10.)
        data[1]['A'].loc[d[2],'sell_signal']=True
        result=execute(data)
        pnl,fees=economics(result,True)
        closed=result['trades'].iloc[0]
        self.assertAlmostEqual(pnl.loc[closed.trade_id],closed.economic_pnl)
        self.assertEqual(fees['interest'],0)


if __name__=='__main__': unittest.main()
