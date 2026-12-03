"""売買の全期間損益と、ピーク起点寄与を区別する会計検算。"""
import unittest
import pandas as pd
from scripts.diagnose_max_drawdown import attribution


class AttributionTests(unittest.TestCase):
    def test_profitable_trade_can_reduce_peak_wealth(self):
        # 購入原価100に対して売却120で黒字でも、ピーク200からは80減る。
        e=pd.DataFrame([dict(trade_id='X:1',kind='sell',quantity=1,base_price=120,
                             amount=119.94,gross=0,withheld=0)])
        r=attribution({'X:1':200},{},e).iloc[0]
        self.assertAlmostEqual(r.contribution,-80.06)
        self.assertAlmostEqual(r.execution_slippage,.06)

    def test_new_buy_mark_and_dividend(self):
        e=pd.DataFrame([
            dict(trade_id='X:1',kind='buy',quantity=2,base_price=100,amount=-200.1,gross=0,withheld=0),
            dict(trade_id='X:1',kind='dividend',quantity=2,base_price=0,amount=1.6,gross=2,withheld=.4)])
        r=attribution({}, {'X:1':180},e).iloc[0]
        self.assertAlmostEqual(r.contribution,-18.5)
        self.assertAlmostEqual(r.price_and_trading_pnl,-20)
        self.assertAlmostEqual(r.execution_slippage,.1)

    def test_split_does_not_count_as_trading_cash(self):
        e=pd.DataFrame([dict(trade_id='X:1',kind='split',quantity=0,base_price=0,
                             amount=float('nan'),gross=0,withheld=0)])
        r=attribution({'X:1':200},{'X:1':210},e).iloc[0]
        self.assertEqual(r.contribution,10)


if __name__=='__main__':
    unittest.main()
