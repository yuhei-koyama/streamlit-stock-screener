import unittest
from dataclasses import replace
import pandas as pd
from test_general_margin import inputs
from stock_screener.cash_allocation import AllocationPlan
from stock_screener.whole_share_backtest import compile_context,run_whole_share_backtest
from stock_screener.finite_capital import FiniteCapitalConfig
from scripts.review_cash_allocation import replay
from scripts.finalize_cash_allocation_search import admission_audit


class ReviewTests(unittest.TestCase):
    def test_cash_admission_replay_splits_dividends_and_taxes(self):
        for plan in [AllocationPlan(),AllocationPlan(mode='nav_fraction',cap_100=False)]:
            m,f,a,d=inputs({'A':400.,'B':1200.,'C':50.})
            a['A'][2]=(1.3333,3.)
            m['A'].loc[d[2]:,['Open','High','Low','Close']]=300.
            f['A'].loc[d[2],'sell_signal']=True
            f['C'].buy_signal=False; f['C'].loc[d[2],'buy_signal']=True
            ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
            cfg=FiniteCapitalConfig(initial_cash=200_000.,purchase_budget=100_000.,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
            r=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=plan)
            replay(r,ctx)
            planned={date:g.to_dict('records') for date,g in r['planned_orders'].groupby('effective_from')}
            audit=admission_audit(r,planned,m,a,d)
            self.assertEqual(len(audit),len(r['rejections'])+r['events'].kind.eq('buy').sum())

    def test_intraday_sale_cash_is_not_used_for_open_buy(self):
        m,f,a,d=inputs({'A':900.,'B':1000.})
        f['B'].buy_signal=False; f['B'].loc[d[1],'buy_signal']=True
        m['A'].loc[d[2],'Low']=800.
        ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
        cfg=FiniteCapitalConfig(initial_cash=150_000.,purchase_budget=100_000.,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
        r=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=AllocationPlan())
        replay(r,ctx)
        planned={date:g.to_dict('records') for date,g in r['planned_orders'].groupby('effective_from')}
        audit=admission_audit(r,planned,m,a,d)
        self.assertEqual(audit[audit.ticker.eq('B')].result.iloc[0],'insufficient_cash')

    def test_missing_next_open_is_recorded_as_not_tradable(self):
        m,f,a,d=inputs({'A':400.,'B':600.})
        m['A']=m['A'].drop(index=d[1])
        ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
        cfg=FiniteCapitalConfig(initial_cash=1_000_000.,purchase_budget=100_000.,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)
        r=run_whole_share_backtest(ctx,cfg,'B',allocation_plan=AllocationPlan())
        replay(r,ctx)
        planned={date:g.to_dict('records') for date,g in r['planned_orders'].groupby('effective_from')}
        audit=admission_audit(r,planned,m,a,d)
        self.assertEqual(audit[audit.ticker.eq('A')].result.iloc[0],'not_tradable')

if __name__=='__main__': unittest.main()
