"""一般信用の元本・費用・保証金・S株・未来情報の動作検算。"""
import unittest
from dataclasses import replace
import numpy as np
import pandas as pd

from stock_screener.general_margin import (GeneralMarginConfig,MarginInputReviewRequired,
    credit_expenses,simulate_general_margin)
from stock_screener.whole_share_backtest import compile_context
from stock_screener.capital_tax import settlement_sessions


def inputs(prices=None,days=None):
    prices=prices or {'A':500.}
    days=pd.DatetimeIndex(['2021-01-04','2021-01-05','2021-01-06','2021-01-07','2021-01-08']) if days is None else days
    market={}; flags={}; actions={}
    for t,price in prices.items():
        market[t]=pd.DataFrame(dict(Open=price,High=price,Low=price,Close=price,Volume=1000.,CanBuy=True),index=days)
        flags[t]=pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=days)
        flags[t].loc[days[0],'buy_signal']=True
        actions[t]={}
    return market,flags,actions,days


def execute(data,**overrides):
    m,f,a,d=data
    ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
    cfg=replace(GeneralMarginConfig(dividend_factor=.84685),**overrides)
    return simulate_general_margin(ctx,cfg)


def reconcile(result):
    """別方式で全日の現金フロー・貸付元本・時価・費用を接続。"""
    e=result['events']; cash=result['config']['initial_cash']
    for d,row in result['daily'].iterrows():
        cash+=e.loc[e.date.eq(d),'amount'].sum() if len(e) else 0
        np.testing.assert_allclose(cash,row.cash,atol=1e-6)
        held=result['holdings']
        h=held[held.date.eq(d)] if len(held) else held
        value=sum(x.quantity*x.mark for x in h.itertuples()) if len(h) else 0
        debt=h.principal.sum() if len(h) else 0
        np.testing.assert_allclose(cash+value-debt+row.refund_receivable-row.accrued_expenses,row.nav,atol=1e-6)
        np.testing.assert_allclose(row.nav-row.hypothetical_sale_cost-row.hypothetical_incremental_tax,
                                   row.liquidation_nav,atol=1e-6)


class GeneralMarginTests(unittest.TestCase):
    def test_expense_cache_preserves_every_financial_table(self):
        sessions=settlement_sessions(); d=sessions[(sessions>='2021-01-04')&(sessions<='2021-03-10')]
        m,f,a,d=inputs({'A':500.,'B':2000.},days=d)
        a['A'][20]=(2.,3.)
        m['A'].loc[d[20]:,['Open','High','Low','Close']]=250.
        f['A'].loc[d[-2],'sell_signal']=True
        ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
        cfg=GeneralMarginConfig(dividend_factor=.84685)
        old=simulate_general_margin(ctx,cfg,cache_expenses=False)
        new=simulate_general_margin(ctx,cfg,cache_expenses=True)
        for key,value in old.items():
            if isinstance(value,pd.DataFrame): pd.testing.assert_frame_equal(value,new[key])
            else: self.assertEqual(value,new[key])

    def test_hybrid_cash_and_credit_are_distinct(self):
        r=execute(inputs({'A':500.,'B':2000.})); reconcile(r)
        self.assertEqual(set(r['positions'].account),{'credit','cash_s'})
        self.assertAlmostEqual(r['daily'].principal.iloc[-1],50_025.)
        self.assertAlmostEqual(r['daily'].cash.iloc[-1],1_000_000-49*2001)

    def test_credit_only_does_not_silently_buy_s_shares(self):
        r=execute(inputs({'A':2000.}),mode='credit_only'); reconcile(r)
        self.assertTrue(r['positions'].empty)
        self.assertEqual(r['rejections'].reason.iloc[0],'cash_s_excluded')

    def test_credit_buy_does_not_consume_principal_twice(self):
        r=execute(inputs()); reconcile(r)
        self.assertAlmostEqual(r['daily'].cash.iloc[-1],1_000_000)
        self.assertLess(r['daily'].nav.iloc[-1],1_000_000)
        self.assertGreater(r['daily'].nav.iloc[-1],999_000)

    def test_credit_close_returns_only_pnl_minus_expenses_and_tax(self):
        data=inputs(); d=data[3]; data[0]['A'].loc[d[2]:,['Open','High','Low','Close']]=600
        data[1]['A'].loc[d[2],'sell_signal']=True
        r=execute(data); reconcile(r)
        t=r['trades'].iloc[0]
        self.assertEqual(t.exit_date,d[3])
        self.assertAlmostEqual(r['daily'].cash.iloc[-1],1_000_000+t.taxable_pnl*(1-.20315))

    def test_interest_uses_settlement_calendar_inclusive(self):
        p=dict(entry_date=pd.Timestamp('2021-01-05'),principal=100_000.,quantity=100)
        cfg=GeneralMarginConfig(dividend_factor=.84685)
        # 1/5受渡1/7、1/8受渡1/13（週末・祝日を通過）で7暦日。
        c=credit_expenses(p,pd.Timestamp('2021-01-08'),cfg)
        self.assertEqual(c['interest_days'],7)
        self.assertAlmostEqual(c['interest'],100_000*.028*7/365)

    def test_same_day_credit_round_trip_still_has_one_day_interest(self):
        data=inputs(); d=data[3]; data[0]['A'].loc[d[1],'Low']=400
        r=execute(data); reconcile(r)
        self.assertAlmostEqual(r['trades'].interest.iloc[0],50_025*.028/365)

    def test_monthly_fee_respects_original_anniversaries(self):
        p=dict(entry_date=pd.Timestamp('2021-01-29'),principal=100_000.,quantity=100)
        cfg=GeneralMarginConfig(dividend_factor=.84685)
        self.assertEqual(credit_expenses(p,pd.Timestamp('2021-02-26'),cfg)['management'],0)
        self.assertEqual(credit_expenses(p,pd.Timestamp('2021-03-01'),cfg)['management'],110)
        self.assertEqual(credit_expenses(p,pd.Timestamp('2021-03-30'),cfg)['management'],220)

    def test_split_does_not_reprice_past_management_fees(self):
        p=dict(entry_date=pd.Timestamp('2021-01-05'),principal=100_000.,quantity=10_000,
               quantity_history=[(pd.Timestamp('2021-01-05'),100),(pd.Timestamp('2021-02-10'),10_000)])
        c=credit_expenses(p,pd.Timestamp('2021-03-08'),GeneralMarginConfig(dividend_factor=.84685))
        self.assertEqual(c['management'],110+1100)

    def test_minimum_collateral_prevents_credit(self):
        r=execute(inputs(),initial_cash=200_000.); reconcile(r)
        self.assertTrue(r['positions'].empty)
        self.assertEqual(r['rejections'].reason.iloc[0],'initial_collateral_shortage')

    def test_s_shares_cannot_consume_reserved_cash_collateral(self):
        r=execute(inputs({'A':500.,'Z':2000.}),initial_cash=350_000.); reconcile(r)
        self.assertEqual(r['positions'].ticker.tolist(),['A'])
        self.assertEqual(r['rejections'].reason.iloc[0],'initial_collateral_shortage')

    def test_exposure_limit_does_not_force_target_purchase(self):
        data=inputs({str(i):500. for i in range(12)})
        r=execute(data,initial_cash=300_100.,minimum_collateral=100.,max_exposure=1.)
        reconcile(r)
        self.assertTrue(r['rejections'].reason.eq('gross_exposure_limit').any())
        self.assertLessEqual(r['daily'].gross_exposure.iloc[1],r['daily'].nav.iloc[1]+1e-6)

    def test_larger_limit_can_admit_more_without_cash_injection(self):
        data=inputs({str(i):500. for i in range(12)})
        a=execute(data,initial_cash=300_100.,minimum_collateral=100.,max_exposure=1.)
        b=execute(data,initial_cash=300_100.,minimum_collateral=100.,max_exposure=1.5)
        reconcile(b)
        self.assertGreater(len(b['positions']),len(a['positions']))

    def test_credit_dividend_reduces_tax_basis_not_twice_withheld(self):
        data=inputs(); d=data[3]; data[2]['A'][2]=(1.,10.)
        data[1]['A'].loc[d[2],'sell_signal']=True
        r=execute(data); reconcile(r)
        div=r['events'].query("kind=='credit_dividend_adjustment'").iloc[0]
        self.assertAlmostEqual(div.amount,1000*.84685)
        t=r['trades'].iloc[0]
        self.assertAlmostEqual(t.taxable_pnl,t.capital_pnl+div.amount)
        self.assertEqual(t.rights,55.)

    def test_dividend_factor_is_explicit_and_sensitivity_supported(self):
        data=inputs(); data[2]['A'][2]=(1.,10.)
        a,b=execute(data,dividend_factor=.84685),execute(data,dividend_factor=1.)
        self.assertAlmostEqual(b['daily'].cash.iloc[-1]-a['daily'].cash.iloc[-1],153.15)
        m,f,a,d=data; ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
        with self.assertRaises(MarginInputReviewRequired): simulate_general_margin(ctx,GeneralMarginConfig())

    def test_integer_split_keeps_debt_and_price_stop_consistent(self):
        data=inputs(); d=data[3]; data[2]['A'][2]=(2.,0.)
        data[0]['A'].loc[d[2]:,['Open','High','Low','Close']]=250.
        r=execute(data); reconcile(r)
        self.assertEqual(r['positions'].quantity.iloc[0],200)
        self.assertAlmostEqual(r['positions'].principal.iloc[0],50_025)
        self.assertAlmostEqual(r['positions'].stop.iloc[0],500.25*.92/2)

    def test_nonstandard_credit_action_requires_review(self):
        data=inputs(); data[2]['A'][2]=(.5,0.)
        with self.assertRaises(MarginInputReviewRequired): execute(data)

    def test_registered_deadline_closes_without_using_next_price(self):
        data=inputs(); m,f,a,d=data
        ctx=compile_context(m,f,a,d,'lbr_anti_310_adaptation_v1')
        r=simulate_general_margin(ctx,GeneralMarginConfig(dividend_factor=.84685),repayment_deadlines={'A':[d[2]]})
        reconcile(r)
        self.assertEqual(r['trades'].exit_reason.iloc[0],'registered_repayment_deadline')
        self.assertEqual(r['trades'].exit_date.iloc[0],d[2])

    def test_maintenance_breach_queues_next_tradable_open_not_same_close(self):
        data=inputs(); d=data[3]
        # 初期ストップを広げて、保証金の発動を独立検算。
        data[0]['A'].loc[d[2]:,['Open','High','Low','Close']]=200.
        r=execute(data,initial_cash=320_000.,initial_stop=.99)
        reconcile(r)
        self.assertEqual(r['margin_calls'].date.iloc[0],d[2])
        self.assertEqual(r['trades'].exit_date.iloc[0],d[3])
        self.assertEqual(r['trades'].exit_reason.iloc[0],'margin_call')

    def test_force_liquidation_waits_when_volume_zero(self):
        data=inputs(); d=data[3]
        data[0]['A'].loc[d[2]:,['Open','High','Low','Close']]=200.
        data[0]['A'].loc[d[3],'Volume']=0
        r=execute(data,initial_cash=320_000.,initial_stop=.99); reconcile(r)
        self.assertEqual(r['trades'].exit_date.iloc[0],d[4])

    def test_no_automatic_six_month_exit(self):
        sessions=settlement_sessions(); d=sessions[(sessions>='2021-01-04')&(sessions<='2021-10-29')]
        r=execute(inputs(days=d)); reconcile(r)
        self.assertTrue(r['trades'].empty)
        self.assertEqual(len(r['positions']),1)

    def test_future_price_does_not_change_earlier_orders_or_nav(self):
        data=inputs(); altered=inputs(); altered[0]['A'].loc[altered[3][-1],['High','Close']]=1500
        a,b=execute(data),execute(altered)
        pd.testing.assert_frame_equal(a['daily'].iloc[:-1],b['daily'].iloc[:-1])
        pd.testing.assert_frame_equal(a['events'][a['events'].date.lt(data[3][-1])],b['events'][b['events'].date.lt(data[3][-1])])


if __name__=='__main__': unittest.main()
