"""承認された初期資産4水準と3購入方式。売買ロジックは変更しない。"""
import numpy as np
from .finite_capital import FiniteCapitalConfig
from .cash_allocation import AllocationPlan

CAPITALS=(1_000_000,3_000_000,5_000_000,10_000_000)


def methods():
    return [dict(method='A',name='固定10万円・最大100株',source_id='fixed_100_cap100--code',plan=None),
            dict(method='B',name='純資産10%・最大100株',source_id='nav10_cap100--code',plan=AllocationPlan(mode='nav_fraction')),
            dict(method='C',name='純資産10%・100株上限なし',source_id='nav10_lots--code',plan=AllocationPlan(mode='nav_fraction',cap_100=False))]


def configuration(days,initial):
    if isinstance(initial,bool) or initial not in CAPITALS or not len(days):raise ValueError('承認資産額と空でない営業日が必要')
    return FiniteCapitalConfig(start=str(days[0].date()),end=str(days[-1].date()),initial_cash=float(initial),
        purchase_budget=100_000,commission=0.,slippage=.0005,initial_stop=.08,tax_rate=.20315)


def benchmark(nav,days,initial):
    values=nav.reindex(days)
    if not len(values) or not np.isfinite(values).all() or not values.gt(0).all():raise ValueError('比較期間の基準価額が不正/欠損')
    return values/values.iloc[0]*initial
