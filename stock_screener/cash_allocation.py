"""現物購入予算・100株上限・判定日上昇率順位の研究設定。"""
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AllocationPlan:
    mode: str = 'fixed'
    fixed_budget: float = 100_000.
    nav_fraction: float = .1
    cap_100: bool = True

    def __post_init__(self):
        if self.mode not in ('fixed','nav_fraction') or type(self.cap_100) is not bool:
            raise ValueError('予算方式または100株上限が不正です')
        if isinstance(self.fixed_budget,bool) or not math.isfinite(self.fixed_budget) or self.fixed_budget<=0:
            raise ValueError('購入枠は正の有限値が必要です')
        if isinstance(self.nav_fraction,bool) or not math.isfinite(self.nav_fraction) or not 0<self.nav_fraction<=1:
            raise ValueError('資産比率は0より大きく1以下が必要です')

    def budget_for(self,nav):
        if not math.isfinite(nav) or nav<=0:
            return 0.
        return self.fixed_budget if self.mode=='fixed' else nav*self.nav_fraction


def allocation_quantity(price,budget,cap_100):
    if not math.isfinite(price) or price<=0 or not math.isfinite(budget) or budget<=0:
        return 0
    whole=math.floor(budget/price)
    if whole*price>budget: whole-=1
    return min(100,whole) if cap_100 else whole//100*100 if whole>=100 else max(0,whole)


def allocation_settings():
    purchases=[('fixed_50_cap100','固定5万円・最大100株',dict(fixed_budget=50_000.)),
        ('fixed_100_cap100','固定10万円・最大100株',dict(fixed_budget=100_000.)),
        ('fixed_200_cap100','固定20万円・最大100株',dict(fixed_budget=200_000.)),
        ('nav10_cap100','資産10%・最大100株',dict(mode='nav_fraction')),
        ('fixed_100_lots','固定10万円・100株上限なし',dict(cap_100=False)),
        ('nav10_lots','資産10%・100株上限なし',dict(mode='nav_fraction',cap_100=False))]
    return [dict(setting_id=pid+'--'+order,purchase_id=pid,name=label+'・'+('コード順' if order=='code' else '20日上昇率順'),
                 order=order,plan=AllocationPlan(**kw))
            for pid,label,kw in purchases for order in ['code','momentum20']]


def momentum_scores(prices,calendar,days):
    result={}
    for ticker,frame in prices.items():
        close=frame.Close.reindex(calendar)
        clean=close.where(np.isfinite(close)&close.gt(0))
        score=(clean/clean.shift(20)-1).replace([np.inf,-np.inf],np.nan)
        result[ticker]=score.reindex(days).to_numpy(float)
    return result


def rank_candidates(candidates,scores):
    ranked={}; records=[]
    for i,tickers in candidates.items():
        key=lambda t:(not np.isfinite(scores[t][i]),-scores[t][i] if np.isfinite(scores[t][i]) else 0.,t)
        order=sorted(tickers,key=key)
        if set(order)!=set(tickers) or len(order)!=len(tickers): raise ArithmeticError('候補集合が変わりました')
        ranked[i]=order
        records.extend(dict(session=i,ticker=t,rank=n,score=scores[t][i],score_available=bool(np.isfinite(scores[t][i])))
                       for n,t in enumerate(order,1))
    return ranked,pd.DataFrame(records)
