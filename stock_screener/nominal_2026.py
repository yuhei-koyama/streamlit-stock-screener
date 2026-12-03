"""保存原本の分割調整を当時の整数株価格・出来高・配当へ接続する。"""
import numpy as np
import pandas as pd

def future_split_factors(index,splits):
    factors=pd.Series(1.,index=index)
    for date,ratio in sorted(splits.items()):
        if not np.isfinite(ratio) or ratio<=0:raise ValueError('分割倍率が不正')
        factors.loc[factors.index<pd.Timestamp(date)]*=ratio
    return factors

def restore_nominal(raw,index):
    if not {'Dividends','Stock Splits'}.issubset(raw.columns):raise ValueError('企業行動列が不足')
    splits={pd.Timestamp(d):float(v) for d,v in raw['Stock Splits'].items() if np.isfinite(v) and v>0 and v!=1}
    if raw['Stock Splits'].lt(0).any() or raw.Dividends.lt(0).any():raise ValueError('企業行動額・倍率が負')
    factors=future_split_factors(pd.DatetimeIndex(index),splits)
    frame=raw.reindex(index)[['Open','High','Low','Close','Volume']].astype(float).copy()
    frame.loc[:,['Open','High','Low','Close']]=frame[['Open','High','Low','Close']].mul(factors,axis=0)
    frame['Volume']=frame.Volume/factors
    events={}
    for date in sorted(set(splits)|set(raw.index[raw.Dividends.gt(0)])):
        after=float(np.prod([v for d,v in splits.items() if d>date]))
        dividend=float(raw.at[date,'Dividends'])*after if date in raw.index and pd.notna(raw.at[date,'Dividends']) else 0.
        events[date]=(splits.get(date,1.),dividend)
    return frame,events,factors
