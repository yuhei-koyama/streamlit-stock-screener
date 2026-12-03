"""既存入口を短い固定期限で比較するための独立診断用関数。"""
import numpy as np
import pandas as pd

HORIZONS=(1,3,5,10)
PERIODS={'all':('2019-01-04','2025-12-30'),'2019_2021':('2019-01-04','2021-12-31'),
         '2022_2023':('2022-01-01','2023-12-31'),'2024_2025':('2024-01-01','2025-12-30')}


def period_mask(frame,period):
    lo,hi=PERIODS[period]
    return frame.entry_date.between(lo,hi)&frame.horizon_date.le(hi)


def peer_means(returned,quality,eligible,feasible,cells):
    """判定日に固定した同層から自己を除外。将来不良は別層へ替えない。"""
    n,d=returned.shape
    pool=eligible&(cells>=0)
    valid=pool&(quality==3)&feasible&np.isfinite(returned)
    group=np.tile(np.arange(d)*125,(n,1))+np.maximum(cells,0)
    count=np.bincount(group[valid],minlength=d*125)
    total=np.bincount(group[valid],weights=returned[valid],minlength=d*125)
    original=np.bincount(group[pool],minlength=d*125)
    peer_count=count[group]-valid
    pool_count=np.where(pool,original[group]-1,0)
    peer=np.full((n,d),np.nan);matched=valid&(peer_count>0)
    peer[matched]=(total[group[matched]]-returned[matched])/peer_count[matched]
    return peer,np.where(pool,peer_count,0).astype(np.uint16),pool_count.astype(np.uint16)


def mean_days(frame,column):
    return float(frame.groupby('entry_date')[column].mean().mean()) if len(frame) else np.nan


def summarize(frame,selected):
    g=frame.loc[selected];path=g[g.path_valid]
    paired=g[g.peer_return.notna()].copy()
    paired['excess_peer']=paired.net_return-paired.peer_return
    positive=g.groupby('ticker').net_return.sum().clip(lower=0).sort_values(ascending=False)
    gross=(1+g.net_return)*1.0005/.9995-1
    return dict(valid=len(g),tickers=g.ticker.nunique(),entry_dates=g.entry_date.nunique(),
        mean_return=g.net_return.mean(),median_return=g.net_return.median(),positive_rate=g.net_return.gt(0).mean() if len(g) else np.nan,
        day_return=mean_days(g,'net_return'),day_excess_fund=mean_days(g,'excess_fund'),day_excess_topix=mean_days(g,'excess_topix'),
        day_positive_rate=float(g.assign(positive=g.net_return.gt(0).astype(float)).groupby('entry_date').positive.mean().mean()) if len(g) else np.nan,
        gross_return=float(gross.groupby(g.entry_date).mean().mean()) if len(g) else np.nan,
        mean_mae=path.mae.mean(),mae_p05=path.mae.quantile(.05),mean_mfe=path.mfe.mean(),
        mean_excess_fund=g.excess_fund.mean(),mean_excess_topix=g.excess_topix.mean(),
        pairs=len(paired),pair_dates=paired.entry_date.nunique(),day_target_paired=mean_days(paired,'net_return'),
        day_peer=mean_days(paired,'peer_return'),day_excess_peer=mean_days(paired,'excess_peer'),unmatched=len(g)-len(paired),
        mean_peer_pool_size=g.peer_pool_size.mean(),mean_peer_valid_size=g.peer_valid_size.mean(),
        top5_positive_ticker_share=positive.head(5).sum()/positive.sum() if positive.sum()>0 else np.nan,
        sum_positive_100k=g.net_return.clip(lower=0).sum()*1e5,sum_negative_100k=g.net_return.clip(upper=0).sum()*1e5,
        insufficient_sample=bool(len(g)<30 or g.entry_date.nunique()<20))
