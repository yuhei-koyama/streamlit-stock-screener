"""Anti 3/10の既存買い候補に対する内部強度の追加条件。"""
from dataclasses import replace
from itertools import combinations
import numpy as np
import pandas as pd
from .volatility import wilder_atr

FEATURES=('reversal','prior_trend','pullback_depth')
NAMES=('反転の勢い','押し目前の上昇の強さ','押し戻りの深さ')
QUANTILES=(1/3,2/3)


def features(frame,signals,days,calendar=None):
    """3本以上の連続したfast下落の直前を、押し目開始前として参照。"""
    close=frame.Close.replace([np.inf,-np.inf],np.nan).astype(float)
    fast=close.rolling(3).mean()-close.rolling(10).mean();slow=fast.rolling(16).mean()
    grid=frame.index if calendar is None else calendar
    clean=frame.reindex(grid)[['Open','High','Low','Close','Volume']].astype(float).copy()
    good=np.isfinite(clean.to_numpy()).all(axis=1)&clean.gt(0).all(axis=1)
    clean.loc[~good,:]=np.nan
    atr=wilder_atr(clean,14).reindex(frame.index).to_numpy();f=fast.to_numpy();s=slow.to_numpy();slope=fast.diff().to_numpy()
    target=frame.index.get_indexer(days)
    buys=signals.reindex(days).eq(True).to_numpy(bool)
    if ((target<0)&buys).any():raise ValueError('元価格にない買い判定日')
    output=np.full((len(days),3),np.nan);counts=np.zeros(len(days),np.int16)
    for j in np.flatnonzero(buys):
        t=target[j];k=t-1
        while k>=0 and np.isfinite(slope[k]) and slope[k]<0:k-=1
        count=t-1-k;counts[j]=count
        if count<3:raise ValueError('既存Anti買い候補の押し戻り本数が不一致')
        if atr[t]>0 and np.isfinite(slope[t]):output[j,0]=slope[t]/atr[t]
        if k>=3 and atr[k]>0 and np.isfinite([s[k],s[k-3]]).all():output[j,1]=(s[k]-s[k-3])/atr[k]
        if k>=0 and atr[t-1]>0 and np.isfinite([f[k],f[t-1]]).all():output[j,2]=(f[k]-f[t-1])/atr[t-1]
    return output,counts


def single_rules(values):
    rules=[]
    for j in range(3):
        usable=values[:,j][np.isfinite(values[:,j])]
        if not len(usable):raise ValueError('学習期間の特徴が空')
        for q in QUANTILES:
            v=float(np.quantile(usable,q,method='linear'))
            for side in ('le','ge'):
                rules.append(dict(setting_id=f'f{j}-q{round(q*100)}-{side}',kind='single',terms=[dict(feature=j,quantile=q,side=side,value=v)]))
    return rules


def mask(values,rule):
    selected=np.ones(len(values),bool)
    for term in rule['terms']:
        x=values[:,term['feature']]
        selected &= np.isfinite(x)&(x<=term['value'] if term['side']=='le' else x>=term['value'])
    return selected


def combinations_from_train(rules,train):
    """学習区間だけの課税後資産を使い各特徴の最良単独を選ぶ。"""
    winners={}
    for j in range(3):
        ids={r['setting_id'] for r in rules if r['terms'][0]['feature']==j}
        rows=train[train.setting_id.isin(ids)&train.purchases.ge(50)]
        if len(rows):winners[j]=rows.sort_values(['liquidation_nav','liquidation_max_drawdown','setting_id'],ascending=[False,False,True]).iloc[0].setting_id
    lookup={r['setting_id']:r for r in rules};result=[]
    for a,b in combinations(sorted(winners),2):
        parents=sorted([winners[a],winners[b]])
        result.append(dict(setting_id='__AND__'.join(parents),kind='and',parents=parents,terms=sum([lookup[p]['terms'] for p in parents],[])))
    return result


def context(base,values,tickers,source_days,rule):
    indexes=source_days.get_indexer(base.days)
    if (indexes<0).any():raise ValueError('運用日付の対応不一致')
    candidates={}
    for i,ticker in enumerate(tickers):
        allowed=mask(values[i,indexes,:],rule)
        # 値は元の買い候補にだけ保存されている。新しい買いタイミングを作らない。
        for day in np.flatnonzero(allowed):candidates.setdefault(int(day),[]).append(ticker)
    out=replace(base,candidates={day:sorted(v) for day,v in candidates.items()})
    for day,v in out.candidates.items():
        if not set(v).issubset(base.candidates.get(day,())):raise ValueError('元のAnti以外の買い候補')
    return out


def select_staged(summary,baseline_id):
    train=summary[summary.period.eq('2019_2021')];valid=summary[summary.period.eq('2022_2023')]
    base=train[train.setting_id.eq(baseline_id)].iloc[0]
    shortlist=train[(~train.setting_id.eq(baseline_id))&train.purchases.ge(50)&train.liquidation_nav.gt(base.liquidation_nav)&train.excess_yen.gt(0)]
    ids=set(shortlist.setting_id)
    base=valid[valid.setting_id.eq(baseline_id)].iloc[0]
    finalists=valid[valid.setting_id.isin(ids)&valid.purchases.ge(50)&valid.liquidation_nav.gt(base.liquidation_nav)&valid.excess_yen.gt(0)]
    return dict(shortlist=sorted(ids),selected=finalists.sort_values(['liquidation_nav','liquidation_max_drawdown','setting_id'],ascending=[False,False,True]).setting_id.head(3).tolist())
