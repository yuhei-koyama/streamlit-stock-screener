"""購入時点の特徴から、固定した成功基準を満たす入口を探す診断用関数。"""
from dataclasses import dataclass
import hashlib
import numpy as np
import pandas as pd

FEATURES=('distance_sma20','distance_sma200','return5','return20','distance_prior_high20',
          'atr_ratio','volume_ratio20','relative_return20')
FEATURE_NAMES=('20日線からの距離','200日線からの距離','5日騰落率','20日騰落率',
               '前日まで20日高値からの距離','ATR14比率','前日まで20日平均に対する出来高倍率','TOPIXに対する20日相対騰落率')
QUANTILES=(.2,.4,.6,.8)
PERIODS={'train':('2019-01-04','2021-12-31'),'validation':('2022-01-01','2023-12-31'),
         'assessment':('2024-01-01','2025-12-30'),'all':('2019-01-04','2025-12-30')}


def entry_features(frame,reference,atr_ratio):
    x=frame[['Open','High','Low','Close','Volume']].copy()
    valid=np.isfinite(x.to_numpy()).all(axis=1)&x.gt(0).all(axis=1)
    x.loc[~valid,:]=np.nan
    c=x.Close;r=reference.reindex(x.index)
    out=pd.DataFrame(index=x.index)
    out['distance_sma20']=c/c.rolling(20,min_periods=20).mean()-1
    out['distance_sma200']=c/c.rolling(200,min_periods=200).mean()-1
    out['return5']=(c/c.shift(5)-1).where(c.rolling(6).count().eq(6))
    out['return20']=(c/c.shift(20)-1).where(c.rolling(21).count().eq(21))
    out['distance_prior_high20']=c/x.High.shift(1).rolling(20,min_periods=20).max()-1
    out['atr_ratio']=atr_ratio.reindex(x.index).where(pd.Series(valid,index=x.index))
    out['volume_ratio20']=x.Volume/x.Volume.shift(1).rolling(20,min_periods=20).mean()
    out['relative_return20']=(out.return20-(r/r.shift(20)-1)).where(r.rolling(21).count().eq(21))
    return out[list(FEATURES)]


def scope_sessions(days,horizon,period):
    lo,hi=PERIODS[period];n=len(days);result=np.zeros(n,bool)
    for i in range(max(0,n-horizon-1)):
        result[i]=pd.Timestamp(lo)<=days[i+1]<=pd.Timestamp(hi) and days[i+1+horizon]<=pd.Timestamp(hi)
    return result


def success_labels(returned,fund,mae):
    r=np.asarray(returned);b=np.asarray(fund);m=np.asarray(mae)
    valid=np.isfinite(r)&np.isfinite(b)&np.isfinite(m)
    success=valid&(r>0)&(r>b)&(m>=-.08)
    # 4分類は価格経路が確認できた標本で排他的・網羅的。
    loss=valid&(r<=0);lag=valid&(r>0)&(r<=b)
    deep=valid&(r>0)&(r>b)&(m<-.08)
    return success,loss,lag,deep


def single_rules(thresholds):
    rules=[]
    for j,name in enumerate(FEATURES):
        for qi,q in enumerate(QUANTILES):
            for side in ('le','ge'):
                rules.append(dict(rule_id=f'f{j}_q{int(q*100)}_{side}',terms=[dict(feature=j,quantile=q,side=side,value=float(thresholds[j,qi]))],kind='single'))
    return rules


def fit_thresholds(features,known,days,period):
    lo,hi=PERIODS[period]
    sessions=(days>=lo)&(days<=hi)
    selected=known&sessions[None,:]
    if not selected.any():raise ValueError('分位点の作成標本なし')
    return np.array([np.quantile(features[:,:,j][selected],QUANTILES,method='linear') for j in range(8)])


def rule_mask(features,rule):
    mask=np.ones(features.shape[:2],bool)
    for t in rule['terms']:
        value=features[:,:,t['feature']]
        mask&=np.isfinite(value)&(value<=t['value'] if t['side']=='le' else value>=t['value'])
    return mask


def fingerprint(mask):return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def rule_text(rule):
    parts=[]
    for t in rule['terms']:
        j=t['feature'];v=f'{t["value"]:.6f}倍' if j==6 else f'{t["value"]:.6%}'
        parts.append(FEATURE_NAMES[j]+('以下' if t['side']=='le' else '以上')+v)
    return ' かつ '.join(parts)


def rank_rows(rows):
    valid=[r for r in rows if r['eligible'] and np.isfinite(r['success_uplift'])]
    return sorted(valid,key=lambda r:(-r['success_uplift'],-r['paired_excess_return'],-r['valid'],r['rule_id']))


@dataclass
class Outcomes:
    returned: np.ndarray
    mae: np.ndarray
    mfe: np.ndarray
    fund: np.ndarray
    topix: np.ndarray
    valid: np.ndarray
    success: np.ndarray
    peer_return: np.ndarray
    peer_success: np.ndarray
    peer_count: np.ndarray


def make_outcomes(outcomes,quality,feasible,eligible,cells,benchmarks,hindex,horizon):
    r=np.asarray(outcomes[:,hindex,:,0]);mae=np.asarray(outcomes[:,hindex,:,1]);mfe=np.asarray(outcomes[:,hindex,:,2])
    n,d=r.shape;fund=np.full(d,np.nan);topix=np.full(d,np.nan)
    for name,target in [('all_country',fund),('topix',topix)]:
        b=benchmarks[name].to_numpy(float);length=d-horizon-1
        if length>0:target[:length]=b[horizon+1:]/b[1:d-horizon]-1
    good=(quality[:,hindex,:]==3)&feasible&np.isfinite(r)&np.isfinite(mae)&np.isfinite(mfe)
    success=success_labels(r,fund[None,:],mae)[0]
    # 相手集合は判定日の既存層で固定。将来の欠損による評価不能は層を変えず除外記録。
    pool=eligible&(cells>=0);available=pool&good
    group=np.tile(np.arange(d)*125,(n,1))+np.maximum(cells,0)
    counts=np.bincount(group[available],minlength=d*125)
    sums=np.bincount(group[available],weights=r[available],minlength=d*125)
    wins=np.bincount(group[available],weights=success[available].astype(float),minlength=d*125)
    number=counts[group]-available
    peer=np.full((n,d),np.nan);peer_success=np.full((n,d),np.nan)
    matched=pool&good&(number>0)
    peer[matched]=(sums[group[matched]]-r[matched])/number[matched]
    peer_success[matched]=(wins[group[matched]]-success[matched])/number[matched]
    number=np.where(pool,number,0)
    return Outcomes(r,mae,mfe,fund,topix,good,success,peer,peer_success,number)


def daily_mean(values,selected):
    count=selected.sum(axis=0);sums=np.where(selected,values,0.).sum(axis=0)
    v=count>0
    return float(np.mean(sums[v]/count[v])) if v.any() else np.nan


def measure(mask,known,days,out,horizon,period,rule_id):
    selected=mask&known&scope_sessions(days,horizon,period)[None,:]
    valid=selected&out.valid;pair=valid&np.isfinite(out.peer_return)
    values=out.returned[valid];mae=out.mae[valid]
    classes=success_labels(out.returned,out.fund[None,:],out.mae)
    sessions=int(valid.any(axis=0).sum());pair_dates=int(pair.any(axis=0).sum())
    success=daily_mean(out.success,valid);psuccess=daily_mean(out.success,pair);peer=daily_mean(out.peer_success,pair)
    paired_diff=daily_mean(out.returned-out.peer_return,pair)
    return dict(rule_id=rule_id,horizon=horizon,period=period,candidates=int(selected.sum()),valid=int(valid.sum()),
        invalid_purchase_or_path=int((selected&~out.valid).sum()),entry_dates=sessions,
        mean_return=float(np.mean(values)) if len(values) else np.nan,median_return=float(np.median(values)) if len(values) else np.nan,
        day_return=daily_mean(out.returned,valid),day_excess_fund=daily_mean(out.returned-out.fund[None,:],valid),
        day_excess_topix=daily_mean(out.returned-out.topix[None,:],valid),success_rate=success,
        nonpositive_rate=daily_mean(classes[1],valid),profitable_lag_rate=daily_mean(classes[2],valid),
        outperform_deep_dip_rate=daily_mean(classes[3],valid),mean_mae=float(np.mean(mae)) if len(mae) else np.nan,
        mae_p05=float(np.quantile(mae,.05)) if len(mae) else np.nan,
        pairs=int(pair.sum()),pair_dates=pair_dates,paired_success=psuccess,peer_success=peer,success_uplift=psuccess-peer,
        paired_excess_return=paired_diff,unmatched=int((valid&~pair).sum()),
        eligible=bool(valid.sum()>=500 and sessions>=50 and pair.sum()>=500 and pair_dates>=50))
