"""必要な特徴だけを要求するRSI2逆算用の準備判定。価格や指標は補完しない。"""
import numpy as np
from .inverse_entry import QUANTILES,PERIODS


def required_features(rule):
    return sorted({int(term['feature']) for term in rule['terms']})


def ready_mask(features,eligible,rule):
    columns=required_features(rule)
    if not columns:raise ValueError('特徴のない条件は候補にできない')
    return np.asarray(eligible,bool)&np.isfinite(features[:,columns]).all(axis=1)


def per_feature_quantiles(features,eligible,events,period):
    lo,hi=PERIODS[period];scope=events.signal_date.between(lo,hi).to_numpy()&eligible
    quantiles=[];counts=[]
    for j in range(8):
        selected=scope&np.isfinite(features[:,j])
        if not selected.any():raise ValueError('分位点を作れない特徴 '+str(j))
        quantiles.append(np.quantile(features[selected,j],QUANTILES,method='linear'));counts.append(int(selected.sum()))
    return np.asarray(quantiles),counts
