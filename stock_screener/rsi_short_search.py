"""RSI2候補を4期限で幅広く比較し、追加条件を逆算する診断用関数。"""
import hashlib
import numpy as np
import pandas as pd
from .inverse_entry import FEATURES,QUANTILES,PERIODS
from .short_horizon import summarize,mean_days

HORIZONS=(1,3,5,10)
PAIR_ORDER=(5,1,3,10)


def parent_reference(frame):
    """同日RSI2候補のうち購入/経路を評価できる他候補の平均。自己を除く。"""
    valid=frame.return_valid&frame.path_valid&frame.purchase_feasible
    totals=frame.loc[valid].groupby('signal_session').net_return.agg(['sum','count'])
    count=frame.signal_session.map(totals['count']).fillna(0).to_numpy(float)-valid.to_numpy(int)
    total=frame.signal_session.map(totals['sum']).fillna(0).to_numpy(float)
    result=np.full(len(frame),np.nan);pair=valid.to_numpy()&(count>0)
    result[pair]=(total[pair]-frame.net_return.to_numpy()[pair])/count[pair]
    return result,count.astype(int)


def mask_rule(features,rule):
    selected=np.ones(len(features),bool)
    for term in rule['terms']:
        x=features[:,term['feature']]
        selected&=np.isfinite(x)&(x<=term['value'] if term['side']=='le' else x>=term['value'])
    return selected


def fingerprint(mask):return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def fit_thresholds(features,known,events,period):
    lo,hi=PERIODS[period];scope=events.signal_date.between(lo,hi).to_numpy()
    selected=known&scope
    if not selected.any():raise ValueError('RSI2の分位点作成標本なし')
    return np.array([np.quantile(features[selected,j],QUANTILES,method='linear') for j in range(8)])


def measure(frame,mask,known,period,rule_id):
    lo,hi=PERIODS[period];scope=frame.entry_date.between(lo,hi)&frame.horizon_date.le(hi)
    candidate=mask&known&scope.to_numpy()
    valid=frame.return_valid&frame.path_valid&frame.purchase_feasible
    selected=candidate&valid.to_numpy();g=frame.loc[selected]
    p=g[g.parent_return.notna()].copy();p['parent_difference']=p.net_return-p.parent_return
    values=summarize(frame,selected)
    return dict(rule_id=rule_id,period=period,horizon=int(frame.horizon.iloc[0]),candidates=int(candidate.sum()),
        invalid_purchase_or_path=int((candidate&~valid.to_numpy()).sum()),**values,
        parent_pairs=len(p),parent_dates=p.entry_date.nunique(),day_parent=mean_days(p,'parent_return'),
        day_target_parent=mean_days(p,'net_return'),day_excess_parent=mean_days(p,'parent_difference'),
        no_parent=len(g)-len(p),eligible=bool(len(g)>=500 and g.entry_date.nunique()>=50 and len(p)>=500 and p.entry_date.nunique()>=50))


def ranked(rows,horizon):
    frame=pd.DataFrame(rows)
    return frame[frame.horizon.eq(horizon)&frame.eligible&frame.day_excess_parent.notna()].sort_values(
        ['day_excess_parent','day_return','valid','rule_id'],ascending=[False,False,False,True])


def rank_profile(rows):
    """期限の長さによる利幅差を混ぜず、期限内の相対順位を0〜1に揃える。"""
    profile={}
    for h in HORIZONS:
        r=ranked(rows,h)
        for i,row in enumerate(r.to_dict('records')):
            profile.setdefault(row['rule_id'],{})[h]=dict(row,rank_percentile=1-i/max(1,len(r)-1))
    return profile


def choose_three(rows,fingerprints):
    """5日首位、全期限で安定する別案、1/3/10日で強い別案の最大3つ。"""
    profile=rank_profile(rows);selected=[];seen=set()
    def add(key,role,h):
        if key in [r['rule_id'] for r in selected] or fingerprints[key] in seen:return False
        selected.append(dict(rule_id=key,role=role,selection_horizon=h));seen.add(fingerprints[key]);return True
    for row in ranked(rows,5).to_dict('records'):
        if add(row['rule_id'],'primary_5',5):break
    stable=[]
    for key,p in profile.items():
        if len(p)!=4:continue
        pct=[p[h]['rank_percentile'] for h in HORIZONS]
        stable.append((key,sum(p[h]['day_excess_parent']>0 for h in HORIZONS),min(pct),np.mean(pct),p[5]['day_excess_parent']))
    for key,*_ in sorted(stable,key=lambda x:(-x[1],-x[2],-x[3],-x[4],x[0])):
        if add(key,'balanced_4',0):break
    alternatives=[]
    for key,p in profile.items():
        for h in (1,3,10):
            if h in p:
                pct=p[h]['rank_percentile'];gap=pct-p.get(5,{}).get('rank_percentile',0.)
                alternatives.append((key,h,pct,gap,p[h]['day_excess_parent']))
    for key,h,*_ in sorted(alternatives,key=lambda x:(-x[2],-x[3],-x[4],x[0],x[1])):
        if add(key,'alternative_horizon',h):break
    return selected
