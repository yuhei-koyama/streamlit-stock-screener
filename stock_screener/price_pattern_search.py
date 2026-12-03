"""既存入口に依存しない24個の価格形状仮説。確定足までだけを使用する。"""
from itertools import product
import numpy as np
import pandas as pd
from .volatility import wilder_atr

HORIZONS = (5, 10, 21, 63)
PERIODS = {'train':('2019-01-04','2021-12-31'), 'validation':('2022-01-01','2023-12-31'),
           'assessment':('2024-01-01','2025-12-30'), 'all':('2019-01-04','2025-12-30')}


def settings():
    rows=[]
    for n, a, v in product((20,60),(.8,1.),(1.2,1.5)):
        rows.append(dict(setting_id=f'A-high{n}-atr{a:g}-vol{v:g}',family='A',lookback=n,contraction=a,volume=v))
    for drop, pos, recovery in product((.05,.08),(.6,.8),('close','high')):
        rows.append(dict(setting_id=f'B-drop{drop:g}-pos{pos:g}-{recovery}',family='B',drop=drop,position=pos,recovery=recovery))
    for touch, v, relative in product((3,5),(1.,1.5),(False,True)):
        rows.append(dict(setting_id=f'C-touch{touch}-vol{v:g}-rs{int(relative)}',family='C',touch=touch,volume=v,relative=relative))
    return rows


def features(frame, reference):
    x=frame[['Open','High','Low','Close','Volume']].astype(float).copy()
    valid=np.isfinite(x.to_numpy()).all(axis=1)&x.gt(0).all(axis=1)
    x.loc[~valid,:]=np.nan
    c=x.Close;out=pd.DataFrame(index=x.index)
    out['valid']=valid;out['close']=c;out['low']=x.Low
    out['previous_close']=c.shift(1);out['previous_high']=x.High.shift(1)
    out['high20']=x.High.shift(1).rolling(20).max()
    out['high60']=x.High.shift(1).rolling(60).max()
    out['low20']=x.Low.shift(1).rolling(20).min()
    out['return5']=(c/c.shift(5)-1).where(c.rolling(6).count().eq(6))
    ref=reference.reindex(x.index).where(lambda z: np.isfinite(z)&z.gt(0))
    out['relative20']=(c/c.shift(20)-ref/ref.shift(20)).where(c.rolling(21).count().eq(21)&ref.rolling(21).count().eq(21))
    out['volume_ratio']=x.Volume/x.Volume.shift(1).rolling(20).mean()
    out['position']=(c-x.Low)/(x.High-x.Low).where(x.High.gt(x.Low))
    atr=wilder_atr(x,14)
    out['atr_ratio_median']=atr/atr.shift(1).rolling(20).median().where(lambda z:z.gt(0))
    sma20=c.rolling(20).mean();sma200=c.rolling(200).mean()
    out['sma200']=sma200;out['sma200_previous20']=sma200.shift(20)
    touching=(x.Low.le(sma20)&x.High.ge(sma20)).astype(float).where(sma20.notna()&c.notna())
    for n in (3,5):out[f'touch{n}']=touching.shift(1).rolling(n).max()
    return out


def signal(feature, setting):
    f=feature;s=setting
    if s['family']=='A':
        cols=['close',f'high{s["lookback"]}','atr_ratio_median','volume_ratio','relative20']
        passed=(f.close.gt(f[cols[1]])&f.atr_ratio_median.le(s['contraction'])&f.volume_ratio.ge(s['volume'])&f.relative20.gt(0))
    elif s['family']=='B':
        recovery='previous_'+s['recovery'];cols=['close','low','low20','return5','position',recovery]
        passed=(f.return5.le(-s['drop'])&f.low.lt(f.low20)&f.position.ge(s['position'])&f.close.gt(f[recovery]))
    else:
        cols=['close','sma200','sma200_previous20',f'touch{s["touch"]}','previous_high','volume_ratio']
        passed=(f.close.gt(f.sma200)&f.sma200.gt(f.sma200_previous20)&f[cols[3]].eq(1)&f.close.gt(f.previous_high)&f.volume_ratio.ge(s['volume']))
        if s['relative']:cols+=['relative20'];passed &= f.relative20.gt(0)
    ready=f.valid&np.isfinite(f[cols]).all(axis=1)
    return ready,ready&passed


def supported(row):
    return row['valid']>=500 and row['entry_dates']>=50 and row['day_return']>0 and row['day_excess_fund']>0


def rank(rows):
    return sorted(rows,key=lambda r:(-r['day_excess_fund'],-r['mean_mae'],r['setting_id'],r['horizon']))


def select(summary, full=False):
    creation='all' if full else 'train';chosen=[]
    for fam,h in product(('A','B','C'),HORIZONS):
        group=summary[(summary.family==fam)&(summary.horizon==h)&(summary.period==creation)].to_dict('records')
        good=rank([r for r in group if supported(r)])
        if good:chosen.append(good[0])
    if full:pool=chosen
    else:
        keys={(r['setting_id'],r['horizon']) for r in chosen}
        pool=[r for r in summary[summary.period=='validation'].to_dict('records') if (r['setting_id'],r['horizon']) in keys and supported(r)]
    finalists=[];seen=set()
    for r in rank(pool):
        if r['setting_id'] in seen:continue
        seen.add(r['setting_id']);finalists.append(dict(setting_id=r['setting_id'],family=r['family'],horizon=r['horizon']))
        if len(finalists)==3:break
    return dict(creation_period=creation,selection_period='all' if full else 'validation',
                shortlist=[dict(setting_id=r['setting_id'],family=r['family'],horizon=r['horizon']) for r in chosen],selected=finalists)
