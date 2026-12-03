"""買い候補集合を保った下落指標順・再現可能な無作為順。"""
import hashlib
import numpy as np
import pandas as pd

def priority_settings():
    return [dict(setting_id='code',name='従来コード順',stage=1,seed=None),
        dict(setting_id='rsi2_low',name='RSI2が低い順',stage=1,seed=None),
        dict(setting_id='return5_low',name='5営業日騰落率が低い順',stage=1,seed=None),
        *[dict(setting_id=f'random_{i:02d}',name=f'無作為系列{i:02d}',stage=2,seed=i) for i in range(20)]]

def random_key(seed,date,ticker):
    return hashlib.sha256(f'{seed}|{pd.Timestamp(date).date().isoformat()}|{ticker}'.encode('utf-8')).hexdigest()

def rank_priority(candidates,days,setting,values=None):
    ranked={}; rows=[]; mode=setting['setting_id']
    for i,tickers in candidates.items():
        if mode=='code': order=sorted(tickers)
        elif setting['seed'] is not None:
            order=sorted(tickers,key=lambda t:(random_key(setting['seed'],days[i],t),t))
        else:
            order=sorted(tickers,key=lambda t:(not np.isfinite(values[t][i]),values[t][i] if np.isfinite(values[t][i]) else 0.,t))
        if len(order)!=len(tickers) or set(order)!=set(tickers): raise ArithmeticError('買い候補集合の変更')
        ranked[i]=order
        for n,t in enumerate(order,1):
            score=values[t][i] if values is not None and mode not in ['code'] and setting['seed'] is None else np.nan
            rows.append(dict(signal_date=days[i],ticker=t,rank=n,score=score,
                score_available=bool(np.isfinite(score)),random_key=random_key(setting['seed'],days[i],t) if setting['seed'] is not None else '',
                reason='指標値欠損・末尾' if setting['seed'] is None and mode!='code' and not np.isfinite(score) else ''))
    return ranked,pd.DataFrame(rows)

def return5_values(prices,calendar,days):
    result={}
    for t,f in prices.items():
        close=f.Close.reindex(calendar); clean=close.where(np.isfinite(close)&close.gt(0))
        result[t]=(clean/clean.shift(5)-1).replace([np.inf,-np.inf],np.nan).reindex(days).to_numpy(float)
    return result
