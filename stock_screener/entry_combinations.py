"""既存7入口の同日AND／OR。価格や入口の数式は変更しない。"""
from itertools import combinations

import numpy as np

from .backtest_signals import STRATEGIES
from .domestic_entry_diagnosis import NAMES


def combination_settings():
    rows = [dict(setting_id='single--'+s,mode='single',left=s,right=None,
                 name=NAMES[s]+'（単独）') for s in STRATEGIES]
    for a,b in combinations(STRATEGIES,2):
        for mode in ('and','or'):
            rows.append(dict(setting_id=mode+'--'+a+'--'+b,mode=mode,left=a,right=b,
                             name=NAMES[a]+(' AND ' if mode=='and' else ' OR ')+NAMES[b]))
    if len(rows)!=49 or len({r['setting_id'] for r in rows})!=49:
        raise ArithmeticError('49設定の構成が不一致です')
    return rows


def membership_mask(signal_bits,setting):
    """各入口はreadyかつbuyの時だけビットを持つ。ORは片側未準備でも成立可能。"""
    values = np.asarray(signal_bits,dtype=np.uint8)
    left = (values & (1<<STRATEGIES.index(setting['left'])))!=0
    mode = setting['mode']
    if mode=='single':
        return left
    if mode not in ('and','or') or setting['right'] not in STRATEGIES:
        raise ValueError('AND／OR設定が不正です')
    right = (values & (1<<STRATEGIES.index(setting['right'])))!=0
    return left & right if mode=='and' else left | right
