"""既存の出口を保持した入口差し替えと、判定時点の市場分類。"""
from dataclasses import replace
import numpy as np
import pandas as pd
from .linda_versions import ANTI_310

SETTINGS = (
    (ANTI_310, '現行・3本・交差許可', 1),
    ('anti_2_no_cross', '2本・交差禁止', 9),
    ('anti_2_cross', '2本・交差許可', 7),
    ('anti_3_no_cross', '3本・交差禁止', 8),
)
REGIMES = ('上昇', '下落', 'その他', '判定不可')


def market_regimes(close, days):
    """当日確定値まで。200本不足や20本前との比較不可はその他に混ぜない。"""
    mean = close.rolling(200, min_periods=200).mean()
    prior = mean.shift(20)
    valid = close.notna() & mean.notna() & prior.notna() & close.gt(0)
    up = valid & close.ge(mean) & mean.gt(prior)
    down = valid & close.lt(mean) & mean.lt(prior)
    label = pd.Series('判定不可', index=close.index)
    label.loc[valid] = 'その他'
    label.loc[up] = '上昇'
    label.loc[down] = '下落'
    return pd.DataFrame(dict(close=close, sma200=mean, sma200_lag20=prior, regime=label)).reindex(days)


def entry_context(base, masks, tickers, source_days, setting_index):
    """価格・売却判定・readyを共有し、買い候補だけ保存済みマスクへ差替え。"""
    indexes = source_days.get_indexer(base.days)
    if (indexes < 0).any() or set(tickers) != set(base.prices):
        raise ValueError('対象または日付が一致しない')
    candidates = {}
    for ti, ticker in enumerate(tickers):
        selected = np.asarray(masks[ti, setting_index, indexes], bool)
        if (selected & ~base.decisions[ticker][0]).any():
            raise ValueError('指標準備前の買い候補')
        for session in np.flatnonzero(selected):
            candidates.setdefault(int(session), []).append(ticker)
    return replace(base, candidates={k: sorted(v) for k, v in candidates.items()})


def day_average(dates, values):
    return float(pd.Series(np.asarray(values, float), index=pd.DatetimeIndex(dates)).groupby(level=0).mean().mean()) if len(values) else np.nan
