"""承認済み6入口の特徴量と、48設定・近傍設定の定義。"""
from dataclasses import dataclass, replace
from itertools import product

import pandas as pd

from .search import rsi
from .volatility import wilder_atr


ENTRIES = ('momentum6', 'momentum12', 'breakout55', 'breakout120', 'rsi2', 'pullback20')
ENTRY_NAMES = dict(momentum6='6か月上昇率', momentum12='12か月上昇率',
                   breakout55='55日高値更新', breakout120='120日高値更新',
                   rsi2='上昇中のRSI2急落', pullback20='20日移動平均回復')


@dataclass(frozen=True)
class SearchSetting:
    entry: str
    market_filter: bool
    slots: int
    atr_multiple: int
    change: str = 'base'

    @property
    def id(self):
        return f'{self.entry}-market{int(self.market_filter)}-n{self.slots}-atr{self.atr_multiple}-{self.change}'

    @property
    def strategy_id(self):
        return 'after_tax_search_' + self.entry

    @property
    def slippage(self):
        return {'slip10': .001, 'slip20': .002}.get(self.change, .0005)


def basic_settings():
    return [SearchSetting(*values) for values in product(ENTRIES, (False, True), (10, 20), (2, 3))]


def nearby_settings(setting):
    return [replace(setting, change=name) for name in ('slip10', 'slip20', 'shorter', 'longer')]


def features(frame, turnover):
    """frameは取引営業日グリッド。欠損日は埋めず、指標を再準備する。"""
    out = pd.DataFrame(index=frame.index)
    close = frame.Close
    out['atr'] = wilder_atr(frame)
    out['close'] = close
    out['sma200'] = close.rolling(200).mean()
    out['rsi2'] = rsi(close, 2)
    out['score126'] = close / close.shift(126) - 1
    out['liquid'] = turnover.reindex(frame.index).rolling(20).mean().ge(1_000_000_000)
    out['tradable'] = frame.Volume.gt(0) & frame[['Open', 'High', 'Low', 'Close']].notna().all(axis=1)
    for length in (101, 126, 151, 202, 252, 302):
        out[f'momentum{length}'] = (close.shift(21) / close.shift(length) - 1).where(
            close.rolling(length + 1).count().eq(length + 1))
    for length in (44, 55, 66, 96, 120, 144):
        out[f'breakout{length}'] = frame.High.shift(1).rolling(length).max()
    for length in (16, 20, 24):
        out[f'sma{length}'] = close.rolling(length).mean()
    # 調整OHLCの分母に現在足を含める計算も、引け以後にだけ使う。
    return out


def search_flags(feature, setting, market_pass):
    frame = feature
    shorter, longer = setting.change == 'shorter', setting.change == 'longer'
    close = frame.close
    ready = frame[['close', 'sma200', 'atr', 'score126']].notna().all(axis=1)
    common = frame.liquid & frame.tradable & close.gt(frame.sma200)
    score = frame.score126
    if setting.entry.startswith('momentum'):
        base = 126 if setting.entry == 'momentum6' else 252
        lengths = {126: (101, 151), 252: (202, 302)}
        length = lengths[base][0] if shorter else lengths[base][1] if longer else base
        score = frame[f'momentum{length}']
        ready &= score.notna()
        entry = score.gt(0)
    elif setting.entry.startswith('breakout'):
        base = int(setting.entry.removeprefix('breakout'))
        lengths = {55: (44, 66), 120: (96, 144)}
        length = lengths[base][0] if shorter else lengths[base][1] if longer else base
        threshold = frame[f'breakout{length}']
        ready &= threshold.notna()
        entry = close.gt(threshold)
    elif setting.entry == 'rsi2':
        threshold = 8 if shorter else 12 if longer else 10
        ready &= frame.rsi2.notna()
        entry = frame.rsi2.le(threshold)
    elif setting.entry == 'pullback20':
        length = 16 if shorter else 24 if longer else 20
        average = frame[f'sma{length}']
        ready &= average.shift(1).notna() & frame.sma200.shift(20).notna()
        entry = (close.shift(1).le(average.shift(1)) & close.gt(average)
                 & frame.sma200.gt(frame.sma200.shift(20)))
    else:
        raise ValueError('探索の入口が不正です')
    return pd.DataFrame(dict(buy_signal=ready & common & entry, sell_signal=False,
        ready=ready, strategy_id=setting.strategy_id, atr=frame.atr,
        candidate_score=score, market_pass=market_pass.reindex(frame.index).fillna(False).astype(bool)),
        index=frame.index)
