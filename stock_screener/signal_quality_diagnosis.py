"""検索機能を変更せず、シグナル改良と同日類似銘柄の診断を行う。"""
import hashlib
import numpy as np
import pandas as pd
from .backtest_signals import STRATEGIES
from .domestic_entry_diagnosis import NAMES
from .linda_versions import ANTI_310
from .anti import detect_anti_from_lines
from .indicators import calculate_lbr_310

HORIZONS = (21, 63, 126)
PARAMETERS = ((2, True), (3, False), (2, False))
EXTRA_IDS = ('anti_2_cross', 'anti_3_no_cross', 'anti_2_no_cross',
             'anti_prior_high', 'anti_volume_15', 'anti_high_and_volume')
EXTRA_NAMES = ('Anti・押し戻り2本・交差許可', 'Anti・押し戻り3本・交差禁止',
               'Anti・押し戻り2本・交差禁止', 'Anti＋前日高値超え',
               'Anti＋出来高1.5倍', 'Anti＋高値超え・出来高1.5倍')


def settings():
    return [dict(setting_id=s, name=NAMES[s], kind='既存') for s in STRATEGIES] + [
        dict(setting_id=s, name=n, kind='改良案') for s, n in zip(EXTRA_IDS, EXTRA_NAMES)]


def extra_masks(frame, base):
    if frame.empty:
        return np.zeros((6, len(base)), dtype=bool)
    lines = calculate_lbr_310(frame)
    masks = []
    for bars, cross in PARAMETERS:
        out = detect_anti_from_lines(lines.fast, lines.slow, strategy_id=ANTI_310,
                                    min_pullback_bars=bars, allow_cross=cross,
                                    histogram=lines.histogram)
        ready = out.warmup_ready & out.fast_slope.notna() & out.slow_slope.notna()
        masks.append((ready & out.hook_long).reindex(base.index).eq(True))
    high = frame.Close.gt(frame.High.shift(1)).reindex(base.index).eq(True)
    prior_volume = frame.Volume.shift(1).rolling(20, min_periods=20).mean()
    volume = (prior_volume.gt(0) & frame.Volume.ge(prior_volume * 1.5)).reindex(base.index).eq(True)
    masks += [base & high, base & volume, base & high & volume]
    return np.stack([x.to_numpy(bool) for x in masks])


def day_cells(features, eligible):
    """当日3特徴だけで層を決める。同値は銘柄順で引き裂かない。"""
    values = np.asarray(features, float)
    allowed = np.asarray(eligible, bool) & np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
    cells = np.full(len(values), -1, dtype=np.int16)
    if allowed.any():
        rank = pd.DataFrame(values[allowed]).rank(pct=True, method='average').to_numpy()
        bins = np.minimum(4, np.maximum(0, np.ceil(rank * 5).astype(int) - 1))
        cells[allowed] = bins[:, 0] * 25 + bins[:, 1] * 5 + bins[:, 2]
    return cells


def choose_controls(pool, target, ticker, date, seeds=20):
    """入力poolはコード順。自己を除外し、将来損益へアクセスしない。"""
    choices = np.asarray([i for i in pool if i != target], dtype=np.int16)
    if not len(choices):
        return np.full(seeds, -1, dtype=np.int16)
    return np.array([choices[int.from_bytes(hashlib.sha256(
        f'{seed}|{date}|{ticker}'.encode('utf-8')).digest()[:8], 'big') % len(choices)]
        for seed in range(seeds)], dtype=np.int16)
