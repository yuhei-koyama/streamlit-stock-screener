"""検索画面と探索で共有するWilder方式のATR。"""
import numpy as np
import pandas as pd


def wilder_atr(frame, period=14):
    if type(period) is not int or period < 1:
        raise ValueError('ATR期間は正の整数が必要です')
    previous = frame.Close.shift(1)
    tr = pd.concat([frame.High - frame.Low, (frame.High - previous).abs(),
                    (frame.Low - previous).abs()], axis=1).max(axis=1)
    values = tr.where(frame.Close.notna()).to_numpy(dtype=float)
    output = np.full(len(frame), np.nan)
    initial = []
    average = None
    for index, value in enumerate(values):
        if not np.isfinite(value):
            initial, average = [], None
        elif average is None:
            initial.append(value)
            if len(initial) == period:
                average = float(np.mean(initial))
                output[index] = average
        else:
            average = (average * (period - 1) + value) / period
            output[index] = average
    return pd.Series(output, index=frame.index, name='atr')
