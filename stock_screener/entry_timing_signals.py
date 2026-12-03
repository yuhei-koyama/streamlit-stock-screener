"""現行Anti 3/10で引けと前場の買い判定を比較する。"""

import numpy as np
import pandas as pd

from .anti import evaluate_anti_310
from .indicators import calculate_lbr_310
from .validation import MarketDataError, validate_market_data


def _prior_values(series, prior_rows):
    values = np.full(len(prior_rows), np.nan)
    known = prior_rows >= 0
    values[known] = series.to_numpy(float)[prior_rows[known]]
    return values


def _noon_flags(close, noon_close, full_day, dates):
    prior = close.index.searchsorted(dates, side='left') - 1
    provisional = noon_close.reindex(dates).to_numpy(dtype=float, copy=True)
    provisional[~np.isfinite(provisional) | (provisional <= 0)] = np.nan

    # シグナル当日の引けを参照せず、前日までの確定値と当日の前場値で計算する。
    previous_two = _prior_values(close.rolling(2).sum(), prior)
    previous_nine = _prior_values(close.rolling(9).sum(), prior)
    fast = (previous_two + provisional) / 3 - (previous_nine + provisional) / 10
    previous_fifteen = _prior_values(full_day.fast.rolling(15).sum(), prior)
    slow = (previous_fifteen + fast) / 16
    prior_fast = _prior_values(full_day.fast, prior)
    prior_slow = _prior_values(full_day.slow, prior)
    fast_slope, slow_slope = fast - prior_fast, slow - prior_slow
    ready = np.isfinite(fast_slope) & np.isfinite(slow_slope)

    # 今日の向きを試す前に、直前の確定状態で買いの押し戻りが完成している必要がある。
    previous_setup = _prior_values(full_day.setup_long, prior) == 1
    buys = ready & previous_setup & (fast_slope > 0) & (slow_slope > 0)

    # ゼロ近傍では和の順序だけで傾きの符号が変わり得る。価格を1本追加した
    # 既存計算式で照合し、元の厳密な不等号を適用する。
    prior_scale = _prior_values(close.rolling(26, min_periods=1).max(), prior)
    tolerance = 128 * np.finfo(float).eps * np.maximum(prior_scale, provisional)
    close_to_zero = ((np.abs(fast_slope) <= tolerance) | (np.abs(slow_slope) <= tolerance))
    ambiguous = (ready & previous_setup & close_to_zero
                 & (fast_slope >= -tolerance) & (slow_slope >= -tolerance))
    for row in np.flatnonzero(ambiguous):
        asof_noon = pd.Series([provisional[row]], index=dates[row:row + 1], name='Close')
        prefix = pd.concat([close.iloc[:prior[row] + 1], asof_noon])
        exact = calculate_lbr_310(prefix.to_frame('Close')).iloc[-1]
        buys[row] = exact.fast > prior_fast[row] and exact.slow > prior_slow[row]
    return ready, buys


def entry_timing_signals(daily: pd.DataFrame, noon_close: pd.Series) -> pd.DataFrame:
    """銘柄1件の日付軸で、確定日足と前場までの仮の日足を判定する。

    daily.Close と noon_close は分割や配当を接続済みの同じ価格単位。
    過去の確定日足は承認済み入力と同じ観測行順で使う。
    前場だけ観測できた日も判定日とし、引けの判定は不可とする。
    """
    close = validate_market_data(daily, ('Close',))['Close'].astype(float)
    if (not isinstance(close.index, pd.DatetimeIndex) or not isinstance(noon_close, pd.Series)
            or not isinstance(noon_close.index, pd.DatetimeIndex)
            or not noon_close.index.is_unique or not noon_close.index.is_monotonic_increasing
            or close.index.hasnans or noon_close.index.hasnans
            or not close.index.equals(close.index.normalize())
            or not noon_close.index.equals(noon_close.index.normalize())
            or close.index.tz != noon_close.index.tz):
        raise MarketDataError('確定日足と前場終値は同じ日付形式の昇順一意の系列が必要です')
    close = close.where(np.isfinite(close) & close.gt(0)).rename('Close')
    dates = close.index.union(noon_close.index)
    out = pd.DataFrame(False, index=dates, columns=['ready', 'buy_signal', 'noon_ready', 'noon_buy_signal'])
    if close.empty:
        return out

    full_day = evaluate_anti_310(close.to_frame('Close'))
    ready = full_day.warmup_ready & full_day.fast_slope.notna() & full_day.slow_slope.notna()
    out.loc[:, 'ready'] = ready.reindex(dates, fill_value=False)
    out.loc[:, 'buy_signal'] = (ready & full_day.hook_long).reindex(dates, fill_value=False)
    out['noon_ready'], out['noon_buy_signal'] = _noon_flags(close, noon_close, full_day, dates)
    return out
