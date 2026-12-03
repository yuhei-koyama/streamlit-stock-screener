"""固定日足からAnti 3/10の買い判定を別算式で照合する。"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd


def _rolling_mean(values, width):
    means = np.full(len(values), np.nan)
    if len(values) >= width:
        means[width - 1:] = sliding_window_view(values, width).mean(axis=1)
    return means


def _reference_lines(prices, reference_close):
    close = prices['Close'].to_numpy(dtype=float, copy=True)
    close[~np.isfinite(close) | (close <= 0)] = np.nan
    benchmark = reference_close.reindex(prices.index).to_numpy(dtype=float, copy=True)
    benchmark[~np.isfinite(benchmark) | (benchmark <= 0)] = np.nan
    relative = close / benchmark
    fast_ratio = _rolling_mean(close, 3) / _rolling_mean(close, 10) - 1
    fast_relative = _rolling_mean(relative, 3) - _rolling_mean(relative, 10)
    return {
        'ratio': (fast_ratio, _rolling_mean(fast_ratio, 16)),
        'relative': (fast_relative, _rolling_mean(fast_relative, 16)),
    }


def _scan_pullback_runs(fast, slow):
    """押し戻りの開始を一括抽出し、連続する逆行区間を進める。"""
    fast_step = np.diff(fast, prepend=np.nan)
    slow_step = np.diff(slow, prepend=np.nan)
    ready = np.isfinite(fast_step) & np.isfinite(slow_step)
    positive_start = ((fast[:-1] >= slow[:-1]) & (fast_step[:-1] > 0)
                      & (slow_step[:-1] > 0) & (fast_step[1:] < 0) & (slow_step[1:] > 0))
    negative_start = ((fast[:-1] <= slow[:-1]) & (fast_step[:-1] < 0)
                      & (slow_step[:-1] < 0) & (fast_step[1:] > 0) & (slow_step[1:] < 0))
    starts = np.flatnonzero(positive_start | negative_start) + 1
    distance = np.abs(fast - slow)
    hooks = np.zeros(len(fast), dtype=bool)
    last_used = -1
    for start in starts:
        if start <= last_used:
            continue
        sign = 1 if positive_start[start - 1] else -1
        end = start + 1
        while (end < len(fast) and ready[end] and sign * slow_step[end] > 0
               and sign * fast_step[end] < 0):
            end += 1
        if (sign == 1 and end < len(fast) and ready[end] and end - start >= 3
                and slow_step[end] > 0 and fast_step[end] > 0
                and distance[end - 1] < distance[start - 1]):
            hooks[end] = True
        # 候補が失効または成立した行は、同じ行に別の押し戻りを開始しない。
        last_used = end
    return ready, hooks


def _reference_confirmation(prices, baseline, sessions):
    aligned = baseline.reindex(sessions, fill_value=False)
    close = prices['Close'].reindex(sessions).to_numpy(float)
    high = prices['High'].reindex(sessions).to_numpy(float)
    ready = aligned['ready'].fillna(False).to_numpy(bool) & np.isfinite(close) & (close > 0)
    sell = aligned['sell_signal'].fillna(False).to_numpy(bool)
    buy = aligned['buy_signal'].fillna(False).to_numpy(bool)
    origin_ok = ready & buy & ~sell & np.isfinite(high) & (high >= close)
    origins = np.flatnonzero(origin_ok)
    confirms = np.zeros(len(sessions), dtype=bool)
    for i, origin in enumerate(origins):
        if confirms[origin]:
            continue
        end = min(origin + 3, len(sessions) - 1)
        if i + 1 < len(origins):
            end = min(end, origins[i + 1])
        for candidate in range(origin + 1, end + 1):
            if sell[candidate]:
                break
            if ready[candidate] and close[candidate] > high[origin]:
                confirms[candidate] = True
                break
    return ready, confirms, len(origins)


def _onto_index(values, source_index, target_index):
    row = source_index.get_indexer(target_index)
    present = row >= 0
    result = np.zeros(len(target_index), dtype=bool)
    result[present] = values[row[present]]
    return result


def _check_flags(variant, name, index, ready, buy, sell):
    pd.testing.assert_index_equal(variant.index, index)
    for column, expected in (('ready', ready), ('buy_signal', buy), ('sell_signal', sell)):
        np.testing.assert_array_equal(variant[column].to_numpy(), expected, err_msg=f'{name}: {column}')


def verify_entry_variants(prices, reference_close, baseline_signals, sessions, variants, observed_lines=None):
    """銘柄1件の指標、買い判定、従来売り判定と確認期限を照合する。"""
    if observed_lines is None:
        # 実装側の浮動小数点比較値を読み、独立計算の値と照合する。
        from stock_screener.anti_entry_variants import variant_lines

        observed_lines = variant_lines(prices, reference_close)

    index = baseline_signals.index
    sell = baseline_signals['sell_signal'].to_numpy(bool)
    checked = {}
    for name, (expected_fast, expected_slow) in _reference_lines(prices, reference_close).items():
        fast, slow = observed_lines[name]
        pd.testing.assert_index_equal(fast.index, prices.index)
        pd.testing.assert_index_equal(slow.index, prices.index)
        fast, slow = fast.to_numpy(float), slow.to_numpy(float)
        np.testing.assert_allclose(fast, expected_fast, rtol=1e-10, atol=1e-12, equal_nan=True,
                                   err_msg=f'{name}: fast')
        np.testing.assert_allclose(slow, expected_slow, rtol=1e-10, atol=1e-12, equal_nan=True,
                                   err_msg=f'{name}: slow')
        ready, hooks = _scan_pullback_runs(fast, slow)
        direct_ready, direct_hooks = _scan_pullback_runs(expected_fast, expected_slow)
        np.testing.assert_array_equal(ready, direct_ready, err_msg=f'{name}: 独立指標の準備状態')
        ready = _onto_index(ready, prices.index, index)
        hooks = _onto_index(hooks, prices.index, index)
        direct_hooks = _onto_index(direct_hooks, prices.index, index)
        # ほぼ同じ値でも厳密な不等号の境界では売買判定が変わり得る。
        # 実装側の比較値を使った別方式の判定は全件厳密一致を要求し、平均の演算順で
        # 買いが変わる件数も数えて結果に保存する。
        _check_flags(variants[name], name, index, ready, hooks, sell)
        checked[f'{name}_indicator_cells'] = 2 * len(fast)
        checked[f'{name}_signal_days'] = len(index)
        checked[f'{name}_rounding_sensitive_buys'] = int(np.count_nonzero(hooks != direct_hooks))

    sessions = pd.DatetimeIndex(sessions)
    ready, confirms, origins = _reference_confirmation(prices, baseline_signals, sessions)
    _check_flags(variants['confirmation'], 'confirmation', index,
                 _onto_index(ready, sessions, index), _onto_index(confirms, sessions, index), sell)
    checked['confirmation_origin_rows'] = origins
    checked['confirmation_signal_days'] = len(index)
    checked['original_sell_cells'] = 3 * len(index)
    return checked
