"""既存Antiの売り判定を保持した、3種類の買い判定の比較。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .anti import STRATEGY_310, detect_anti_from_lines
from .indicators import calculate_lbr_310
from .validation import validate_market_data


def _positive_prices(series: pd.Series) -> pd.Series:
    values = series.astype(float)
    return values.where(np.isfinite(values) & values.gt(0))


def variant_lines(prices: pd.DataFrame, reference_close: pd.Series) -> dict[str, tuple[pd.Series, pd.Series]]:
    """調整終値から比率版・対TOPIX版の速い線と遅い線を算出する。"""

    close = _positive_prices(prices['Close'])
    stock = calculate_lbr_310(close.to_frame('Close'))
    ratio_fast = stock.sma_3 / stock.sma_10 - 1
    ratio_slow = ratio_fast.rolling(16, min_periods=16).mean()

    reference = _positive_prices(reference_close.reindex(close.index))
    relative = calculate_lbr_310((close / reference).to_frame('Close'))
    return {
        'ratio': (ratio_fast, ratio_slow),
        'relative': (relative.fast, relative.slow),
    }


def _confirmation_flags(prices, baseline_signals, sessions):
    """シグナル日の調整高値を、次の1〜3取引営業日の終値で確認する。"""

    close = _positive_prices(prices['Close'].reindex(sessions)).to_numpy()
    high = _positive_prices(prices['High'].reindex(sessions)).to_numpy()
    baseline = baseline_signals.reindex(sessions)
    ready = baseline.ready.eq(True).to_numpy(dtype=bool, na_value=False) & np.isfinite(close)
    baseline_buy = baseline.buy_signal.eq(True).to_numpy(dtype=bool, na_value=False)
    baseline_sell = baseline.sell_signal.eq(True).to_numpy(dtype=bool, na_value=False)
    confirmed = np.zeros(len(sessions), dtype=bool)
    expires = None
    threshold = np.nan

    for session, price in enumerate(close):
        if baseline_sell[session]:
            expires = None
            continue
        if expires is not None:
            if session > expires:
                expires = None
            elif ready[session] and price > threshold:
                confirmed[session] = True
                expires = None
                continue
        if baseline_buy[session] and ready[session] and high[session] >= price:
            expires = session + 3
            threshold = high[session]

    return pd.DataFrame({'ready': ready, 'buy_signal': confirmed}, index=sessions)


def entry_variants(
    prices: pd.DataFrame,
    reference_close: pd.Series,
    baseline_signals: pd.DataFrame,
    sessions: pd.DatetimeIndex,
) -> dict[str, pd.DataFrame]:
    """事前準備期間を含む価格を読み、現行の日付で買い判定を返す。

    ready は買い側の準備状態。会計側の売り判定には現行の ready を使う。
    """

    prices = validate_market_data(prices, ('High', 'Close'))
    index = baseline_signals.index
    if (not sessions.is_unique or not sessions.is_monotonic_increasing
            or not prices.index.isin(sessions).all() or not index.isin(sessions).all()):
        raise ValueError('価格と現行判定の全日付を含む、昇順の取引営業日が必要です')

    variants = {}
    for name, (fast, slow) in variant_lines(prices, reference_close).items():
        if fast.empty:
            flags = pd.DataFrame(False, index=index, columns=['ready', 'buy_signal'])
        else:
            detected = detect_anti_from_lines(
                fast, slow, strategy_id=STRATEGY_310, min_pullback_bars=3, allow_cross=True,
            )
            ready = detected.warmup_ready & detected.fast_slope.notna() & detected.slow_slope.notna()
            flags = pd.DataFrame({'ready': ready, 'buy_signal': ready & detected.hook_long})
        variants[name] = flags.reindex(index).eq(True)

    variants['confirmation'] = _confirmation_flags(prices, baseline_signals, sessions).reindex(index)
    for flags in variants.values():
        flags['sell_signal'] = baseline_signals.sell_signal
    return variants
