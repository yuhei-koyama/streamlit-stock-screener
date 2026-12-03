"""承認済み28設定の入口診断。運用資金・再投資・年次課税は扱わない。"""
import numpy as np
import pandas as pd

from .backtest_signals import STRATEGIES, RSI2
from .linda_versions import ANTI_310, ANTI_STOCH, VERSIONS
from .volatility import wilder_atr
from .whole_share_backtest import purchase_quantity

NEW_ENTRIES = ('relative_pullback20', 'contraction_breakout20', 'rebound_after_drop5')
EXTENDED = (ANTI_310, ANTI_STOCH, RSI2, *NEW_ENTRIES)
VARIANTS = ('base', 'trend', 'quality', 'both')
HORIZONS = (21,63,126)
SLIPPAGE = .0005
NAMES = {**{k:v[0] for k,v in VERSIONS.items()},'minervini_screen_v1':'ミネルヴィニ派生版',
         RSI2:'RSI2','rsi14_screen_v1':'RSI14',
         'relative_pullback20':'相対強度＋20日線回復',
         'contraction_breakout20':'値動き縮小＋出来高増の高値更新',
         'rebound_after_drop5':'5日急落後の前日高値回復'}
VARIANT_NAMES = dict(base='追加なし',trend='上昇トレンド追加',quality='流動性・値動き追加',both='両方追加')


def settings():
    rows = []
    for family in [*STRATEGIES,*NEW_ENTRIES]:
        for variant in VARIANTS if family in EXTENDED else ('base',):
            rows.append(dict(setting_id=family+'--'+variant,family=family,variant=variant,
                             name=NAMES[family]+'／'+VARIANT_NAMES[variant]))
    assert len(rows)==28 and len({r['setting_id'] for r in rows})==28
    return rows


def features(frame,turnover,reference):
    """基準足は当日引けまで。無効足を埋めず、売買代金は原本価格からの系列。"""
    x = frame[['Open','High','Low','Close','Volume']].copy()
    finite = pd.Series(np.isfinite(x.to_numpy()).all(axis=1),index=x.index)
    valid = finite & x.gt(0).all(axis=1)
    x.loc[~valid,:] = np.nan
    out = pd.DataFrame(index=x.index)
    close = x.Close
    sma20 = close.rolling(20).mean()
    sma200 = close.rolling(200).mean()
    atr = wilder_atr(x,14)
    out['trend_ready'] = sma200.notna() & sma200.shift(20).notna() & close.notna()
    out['trend_pass'] = out.trend_ready & close.gt(sma200) & sma200.gt(sma200.shift(20))
    turnover20 = turnover.reindex(x.index).where(valid).rolling(20).mean()
    out['quality_ready'] = turnover20.notna() & atr.notna() & close.notna()
    out['turnover20'] = turnover20
    out['atr_ratio'] = atr/close
    out['quality_pass'] = out.quality_ready & turnover20.ge(1e8) & out.atr_ratio.between(.01,.05,inclusive='both')
    ref = reference.reindex(x.index)
    stock63 = close/close.shift(63)-1
    reference63 = ref/ref.shift(63)-1
    # 端点だけでなく、63日窓全体に必要価格があることを確認。
    rs_ready = close.rolling(64).count().eq(64) & ref.rolling(64).count().eq(64)
    out['relative63'] = stock63-reference63
    out['relative_pullback20'] = (valid & rs_ready & out.relative63.gt(0) &
        close.shift(1).le(sma20.shift(1)) & close.gt(sma20))
    prior_high20 = x.High.shift(1).rolling(20).max()
    prior_low20 = x.Low.shift(1).rolling(20).min()
    prior_range5 = x.High.shift(1).rolling(5).max()-x.Low.shift(1).rolling(5).min()
    prior_range20 = prior_high20-prior_low20
    prior_volume20 = x.Volume.shift(1).rolling(20).mean()
    out['contraction_breakout20'] = (valid & prior_range20.gt(0) &
        prior_range5.le(prior_range20*.5) & close.gt(prior_high20) &
        x.Volume.ge(prior_volume20*1.5))
    out['rebound_after_drop5'] = (valid & close.rolling(7).count().eq(7) &
        (close.shift(1)/close.shift(6)-1).le(-.08) &
        close.gt(x.High.shift(1)) & close.gt(x.Open))
    return out


def variant_masks(feature):
    return dict(base=pd.Series(True,index=feature.index),trend=feature.trend_pass,
                quality=feature.quality_pass,both=feature.trend_pass & feature.quality_pass)


def purchase_feasibility(native,actions,days,budget=100_000.):
    """前日で株数を固定。100株以下の整数とし、寄付ギャップで予算超過なら見送る。"""
    frame = native.reindex(days)
    split = np.ones(len(days))
    for i,(ratio,_) in actions.items():
        split[i] = ratio
    next_split = pd.Series(split,index=days).shift(-1)
    expected = frame.Close/next_split*(1+SLIPPAGE)
    q = np.array([purchase_quantity(float(p),budget) for p in expected],dtype=int)
    amount = pd.Series(q,index=days)*frame.Open.shift(-1)*(1+SLIPPAGE)
    values = frame[['Open','High','Low','Close','Volume']]
    can_buy = (np.isfinite(values.to_numpy()).all(axis=1) & values.gt(0).all(axis=1)
               & frame.CanBuy.eq(True)).shift(-1,fill_value=False)
    feasible = can_buy & (q>0) & amount.le(budget+1e-8)
    status = pd.Series('feasible',index=days)
    status.loc[~amount.le(budget+1e-8)] = 'next_open_exceeds_budget'
    status.loc[q==0] = 'below_one_share_or_missing_signal_price'
    status.loc[~can_buy] = 'next_open_not_tradable'
    status.iloc[-1] = 'no_next_session'
    return pd.DataFrame(dict(purchase_feasible=feasible,quantity=q,
        order_type=np.where(q==100,'100株',np.where(q>0,'S株','購入不可')),
        expected_cost=expected*q,next_open_cost=amount,purchase_status=status),index=days)


def direct_verify(rows,prices,days,fund,reference):
    """全端点・全逆行窓を、シフト計算を使わず日付位置から独立照合する。"""
    if rows.empty:
        return 0
    a = prices.reindex(days)[['Open','High','Low','Close','Volume']].to_numpy(float)
    eligibility = np.isfinite(a).all(axis=1) & (a>0).all(axis=1)
    for col in ('CanBuy','CanSell'):
        if col in prices:
            eligibility &= prices.reindex(days)[col].eq(True).to_numpy()
    dates = pd.to_datetime(rows.signal_date)
    start = days.get_indexer(dates)+1
    end = start+rows.horizon.to_numpy(int)
    enough = end<len(days)
    valid = np.zeros(len(rows),bool)
    valid[enough] = eligibility[start[enough]] & eligibility[end[enough]]
    np.testing.assert_array_equal(rows.return_valid.to_numpy(bool),valid)
    observed_end = pd.to_datetime(rows.horizon_date).to_numpy(dtype='datetime64[ns]')
    np.testing.assert_array_equal(~np.isnat(observed_end),enough)
    np.testing.assert_array_equal(observed_end[enough],days.to_numpy()[end[enough]])
    np.testing.assert_array_equal(pd.to_datetime(rows.entry_date).to_numpy(dtype='datetime64[ns]')[start<len(days)],
                                  days.to_numpy()[start[start<len(days)]])
    if valid.any():
        buy = a[start[valid],0]*(1+SLIPPAGE)
        ret = a[end[valid],3]*(1-SLIPPAGE)/buy-1
        f = fund.reindex(days).to_numpy(float)
        b = reference.reindex(days).to_numpy(float)
        fret = f[end[valid]]/f[start[valid]]-1
        bret = b[end[valid]]/b[start[valid]]-1
        for column,expected in dict(net_return=ret,all_country_return=fret,
            excess_return=ret-fret,topix_return=bret,excess_topix=ret-bret).items():
            np.testing.assert_allclose(rows[column].to_numpy(float)[valid],expected,rtol=1e-11,atol=1e-12)
    for h in HORIZONS:
        high = pd.Series(a[:,1])
        low = pd.Series(a[:,2])
        # 窓の端点を明示して全該当候補を直接参照する。rolling実装とは別の配列処理。
        if h+1>len(a):
            continue
        windows_h = np.lib.stride_tricks.sliding_window_view(a[:,1],h+1)
        windows_l = np.lib.stride_tricks.sliding_window_view(a[:,2],h+1)
        windows_v = np.lib.stride_tricks.sliding_window_view(eligibility,h+1)
        indices = np.flatnonzero((rows.horizon.to_numpy(int)==h)&enough)
        if not len(indices):
            continue
        s = start[indices]
        ok = windows_v[s].all(axis=1)
        np.testing.assert_array_equal(rows.path_valid.to_numpy(bool)[indices],ok)
        chosen = indices[ok]
        s = start[chosen]
        np.testing.assert_allclose(rows.mfe.to_numpy(float)[chosen],
            np.maximum(windows_h[s].max(axis=1)/(a[s,0]*(1+SLIPPAGE))-1,0),rtol=1e-11,atol=1e-12)
        np.testing.assert_allclose(rows.mae.to_numpy(float)[chosen],
            np.minimum(windows_l[s].min(axis=1)/(a[s,0]*(1+SLIPPAGE))-1,0),rtol=1e-11,atol=1e-12)
    return len(rows)
