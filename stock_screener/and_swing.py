"""承認済みAND2入口の売却予約を、既存整数株・課税会計へ渡す。"""
import numpy as np
import pandas as pd

from .backtest_signals import RSI2
from .linda_versions import ANTI_310, ANTI_STOCH
from .domestic_entry_diagnosis import NAMES


def swing_settings():
    rows = [dict(setting_id=s,kind='single',anti=s if s!=RSI2 else None,mode='B',
                 name=NAMES[s]+'・単独B') for s in (ANTI_310,ANTI_STOCH,RSI2)]
    for anti in (ANTI_310,ANTI_STOCH):
        for mode in ('first_signal','anti_only'):
            rows.append(dict(setting_id='and_swing--'+anti+'--'+mode,kind='and',anti=anti,mode=mode,
                name=NAMES[anti]+' AND RSI2・'+('RSI回復またはAnti反対' if mode=='first_signal' else 'Anti反対のみ')))
    if len(rows)!=7:
        raise ArithmeticError('7設定の構成が不一致です')
    return rows


def compose_and_flags(anti,rsi,anti_strategy,mode):
    """買いは両方readyかつbuy。売りは方式ごとの有効な指標だけで予約する。"""
    if anti_strategy not in (ANTI_310,ANTI_STOCH) or mode not in ('first_signal','anti_only'):
        raise ValueError('承認済みAND入口・売却方式を指定してください')
    if (not anti.index.equals(rsi.index) or not anti.index.is_unique
            or not anti.index.is_monotonic_increasing):
        raise ValueError('両指標の営業日が一致し、昇順・一意であることが必要です')
    if not {'ready','buy_signal','sell_signal'}.issubset(anti) or not {'ready','buy_signal','rsi'}.issubset(rsi):
        raise ValueError('元の入口とRSI売却判定が不足しています')
    ar,rr = anti.ready.eq(True),rsi.ready.eq(True)
    anti_sell = ar & anti.sell_signal.eq(True)
    rsi_sell = rr & np.isfinite(rsi.rsi) & rsi.rsi.ge(50.)
    ready = ar|rr if mode=='first_signal' else ar
    sell = anti_sell|rsi_sell if mode=='first_signal' else anti_sell
    cause = pd.Series('',index=anti.index)
    cause.loc[anti_sell] = 'anti_opposite'
    if mode=='first_signal':
        cause.loc[rsi_sell] = 'rsi_recovery'
        cause.loc[rsi_sell&anti_sell] = 'both'
    return pd.DataFrame(dict(ready=ready,buy_signal=ar & anti.buy_signal.eq(True)&rr&rsi.buy_signal.eq(True),
        sell_signal=sell,rsi=rsi.rsi,anti_sell=anti_sell,rsi_sell=rsi_sell,sell_cause=cause,
        strategy_id='and_swing--'+anti_strategy+'--'+mode),index=anti.index)


def slice_actions(actions,full_days,days):
    """元の営業日位置で記録した分割・配当を、評価区間の位置へ付け直す。"""
    locations = days.get_indexer(full_days)
    result = {}
    for ticker,events in actions.items():
        selected = {}
        for index,value in events.items():
            if index<0 or index>=len(full_days):
                raise ValueError('企業行動の元営業日位置が不正です')
            if locations[index]>=0:
                selected[int(locations[index])] = value
        result[ticker] = selected
    return result


def stop_followup(result,context,horizons=(5,20)):
    """実際にストップ理由で売却した後の1株相当の価格経路。課税・再投資は除く。"""
    records = []
    for trade in result['trades'].to_dict('records'):
        if 'stop' not in trade['exit_reason']:
            continue
        start = context.days.get_loc(pd.Timestamp(trade['exit_date']))
        ticker = trade['ticker']
        for horizon in horizons:
            end = start+horizon
            row = dict(trade_id=trade['trade_id'],ticker=ticker,exit_date=context.days[start],
                exit_reason=trade['exit_reason'],horizon=horizon,forward_return=np.nan,
                quality='future_period_short',evaluation_date=pd.NaT)
            if end<len(context.days):
                if not context.tradable[ticker][start+1:end+1].all():
                    row['quality'] = 'price_or_volume_gap'
                else:
                    units,dividends = 1.,0.
                    for session in range(start+1,end+1):
                        split,dividend = context.actions[ticker].get(session,(1.,0.))
                        units *= split
                        dividends += units*dividend*(1-result['config']['tax_rate'])
                    proceeds = units*context.prices[ticker][end,3]*(1-result['config']['slippage'])+dividends
                    row.update(forward_return=proceeds/trade['exit_price']-1,
                               quality='complete_path',evaluation_date=context.days[end])
            records.append(row)
    return pd.DataFrame(records,columns=['trade_id','ticker','exit_date','exit_reason','horizon',
        'forward_return','quality','evaluation_date'])
