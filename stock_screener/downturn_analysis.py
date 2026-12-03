"""保存された資産曲線の局面・低迷分析。売買や価格変更は行わない。"""
import numpy as np
import pandas as pd
from .finite_capital import drawdown_periods
from .trading_calendar import trading_day_mask, POLICY_2026


def monthly_intervals(levels):
    if levels.empty or not levels.index.is_unique or not levels.index.is_monotonic_increasing:
        raise ValueError('日付は空でない昇順の一意系列が必要')
    if not np.isfinite(levels.to_numpy()).all() or not levels.gt(0).all().all():
        raise ValueError('資産は有限正数が必要')
    rows=[];previous=None
    for period,group in levels.groupby(levels.index.to_period('M')):
        first,last=group.index[0],group.index[-1]
        expected=pd.date_range(period.start_time,period.end_time.normalize())
        expected=expected[trading_day_mask(expected,POLICY_2026)]
        complete=previous is not None and last==expected[-1] and group.index.equals(expected)
        start=previous if previous is not None else first
        rows.append(dict(month=str(period),start=start,end=last,complete=bool(complete),full_end=bool(last==expected[-1]),
                         **{name:float(levels.at[last,name]/levels.at[start,name]-1) for name in levels}))
        previous=last
    return pd.DataFrame(rows)


def rolling_intervals(levels,monthly):
    ends=pd.DatetimeIndex(monthly.loc[monthly.full_end,'end'])
    rows=[]
    for length in (12,24,36):
        for i in range(length,len(ends)):
            start,end=ends[i-length],ends[i]
            if (end.to_period('M')-start.to_period('M')).n!=length:
                raise ValueError('長期窓の月欠損')
            returned=float(levels.at[end,'all_country']/levels.at[start,'all_country']-1)
            annual=(1+returned)**(12/length)-1
            category='loss' if returned<0 else 'stagnant' if annual<=.05 else 'other'
            rows.append(dict(months=length,start=start,end=end,market_return=returned,market_cagr=annual,category=category))
    return pd.DataFrame(rows,columns=['months','start','end','market_return','market_cagr','category'])


def risk(levels):
    periods=drawdown_periods(levels)
    dd=float((levels/levels.cummax()-1).min())
    if periods.empty:return dict(max_drawdown=dd,dd_recovered=True,recovery_sessions=0,longest_underwater_sessions=0)
    worst=periods.loc[periods.max_drawdown.idxmin()]
    return dict(max_drawdown=dd,dd_peak=worst.peak_date,dd_trough=worst.trough_date,
                dd_recovered=bool(worst.recovered),dd_recovery=worst.recovery_date,
                recovery_sessions=int(worst.trading_sessions),longest_underwater_sessions=int(periods.trading_sessions.max()))


def sensitivity(strategy,market):
    x=np.asarray(strategy,float);y=np.asarray(market,float)
    if len(x)!=len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('対応リターン不正')
    result=dict(observations=len(x),small_sample=len(x)<12,correlation=np.nan,beta=np.nan,capture=np.nan)
    if len(x) and abs(y.mean())>1e-15:result['capture']=float(x.mean()/y.mean())
    if len(x)<3:return result
    centered_x=x-x.mean();centered_y=y-y.mean();xx=np.dot(centered_x,centered_x);yy=np.dot(centered_y,centered_y)
    if xx<=1e-24 or yy<=1e-24:return result
    xy=np.dot(centered_x,centered_y)
    result.update(correlation=float(xy/np.sqrt(xx*yy)),beta=float(xy/yy))
    return result


def merged_spells(intervals):
    spans=sorted((pd.Timestamp(r.start),pd.Timestamp(r.end)) for r in intervals.itertuples())
    merged=[]
    for start,end in spans:
        if not merged or start>merged[-1][1]:merged.append([start,end])
        else:merged[-1][1]=max(merged[-1][1],end)
    return merged


def attribution(begin,end,events):
    """開始・終了の保有と、(開始,終了]のイベントから銘柄別の税配賦前寄与。"""
    keys=sorted(set(begin)|set(end)|set(events.trade_id))
    rows=[]
    for key in keys:
        e=events[events.trade_id.eq(key)];trading=e[e.kind.isin(['buy','sell','fraction_cash'])];div=e[e.kind.eq('dividend')]
        cash=float(trading.amount.sum())
        base=float(sum((-1 if r.kind=='buy' else 1)*r.quantity*r.base_price for r in trading.itertuples()))
        b=float(begin.get(key,0));a=float(end.get(key,0))
        rows.append(dict(trade_id=key,ticker=key.split(':')[0],start_value=b,end_value=a,
                         price_pnl=a-b+base,slippage=base-cash,dividend_gross=float(div.gross.sum()),
                         dividend_withheld=float(div.withheld.sum()),dividend_net=float(div.amount.sum()),
                         contribution=a-b+cash+float(div.amount.sum())))
    return pd.DataFrame(rows,columns=['trade_id','ticker','start_value','end_value','price_pnl','slippage','dividend_gross','dividend_withheld','dividend_net','contribution'])
