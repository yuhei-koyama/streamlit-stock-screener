"""保護後の早期売却と、対応取引・売却後価格の振り返りを扱う。"""
import numpy as np
import pandas as pd


def episodes(result, end_date):
    rows=[]
    for trade in result['trades'].to_dict('records'):
        rows.append(dict(trade_id=trade['trade_id'],entry_price=trade['entry_price'],
            evaluation_date=pd.Timestamp(trade['exit_date']),net_return=trade['net_return'],closed=True))
    cfg=result['config']
    for pos in result['positions'].to_dict('records'):
        proceeds=pos['market_value']*(1-cfg['slippage'])*(1-cfg['commission'])
        pnl=proceeds-pos['entry_cost']+pos['net_dividends']+pos['fraction_net_pnl']
        rows.append(dict(trade_id=pos['trade_id'],entry_price=pos['entry_fill_price'],
            evaluation_date=pd.Timestamp(end_date),net_return=pnl/pos['original_entry_cost'],closed=False))
    return pd.DataFrame(rows,columns=['trade_id','entry_price','evaluation_date','net_return','closed'])


def matched_effects(result,baseline,end_date):
    new,old=episodes(result,end_date),episodes(baseline,end_date)
    paired=new.merge(old,on='trade_id',suffixes=('_new','_base'),validate='one_to_one')
    if len(paired) and not np.allclose(paired.entry_price_new,paired.entry_price_base,rtol=1e-10,atol=1e-7):
        raise ArithmeticError('対応取引の購入価格が不一致です')
    paired['return_difference']=paired.net_return_new-paired.net_return_base
    earlier=paired.closed_new & paired.evaluation_date_new.lt(paired.evaluation_date_base)
    paired['earlier_exit']=earlier
    paired['avoided_loss_per_100k']=np.where(earlier & paired.net_return_base.lt(0),
        np.minimum(-paired.net_return_base,paired.return_difference.clip(lower=0))*100_000,0.)
    paired['missed_profit_per_100k']=np.where(earlier & paired.net_return_base.gt(0),
        np.minimum(paired.net_return_base,(-paired.return_difference).clip(lower=0))*100_000,0.)
    summary=dict(matched_entries=len(paired),new_only_entries=len(new)-len(paired),
        baseline_only_entries=len(old)-len(paired),earlier_matched_exits=int(earlier.sum()),
        matched_avoided_loss_per_100k=float(paired.avoided_loss_per_100k.sum()),
        matched_missed_profit_per_100k=float(paired.missed_profit_per_100k.sum()))
    return paired,summary


def activation_diagnostics(result,days):
    rows=[]
    for trade in result['trades'].to_dict('records'):
        if pd.notna(trade.get('protection_date')):
            start=days.get_loc(pd.Timestamp(trade['protection_date']))
            end=days.get_loc(pd.Timestamp(trade['exit_date']))
            rows.append(dict(trade_id=trade['trade_id'],protection_date=days[start],
                exit_date=days[end],closed=True,sessions_after_protection=end-start,
                stop_exit='stop' in trade['exit_reason'],activation_changed_stop=trade.get('activation_changed_stop')))
    for pos in result['positions'].to_dict('records'):
        if pd.notna(pos.get('protection_date')):
            start=days.get_loc(pd.Timestamp(pos['protection_date']))
            rows.append(dict(trade_id=pos['trade_id'],protection_date=days[start],exit_date=pd.NaT,
                closed=False,sessions_after_protection=len(days)-1-start,stop_exit=False,
                activation_changed_stop=pos.get('activation_changed_stop')))
    frame=pd.DataFrame(rows,columns=['trade_id','protection_date','exit_date','closed',
        'sessions_after_protection','stop_exit','activation_changed_stop'])
    summary=dict(activated_positions=len(frame),activated_closed=int(frame.closed.sum()),
                 activated_open=int((~frame.closed).sum()))
    for window in (1,3,5):
        eligible=frame.closed | frame.sessions_after_protection.ge(window)
        fast=frame.closed & frame.sessions_after_protection.le(window)
        count=int(eligible.sum())
        summary.update({f'eligible_{window}d':count,
            f'exit_within_{window}d':int(fast.sum()),
            f'exit_rate_{window}d':float(fast.sum()/count) if count else None,
            f'stop_rate_{window}d':float((fast & frame.stop_exit).sum()/count) if count else None})
    return frame,summary


def post_exit_paths(result,context,horizon=20):
    """売却後20営業日の1株相当の保有継続を参照する。譲渡税・再投資は省略。"""
    records=[]
    slip=result['config']['slippage']
    tax=result['config']['tax_rate']
    for trade in result['trades'].to_dict('records'):
        if pd.isna(trade.get('protection_date')) or 'stop' not in trade['exit_reason']:
            continue
        start=context.days.get_loc(pd.Timestamp(trade['exit_date']))
        end=start+horizon
        row=dict(trade_id=trade['trade_id'],ticker=trade['ticker'],exit_date=context.days[start],
                 exit_price=trade['exit_price'],forward_return=np.nan,quality='future_period_short')
        if end < len(context.days):
            if not context.tradable[trade['ticker']][start+1:end+1].all():
                row['quality']='price_or_volume_gap'
            else:
                units=1.
                dividends=0.
                for session in range(start+1,end+1):
                    split,dividend=context.actions[trade['ticker']].get(session,(1.,0.))
                    units*=split
                    dividends+=units*dividend*(1-tax)
                proceeds=units*context.prices[trade['ticker']][end,3]*(1-slip)+dividends
                row.update(forward_return=proceeds/trade['exit_price']-1,quality='complete_path',
                           evaluation_date=context.days[end])
        records.append(row)
    return pd.DataFrame(records,columns=['trade_id','ticker','exit_date','exit_price','forward_return','quality','evaluation_date'])
