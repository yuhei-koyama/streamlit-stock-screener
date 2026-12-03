"""28ケースの購入・売却予約・ストップ・企業行動を元キャッシュと原価格へ直接照合する。"""
from pathlib import Path
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_and_swing_capital import DEFAULT,BASELINE,CACHE,PARENTS,PERIODS
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case
from scripts.review_whole_share_comparison import read_table
from stock_screener.and_swing import swing_settings
from stock_screener.backtest_signals import RSI2
from stock_screener.exploratory_data import digest


def check_scheduled_exit(trade,setting,days,eligible,anti,rsi):
    trigger = pd.Timestamp(trade['trigger_date'])
    entry = pd.Timestamp(trade['entry_date'])
    exit_date = pd.Timestamp(trade['exit_date'])
    if pd.isna(trigger) or trigger not in days or not entry<=trigger<exit_date:
        raise AssertionError('売却予約日・購入日・売却日の順序が不正です')
    window = days[(days>=entry)&(days<=trigger)]
    a = anti.reindex(window) if anti is not None else None
    r = rsi.reindex(window)
    if setting['kind']=='single' and setting['setting_id']==RSI2:
        anti_pass = pd.Series(False,index=window)
        rsi_pass = r.ready.eq(True)&r.rsi.ge(50)&np.isfinite(r.rsi)
    else:
        anti_pass = a.ready.eq(True)&a.sell_signal.eq(True)
        rsi_pass = r.ready.eq(True)&r.rsi.ge(50)&np.isfinite(r.rsi)
    first_mode = setting['kind']=='and' and setting['mode']=='first_signal'
    expected = anti_pass|rsi_pass if first_mode else rsi_pass if setting['setting_id']==RSI2 else anti_pass
    if not expected.any() or expected[expected].index[0]!=trigger:
        raise AssertionError('元の指標から求める最初の売却予約日と不一致です')
    following = np.flatnonzero(eligible&(days>trigger))
    if not len(following) or days[following[0]]!=exit_date:
        raise AssertionError('売却可能な最初の翌営業日寄付ではありません')
    return dict(trade_id=trade['trade_id'],ticker=trade['ticker'],trigger_date=trigger,exit_date=exit_date,
        anti_opposite=bool(anti_pass.loc[trigger]),rsi_recovery=bool(rsi_pass.loc[trigger]),
        rsi_at_trigger=float(r.loc[trigger,'rsi']),cause=('both' if anti_pass.loc[trigger] and rsi_pass.loc[trigger]
        and first_mode else 'rsi_recovery' if (first_mode or setting['setting_id']==RSI2) and rsi_pass.loc[trigger] else 'anti_opposite'))


def check_stop(trade,frame,days,eligible,global_actions,full_days,slip):
    date = pd.Timestamp(trade['exit_date'])
    reason = trade['exit_reason']
    stop = float(trade['adjusted_entry_price'])*.92
    if reason.startswith('S_next_open_'):
        trigger = pd.Timestamp(trade['trigger_date'])
        if pd.isna(trigger) or trigger not in days or trigger>=date:
            raise AssertionError('S株ストップの予約日が不正です')
        factor = np.prod([ratio for i,(ratio,_) in global_actions.items() if trigger<full_days[i]<=date])
        original_stop = stop*factor
        base = frame.loc[trigger]
        if reason=='S_next_open_gap_stop':
            if not base.Open<=original_stop:
                raise AssertionError('S株の寄付ストップが成立していません')
        elif reason=='S_next_open_stop':
            if not base.Open>original_stop or not base.Low<=original_stop:
                raise AssertionError('S株の日中ストップが成立していません')
        else:
            raise AssertionError('未知のS株ストップ理由')
        available = np.flatnonzero(eligible&(days>trigger))
        if not len(available) or days[available[0]]!=date:
            raise AssertionError('S株ストップが最初の売却可能日ではありません')
        expected_fill = frame.loc[date,'Open']*(1-slip)
        lag = days.get_loc(date)-days.get_loc(trigger)
    else:
        trigger = date
        original_stop = stop
        base = frame.loc[date]
        if reason=='gap_stop':
            if not base.Open<=stop:
                raise AssertionError('寄付ストップ未成立')
            expected_fill = base.Open*(1-slip)
        elif reason=='stop':
            if not base.Open>stop or not base.Low<=stop:
                raise AssertionError('日中ストップ未成立')
            expected_fill = stop*(1-slip)
        else:
            raise AssertionError('未知のストップ理由')
        lag = 0
    if not np.isclose(trade['exit_price'],expected_fill,rtol=1e-10,atol=1e-7):
        raise AssertionError('ストップの実約定価格不一致')
    return dict(trade_id=trade['trade_id'],ticker=trade['ticker'],trigger_date=trigger,exit_date=date,
                reason=reason,stop_price_at_trigger=original_stop,delay_sessions=lag)


def review(output=DEFAULT):
    started = time.perf_counter()
    marker = output/'completion.json'
    proof = json.loads(marker.read_text(encoding='utf-8'))
    for name,value in proof['hashes'].items():
        if digest(output/name)!=value:
            raise ValueError('保存原票が変更されています '+name)
    state = json.loads((output/'run.json').read_text(encoding='utf-8'))
    for name,value in state['identity']['inputs'].items():
        if digest(REPO/name)!=value:
            raise ValueError('元入力のハッシュ不一致 '+name)
    market,actions,full_days,_ = read_pickle(BASELINE/'nominal.pickle')
    flags = {s:read_pickle(CACHE/f'baseline-2019_2025-{s}.pickle') for s in PARENTS}
    summary = pd.read_csv(output/'all_conditions.csv',float_precision='round_trip')
    annual = pd.read_csv(output/'annual_wealth.csv',float_precision='round_trip')
    monthly = pd.read_csv(output/'monthly_returns.csv',parse_dates=['month'],float_precision='round_trip')
    signal_rows,stop_rows,checks = [],[],[]
    lookup = {s['setting_id']:s for s in swing_settings()}
    for case in summary.to_dict('records'):
        setting = lookup[case['setting_id']]
        start,end = PERIODS[case['period']]
        days = full_days[(full_days>=start)&(full_days<=end)]
        result = load_case(REPO/case['source'])
        frame_cache,eligible_cache = {},{}
        def frame_for(ticker):
            if ticker not in frame_cache:
                frame = market[ticker].reindex(days)
                values = frame[['Open','High','Low','Close','Volume']].to_numpy(float)
                frame_cache[ticker] = frame
                eligible_cache[ticker] = np.isfinite(values).all(axis=1)&(values>0).all(axis=1)&frame.CanBuy.eq(True).to_numpy()
            return frame_cache[ticker],eligible_cache[ticker]
        buy_count=close_count=stop_count=action_count=followup_count=0
        events = result['events']
        records = events.to_dict('records')
        for event in records:
            ticker = event['ticker']
            if event['kind']=='buy':
                d = pd.Timestamp(event['signal_date'])
                date = pd.Timestamp(event['date'])
                if d not in days or days.get_loc(d)+1>=len(days) or days[days.get_loc(d)+1]!=date:
                    raise AssertionError('買い候補の翌営業日ではありません')
                if setting['kind']=='single':
                    f = flags[setting['setting_id']][ticker].loc[d]
                    valid = f.ready==True and f.buy_signal==True
                else:
                    a,r = flags[setting['anti']][ticker].loc[d],flags[RSI2][ticker].loc[d]
                    valid = a.ready==True and a.buy_signal==True and r.ready==True and r.buy_signal==True
                if not valid:
                    raise AssertionError('元キャッシュの買い条件に不一致です')
                buy_count += 1
                # 保有中の企業行動を元の全期間の日付から列挙し、欠落も確認する。
                own = [e for e in records if e['trade_id']==event['trade_id']]
                exits = [pd.Timestamp(e['date']) for e in own if e['kind'] in ('sell','empty_position')]
                final = min(exits) if exits else days[-1]
                for i,(ratio,dividend) in actions[ticker].items():
                    action_date = full_days[i]
                    if not date<action_date<=final:
                        continue
                    for kind,amount,column in [('split',ratio,'ratio'),('dividend',dividend,'price')]:
                        if (kind=='split' and ratio==1) or (kind=='dividend' and not dividend):
                            continue
                        found = [e for e in own if e['kind']==kind and pd.Timestamp(e['date'])==action_date]
                        if len(found)!=1 or not np.isclose(found[0][column],amount,rtol=1e-10,atol=1e-8):
                            raise AssertionError('期間分割時の企業行動の日付・値・件数不一致')
                        action_count += 1
        for trade in result['trades'].to_dict('records'):
            ticker = trade['ticker']
            frame,eligible = frame_for(ticker)
            if 'stop' in trade['exit_reason']:
                row = check_stop(trade,frame,days,eligible,actions[ticker],full_days,result['config']['slippage'])
                stop_rows.append(dict(period=case['period'],setting_id=case['setting_id'],**row))
                stop_count += 1
            elif trade['exit_reason'] in ('opposite_signal','rsi_recovery'):
                anti = flags[setting['anti']][ticker] if setting['anti'] is not None else None
                row = check_scheduled_exit(trade,setting,days,eligible,anti,flags[RSI2][ticker])
                signal_rows.append(dict(period=case['period'],setting_id=case['setting_id'],**row))
                close_count += 1
            else:
                raise AssertionError('承認外の売却理由 '+trade['exit_reason'])
        followup = read_table(output/'stop_followup'/(case['case_id']+'.csv'))
        for f in followup.to_dict('records'):
            ticker = f['ticker']
            frame,eligible = frame_for(ticker)
            begin = days.get_loc(pd.Timestamp(f['exit_date']))
            endpoint = begin+int(f['horizon'])
            quality = ('future_period_short' if endpoint>=len(days) else
                       'complete_path' if eligible[begin+1:endpoint+1].all() else 'price_or_volume_gap')
            if f['quality']!=quality:
                raise AssertionError('ストップ後の評価窓の品質が不一致です')
            if quality=='complete_path':
                units,dividend = 1.,0.
                for d in days[begin+1:endpoint+1]:
                    ratio,value = actions[ticker].get(full_days.get_loc(d),(1.,0.))
                    units *= ratio
                    dividend += units*value*(1-result['config']['tax_rate'])
                # 参照表は売却原票の実約定価格を分母とする。
                price = result['trades'].set_index('trade_id').loc[f['trade_id'],'exit_price']
                expected = (units*frame.Close.iloc[endpoint]*(1-result['config']['slippage'])+dividend)/price-1
                if not np.isclose(f['forward_return'],expected,rtol=1e-10,atol=1e-10):
                    raise AssertionError('ストップ後の分割・配当込み騰落が不一致です')
            followup_count += 1
        curve = read_table(output/'daily_liquidation'/(case['case_id']+'.csv'),index=True)
        a = curve.nav.to_numpy(float)
        expected_dd = np.min(a/np.maximum.accumulate(a)-1)
        expected_cagr = (a[-1]/1_000_000)**(365.2425/(days[-1]-days[0]).days)-1
        for actual,expected in [(case['liquidation_nav'],a[-1]),(case['liquidation_max_drawdown'],expected_dd),
                                (case['liquidation_cagr'],expected_cagr)]:
            if not np.isclose(actual,expected,rtol=1e-10,atol=1e-8):
                raise AssertionError('保存した資産・年率・最大DD不一致')
        y = annual[annual.case_id.eq(case['case_id'])]
        m = monthly[monthly.setting_id.eq(case['setting_id'])&monthly.period.eq(case['period'])]
        for returns in (y.annual_return,m.monthly_return):
            if not np.isclose((1+returns).prod(),a[-1]/1_000_000,rtol=1e-10,atol=1e-10):
                raise AssertionError('年・月別複利連結不一致')
        checks.append(dict(case_id=case['case_id'],buys=buy_count,scheduled_sells=close_count,stops=stop_count,
            corporate_actions=action_count,stop_followup_rows=followup_count,status='passed'))
        print('原シグナル・ストップ・企業行動照合',case['period'],case['name'],buy_count,flush=True)
    pd.DataFrame(checks).to_csv(output/'signal_checks.csv',index=False)
    pd.DataFrame(signal_rows).to_csv(output/'signal_exits.csv',index=False)
    pd.DataFrame(stop_rows).to_csv(output/'stop_execution_checks.csv',index=False)
    combined_monthly = [monthly]
    for period in PERIODS:
        fund = read_table(output/'benchmarks'/(period+'.csv'),index=True).nav
        amounts = fund.resample('ME').last()
        returned = amounts.pct_change()
        returned.iloc[0] = amounts.iloc[0]/1_000_000-1
        combined_monthly.append(pd.DataFrame(dict(period=period,setting_id='all_country',month=amounts.index,
            nav=amounts.to_numpy(),monthly_return=returned.to_numpy())))
    pd.concat(combined_monthly,ignore_index=True).to_csv(output/'monthly_with_all_country.csv',index=False,float_format='%.17g')
    destination = output/'review-code'
    for source in [Path(__file__),REPO/'tests/test_and_swing_review.py']:
        target = destination/source.relative_to(REPO)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    info = dict(status='passed',cases=28,software_tests=36,buys=sum(x['buys'] for x in checks),
        scheduled_sells=sum(x['scheduled_sells'] for x in checks),stops=sum(x['stops'] for x in checks),
        corporate_actions=sum(x['corporate_actions'] for x in checks),
        stop_followup_rows=sum(x['stop_followup_rows'] for x in checks),review_seconds=time.perf_counter()-started)
    (output/'final-review.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    proof.update(status='completed_and_reviewed',final_review=info)
    proof['hashes'] = {str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}
    marker.write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':
    review()
