"""固定OCOを原価格・元シグナルへ照合。過去の利確なしAも補助参照する。"""
from pathlib import Path
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_fixed_profit_capital import OUTPUT,PREVIOUS
from scripts.run_and_swing_capital import BASELINE,CACHE,PARENTS,PERIODS,liquidation_checked
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.run_whole_share_comparison import verify_result
from scripts.review_and_swing_capital import check_scheduled_exit
from stock_screener.fixed_profit import fixed_profit_settings
from stock_screener.backtest_signals import RSI2
from stock_screener.linda_versions import ANTI_310
from stock_screener.whole_share_backtest import compile_context
from stock_screener.exploratory_data import digest


def expected_price_exit(opening,high,low,stop,target):
    """寄付を先に、その後の順序不明を損切り優先として独立に判定する。"""
    if opening<=stop:
        return 'gap_stop',opening,False
    if opening>=target:
        return 'take_profit',target,False
    if low<=stop:
        return 'stop',stop,bool(high>=target)
    if high>=target:
        return 'take_profit',target,False
    return None,None,False


def next_effective_date(date,is_entry,days,period_end):
    date = pd.Timestamp(date)
    if is_entry:
        return date
    index = days.get_loc(date)+1
    return days[index] if index<len(days) and days[index]<=pd.Timestamp(period_end) else pd.NaT


def supplement_reference(output,summary,market,raw,actions,days):
    """全7年の既存Aだけを補助比較する。独立区間には流用しない。"""
    source = BASELINE/'cases'/ANTI_310/'A_stop_0.08'
    source_proof = json.loads((source/'completed.json').read_text(encoding='utf-8'))
    verify_files(source,source_proof['hashes'])
    a_result = load_case(source)
    for key,value in dict(start='2019-01-04',end='2025-12-30',initial_cash=1_000_000,purchase_budget=100_000,
        initial_stop=.08,commission=0.,slippage=.0005,tax_rate=.20315,time_exit_enabled=False,strategy=ANTI_310,exit_policy='A').items():
        if a_result['config'].get(key)!=value:
            raise ValueError('補助比較の既存A8と条件が異なります '+key)
    context = compile_context(market,raw[ANTI_310],actions,days,ANTI_310)
    verify_result(a_result,context)
    a_curve = liquidation_checked(a_result)
    supplemental = []
    for r in summary[summary.entry_id.eq('anti310_single')&~summary.with_signal].to_dict('records'):
        supplemental.append(dict(setting_id=r['setting_id'],profit=r['profit'],baseline_no_signal_no_profit_nav=float(a_curve.nav.iloc[-1]),
            fixed_profit_nav=r['liquidation_nav'],wealth_difference=r['liquidation_nav']-a_curve.nav.iloc[-1],
            baseline_source=str(source.relative_to(REPO)),comparison_type='同じ反対売却なしで固定利確を追加'))
    pd.DataFrame(supplemental).to_csv(output/'supplement_no_anti.csv',index=False,float_format='%.17g')
    (output/'supplement_source.json').write_text(json.dumps(dict(source=str(source.relative_to(REPO)),
        completed_sha256=digest(source/'completed.json'),hashes=source_proof['hashes'],status='accounting_checked'),indent=2),encoding='utf-8')


def review(output=OUTPUT,*,include_supplement=True,software_tests=74):
    started = time.perf_counter()
    proof = json.loads((output/'completion.json').read_text(encoding='utf-8'))
    verify_files(output,proof['hashes'])
    state = json.loads((output/'run.json').read_text(encoding='utf-8'))
    for name,value in state['identity']['inputs'].items():
        if digest(REPO/name)!=value:
            raise ValueError('参照入力が変わっています '+name)
    market,actions,days,_ = read_pickle(BASELINE/'nominal.pickle')
    raw = {s:read_pickle(CACHE/f'baseline-2019_2025-{s}.pickle') for s in PARENTS}
    prices,eligible,factors = {},{},{}
    def prepare(ticker):
        if ticker not in prices:
            frame = market[ticker].reindex(days)
            a = frame[['Open','High','Low','Close','Volume']].to_numpy(float)
            prices[ticker] = a
            eligible[ticker] = np.isfinite(a).all(axis=1)&(a>0).all(axis=1)&frame.CanBuy.eq(True).to_numpy()
            ratios = np.ones(len(days))
            for i,(ratio,_) in actions[ticker].items():
                ratios[i] = ratio
            factors[ticker] = ratios.cumprod()
        return prices[ticker],eligible[ticker],factors[ticker]
    def first_hit(ticker,entry_date,fill,end_date,profit):
        a,e,factor = prepare(ticker)
        begin,end = days.get_loc(pd.Timestamp(entry_date)),days.get_loc(pd.Timestamp(end_date))
        scale = factor[begin]/factor[begin:end+1]
        stop,target = fill*.92*scale,fill*(1+profit)*scale
        window = a[begin:end+1]
        hits = np.flatnonzero(e[begin:end+1]&((window[:,0]<=stop)|(window[:,0]>=target)|
                                            (window[:,2]<=stop)|(window[:,1]>=target)))
        return begin+int(hits[0]) if len(hits) else None
    summary = pd.read_csv(output/'all_conditions.csv',float_precision='round_trip')
    annual = pd.read_csv(output/'annual_wealth.csv',float_precision='round_trip')
    monthly = pd.read_csv(output/'monthly_with_all_country.csv',float_precision='round_trip')
    lookup = {s['setting_id']:s for s in fixed_profit_settings()}
    checks,order_rows,price_rows,signal_rows = [],[],[],[]
    for case in summary.to_dict('records'):
        setting = lookup[case['setting_id']]
        period = case.get('period','2019_2025')
        period_start,period_end = map(pd.Timestamp,PERIODS[period])
        case_id = case.get('case_id',case['setting_id'])
        result = load_case(REPO/case['source'])
        events = result['events']
        buys = events[events.kind.eq('buy')].set_index('trade_id')
        bought = 0
        for buy in buys.to_dict('records'):
            date,t = pd.Timestamp(buy['signal_date']),buy['ticker']
            a,r = raw[setting['anti']][t].loc[date],raw[RSI2][t].loc[date]
            passed = a.ready==True and a.buy_signal==True
            if setting['kind']=='and':
                passed = passed and r.ready==True and r.buy_signal==True
            if not passed or not period_start<=date<period_end or days[days.get_loc(date)+1]!=buy['date']:
                raise AssertionError('購入シグナル・翌営業日が不一致です')
            bought += 1
        orders = result['order_updates']
        for o in orders.to_dict('records'):
            buy = buys.loc[o['trade_id']]
            ticker,date = o['ticker'],pd.Timestamp(o['date'])
            _,_,factor = prepare(ticker)
            begin,end = days.get_loc(buy['date']),days.get_loc(date)
            fill = buy['price']*factor[begin]/factor[end]
            if not np.allclose([o['stop'],o['target']],[fill*.92,fill*(1+setting['profit'])],rtol=1e-10,atol=1e-7):
                raise AssertionError('固定注文が分割以外で変化しています')
            if pd.notna(o['ratchet_step']) or o['event'] not in ('entry','S_next_open_stop','S_next_open_gap_stop','S_next_open_take_profit'):
                raise AssertionError('固定OCOで切り上げ・未承認注文が存在します')
            expected = next_effective_date(date,o['event']=='entry',days,period_end)
            if not ((pd.isna(expected) and pd.isna(o['effective_from'])) or o['effective_from']==expected):
                raise AssertionError('注文の有効日が不一致です')
            order_rows.append(dict(case_id=case_id,period=period,setting_id=case['setting_id'],trade_id=o['trade_id'],date=date,stop=o['stop'],target=o['target']))
        pcount=scount=0
        for trade in result['trades'].to_dict('records'):
            ticker = trade['ticker']
            a,e,factor = prepare(ticker)
            active = e&(days>=period_start)&(days<=period_end)
            exit_date = pd.Timestamp(trade['exit_date'])
            exit_i = days.get_loc(exit_date)
            reason = trade['exit_reason']
            if reason=='opposite_signal':
                if not setting['with_signal']:
                    raise AssertionError('Anti併用なしでシグナル売却しています')
                adapter = dict(kind=setting['kind'],mode='anti_only',setting_id=result['config']['strategy'],anti=setting['anti'])
                checked_signal = check_scheduled_exit(trade,adapter,days,active,raw[setting['anti']][ticker],raw[RSI2][ticker])
                if first_hit(ticker,trade['entry_date'],trade['entry_price'],trade['trigger_date'],setting['profit']) is not None:
                    raise AssertionError('Anti売却予約より前にOCOが成立しています')
                stop,target = trade['adjusted_entry_price']*.92,trade['adjusted_entry_price']*(1+setting['profit'])
                if trade['quantity']%100==0 and (a[exit_i,0]<=stop or a[exit_i,0]>=target):
                    raise AssertionError('通常単位の寄付OCOよりAnti予約が優先されています')
                if not np.isclose(trade['exit_price'],a[exit_i,0]*.9995,rtol=1e-10,atol=1e-7):
                    raise AssertionError('Anti予約の約定価格不一致')
                signal_rows.append(dict(case_id=case_id,period=period,setting_id=case['setting_id'],**checked_signal))
                scount += 1
                continue
            queued = reason.startswith('S_next_open_')
            trigger = pd.Timestamp(trade['trigger_date']) if queued else exit_date
            trigger_i = days.get_loc(trigger)
            scale = factor[exit_i]/factor[trigger_i]
            stop = trade['adjusted_entry_price']*.92*scale
            target = trade['adjusted_entry_price']*(1+setting['profit'])*scale
            expected,base,ambiguous = expected_price_exit(*a[trigger_i,:3],stop,target)
            plain = reason.removeprefix('S_next_open_') if queued else reason
            if plain!=expected:
                raise AssertionError('寄付・日足内のOCO優先順が不一致です')
            if first_hit(ticker,trade['entry_date'],trade['entry_price'],trigger,setting['profit'])!=trigger_i:
                raise AssertionError('最初のOCO到達日に処理していません')
            if queued:
                following = np.flatnonzero(active&(days>trigger))
                if not len(following) or days[following[0]]!=exit_date:
                    raise AssertionError('S株予約が最初の売却可能日ではありません')
                price = a[exit_i,0]*.9995
            else:
                price = base if expected=='take_profit' else base*.9995
            if not np.isclose(price,trade['exit_price'],rtol=1e-10,atol=1e-7):
                raise AssertionError('固定OCOの実約定価格不一致')
            price_rows.append(dict(case_id=case_id,period=period,setting_id=case['setting_id'],trade_id=trade['trade_id'],ticker=ticker,
                trigger_date=trigger,exit_date=exit_date,reason=reason,queued_s_share=queued,
                ambiguous_intraday=ambiguous,stop_at_trigger=stop,target_at_trigger=target,
                actual_exit_price=trade['exit_price'],s_target_below_original_target=bool(queued and plain=='take_profit' and price<target/factor[exit_i]*factor[trigger_i])))
            pcount += 1
        for pos in result['positions'].to_dict('records'):
            a,e,factor = prepare(pos['ticker'])
            if not np.allclose([pos['stop'],pos['target']],[pos['entry_price']*.92,pos['entry_price']*(1+setting['profit'])]):
                raise AssertionError('期末保有の固定注文不一致')
            if pd.notna(pos['pending_exit']):
                trigger = pd.Timestamp(pos['trigger_date'])
                if (e&(days>trigger)&(days<=period_end)).any():
                    raise AssertionError('売却可能日を過ぎても予約が残っています')
            elif first_hit(pos['ticker'],pos['entry_date'],pos['entry_fill_price'],period_end,setting['profit']) is not None:
                raise AssertionError('未処理のOCO到達が期末保有にあります')
        curve = liquidation_checked(result)
        if not np.isclose(curve.nav.iloc[-1],case['liquidation_nav'],rtol=1e-10,atol=1e-6):
            raise AssertionError('保存された清算額不一致')
        for values in (annual.loc[annual.setting_id.eq(case['setting_id'])&annual.period.eq(period),'annual_return'],
                       monthly.loc[monthly.setting_id.eq(case['setting_id'])&monthly.period.eq(period),'monthly_return']):
            if not np.isclose((1+values).prod(),case['liquidation_nav']/1_000_000,rtol=1e-10,atol=1e-10):
                raise AssertionError('年・月別連結不一致')
        checks.append(dict(case_id=case_id,period=period,setting_id=case['setting_id'],buy_checks=bought,order_checks=len(orders),
            price_exit_checks=pcount,anti_exit_checks=scount,status='passed'))
        print('固定注文・優先順・利確約定照合',period,setting['label'],len(orders),flush=True)
    pd.DataFrame(checks).to_csv(output/'execution_checks.csv',index=False)
    pd.DataFrame(order_rows).to_csv(output/'fixed_order_checks.csv',index=False)
    pd.DataFrame(price_rows).to_csv(output/'price_exit_checks.csv',index=False)
    pd.DataFrame(signal_rows).to_csv(output/'anti_exit_checks.csv',index=False)
    if include_supplement:
        if set(summary.period)!={'2019_2025'}:
            raise ValueError('全期間の既存Aを独立区間へ流用できません')
        supplement_reference(output,summary,market,raw,actions,days)
    dest = output/'review-code'
    for p in [Path(__file__),REPO/'tests/test_fixed_profit_review.py']:
        target = dest/p.relative_to(REPO)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
    info = dict(status='passed',cases=len(summary),software_tests=software_tests,buy_checks=sum(x['buy_checks'] for x in checks),
        order_checks=sum(x['order_checks'] for x in checks),price_exit_checks=sum(x['price_exit_checks'] for x in checks),
        anti_exit_checks=sum(x['anti_exit_checks'] for x in checks),
        ambiguous_intraday=sum(bool(x['ambiguous_intraday']) for x in price_rows),review_seconds=time.perf_counter()-started)
    (output/'final-review.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    proof.update(status='completed_and_reviewed',final_review=info)
    proof['hashes'] = {str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}
    (output/'completion.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':
    review()
