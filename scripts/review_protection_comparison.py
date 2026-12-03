#!/usr/bin/env python3
"""ATRとH/Iの保護水準・発動日・注文適用日を原価格から独立照合する。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_protection_comparison import BASELINE,label
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import checked,verify_files
from scripts.review_whole_share_comparison import read_table
from scripts.run_finite_capital_backtest import write_json
from stock_screener.backtest_signals import MINERVINI
from stock_screener.exploratory_data import digest


def independent_atr(high,low,close,valid):
    close=np.where(valid,close,np.nan)
    previous=np.r_[np.nan,close[:-1]]
    tr=np.fmax(high-low,np.fmax(np.abs(high-previous),np.abs(low-previous)))
    tr=np.where(valid,tr,np.nan)
    out=np.full(len(close),np.nan)
    count=0
    total=0.
    average=np.nan
    for i,value in enumerate(tr):
        if not np.isfinite(value):
            count=0
            total=0.
            average=np.nan
        elif count<14:
            count+=1
            total+=value
            if count==14:
                average=total/14
                out[i]=average
        else:
            average=(average*13+value)/14
            out[i]=average
    return out


def findings(output,summary):
    ranking=pd.read_csv(output/'ranking_with_all_country.csv',float_precision='round_trip')
    activation=pd.read_csv(output/'activation_summary.csv',float_precision='round_trip')
    matched=pd.read_csv(output/'matched_summary.csv',float_precision='round_trip')
    future=pd.read_csv(output/'post_exit_paths.csv.gz',float_precision='round_trip')
    new=summary[~summary.reused].sort_values('liquidation_nav',ascending=False)
    best_h=new[new.exit_policy.eq('H')].iloc[0]
    best_i=new[new.exit_policy.eq('I')].iloc[0]
    old=summary[summary.reused].sort_values('liquidation_nav',ascending=False).iloc[0]
    fund=ranking[ranking.case_id.eq('all_country')].iloc[0]
    lines=['# 早い建値保護・ATR追随の主要所見','','2019〜2025年・初期100万円・100株／S株・初期損切り8%。株式は課税後清算額、オルカンは非課税相当。手数料0%・成行スリッページ0.05%。','',
        '|区分|条件|期末資産|年率|清算最大DD|','|---|---|---:|---:|---:|']
    for name,row in [('オルカン',fund),('既存175条件最高',old),('早い保護H最高',best_h),('ATR追随I最高',best_i)]:
        lines.append(f'|{name}|{label(row)}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|')
    lines+=['',f'新規112条件の試算額でオルカン超過は{int(new.beats_all_country.sum())}件、全287条件では{int(summary.beats_all_country.sum())}件。価格品質の確認可能設定は{int(summary.price_comparable.sum())}件。','',
        '## 早い保護はどれほど早く売却されたか','','|条件|期末資産|発動数|1日以内売却率|3日以内|5日以内|',
        '|---|---:|---:|---:|---:|---:|']
    focus=new[new.exit_policy.eq('H')&new.strategy.eq('lbr_anti_310_adaptation_v1')].sort_values(['early_floor','early_trigger'])
    for row in focus.itertuples():
        a=activation[activation.case_id.eq(row.case_id)].iloc[0]
        lines.append(f'|{label(row)}|{row.liquidation_nav:,.0f}円|{int(a.activated_positions)}|{a.exit_rate_1d:.1%}|{a.exit_rate_3d:.1%}|{a.exit_rate_5d:.1%}|')
    lines+=['','分母は決済済み、または指定日数を観測できた保有。期末観測不足を除き、全売却理由を含む。ストップ売却だけの率はactivation_summary.csvに保存した。','',
        '## 取引対応と売却後価格','']
    for name,row in [('H最高',best_h),('I最高',best_i)]:
        m=matched[matched.case_id.eq(row.case_id)].iloc[0]
        group=future[future.case_id.eq(row.case_id)]
        complete=group[group.quality.eq('complete_path')]
        mean=float(complete.forward_return.mean()) if len(complete) else np.nan
        lines.append(f'- {name}の対応購入は{int(m.matched_entries)}件、新規方式だけの購入は{int(m.new_only_entries)}件、基準だけの購入は{int(m.baseline_only_entries)}件。早く売却した対応取引の基準損失縮小は10万円換算合計{m.matched_avoided_loss_per_100k:,.0f}円、基準利益減少は同{m.matched_missed_profit_per_100k:,.0f}円。')
        lines.append(f'- {name}の保護後ストップ売却から20営業日後までの価格経路を確認できたのは{len(complete)}/{len(group)}件、保有継続の平均参考リターンは{mean:.2%}。')
    lines+=['','対応取引の10万円換算は費用・配当源泉税後、譲渡税配賦前の独立参考値。全体の資産差には新たな購入・再投資・課税が作用する。売却後20日は未来価格を使う振り返りで、実際の出口判定には使わない。','',
        '## 保存先と制約','',
        'REPORT.mdに仕様と上位順位、BY_ENTRY.mdに全7入口の各41設定、all_conditions.csvに287条件を保存した。activation_summary.csvが早期売却率、matched_summary.csvとmatched_trades.csv.gzが対応取引、post_exit_paths.csv.gzが売却後価格と欠損区分。','',
        '価格欠損・出来高0・配当支払日・S株約定と取扱可否・端株精算に近似を含み、固定対象の生存者バイアスと同期間の繰り返し探索を引き継ぐ。品質区分を伴う参考値として扱う。']
    (output/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def review(output):
    output=Path(output).resolve()
    proof=json.loads((output/'completion.json').read_text(encoding='utf-8'))
    verify_files(output,proof['hashes'])
    market,actions,days,_=read_pickle(BASELINE/'nominal.pickle')
    stored=read_pickle(output/'trailing_atr.pickle')
    cache={}
    ready=0
    indicator_rows=0
    for ticker,frame in market.items():
        frame=frame.reindex(days)
        values=frame[['Open','High','Low','Close','Volume']].to_numpy(float)
        valid=np.isfinite(values).all(axis=1)&(values>0).all(axis=1)&frame.CanBuy.eq(True).to_numpy(bool)
        ratios=np.ones(len(days))
        for session,(ratio,_) in actions[ticker].items():
            ratios[session]=ratio
        factor=ratios.cumprod()
        close=values[:,3]*factor
        high=values[:,1]*factor
        atr=independent_atr(high,values[:,2]*factor,close,valid)
        checked(stored[ticker],atr/factor)
        ready+=int(np.isfinite(atr).sum())
        indicator_rows+=len(days)
        cache[ticker]=(factor,close,high,valid,atr)
    del market,stored
    summary=pd.read_csv(output/'all_conditions.csv',float_precision='round_trip')
    records=[]
    for case in summary[~summary.reused].itertuples():
        source=REPO/case.source
        verify_files(source,json.loads((source/'completed.json').read_text(encoding='utf-8'))['hashes'])
        cfg=json.loads((source/'config.json').read_text(encoding='utf-8'))
        events=read_table(source/'events.csv')
        buys=events[events.kind.eq('buy')]
        orders=read_table(source/'order_updates.csv')
        orders=orders[orders.event.isin(['entry','update','protection_activate'])]
        order_groups={k:g for k,g in orders.groupby('trade_id',sort=False)}
        trades=read_table(source/'trades.csv')
        positions=read_table(source/'positions.csv')
        endings={r['trade_id']:(days.get_loc(pd.Timestamp(r['exit_date']))-1,r.get('protection_date')) for r in trades.to_dict('records')}
        endings.update({r['trade_id']:(len(days)-1,r.get('protection_date')) for r in positions.to_dict('records')})
        for event in events[events.kind.eq('empty_position')].itertuples():
            activated=order_groups[event.trade_id].query("event == 'protection_activate'")
            date=activated.date.iloc[0] if len(activated) else pd.NaT
            endings[event.trade_id]=(days.get_loc(event.date)-1,date)
        verified=0
        activations=0
        unavailable=0
        for buy in buys.itertuples():
            start=days.get_loc(buy.date)
            factor,closes,highs,valid,atr=cache[buy.ticker]
            entry=buy.price*factor[start]
            stop=entry*(1-cfg['initial_stop'])
            floor=entry if case.exit_policy=='H' and cfg['early_floor']=='entry' else entry/(1-cfg['slippage'])
            end,activation_date=endings[buy.trade_id]
            peak_close=entry
            peak_high=entry
            triggered=False
            active_date=pd.NaT
            group=order_groups[buy.trade_id]
            initial=group[group.event.eq('entry')].iloc[0]
            checked(initial.stop,stop/factor[start])
            if initial.effective_from!=initial.date:
                raise ArithmeticError('初期注文適用日が不一致です')
            verified+=1
            updates={date:list(part.itertuples()) for date,part in group[~group.event.eq('entry')].groupby('date')}
            for session in range(start,end+1):
                if np.isfinite(highs[session]):
                    peak_high=max(peak_high,highs[session])
                with_b=case.exit_policy=='H' or cfg['atr_trailing_with_b']
                if with_b and case.strategy==MINERVINI:
                    stop=max(stop,peak_high*.9)
                if valid[session]:
                    peak_close=max(peak_close,closes[session])
                    trigger=cfg['early_trigger'] if case.exit_policy=='H' else cfg['atr_trailing_trigger']
                    crossed=closes[session]>entry if trigger==0 else closes[session]>=entry*(1+trigger)
                    triggered|=crossed
                    if case.exit_policy=='I' and not np.isfinite(atr[session]):
                        unavailable+=1
                    ready_now=case.exit_policy=='H' or (np.isfinite(atr[session]) and atr[session]>0)
                    if triggered and ready_now:
                        if pd.isna(active_date):
                            active_date=days[session]
                        stop=max(stop,floor)
                        if case.exit_policy=='I':
                            stop=max(stop,peak_close-cfg['atr_trailing_multiple']*atr[session])
                for order in updates.get(days[session],()):
                    checked(order.stop,stop/factor[session])
                    if session+1>=len(days) or order.effective_from!=days[session+1]:
                        raise ArithmeticError('保護更新の翌営業日適用が不一致です')
                    verified+=1
            saved=pd.Timestamp(activation_date) if pd.notna(activation_date) else pd.NaT
            if (pd.isna(saved)!=pd.isna(active_date)) or (pd.notna(saved) and saved!=active_date):
                raise ArithmeticError(f'保護発動日が不一致です {case.case_id} {buy.trade_id}')
            activations+=int(pd.notna(active_date))
        if verified!=len(orders):
            raise ArithmeticError('注文照合件数が不一致です')
        if case.exit_policy=='I':
            impacts=read_table(source/'quality_impacts.csv')
            count=int(impacts.reason.eq('trailing_atr_unavailable').sum()) if len(impacts) else 0
            checked(count,unavailable)
        records.append(dict(case_id=case.case_id,orders_verified=verified,activations_verified=activations,
                            atr_unavailable_events=unavailable))
    if len(records)!=112:
        raise ArithmeticError('新規112条件の照合が不足しています')
    frame=pd.DataFrame(records)
    frame.to_csv(output/'price_order_checks.csv',index=False)
    findings(output,summary)
    write_json(output/'price_order_review.json',dict(cases=112,orders_verified=int(frame.orders_verified.sum()),
        activations_verified=int(frame.activations_verified.sum()),atr_rows_verified=indicator_rows,
        atr_ready_rows=ready,reviewer_sha256=digest(Path(__file__)),checks_sha256=digest(output/'price_order_checks.csv')))
    print(frame.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    review(parser.parse_args().output)
