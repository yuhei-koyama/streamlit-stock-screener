#!/usr/bin/env python3
"""新規112条件の注文水準・更新日を名目原価格から独立照合する。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_setting_search import BASELINE, label
from scripts.run_exit_ef_comparison import verify_files, checked
from scripts.run_finite_capital_backtest import write_json
from scripts.review_whole_share_comparison import read_table
from stock_screener.backtest_signals import MINERVINI
from stock_screener.exploratory_data import digest


def findings(output,summary):
    ranking=pd.read_csv(output/'ranking_with_all_country.csv',float_precision='round_trip')
    near=pd.read_csv(output/'neighborhood.csv',float_precision='round_trip')
    new=summary[~summary.reused].sort_values('liquidation_nav',ascending=False)
    old=summary[summary.reused].sort_values('liquidation_nav',ascending=False)
    fund=ranking[ranking.case_id.eq('all_country')].iloc[0]
    selected=[('オルカン',fund),('既存63条件の最高',old.iloc[0]),('新規112条件の最高',new.iloc[0])]
    for policy in ['E','F','G']:
        group=summary[summary.exit_policy.eq(policy)].sort_values('liquidation_nav',ascending=False)
        selected.append((f'出口{policy}の最高',group.iloc[0]))
    lines=['# 出口設定の追加探索・主要所見','','## 検証条件','',
        '2019〜2025年、普通株3,641銘柄、全7入口、初期100万円・1銘柄10万円上限・100株／S株。初期損切り8%、手数料0%・スリッページ0.05%。株式は課税後清算額、オルカンは同額非課税相当で比較した。','',
        'Fの利確幅と更新刻み、Eの発動幅、利益8%到達後に最高終値へ追随するストップとB併用の有無を追加した。新規112条件と保存済み63条件の計175条件。','',
        '## 資産額の比較','','|区分|条件|期末資産|年率|清算最大DD|','|---|---|---:|---:|---:|']
    for name,row in selected:
        lines.append(f'|{name}|{label(row)}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|')
    lines+=['',f'全175条件の試算額でオルカン超過は{int(summary.beats_all_country.sum())}件、新規112条件では{int(new.beats_all_country.sum())}件。価格経路と期末売却を確認可能な条件は{int(summary.price_comparable.sum())}件、その中での超過は{int((summary.price_comparable&summary.beats_all_country).sum())}件。','',
        f'新規最高とオルカンの期末資産差は{new.iloc[0].excess_yen:+,.0f}円。既存最高との差は{new.iloc[0].liquidation_nav-old.iloc[0].liquidation_nav:+,.0f}円。','',
        '## 新規上位の近傍安定性','','|新規条件|期末資産|近傍数|近傍の最低資産|近傍の最低年率|近傍の最悪最大DD|近傍の超過数|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in new.head(10).itertuples():
        neighbor=near[near.case_id.eq(row.case_id)].iloc[0]
        lines.append(f'|{label(row)}|{row.liquidation_nav:,.0f}円|{neighbor.neighbor_count}|{neighbor.neighbor_min_nav:,.0f}円|{neighbor.neighbor_min_cagr:.2%}|{neighbor.neighbor_worst_drawdown:.2%}|{neighbor.neighbors_beat_all_country}|')
    lines+=['','近傍は同じ入口・他設定を固定した隣接値。Eは発動幅、Fは初期利確と更新刻み、GはB併用条件を固定した戻り幅を比較した。','',
        '## 評価上の制約','',
        '保有中の価格欠損・出来高0・端株精算の近似・期末売却可否を品質区分へ反映した。配当支払日とS株の約定・取扱可否にも近似を含む。固定対象の生存者バイアスと、既に見た2019〜2025年を繰り返し探索する影響を引き継ぐ。有望候補は設定を固定した後の新期間で確認する。','',
        '## 保存した資料','',
        '- REPORT.mdに上位順位、仕様、比較と保存案内。BY_ENTRY.mdに全7入口の25設定ずつ。',
        '- all_conditions.csv、ranking_with_all_country.csv、paired_comparisons.csv、neighborhood.csvに全設定と対応・近傍比較。',
        '- annual_wealth.csvとannual_comparison.csvに各年の資産・リターン・同年オルカン差。日次清算評価と原票は各source参照先へ接続。',
        '- accounting_checks.csvとprice_order_checks.csvに保存原票の資金会計と、原価格からの独立注文照合。']
    (output/'FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    annual=pd.read_csv(output/'annual_wealth.csv',float_precision='round_trip')
    benchmark=annual[annual.case_id.eq('all_country')][['year','liquidation_nav','annual_return']].rename(
        columns={'liquidation_nav':'all_country_nav','annual_return':'all_country_annual_return'})
    comparison=annual[~annual.case_id.eq('all_country')].merge(benchmark,on='year',validate='many_to_one')
    comparison['excess_yen']=comparison.liquidation_nav-comparison.all_country_nav
    comparison['annual_return_excess']=comparison.annual_return-comparison.all_country_annual_return
    comparison.to_csv(output/'annual_comparison.csv',index=False,float_format='%.17g')


def reference_levels(entry, closes, highs, config, policy, strategy):
    """分割接続済みの保有開始単位で、価格経路から水準を直接計算する。"""
    initial=entry*(1-config['initial_stop'])
    peak_close=max(entry,float(np.max(closes))) if len(closes) else entry
    floor=entry*(1+config['commission'])/((1-config['commission'])*(1-config['slippage']))
    if policy == 'F':
        amount=entry*config['progressive_step']
        step=max(0,int(np.floor((peak_close-entry)/amount)))
        if peak_close < entry+step*amount:
            step-=1
        if peak_close >= entry+(step+1)*amount:
            step+=1
        return initial+step*amount, entry*(1+config['initial_profit'])+step*amount, step
    stop=initial
    with_b=policy=='E' or config.get('trailing_with_b',False)
    if with_b and strategy==MINERVINI:
        finite=highs[np.isfinite(highs)]
        peak_high=max(entry,float(np.max(finite))) if len(finite) else entry
        stop=max(stop,peak_high*.9)
    trigger=config['breakeven_trigger'] if policy=='E' else .08
    if peak_close >= entry*(1+trigger):
        stop=max(stop,floor)
        if policy=='G':
            stop=max(stop,peak_close*(1-config['trailing_distance']))
    return stop,None,None


def review(output):
    output=Path(output).resolve()
    completion=json.loads((output/'completion.json').read_text(encoding='utf-8'))
    verify_files(output,completion['hashes'])
    market,actions,days,_=read_pickle(BASELINE/'nominal.pickle')
    cache={}
    for ticker,frame in market.items():
        values=frame.reindex(days)
        prices=values[['Open','High','Low','Close','Volume']].to_numpy(float)
        valid=np.isfinite(prices).all(axis=1)&(prices>0).all(axis=1)&values.CanBuy.eq(True).to_numpy(bool)
        split=np.ones(len(days))
        for session,(ratio,_) in actions[ticker].items():
            split[session]=ratio
        factor=split.cumprod()
        cache[ticker]=(factor,prices[:,3]*factor,prices[:,1]*factor,valid)
    del market
    summary=pd.read_csv(output/'all_conditions.csv',float_precision='round_trip')
    records=[]
    for case in summary[~summary.reused].itertuples():
        source=REPO/case.source
        proof=json.loads((source/'completed.json').read_text(encoding='utf-8'))
        verify_files(source,proof['hashes'])
        cfg=json.loads((source/'config.json').read_text(encoding='utf-8'))
        events=read_table(source/'events.csv')
        buys=events[events.kind.eq('buy')].set_index('trade_id')
        orders=read_table(source/'order_updates.csv')
        count=0
        updates=0
        for order in orders[orders.event.isin(['entry','update'])].itertuples():
            buy=buys.loc[order.trade_id]
            start=days.get_loc(buy.date)
            current=days.get_loc(order.date)
            factors,closes,highs,valid=cache[order.ticker]
            entry=buy.price*factors[start]
            if order.event=='entry':
                stop=entry*(1-cfg['initial_stop'])
                target=entry*(1+cfg['initial_profit']) if case.exit_policy=='F' else None
                step=0
                if order.effective_from!=order.date:
                    raise ArithmeticError('初期注文の適用日が不一致です')
            else:
                selected=slice(start,current+1)
                stop,target,step=reference_levels(entry,closes[selected][valid[selected]],highs[selected],
                                                  cfg,case.exit_policy,case.strategy)
                if current+1>=len(days) or order.effective_from!=days[current+1]:
                    raise ArithmeticError('終値更新の翌営業日適用が不一致です')
                updates+=1
            checked(order.stop,stop/factors[current])
            if target is not None:
                checked(order.target,target/factors[current])
                checked(order.ratchet_step,step)
            count+=1
        records.append(dict(case_id=case.case_id,orders_verified=count,updates_verified=updates))
    if len(records)!=112:
        raise ArithmeticError('112条件の注文照合件数が不一致です')
    frame=pd.DataFrame(records)
    frame.to_csv(output/'price_order_checks.csv',index=False)
    findings(output,summary)
    write_json(output/'price_order_review.json',dict(cases=112,orders_verified=int(frame.orders_verified.sum()),
        updates_verified=int(frame.updates_verified.sum()),reviewer_sha256=digest(Path(__file__)),
        checks_sha256=digest(output/'price_order_checks.csv')))
    print(frame.to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    review(parser.parse_args().output)
