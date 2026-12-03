"""48比較の保存集計・全注文の資金判定を別式照合し日本語報告を保存する。"""
from dataclasses import asdict
from pathlib import Path
import json,math,sys,time
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_cash_allocation_search import OUTPUT,BASE_ID,write_json
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.review_whole_share_comparison import read_table
from scripts.review_cash_allocation import checked
from scripts.evaluate_whole_share_conditions import curve_metrics
from stock_screener.cash_allocation import allocation_settings
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest

def admission_audit(result,planned,market,actions,full_days,compiled=None):
    """買付前現金を前日現金＋朝の受払から再構成し、全採否と見送り理由を照合。"""
    cfg=result['config']; plan=cfg.get('allocation_plan'); days=result['daily'].index
    events=result['events']; taxes=result['tax_events']; trades=result['trades']
    bydate={d:g for d,g in events.groupby('date')}
    exit_rows=trades.set_index('trade_id').to_dict('index') if len(trades) else {}
    tax_by_id=taxes.set_index('trade_id').tax_change.to_dict() if len(taxes) else {}
    refunds=taxes[taxes.tax_change.lt(0)] if len(taxes) else taxes
    release={}
    for t in refunds.itertuples():
        future=days[days>=pd.Timestamp(t.settlement_date)]
        if len(future): release[future[0]]=release.get(future[0],0)-t.tax_change
    rejected={(pd.Timestamp(r.date),r.ticker):r for r in result['rejections'].itertuples()}
    buy_rows={(pd.Timestamp(r.date),r.ticker):r for r in events[events.kind.eq('buy')].itertuples()}
    previous_cash=cfg['initial_cash']; records=[]; checked_buys=checked_rejections=0
    compiled={} if compiled is None else compiled
    for ticker in {o['ticker'] for orders in planned.values() for o in orders}:
        if ticker not in compiled:
            aligned=market[ticker].reindex(full_days)
            compiled[ticker]=(aligned[['Open','High','Low','Close','Volume']].to_numpy(float),aligned.CanBuy.eq(True).to_numpy())
    global_indexes={date:i for i,date in enumerate(full_days)}
    nav_bydate=result['daily'].nav.to_dict()
    for i,date in enumerate(days):
        cash=previous_cash+release.get(date,0.)
        daily_events=bydate.get(date,pd.DataFrame())
        if len(daily_events):
            for e in daily_events.itertuples():
                early=e.kind in ['dividend','fraction_cash']
                if e.kind=='sell':
                    t=exit_rows[e.trade_id]
                    early=(t['exit_reason'].startswith('S_next_open_') or t['exit_reason'] in ('opposite_signal','rotation')
                        or t['exit_reason']=='gap_stop' and pd.Timestamp(t['entry_date'])<date)
                if early:
                    taxid=e.trade_id+':fraction' if e.kind=='fraction_cash' else e.trade_id
                    withholding=max(tax_by_id.get(taxid,0.),0.) if e.kind!='dividend' else 0.
                    cash+=e.amount-withholding
        for order in planned.get(date,[]):
            ticker=order['ticker']; signal=pd.Timestamp(order['signal_date']); before=cash
            budget=(plan['fixed_budget'] if plan['mode']=='fixed' else nav_bydate[signal]*plan['nav_fraction']) if plan else cfg['purchase_budget']
            gi=global_indexes[date]; split=actions[ticker].get(gi,(1.,0))[0]
            bars,allowed=compiled[ticker]
            reference=bars[global_indexes[signal],3]/split*(1+cfg['slippage'])
            quantity=math.floor(budget/reference) if np.isfinite(reference) and reference>0 and budget>0 else 0
            if quantity and quantity*reference>budget: quantity-=1
            quantity=min(100,quantity) if not plan or plan['cap_100'] else 100*(quantity//100) if quantity>=100 else quantity
            values=bars[gi]; tradable=np.isfinite(values).all() and (values>0).all() and allowed[gi]
            expected='not_tradable' if not tradable else 'insufficient_cash' if cash+1e-8<budget else 'below_one_share_budget' if quantity==0 else 'open_price_exceeds_order_budget' if quantity*values[0]*(1+cfg['slippage'])>budget+1e-8 else 'buy'
            key=(date,ticker)
            if expected=='buy':
                if key not in buy_rows or key in rejected: raise ArithmeticError('購入されるべき注文の欠落')
                e=buy_rows[key]; checked(quantity,e.quantity); cash+=e.amount; checked_buys+=1
            else:
                if key not in rejected or key in buy_rows or rejected[key].reason!=expected: raise ArithmeticError('見送り理由不一致 '+str((date,ticker,expected)))
                checked_rejections+=1
            records.append(dict(date=date,signal_date=signal,ticker=ticker,quantity=quantity,budget=budget,cash_before=before,result=expected))
        previous_cash=result['daily'].at[date,'cash']
    if checked_buys!=len(buy_rows) or checked_rejections!=len(rejected): raise ArithmeticError('購入・見送りの未照合')
    return pd.DataFrame(records)

def report(summary,ranking,robust,seconds):
    continuous=ranking[ranking.period.eq('2019_2025')]
    lines=['# 現物の購入予算・株数・候補順位48比較','',
        'Anti 3/10・出口B・損切り8%、国内普通株3,641銘柄、初期100万円、手数料0%、成行スリッページ0.05%。6購入方式×2選び順×4期間。新規44ケース、従来4ケースを再利用。新しい価格取得なし。',
        '', '## 連続2019〜2025年：課税後清算額の主順位','',
        '|条件|課税後清算額|年率|最大DD|オルカン差|平均資金稼働|最大1銘柄比率|購入件数|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in continuous.itertuples():
        if r.setting_id=='all_country':
            lines.append(f'|オルカン非課税相当|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|—|100%|—|—|')
        else:
            lines.append(f'|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{r.excess_yen:+,.0f}円|{r.average_invested_ratio:.2%}|{r.max_position_weight:.2%}|{r.purchases:,}|')
    lines+=['','## 独立区間と連続運用を区別','',
        '|期間|条件|課税後清算額|年率|最大DD|オルカン差|','|---|---|---:|---:|---:|---:|']
    for r in ranking[ranking.period.ne('2019_2025')].itertuples():
        difference='—' if r.setting_id=='all_country' else f'{r.excess_yen:+,.0f}円'
        lines.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{difference}|')
    lines+=['','## 予算使用と売買単位','',
        '|条件（連続）|平均購入額|平均注文予算|平均予算使用率|初回S株比率|資金不足見送り|日次出来高の1%超購入|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in summary[summary.period.eq('2019_2025')].itertuples():
        lines.append(f'|{r.name}|{r.average_entry_amount:,.0f}円|{r.average_order_budget:,.0f}円|{r.mean_budget_use:.2%}|{r.initial_s_purchase_ratio:.2%}|{r.insufficient_cash:,}|{r.purchases_over_1_percent_volume:,}|')
    lines+=['','## 再現条件・照合と制約','',
        '判定日引けで予算と株数を固定し、翌営業日寄付で購入。資産10%の分母は、その日の実現課税拘束後現金＋保有時価＋還付待ち。全候補が同じ引け資産を参照する。仮清算追加税を引いた額ではない。',
        '100株上限なしは予算内の最大100株単位。100株を買えない場合だけ1〜99株のS株。100株とS株は同一注文で混在させない。購入時点で現金が注文予算全額に足りなければ、実購入額を払える場合でも見送る従来仕様。翌寄付の価格上昇で予算超過なら株数を減らさず見送る。買増し・日々のリバランス・追加入金・借入はしない。',
        '20日上昇率は分割・配当調整済み終値の当日と20取引営業日前の比。期間前の指標準備履歴を使う。単なる日付差20日ではない。欠損は理由を記録して末尾、同率はコード順。買い候補集合は変更しない。候補順位は保有中銘柄を含む全候補の順位で、実注文は保有中を除く。',
        '通常単元株は寄付の既存売却条件を先に処理し、余力へ反映。その後購入、日中ストップの順。S株は水準到達確認後の翌売却可能寄付。反対シグナルの予約は従来Bを継承。分割後の整数株数で単元／S株の出口を切り替える。',
        '譲渡税20.315%の受渡年内損益通算・税拘束・受渡還付、損失繰越なし。配当は源泉税控除して権利落ち日に入金する近似。期末保有を終値売却した費用と追加税後の清算額で順位・年率・DDを評価。オルカンは同額非課税相当で当時のNISA枠を再現しない。',
        '2019〜2025は連続運用。2019〜2021・2022〜2023・2024〜2025は毎回現金100万円・保有税0へ戻す独立運用で、連続運用の部分切出しではない。年次月次は各該当ケースの保有と課税を持ち越す。区間ごとの最良設定を後から切替えた運用ではない。',
        '旧APIと新APIの標準配分で基準4ケースの全金融表が一致。全48の日次現金・株数・原価・分割・配当・受渡年税・清算を別再生し、購入価格・数量・全計画注文・全採否と資金不足理由、売却価格・ストップ・元Anti指標を照合。価格経路・保有中出来高0等は品質区分へ継承し全件参考値。',
        '固定一覧の生存者バイアス、同一期間の反復探索、実S株取扱・約定・配当時点の近似を含む。スリッページは固定で、市場インパクトや板の流動性を再現しない。購入株数／当日総出来高が1%を超える件数を別記するが、判定時点の絞り込みには使用しない。良い過去結果が将来にも続くと確立したものではない。',
        '', '## 保存先','',
        'all_conditions.csv48、ranking_with_all_country.csv52、paired_comparisons.csv（基準差と同購入方式のコード順との差）、robustness.csv、annual_wealth.csv、monthly_returns.csv、drawdown_periods.csv。',
        'cases/新規44原票、source列は再利用4原票にも接続。daily_liquidation/、holdings/、purchase_audits/、candidate_order/、admission_checks/。score_available=falseは上昇率計算不可。各ケースのquality_impacts等に保有中品質影響。',
        'accounting_checks.csv、regression_checks.json、momentum_source_checks.json、aggregation_checks.csv、independent-review.json、approval.json・run.json・code/・completion.jsonが再現と照合の証跡。別端末にはsource列の参照先と入力データも必要。',
        f'計算・原票再生・売却検算・保存は{seconds:.1f}秒。実装・試験と最終集計確認・報告作成は別。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def run():
    started=time.perf_counter(); state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status'] not in ['calculated_and_accounting_checked','reviewed_report_pending_findings'] or (OUTPUT/'completion.json').exists(): raise ValueError('未確定かつ全ケース計算完了が必要')
    verify_files(REPO,state['identity']['inputs']); verify_files(REPO,state['identity']['code']); verify_files(OUTPUT/'code',state['identity']['code'])
    from scripts.run_after_tax_search import read_pickle
    from scripts.run_and_swing_capital import BASELINE,CACHE,PERIODS
    from stock_screener.linda_versions import ANTI_310
    market,actions,full_days,nav=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    summary=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip')
    ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip')
    monthly=read_table(OUTPUT/'monthly_returns.csv'); downs=read_table(OUTPUT/'drawdown_periods.csv')
    robust=pd.read_csv(OUTPUT/'robustness.csv',float_precision='round_trip'); pairs=pd.read_csv(OUTPUT/'paired_comparisons.csv',float_precision='round_trip')
    if len(summary)!=48 or len(ranking)!=52 or len(annual)!=182 or len(monthly)!=2184: raise ArithmeticError('集計件数不一致')
    settings={s['setting_id']:s for s in allocation_settings()}; aggregation=[]; admissions=[]; order_totals=0; compiled={}
    (OUTPUT/'admission_checks').mkdir(exist_ok=True)
    for row in summary.itertuples():
        path=REPO/row.source; verify_files(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes'])
        result=load_case(path); curve=read_table(OUTPUT/'daily_liquidation'/f'{row.case_id}.csv',index=True)
        risk=curve_metrics(curve.nav,1e6); checked([curve.nav.iloc[-1],risk['cagr'],risk['max_drawdown']],
            [row.liquidation_nav,row.liquidation_cagr,row.liquidation_max_drawdown])
        if row.setting_id!=BASE_ID and result['config']['allocation_plan']!=asdict(settings[row.setting_id]['plan']): raise ArithmeticError('設定保存不一致')
        first,last=PERIODS[row.period]; days=full_days[(full_days>=first)&(full_days<=last)]
        if not days.equals(curve.index) or not days.equals(result['daily'].index): raise ArithmeticError('評価期間不一致')
        candidate=read_table(OUTPUT/'candidate_order'/f'{row.period}.csv.gz')
        held=read_table(OUTPUT/'holdings'/f'{row.case_id}.csv.gz'); held['date']=pd.to_datetime(held.date)
        prev_held={d:set(g.ticker) for d,g in held.groupby('date')}
        ranked_bydate={d:list(g.sort_values('rank').ticker) for d,g in candidate.groupby('signal_date')}
        if row.setting_id==BASE_ID:
            orders=[]
            for session in range(len(days)-1):
                signal=days[session]
                for ticker in sorted(ranked_bydate.get(signal,[])):
                    if ticker not in prev_held.get(signal,set()): orders.append(dict(signal_date=signal,effective_from=days[session+1],ticker=ticker))
            planned=pd.DataFrame(orders)
        else: planned=result['planned_orders']
        scheduled={d:g.to_dict('records') for d,g in planned.groupby('effective_from')}
        audits=admission_audit(result,scheduled,market,actions,full_days,compiled)
        audit_path=OUTPUT/'admission_checks'/f'{row.case_id}.csv.gz'
        if audit_path.exists():
            old=read_table(audit_path)
            pd.testing.assert_frame_equal(audits,old,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-6)
        audits.to_csv(audit_path,index=False,float_format='%.17g')
        order_totals+=len(audits)
        for date,g in planned.groupby('signal_date',sort=False):
            names=ranked_bydate.get(date,[]) if row.order=='momentum20' else sorted(ranked_bydate.get(date,[]))
            occupied=prev_held.get(date,set())
            if g.ticker.tolist()!=[t for t in names if t not in occupied]: raise ArithmeticError('購入計画の優先順不一致')
        for e in result['events'].query("kind=='buy'").itertuples():
            signal=pd.Timestamp(e.signal_date)
            if not flags[e.ticker].at[signal,'ready'] or not flags[e.ticker].at[signal,'buy_signal']: raise ArithmeticError('元入口条件不成立')
        ys=annual[annual.period.eq(row.period)&annual.setting_id.eq(row.setting_id)].sort_values('year')
        ms=monthly[monthly.period.eq(row.period)&monthly.setting_id.eq(row.setting_id)].sort_values('month')
        checked(ys.liquidation_nav.to_numpy(),curve.nav.resample('YE').last().to_numpy())
        checked(ms.nav.to_numpy(),curve.nav.resample('ME').last().to_numpy())
        checked([1e6*np.prod(1+ys.annual_return),1e6*np.prod(1+ms.monthly_return)],[row.liquidation_nav]*2)
        dd=drawdown_periods(curve.nav); saved=downs[downs.case_id.eq(row.case_id)].drop(columns='case_id').reset_index(drop=True)
        for col in ['peak_date','trough_date','recovery_date','end_date']: saved[col]=pd.to_datetime(saved[col])
        pd.testing.assert_frame_equal(dd,saved,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-8)
        aggregation.append(dict(case_id=row.case_id,annual=True,monthly=True,drawdowns=True,admissions=len(audits)))
        base=summary[summary.period.eq(row.period)&summary.setting_id.eq(BASE_ID)].iloc[0]
        code=summary[summary.period.eq(row.period)&summary.purchase_id.eq(row.purchase_id)&summary.order.eq('code')].iloc[0]
        pair=pairs[pairs.period.eq(row.period)&pairs.setting_id.eq(row.setting_id)].iloc[0]
        checked([row.liquidation_nav-base.liquidation_nav,row.liquidation_nav-code.liquidation_nav],
                [pair.wealth_difference,pair.order_wealth_difference])
        print('最終照合',len(aggregation),'/48',row.case_id,flush=True)
    # 比較対象の年次・月次も日次基準価額から再計算。
    for period,(first,last) in PERIODS.items():
        fund=read_table(OUTPUT/'benchmarks'/f'{period}.csv',index=True).nav
        expected=nav.reindex(fund.index)/nav.at[fund.index[0]]*1e6; checked(fund,expected)
        ys=annual[annual.period.eq(period)&annual.setting_id.eq('all_country')].sort_values('year')
        ms=monthly[monthly.period.eq(period)&monthly.setting_id.eq('all_country')].sort_values('month')
        checked(ys.liquidation_nav,fund.resample('YE').last()); checked(ms.nav,fund.resample('ME').last())
        checked([1e6*np.prod(1+ys.annual_return),1e6*np.prod(1+ms.monthly_return)],[fund.iloc[-1]]*2)
        group=ranking[ranking.period.eq(period)]; ranks=group.liquidation_nav.rank(ascending=False,method='min')
        checked(ranks,group['rank'])
        for r in summary[summary.period.eq(period)].itertuples(): checked(r.excess_yen,r.liquidation_nav-fund.iloc[-1])
    pd.DataFrame(aggregation).to_csv(OUTPUT/'aggregation_checks.csv',index=False)
    report(summary,ranking,robust,state['seconds'])
    proof=dict(status='passed',cases=48,new_cases=44,reused_cases=4,all_order_decisions=order_totals,
        annual_rows=182,monthly_rows=2184,summary_rankings_and_period_compounding=True,seconds=time.perf_counter()-started)
    write_json(OUTPUT/'independent-review.json',proof)
    shutil_source=Path(__file__); target=OUTPUT/'code/scripts'/shutil_source.name
    target.write_bytes(shutil_source.read_bytes())
    state.update(status='reviewed_report_pending_findings',review_seconds=proof['seconds'])
    write_json(OUTPUT/'run.json',state)
    print(json.dumps(proof,ensure_ascii=False),flush=True)

if __name__=='__main__': run()
