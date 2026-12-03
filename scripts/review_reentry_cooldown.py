"""再購入待機の実売却起点・全見送り・期間集計を照合する。"""
from pathlib import Path
import json,sys,time
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.review_cash_allocation import checked
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.review_whole_share_comparison import read_table
from scripts.evaluate_whole_share_conditions import curve_metrics
from stock_screener.finite_capital import drawdown_periods

def audit_cooldown(result,context,held):
    cfg=result['config'].get('reentry_cooldown');days=context.days
    if not cfg:return [],dict(cooldown_updates=0,cooldown_skips=0)
    trades=result['trades'];eligible=trades if cfg['mode']=='all_exits' else trades[trades.exit_reason.isin(['stop','gap_stop','S_next_open_stop','S_next_open_gap_stop'])]
    updates=result['cooldown_updates'];skips=result['cooldown_skips'];holdings={d:set(g.ticker) for d,g in held.groupby('date')}
    expected=[];latest={};sales={d:g for d,g in eligible.groupby('exit_date')}
    for i,date in enumerate(days):
        if date in sales:
            for r in sales[date].itertuples():latest[r.ticker]=(i,r.trade_id,r.exit_reason,date)
        if i+1==len(days):continue
        for t in context.candidates.get(i,[]):
            if t in holdings.get(date,set()) or t not in latest:continue
            sale,tid,reason,sold=latest[t];resume=sale+cfg['wait_sessions']
            if i<resume:expected.append((date,t,tid,resume,resume-i,sold,reason))
    actual=[(r.signal_date,r.ticker,r.sold_trade_id,int(r.resume_session),int(r.remaining_sessions),r.sold_date,r.exit_reason) for r in skips.itertuples()] if len(skips) else []
    # read_tableはsold_dateを型変換しないのでここで揃える。
    actual=[(*v[:5],pd.Timestamp(v[5]),v[6]) for v in actual]
    if actual!=expected:raise ArithmeticError('待機見送りの全件不一致')
    if len(updates)!=len(eligible):raise ArithmeticError('待機開始件数不一致')
    for u,r in zip(updates.itertuples(),eligible.itertuples()):
        resume=days.get_loc(pd.Timestamp(r.exit_date))+cfg['wait_sessions']
        if u.trade_id!=r.trade_id or pd.Timestamp(u.date)!=pd.Timestamp(r.exit_date):raise ArithmeticError('実売却起点不一致')
        checked(u.resume_session,resume)
        signal=days[resume] if resume<len(days) else pd.NaT;buy=days[resume+1] if resume+1<len(days) else pd.NaT
        if not (pd.isna(signal) and pd.isna(u.resume_signal_date)) and pd.Timestamp(u.resume_signal_date)!=signal:raise ArithmeticError('再開引け不一致')
        if not (pd.isna(buy) and pd.isna(u.earliest_buy_date)) and pd.Timestamp(u.earliest_buy_date)!=buy:raise ArithmeticError('最短購入日不一致')
    intervals=[]
    for e in result['events'].query("kind=='buy'").itertuples():
        sold=eligible[eligible.ticker.eq(e.ticker)&eligible.exit_date.lt(e.date)]
        if len(sold):
            last=sold.iloc[-1];gap=days.get_loc(e.date)-days.get_loc(last.exit_date)
            if gap<cfg['wait_sessions']+1:raise ArithmeticError('待機中の購入')
            intervals.append(dict(ticker=e.ticker,previous_exit=last.exit_date,entry_date=e.date,gap_sessions=gap,previous_trade_id=last.trade_id))
    return intervals,dict(cooldown_updates=len(updates),cooldown_skips=len(skips))

def run():
    from scripts.run_reentry_cooldown import OUTPUT,write_json
    start=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_and_accounting_checked':raise ValueError('計算未完了')
    verify_files(REPO,state['identity']['inputs']);verify_files(REPO,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code'])
    s=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip');monthly=read_table(OUTPUT/'monthly_returns.csv');downs=read_table(OUTPUT/'drawdown_periods.csv')
    if (len(s),len(ranking),len(annual),len(monthly))!=(28,32,112,1344):raise ArithmeticError('集計件数不一致')
    checks=[]
    for r in s.itertuples():
        path=REPO/r.source;verify_files(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes'])
        curve=read_table(OUTPUT/'daily_liquidation'/f'{r.case_id}.csv',index=True);risk=curve_metrics(curve.nav,1e6)
        checked([curve.nav.iloc[-1],risk['cagr'],risk['max_drawdown']],[r.liquidation_nav,r.liquidation_cagr,r.liquidation_max_drawdown])
        ys=annual[annual.period.eq(r.period)&annual.setting_id.eq(r.setting_id)].sort_values('year');ms=monthly[monthly.period.eq(r.period)&monthly.setting_id.eq(r.setting_id)].sort_values('month')
        checked(ys.liquidation_nav,curve.nav.resample('YE').last());checked(ms.nav,curve.nav.resample('ME').last())
        checked([1e6*np.prod(1+ys.annual_return),1e6*np.prod(1+ms.monthly_return)],[r.liquidation_nav]*2)
        dd=drawdown_periods(curve.nav);saved=downs[downs.case_id.eq(r.case_id)].drop(columns='case_id').reset_index(drop=True)
        for c in ['peak_date','trough_date','recovery_date','end_date']:saved[c]=pd.to_datetime(saved[c])
        pd.testing.assert_frame_equal(dd,saved,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-8)
        checks.append(dict(case_id=r.case_id,annual=True,monthly=True,drawdown=True))
    for period,g in ranking.groupby('period'):
        checked(g['rank'],g.liquidation_nav.rank(ascending=False,method='min'))
        f=read_table(OUTPUT/'benchmarks'/f'{period}.csv',index=True).nav
        ys=annual[annual.period.eq(period)&annual.setting_id.eq('all_country')].sort_values('year');ms=monthly[monthly.period.eq(period)&monthly.setting_id.eq('all_country')].sort_values('month')
        checked(ys.liquidation_nav,f.resample('YE').last());checked(ms.nav,f.resample('ME').last())
        checked([1e6*np.prod(1+ys.annual_return),1e6*np.prod(1+ms.monthly_return)],[f.iloc[-1]]*2)
        for r in s[s.period.eq(period)].itertuples():checked(r.excess_yen,r.liquidation_nav-f.iloc[-1])
    pd.DataFrame(checks).to_csv(OUTPUT/'aggregation_checks.csv',index=False)
    lines=['# 再購入待機：28比較','',
        '承認call_9c960e9ee5254c8fa385c31288a2600d。新規24＋従来4再利用。Anti 3/10 B8、コード順、初期100万円・固定10万円・最大100株／S株、手数料0%・スリッページ0.05%、既存課税・配当近似。新規取得なし。',
        '', '|期間|条件|課税後清算額|年率|清算最大DD|オルカン差|待機見送り|購入数|','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in ranking.itertuples():
        fund=r.setting_id=='all_country';difference='—' if fund else f'{r.excess_yen:+,.0f}円';blocked='—' if fund else str(int(r.cooldown_skips));buys='—' if fund else str(int(r.purchases))
        lines.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{difference}|{blocked}|{buys}|')
    lines+=['','## ルールと解釈','',
        '実売却日0→N営業日後の引けから新しいシグナルを許可し、翌寄付で購入。S株の到達日ではなく実約定日が起点。待機中注文は繰越さない。通常の全売却／損切り理由の売却だけを比較。配当・分割・端数換金だけでは待機を開始しない。',
        '連続2019〜2025と独立3区間は別運用。独立区間は現金100万円・保有税待機履歴0に戻す。課税後清算額は期末保有の売却費用と追加税を含み、最大DDも同じ日次清算評価。オルカンは非課税相当で当時のNISA枠を再現しない。',
        'trade_comparison/は同じ購入日・銘柄IDを対応付け、共通・新規・見送りに分けた経済損益（配当源泉税後、譲渡税配賦と期末売却費用前）。missed_and_avoided.csvの見送った利益と回避損失は固定元取引の振り返りで、税・再投資を含む最終資産差と同一視しない。',
        '価格欠損・出来高0・分割端数・S株・配当日近似、生存者バイアス・同期間反復探索を継承。参考値の優劣は将来の確立した優位性ではない。④入替え・⑤未使用期間は今回実行しない。',
        '', '## 保存・照合','',
        'all_conditions.csv28、ranking_with_all_country.csv32、annual_wealth.csv112、monthly_returns.csv1344、drawdown_periods.csv、paired_comparisons.csv、missed_and_avoided.csv、reentry_intervals.csv、trade_comparison/、cases/新規24、source列の従来4原票。daily_liquidation/・holdings/・purchase_audits/・admission_checks/、各ケースcooldown_updates.csvとcooldown_skips.csvへ全待機明細。',
        'accounting_checks.csv・regression_checks.json・aggregation_checks.csvとindependent-review.json、approval.json・specification.md・run.json・code/・completion.jsonが再現証跡。全日次会計・全買付採否・全待機境界・全売却理由と価格、年別月別・DD回復・順位を照合。',
        f'計算・会計・注文採否・待機境界と保存は{state["seconds"]:.1f}秒。実装・テスト・最終集計と報告は別。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(OUTPUT/'independent-review.json',dict(status='passed',cases=28,annual=112,monthly=1344,seconds=time.perf_counter()-start))
    state['status']='reviewed_findings_pending';write_json(OUTPUT/'run.json',state)
    print('28比較の集計・保存原票照合完了',flush=True)

if __name__=='__main__':run()
