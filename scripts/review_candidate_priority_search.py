"""92比較の指標原価格・順位・保存集計を独立照合し日本語報告を保存。"""
from pathlib import Path
import gc,hashlib,json,sys,time
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_candidate_priority_search import OUTPUT,PREPARED,CACHE,PERIODS,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.review_whole_share_comparison import read_table
from scripts.evaluate_whole_share_conditions import curve_metrics
from scripts.review_cash_allocation import checked
from stock_screener.backtest_signals import RSI2
from stock_screener.linda_versions import ANTI_310
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest

def direct_rsi(close):
    output=np.full(len(close),np.nan);previous=None;gains=[];losses=[];gain=loss=None
    for i,v in enumerate(close):
        if not np.isfinite(v):previous=None;gains=[];losses=[];gain=loss=None;continue
        if previous is not None:
            delta=v-previous;up=max(delta,0);down=max(-delta,0)
            if gain is None:
                gains.append(up);losses.append(down)
                if len(gains)==2:gain=sum(gains)/2;loss=sum(losses)/2
            else:gain=(gain+up)/2;loss=(loss+down)/2
            if gain is not None:output[i]=50. if gain==loss==0 else 100. if loss==0 else 100.-100./(1.+gain/loss)
        previous=v
    return output

def report(summary,ranking,distribution,concentration,seconds):
    lines=['# 買い候補順の①下落順・②無作為順：92比較','',
        '承認call_7303a3f80ba64bb0afc897027a64f69c。①の3方式×4期間を完了してから②の無作為20系列×4期間を実施。新規88・従来4再利用。普通株3,641、Anti 3/10・出口B・損切り8%、初期100万円、固定10万円・最大100株／S株、現物のみ。手数料0%・スリッページ0.05%、既存課税・配当近似。',
        '', '## ① 決められた順位とオルカン','',
        '|期間|条件|課税後清算額|年率|最大DD|オルカン差|最大1銘柄比率|','|---|---|---:|---:|---:|---:|---:|']
    for r in ranking[ranking.setting_id.isin(['code','rsi2_low','return5_low','all_country'])].itertuples():
        excess='—' if r.setting_id=='all_country' else f'{r.excess_yen:+,.0f}円'
        weight='—' if r.setting_id=='all_country' else f'{r.max_position_weight:.2%}'
        lines.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{excess}|{weight}|')
    lines+=['','## ② 無作為20系列との比較','',
        '|期間|条件|課税後清算額|無作為中央値|無作為範囲|この条件を上回った無作為系列|','|---|---|---:|---:|---:|---:|']
    for r in distribution.itertuples():
        lines.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.random_median:,.0f}円|{r.random_min:,.0f}〜{r.random_max:,.0f}円|{r.random_beats}/20|')
    lines+=['','## 全92比較（無作為系列は分布を調べる参照）','',
        '|期間|条件|課税後清算額|年率|最大DD|購入数|初回S株比率|オルカン差|品質|','|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in summary.sort_values(['period','liquidation_nav'],ascending=[True,False]).itertuples():
        lines.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{r.purchases}|{r.initial_s_purchase_ratio:.2%}|{r.excess_yen:+,.0f}円|{r.quality_status}|')
    lines+=['','## ルールと解釈','',
        '買い候補集合・売却・購入額は固定。RSI2順は既存RSI2値（Wilder方式）の小さい順。RSI買い条件や200日線の追加条件は課さない。5営業日騰落率順は分割・配当調整終値の当日／5取引営業日前−1が小さい順。必ず下落した銘柄だけに限定せず、値が有効な全候補を順位化する。同率はコード順、欠損は理由を記録して最後へ回す。準備履歴を使い未来の価格は使わない。',
        '無作為キーはSHA256の「系列ID|判定日YYYY-MM-DD|銘柄コード」のUTF-8文字列。キー昇順、衝突時はコード順。系列IDは0〜19で、同じ日の順序を連続・独立区間で共通化する。系列の最良結果を実運用へ採用せず、20系列は粗い参考分布とする。超過割合を将来勝率や統計的有意性と解釈しない。',
        '判定日終値で株数を固定して翌営業日寄付。全10万円の余力が必要で、寄付で予算超過なら株数を変えず見送り。100株なら当日ストップ、S株は到達確認後の翌売却可能寄付。寄付売却後の代金は同日寄付の買いに再利用でき、日中売却後の代金は当日寄付買いには使わない。',
        '清算額・年率・最大DDは日次仮清算の費用・追加税後。譲渡損益は受渡年内通算20.315%、税拘束と受渡還付、損失繰越なし。配当は権利落ち日に源泉税後入金する近似。オルカンは同額非課税相当で当時のNISA枠を再現しない。独立3区間は現金100万円へリセットし、連続運用の切出しではない。',
        'trade_contributions/は銘柄別の売買現金フロー＋配当税後入金＋期末保有時価。譲渡税と期末売却費用の銘柄別配賦前。contribution_concentration.csvの上位比率は、正となった銘柄の経済損益合計を分母とする。後から好不調銘柄を除いた運用成績を作らない。',
        '固定対象の生存者バイアス・同期間の反復探索、保有中価格欠損・出来高0、分割端数、S株執行と配当日、市場インパクト未再現を引き継ぐ。参考値の優劣を最終採用の根拠としない。2019〜2025の結果は未使用期間の成績ではなく、③〜⑤の開始承認も今回には含まれない。',
        '', '## 保存・照合','',
        'all_conditions.csv92、ranking_with_all_country.csv96、random_comparison.csv、random_distribution.csv、annual_wealth.csv336、monthly_returns.csv4032、drawdown_periods.csv、contribution_concentration.csv、trade_contributions/、stage1_conditions.csvとstage1-completion.json。',
        'cases/新規88、source列は基準4原票へも接続。candidate_order/全92の候補順位と理由、priority-values.pickleとjsonは全指標値、daily_liquidation/・holdings/・purchase_audits/・admission_checks/は全原票の照合明細。accounting_checks.csv、regression_checks.json、aggregation_checks.csv、candidate_checks.csv、independent-review.json、code/・run.json・approval.json・completion.jsonへ再現証跡。',
        f'計算・会計・売却根拠・全注文採否・保存は{seconds:.1f}秒。実装・試験・最終集計と報告作成は別。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def run():
    started=time.perf_counter();state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    if state['status']!='calculated_and_accounting_checked':raise ValueError('計算未完了')
    verify_files(REPO,state['identity']['inputs']);verify_files(REPO,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code'])
    scores=read_pickle(OUTPUT/'priority-values.pickle');days=scores['days'];values=scores['values']
    data=read_pickle(PREPARED);prices=data[1];calendar=data[3]
    cache=read_pickle(CACHE/f'baseline-2019_2025-{RSI2}.pickle')
    for ticker,f in cache.items():
        direct=direct_rsi(prices[ticker].Close.reindex(f.index).to_numpy(float))
        expected=pd.Series(direct,index=f.index).reindex(days).to_numpy(float)
        np.testing.assert_allclose(expected,values['rsi2_low'][ticker],rtol=1e-10,atol=1e-8,equal_nan=True)
        close=prices[ticker].Close.reindex(calendar).to_numpy(float);ix=calendar.get_indexer(days)
        a,b=close[ix],close[ix-5];good=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
        direct=np.full(len(ix),np.nan);direct[good]=(a[good]-b[good])/b[good]
        np.testing.assert_allclose(direct,values['return5_low'][ticker],rtol=1e-10,atol=1e-10,equal_nan=True)
    del data,prices,cache;gc.collect()
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    expected_sets={}
    for period,(first,last) in PERIODS.items():
        pairs=set()
        for ticker,f in flags.items():
            g=f.loc[first:last];pairs.update((d,ticker) for d in g.index[g.ready.eq(True)&g.buy_signal.eq(True)])
        expected_sets[period]=pairs
    del flags;gc.collect()
    s=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip');monthly=read_table(OUTPUT/'monthly_returns.csv');downs=read_table(OUTPUT/'drawdown_periods.csv')
    if (len(s),len(ranking),len(annual),len(monthly))!=(92,96,336,4032):raise ArithmeticError('集計件数不一致')
    checks=[];rank_checks=[];decision_count=0
    for row in s.itertuples():
        path=REPO/row.source;verify_files(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes'])
        result=load_case(path);curve=read_table(OUTPUT/'daily_liquidation'/f'{row.case_id}.csv',index=True)
        risk=curve_metrics(curve.nav,1e6);checked([curve.nav.iloc[-1],risk['cagr'],risk['max_drawdown']],[row.liquidation_nav,row.liquidation_cagr,row.liquidation_max_drawdown])
        table=read_table(OUTPUT/'candidate_order'/f'{row.case_id}.csv.gz')
        if len(table)!=len(expected_sets[row.period]) or set(zip(table.signal_date,table.ticker))!=expected_sets[row.period]:raise ArithmeticError('候補集合不一致')
        if row.setting_id in values:
            direct=np.array([values[row.setting_id][t][days.get_loc(d)] for d,t in zip(table.signal_date,table.ticker)])
            np.testing.assert_allclose(direct,table.score,rtol=1e-12,atol=1e-12,equal_nan=True)
        held=read_table(OUTPUT/'holdings'/f'{row.case_id}.csv.gz');held_bydate={d:set(g.ticker) for d,g in held.groupby('date')}
        actual_orders={d:g.ticker.tolist() for d,g in result['planned_orders'].groupby('signal_date')} if row.setting_id!='code' else None
        count=0
        for date,g in table.groupby('signal_date'):
            if row.setting_id=='code':expected=g.sort_values('ticker')
            elif row.setting_id.startswith('random_'):
                seed=int(row.seed);keys=[hashlib.sha256(f'{seed}|{date.date().isoformat()}|{t}'.encode('utf-8')).hexdigest() for t in g.ticker]
                if list(g.random_key)!=keys:raise ArithmeticError('無作為キー不一致')
                expected=g.assign(direct_key=keys).sort_values(['direct_key','ticker'])
            else:expected=g.sort_values(['score','ticker'],na_position='last')
            actual=g.sort_values('rank');np.testing.assert_array_equal(actual['rank'],np.arange(1,len(g)+1))
            if actual.ticker.tolist()!=expected.ticker.tolist():raise ArithmeticError('独立順位不一致')
            if actual_orders is not None and date!=curve.index[-1]:
                if actual_orders.get(date,[])!=[t for t in expected.ticker if t not in held_bydate.get(date,set())]:raise ArithmeticError('注文優先順不一致')
            count+=1
        ys=annual[annual.period.eq(row.period)&annual.setting_id.eq(row.setting_id)].sort_values('year');ms=monthly[monthly.period.eq(row.period)&monthly.setting_id.eq(row.setting_id)].sort_values('month')
        checked(ys.liquidation_nav,curve.nav.resample('YE').last());checked(ms.nav,curve.nav.resample('ME').last())
        checked([1e6*np.prod(1+ys.annual_return),1e6*np.prod(1+ms.monthly_return)],[row.liquidation_nav]*2)
        dd=drawdown_periods(curve.nav);saved=downs[downs.case_id.eq(row.case_id)].drop(columns='case_id').reset_index(drop=True)
        for col in ['peak_date','trough_date','recovery_date','end_date']:saved[col]=pd.to_datetime(saved[col])
        pd.testing.assert_frame_equal(dd,saved,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-8)
        decisions=read_table(OUTPUT/'admission_checks'/f'{row.case_id}.csv.gz');decision_count+=len(decisions)
        if decisions.result.eq('buy').sum()!=row.purchases:raise ArithmeticError('注文購入件数不一致')
        checks.append(dict(case_id=row.case_id,annual=True,monthly=True,drawdowns=True,decisions=len(decisions)))
        rank_checks.append(dict(case_id=row.case_id,candidate_rows=len(table),signal_dates=count,missing_scores=int(table.score.isna().sum()) if row.setting_id in values else 0))
        print('最終照合',len(checks),'/92',row.case_id,flush=True)
    distribution=[];random_rows=[]
    for period,g in s.groupby('period'):
        random=g[g.stage.eq(2)];fund=read_table(OUTPUT/'benchmarks'/f'{period}.csv',index=True).nav
        for r in g[g.stage.eq(1)].itertuples():
            distribution.append(dict(period=period,setting_id=r.setting_id,name=r.name,liquidation_nav=r.liquidation_nav,
                random_median=random.liquidation_nav.median(),random_min=random.liquidation_nav.min(),random_max=random.liquidation_nav.max(),
                random_beats=int(random.liquidation_nav.gt(r.liquidation_nav).sum()),random_ties=int(np.isclose(random.liquidation_nav,r.liquidation_nav,rtol=0,atol=1e-6).sum()),
                random_median_drawdown=random.liquidation_max_drawdown.median()))
        random_rows.append(dict(period=period,series=20,median=random.liquidation_nav.median(),minimum=random.liquidation_nav.min(),maximum=random.liquidation_nav.max(),
            fund_wins=int(random.beats_all_country.sum()),median_drawdown=random.liquidation_max_drawdown.median()))
        group=ranking[ranking.period.eq(period)];checked(group['rank'],group.liquidation_nav.rank(method='min',ascending=False))
        for r in g.itertuples():checked(r.excess_yen,r.liquidation_nav-fund.iloc[-1])
        ys=annual[annual.period.eq(period)&annual.setting_id.eq('all_country')].sort_values('year');ms=monthly[monthly.period.eq(period)&monthly.setting_id.eq('all_country')].sort_values('month')
        checked(ys.liquidation_nav,fund.resample('YE').last());checked(ms.nav,fund.resample('ME').last())
        checked([1e6*np.prod(1+ys.annual_return),1e6*np.prod(1+ms.monthly_return)],[fund.iloc[-1]]*2)
    dist=pd.DataFrame(distribution)
    for name,frame in [('random_comparison',dist),('random_distribution',pd.DataFrame(random_rows)),('aggregation_checks',pd.DataFrame(checks)),('candidate_checks',pd.DataFrame(rank_checks))]:frame.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    report(s,ranking,dist,pd.read_csv(OUTPUT/'contribution_concentration.csv'),state['seconds'])
    write_json(OUTPUT/'independent-review.json',dict(status='passed',cases=92,annual=336,monthly=4032,order_decisions=decision_count,
        candidate_rows=sum(r['candidate_rows'] for r in rank_checks),signal_date_rankings=sum(r['signal_dates'] for r in rank_checks),seconds=time.perf_counter()-started))
    state['status']='reviewed_findings_pending';write_json(OUTPUT/'run.json',state)
    print('92比較の最終照合完了',flush=True)

if __name__=='__main__':run()
