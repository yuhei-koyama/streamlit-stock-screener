"""照合済み一般信用48ケースを現物・オルカンと比較し、日本語で保存する。"""
from pathlib import Path
import json
import sys
import shutil

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.review_general_margin_backtest import OUTPUT,PREPARATION
from scripts.run_exit_ef_comparison import load_case,annual_rows,verify_files
from scripts.review_whole_share_comparison import read_table
from scripts.run_general_margin_backtest import PREVIOUS
from scripts.evaluate_whole_share_conditions import checked,curve_metrics
from stock_screener.general_margin import GeneralMarginConfig,credit_expenses
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def load_margin(path):
    return {**{name:read_table(path/f'{name}.csv',index=name=='daily') for name in
        ['daily','events','trades','positions','tax_events','margin_calls','quality_impacts','rejections']},
        'config':json.loads((path/'config.json').read_text(encoding='utf-8'))}


def economics(result,margin):
    events=result['events']
    if margin:
        keep=events[events.kind.ne('tax_refund')]
        flows=keep.groupby('trade_id').amount.sum()
        if 'tax_reserved' in keep:
            flows=flows.add(keep.groupby('trade_id').tax_reserved.sum(),fill_value=0)
    else:
        keep=events[events.kind.isin(['buy','sell','fraction_cash','dividend'])]
        flows=keep.groupby('trade_id').amount.sum()
    open_fees=dict(interest=0.,management=0.,rights=0.)
    cfg=GeneralMarginConfig(**result['config']) if margin else None
    for p in result['positions'].itertuples():
        mv=p.quantity*p.mark; fees=0.
        if margin and p.account=='credit':
            entry=events[events.kind.eq('buy')&events.trade_id.eq(p.trade_id)].iloc[0]
            history=[(pd.Timestamp(p.entry_date),entry.quantity)]
            history.extend((r.date,r.quantity) for r in events[events.kind.eq('split')&events.trade_id.eq(p.trade_id)].itertuples())
            state=dict(entry_date=pd.Timestamp(p.entry_date),principal=p.principal,quantity=p.quantity,
                       quantity_history=history,rights_cost=p.rights_cost)
            cost=credit_expenses(state,result['daily'].index[-1],cfg)
            fees=cost['total']
            for name in open_fees: open_fees[name]+=cost[name]
        residual=mv-(p.principal if margin else 0)-fees
        flows.loc[p.trade_id]=flows.get(p.trade_id,0.)+residual
    curve=result['daily'] if margin else result['curve']
    final=curve.liquidation_nav.iloc[-1] if margin else curve.nav.iloc[-1]
    extra=curve.hypothetical_incremental_tax.iloc[-1]
    sell=curve.hypothetical_sale_cost.iloc[-1] if margin else curve.sell_cost.iloc[-1]
    taxes=result['tax_events'].tax_change.sum() if len(result['tax_events']) else 0.
    checked(1_000_000+flows.sum()-taxes-extra-sell,final)
    return flows,open_fees


def run():
    review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if review['status']!='independent_accounting_reviewed' or review['cases']!=48 or review['blocked']:
        raise ValueError('48ケースの独立照合が未完了')
    raw=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip')
    check=pd.read_csv(OUTPUT/'independent_accounting_checks.csv',float_precision='round_trip')
    baseline=pd.read_csv(OUTPUT/'cash_baselines.csv',float_precision='round_trip')
    base_results={}; base_economics={}; all_rows=[]; annual=[]; monthly=[]; downs=[]; bridges=[]; comparisons=[]; concentration=[]; calls=[]
    series={}
    for r in baseline.itertuples():
        result=load_case(REPO/r.source)
        verify_files(REPO/r.source,json.loads((REPO/r.source/'completed.json').read_text(encoding='utf-8'))['hashes'])
        result['curve']=read_table(PREVIOUS/'daily_liquidation'/f'{r.period}--{r.setting_id}.csv',index=True)
        base_results[r.period]=result; base_economics[r.period]=economics(result,False)[0]
        key=r.period+'--cash_baseline'; series[key]=dict(period=r.period,setting_id='cash_baseline',nav=result['curve'].nav)
        risk=curve_metrics(result['curve'].nav,1_000_000)
        all_rows.append(dict(case_id=key,period=r.period,name='現物100株／S株・変更なし',kind='cash_baseline',
            liquidation_nav=r.liquidation_nav,liquidation_cagr=risk['cagr'],max_drawdown=risk['max_drawdown'],
            quality_status='既存価格品質の参考値'))
        fund=read_table(OUTPUT/'benchmarks'/f'{r.period}.csv',index=True).nav
        key=r.period+'--all_country'; series[key]=dict(period=r.period,setting_id='all_country',nav=fund)
        risk=curve_metrics(fund,1_000_000)
        all_rows.append(dict(case_id=key,period=r.period,name='オルカン非課税相当',kind='benchmark',
            liquidation_nav=fund.iloc[-1],liquidation_cagr=risk['cagr'],max_drawdown=risk['max_drawdown'],quality_status='基準価額比較'))
    detailed=[]
    for row in raw.itertuples():
        path=OUTPUT/'cases'/row.case_id
        verify_files(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes'])
        r=load_margin(path); daily=r['daily']; trades=r['trades']; events=r['events']
        econ,open_fees=economics(r,True)
        costs={name:float(trades[name].sum()+open_fees[name]) for name in open_fees}
        checked(sum(costs.values()),trades.total.sum()+daily.accrued_expenses.iloc[-1])
        actual_calls=r['margin_calls']
        for c in actual_calls.itertuples():
            calls.append(dict(case_id=row.case_id,date=c.date,collateral=c.collateral,principal=c.principal,
                margin_ratio=c.collateral/c.principal if c.principal else np.nan,
                below_300k=c.collateral<300_000,below_20_percent=c.collateral<.2*c.principal))
        base=base_results[row.period]; old=base_economics[row.period]
        paired=pd.concat([old.rename('cash_pnl'),econ.rename('margin_pnl')],axis=1)
        paired.index.name='trade_id'
        paired['group']=np.where(paired.cash_pnl.isna(),'new_purchase',np.where(paired.margin_pnl.isna(),'omitted_purchase','common_purchase'))
        paired['difference']=paired.margin_pnl.fillna(0)-paired.cash_pnl.fillna(0)
        folder=OUTPUT/'trade_comparison'; folder.mkdir(exist_ok=True)
        paired.to_csv(folder/f'{row.case_id}.csv',float_format='%.17g')
        terms={k:float(g.difference.sum()) for k,g in paired.groupby('group')}
        terms['realized_tax']=-(r['tax_events'].tax_change.sum()-base['tax_events'].tax_change.sum())
        terms['terminal_extra_tax']=-(daily.hypothetical_incremental_tax.iloc[-1]-base['curve'].hypothetical_incremental_tax.iloc[-1])
        terms['terminal_sale_cost']=-(daily.hypothetical_sale_cost.iloc[-1]-base['curve'].sell_cost.iloc[-1])
        difference=row.liquidation_nav-base['curve'].nav.iloc[-1]
        checked(sum(terms.values()),difference)
        bridges.extend(dict(case_id=row.case_id,component=k,difference=v) for k,v in terms.items())
        positive=econ.clip(lower=0).sort_values(ascending=False)
        concentration.append(dict(case_id=row.case_id,positive_pnl=positive.sum(),
            top5_positive_pnl_share=positive.head(5).sum()/positive.sum()))
        credit_buys=events[events.kind.eq('buy')&events.account.eq('credit')]
        record={**row._asdict(),**{f'total_{k}':v for k,v in costs.items()},
            'total_credit_costs':sum(costs.values()),'cash_difference':difference,
            'average_exposure':float((daily.gross_exposure/daily.nav).mean()),
            'average_credit_principal':float(daily.principal.mean()),
            'credit_purchases':len(credit_buys),'cash_s_purchases':int((events.kind.eq('buy')&events.account.eq('cash_s')).sum()),
            'mean_credit_entry_notional':float((credit_buys.quantity*credit_buys.price).mean()),
            'margin_liquidation_trades':int(trades.exit_reason.eq('margin_call').sum()),
            'registered_deadline_exits':int(trades.exit_reason.eq('registered_repayment_deadline').sum()),
            'held_quality_rows':int(check[check.case_id.eq(row.case_id)].quality_held_rows.iloc[0]),
            'beats_cash':bool(difference>0),'beats_all_country':bool(row.excess_yen>0),
            'kind':'general_margin','name':('信用＋S株' if row.mode=='hybrid' else '信用100株のみ')+f'・上限{row.max_exposure:g}倍・配当{row.dividend_factor:.3%}'}
        detailed.append(record); all_rows.append(record)
        key=row.case_id; series[key]=dict(period=row.period,setting_id=key.split('--',1)[1],nav=daily.liquidation_nav)
        comparisons.append(dict(case_id=key,period=row.period,mode=row.mode,max_exposure=row.max_exposure,
            dividend_factor=row.dividend_factor,cash_difference=difference,
            drawdown_difference=row.max_drawdown-float((base['curve'].nav/base['curve'].nav.cummax()-1).min()),
            all_country_difference=row.excess_yen))
    for key,item in series.items():
        nav=item['nav']; period=item['period']; setting=item['setting_id']
        previous=1_000_000
        for date,value in nav.resample('YE').last().items():
            annual.append(dict(case_id=key,period=period,setting_id=setting,year=date.year,nav=value,annual_return=value/previous-1)); previous=value
        previous=1_000_000
        for date,value in nav.resample('ME').last().items():
            monthly.append(dict(case_id=key,period=period,setting_id=setting,month=date,nav=value,monthly_return=value/previous-1)); previous=value
        dd=drawdown_periods(nav); dd.insert(0,'case_id',key); downs.append(dd)
    detail=pd.DataFrame(detailed)
    ranking=pd.DataFrame(all_rows).sort_values(['period','liquidation_nav'],ascending=[True,False])
    ranking['wealth_rank']=ranking.groupby('period').liquidation_nav.rank(ascending=False,method='min').astype(int)
    sensitivities=[]; divergences=[]
    for (period,mode,lev),g in detail.groupby(['period','mode','max_exposure']):
        low=g[g.dividend_factor.eq(.84685)].iloc[0]; high=g[g.dividend_factor.eq(1.)].iloc[0]
        sensitivities.append(dict(period=period,mode=mode,max_exposure=lev,
            low_factor_final=low.liquidation_nav,high_factor_final=high.liquidation_nav,
            difference=high.liquidation_nav-low.liquidation_nav,
            purchase_difference=high.purchases-low.purchases,margin_call_difference=high.margin_calls-low.margin_calls))
        a=read_table(OUTPUT/'cases'/low.case_id/'events.csv')
        b=read_table(OUTPUT/'cases'/high.case_id/'events.csv')
        left=a[a.kind.eq('buy')].set_index('trade_id'); right=b[b.kind.eq('buy')].set_index('trade_id')
        different=left.index.symmetric_difference(right.index)
        dates=pd.concat([left.loc[left.index.intersection(different),'date'],right.loc[right.index.intersection(different),'date']])
        first=dates.min() if len(dates) else pd.NaT
        differences=[]
        if not pd.isna(first):
            for label,frame,opposite,case in [('low',left,right,high.case_id),('high',right,left,low.case_id)]:
                buys=frame[frame.date.eq(first)&~frame.index.isin(opposite.index)]
                rejects=read_table(OUTPUT/'cases'/case/'rejections.csv')
                for trade_id,entry in buys.iterrows():
                    reasons=rejects[rejects.date.eq(first)&rejects.ticker.eq(entry.ticker)].reason.tolist() if len(rejects) else []
                    differences.append(dict(side=label,trade_id=trade_id,other_rejection=' / '.join(reasons) if reasons else '保有・注文経路等の差'))
        divergences.append(dict(period=period,mode=mode,max_exposure=lev,first_different_purchase_date=first,
            differences=json.dumps(differences,ensure_ascii=False)))
    yearly=pd.DataFrame(annual); months=pd.DataFrame(monthly)
    for key,g in yearly.groupby('case_id'):
        checked(1_000_000*np.prod(1+g.annual_return),series[key]['nav'].iloc[-1])
    for key,g in months.groupby('case_id'):
        checked(1_000_000*np.prod(1+g.monthly_return),series[key]['nav'].iloc[-1])
    if len(detail)!=48 or len(ranking)!=56 or len(yearly)!=196 or len(months)!=2352:
        raise ArithmeticError('48条件・56比較・196年次・2352月次の件数不一致')
    for name,table in [('all_conditions',detail),('ranking_with_baselines',ranking),('annual_wealth',yearly),
        ('monthly_returns',months),('cash_comparisons',pd.DataFrame(comparisons)),
        ('wealth_difference_bridge',pd.DataFrame(bridges)),('profit_concentration',pd.DataFrame(concentration)),
        ('margin_call_details',pd.DataFrame(calls)),('dividend_sensitivity',pd.DataFrame(sensitivities)),
        ('dividend_path_divergences',pd.DataFrame(divergences))]:
        table.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    pd.concat(downs,ignore_index=True).to_csv(OUTPUT/'drawdown_periods.csv',index=False,float_format='%.17g')
    report(detail,ranking)
    write_json(OUTPUT/'aggregation-review.json',dict(status='passed',new_cases=48,comparison_series=56,
        yearly_rows=len(yearly),monthly_rows=len(months),annual_monthly_compounding_checks=112,
        wealth_difference_bridges=48,code_sha256=digest(Path(__file__))))
    print('48条件・56系列・年次196・月次2352・資産差48の照合と日本語報告保存完了。')


def report(detail,ranking):
    lines=['# 一般信用・原則無期限48ケースの比較','',
        '承認：call_8ed67b13d9994b49b6efaf70c3330114。Anti 3/10・出口B・損切り8%、普通株3,641、初期100万円・購入枠10万円、信用100株＋現物S株／信用100株のみ、上限1/1.25/1.5倍、4期間、配当受取率84.685/100%の48ケース。',
        '金利2.80%固定、新規31%・維持20%・最低30万円、現金担保のみ、追加入金なし。手数料0%・スリッページ片道0.05%、受渡年内の20.315%課税と還付、損失繰越なし。実際の過去の取扱可否・増担保・公告は未再現。全条件参考値。新しい価格取得なし。','',
        '## 連続2019〜2025年の資産・下落','',
        '|条件|課税後清算額|CAGR|清算最大DD|追証による決済開始回数|',
        '|---|---:|---:|---:|---:|']
    for r in ranking[ranking.period.eq('2019_2025')].itertuples():
        count='—' if r.kind!='general_margin' else str(int(r.margin_calls))
        lines.append(f'|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.max_drawdown:.2%}|{count}|')
    lines+=['','## 連続7年の信用費用と実際の取引','',
        '|購入方式|上限倍率|配当率|購入数（信用／S株）|金利計|管理費計|権利手数料計|実際の最大倍率|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in detail[detail.period.eq('2019_2025')].itertuples():
        lines.append(f'|{r.mode}|{r.max_exposure:g}|{r.dividend_factor:.3%}|{r.credit_purchases}／{r.cash_s_purchases}|{r.total_interest:,.0f}円|{r.total_management:,.0f}円|{r.total_rights:,.0f}円|{r.observed_max_exposure:.3f}|')
    lines+=['','費用計は返済済みの支払費用＋期末保有の未払費用。金利だけでなく、各建玉の管理費最低110円／月が低価格100株の取引では相対的に大きい。利益を元本倍率で掛けただけの計算ではない。倍率上限は新規時の受入条件であり、保有後の変動で一時超過する。','',
        '## 期間別の結果','', '|期間|新規条件数|現物超過|オルカン超過|', '|---|---:|---:|---:|']
    for p,g in detail.groupby('period',sort=False):
        lines.append(f'|{p}|{len(g)}|{int(g.beats_cash.sum())}|{int(g.beats_all_country.sum())}|')
    lines+=['','|期間|条件|清算額|最大DD|現物差|オルカン差|','|---|---|---:|---:|---:|---:|']
    for r in detail.sort_values(['period','liquidation_nav'],ascending=[True,False]).itertuples():
        lines.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.max_drawdown:.2%}|{r.cash_difference:+,.0f}円|{r.excess_yen:+,.0f}円|')
    lines+=['','## モデルの意味・制約','',
        '100株を10万円で買える候補は信用とし、買えない候補はhybridでは現物S株、credit_onlyでは見送り。信用のみは従来現物と対象銘柄・取引機会が異なる。価格が高い銘柄を買うために購入枠を広げる検証ではない。',
        '純資産＝現金＋現物時価＋信用時価−貸付元本＋税還付待ち−未払信用費用。信用売却時は元本返済後の差額を現金へ反映。配当調整金は受取後に取得原価を調整し譲渡損益へ反映、現物配当と同じ源泉税を重ねて引かない。',
        '現金だけを担保にし、S株時価を代用しない。現金が最低30万円等を割ると全清算へ移るため、総資産がある場合でもS株への資金固定で発動し得る。margin_call_details.csvは最低30万円と20%基準のどちらに触れたかを分ける。この発動回数はSBIの実際の追証履歴を再現したものではない。',
        '全清算は判定日の翌売却可能な寄付から実行し、売れないものは繰越して新規を止める。これは承認された自主的な試算ルールで実際の強制執行時刻と異なる。全清算後は新しい引けシグナルから再開する。',
        '非標準分割・併合57件の2営業日前を仮期限、その日〜効力日を新規信用買い停止として採用。実際の公告日・指定期限ではなく事前既知の仮日程。通常整数倍分割以外に黙って信用を継続しない。一律6か月返済なし。',
        '信用管理費は応当日の株数×0.11円・最低110円・最大1100円。休日徴収・円未満丸め等は近似。権利手数料は有配の既存権利落ち日に100株55円を代理計上し、無配株主確定等は未反映。配当調整金も権利落ち日に代理入金するため実際の入金時期・税年・余力と異なる。受取率2通りは資料説明差への感応度で、どちらが実際の口座条件かを確定したものではない。',
        '現物S株は購入時の口座区分を維持し、分割後に株数が100株単位になっても日足確認後の翌寄付を継続する初回モデル。S株の当時の取扱や単元まとめを再現しない。',
        '資金・保有・税が連続して変わるため、受取率が高い方の最終資産が必ず高くなるとは限らない。配当の小さな差から購入の可否や保証金、後の銘柄選択が変わった影響も含む。両率を都合よく期間別に選ばない。',
        '固定対象の生存者バイアス、保有中の価格・出来高欠損や出来高0、期末の仮清算可否、配当日・受渡・費用の近似、同じ過去期間の繰返し探索を継承。現物やオルカンを上回る試算額が出ても将来の優位性を確立したとは扱わない。',
        '', '## 照合と保存','',
        '48ケースの現金・株数・貸付元本・原価・配当・管理費・金利・権利費用・税と還付・日次仮清算を原価格と別方式から再生。実際の購入シグナル・売却価格・翌売却可能日も照合。最適化前後の実入力40営業日の全9表完全一致を別保存。',
        'summary.csvが計算値、all_conditions.csvが費用・取引・現物差・品質を付けた48条件、ranking_with_baselines.csvが現物4とオルカン4を加えた56系列。annual_wealth.csvは196年次、monthly_returns.csvは2352月次。drawdown_periods.csvに回復期間、dividend_sensitivity.csvに受取率差。',
        'trade_comparison/、wealth_difference_bridge.csvは同一購入IDの対応と新規・見送り・共通の経済損益、税と清算費用を最終資産差へ接続。独立取引の損益差だけを借入効果と扱わない。',
        'cases/へ全原票、independent_accounting_checks.csv・held_quality_rows.csv・independent-review.jsonへ別会計照合、aggregation-review.jsonへ年次月次の再連結と資産差照合。code/・approval.json・run.json・completion.jsonに承認・入力とコード・完了証跡。別端末では参照する準備済み入力と現物基準原票も必要。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': run()
