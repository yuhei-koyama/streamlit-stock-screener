#!/usr/bin/env python3
"""保存済み成績を年・月別の参照一覧として表示・保存する。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_exit_ef_comparison import verify_files,checked
from stock_screener.exploratory_data import digest

ACTUAL=REPO/'artifacts/early-atr-protection-20261119-01'
VIRTUAL=REPO/'artifacts/finite-capital-zero-fee-20261112-01'
CASE='lbr_anti_310_adaptation_v1-B-baseline'


def period_returns(nav,initial,frequency):
    values=nav.resample(frequency).last()
    bases=values.shift(1)
    bases.iloc[0]=initial
    return values/bases-1


def markdown_months(lines,title,first,second,label_first,label_second):
    lines.extend([f'## {title}',''])
    for year in first.index.year.unique():
        lines.extend([f'### {year}年','',f'|月|{label_first}|{label_second}|','|---|---:|---:|'])
        for date,value in first[first.index.year==year].items():
            lines.append(f'|{date.month}月|{value:.2%}|{second.loc[date]:.2%}|')
        lines.append('')


def run(output):
    output=Path(output).resolve()
    if output.exists():
        raise ValueError('保存先が存在します。新しい保存先が必要です')
    proof=json.loads((ACTUAL/'completion.json').read_text(encoding='utf-8'))
    names=['all_conditions.csv','annual_wealth.csv',str(Path('daily_liquidation')/(CASE+'.csv'))]
    verify_files(ACTUAL,{name:proof['hashes'][name] for name in names})
    curve_file=ACTUAL/'daily_liquidation'/f'{CASE}.csv'
    curve=pd.read_csv(curve_file,index_col=0,parse_dates=True,float_precision='round_trip').nav
    fund_file=REPO/'artifacts/whole-share-million-20261117-03/all_country_daily.csv'
    fund=pd.read_csv(fund_file,index_col=0,parse_dates=True,float_precision='round_trip').nav
    if not curve.index.equals(fund.index):
        raise ValueError('株式と投信の営業日が不一致です')
    annual_stock=period_returns(curve,1_000_000,'YE')
    annual_fund=period_returns(fund,1_000_000,'YE')
    month_stock=period_returns(curve,1_000_000,'ME')
    month_fund=period_returns(fund,1_000_000,'ME')
    saved=pd.read_csv(ACTUAL/'annual_wealth.csv',float_precision='round_trip')
    for key,annual,monthly in [(CASE,annual_stock,month_stock),('all_country',annual_fund,month_fund)]:
        reference=saved[saved.case_id.eq(key)].sort_values('year')
        checked(annual.to_numpy(),reference.annual_return.to_numpy())
        checked((1+monthly).groupby(monthly.index.year).prod().to_numpy()-1,annual.to_numpy())
    current_annual=pd.DataFrame(dict(year=annual_stock.index.year,stock_return=annual_stock.values,
        all_country_return=annual_fund.values,stock_year_end=curve.resample('YE').last().values,
        all_country_year_end=fund.resample('YE').last().values))
    current_month=pd.DataFrame(dict(year=month_stock.index.year,month=month_stock.index.month,
        stock_return=month_stock.values,all_country_return=month_fund.values))
    old_summary_file=VIRTUAL/'primary-analysis-01/summary.csv'
    old_summary=pd.read_csv(old_summary_file,float_precision='round_trip')
    old=old_summary[old_summary.period.eq('2016_2020')&old_summary.asset_class.eq('stock')]
    best=old.sort_values('cagr',ascending=False).iloc[0]
    choices=[('現在首位と同じ入口出口','lbr_anti_310_adaptation_v1','B',.08),
             ('2016〜2020年の最高条件',best.strategy_id,best.exit_policy,float(best.initial_stop))]
    histories=[]
    periods=[]
    months=[]
    sources=[curve_file,fund_file,ACTUAL/'annual_wealth.csv',ACTUAL/'all_conditions.csv',ACTUAL/'completion.json',old_summary_file]
    old_series=[]
    for name,strategy,policy,stop in choices:
        folder=VIRTUAL/'primary-run-01/2016_2020/stock'/strategy/f'{policy}_stop_{stop:.2f}'
        daily_file=folder/'daily.csv'
        daily=pd.read_csv(daily_file,index_col=0,parse_dates=True,float_precision='round_trip').nav
        annual=period_returns(daily,10_000_000,'YE')
        monthly=period_returns(daily,10_000_000,'ME')
        for filename,computed in [('annual_returns.csv',annual),('monthly_returns.csv',monthly)]:
            source=folder/filename
            stored=pd.read_csv(source,index_col=0,parse_dates=True,float_precision='round_trip').nav
            checked(computed.to_numpy(),stored.to_numpy())
            sources.append(source)
        histories.extend(dict(condition=name,year=date.year,total_return=value) for date,value in annual.items())
        months.extend(dict(condition=name,year=date.year,month=date.month,total_return=value) for date,value in monthly.items())
        old_series.append(monthly)
        for period,last in [('2016〜2020全体',daily.index[-1]),('設定前部分',pd.Timestamp('2018-10-30'))]:
            subset=daily.loc[:last]
            years=(subset.index[-1]-subset.index[0]).days/365.2425
            periods.append(dict(condition=name,strategy=strategy,exit_policy=policy,initial_stop=stop,
                period=period,start=str(subset.index[0].date()),end=str(subset.index[-1].date()),
                total_return=subset.iloc[-1]/10_000_000-1,cagr=(subset.iloc[-1]/10_000_000)**(1/years)-1))
        sources.extend([daily_file,folder/'config.json',folder/'metrics.json'])
    lines=['# 年別・月別の保存成績参照','','新規バックテストを行わず、保存済みの日次評価・年別・月別成績から参照表を作成した。代表は現在の100万円評価で資産額首位のAnti 3/10適応版・出口B・初期損切り8%。','',
        '## 次の検証方向','',
        '両方を追求するが、次は入口と銘柄選択・候補順位付けを優先する。287条件まで出口を広げても今回の試算額ではオルカン超過0件だった。別の6入口の固定期限診断も21/63/126/252営業日の平均でオルカンを下回った。出口Bを共通基準として入口と銘柄選択の効果を検証し、有望候補で出口の組合せを確認する。これらは保存済み検証からの推論。','',
        '## オルカン設定前を含む過去の検証','',
        'オルカン設定日は2018年10月31日。従来の2016〜2020年検証は設定前後を含む。以下は初期1,000万円・1回10万円の仮想端数株・税引前の結果。現在の初期100万円・100株／S株・課税後とは計算条件が異なる。','',
        '|条件|期間|累積損益率|年率|','|---|---|---:|---:|']
    for row in periods:
        lines.append(f'|{row["condition"]}|{row["start"]}〜{row["end"]}|{row["total_return"]:.2%}|{row["cagr"]:.2%}|')
    lines.extend(['','## 過去の年別・税引前','','|年|Anti 3/10・B・8%|Anti 7/4/10・B・10%|','|---|---:|---:|'])
    historical=pd.DataFrame(histories).pivot(index='year',columns='condition',values='total_return')
    for year,row in historical.iterrows():
        lines.append(f'|{year}|{row[choices[0][0]]:.2%}|{row[choices[1][0]]:.2%}|')
    lines.extend(['','## 現在の条件の年別・課税後清算評価','','2019〜2025年・初期100万円・1銘柄10万円上限・100株／S株、手数料0%・スリッページ0.05%。各日の全売却費用と清算税を反映した評価額の変化率。オルカンは同額非課税相当。2019年は1月4日開始。年ごとに現金へ戻して再投資する運用は行っていない。','',
        '|年|株式リターン|オルカン|株式年末資産|オルカン年末資産|','|---|---:|---:|---:|---:|'])
    for row in current_annual.itertuples():
        lines.append(f'|{row.year}|{row.stock_return:.2%}|{row.all_country_return:.2%}|{row.stock_year_end:,.0f}円|{row.all_country_year_end:,.0f}円|')
    markdown_months(lines,'現在の月別・課税後清算評価',month_stock,month_fund,'株式','オルカン')
    markdown_months(lines,'過去の月別・税引前',old_series[0],old_series[1],'Anti 3/10・B8','Anti 7/4/10・B10')
    lines.extend(['## 解釈上の注意','',
        '月別は前月末評価額からの増減率。初月は各検証の初期資金を基準とし、初月・初年は開始日以降の成績。月別を複利で連結して年別との一致を確認した。表示は小数2桁へ丸める。',
        '保存済みの価格欠損・出来高0、配当入金日・S株約定・端株精算の近似、固定一覧の生存者バイアスと多数条件からの選択を引き継ぐ。過去期間と現在期間を1本の連続運用として接続しない。','',
        '設定日の出典は三菱UFJ銀行のファンド案内。https://fs.bk.mufg.jp/webasp/mufg/fund/detail/m00355920.html'])
    output.mkdir(parents=True)
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    current_annual.to_csv(output/'annual-current.csv',index=False,float_format='%.17g')
    current_month.to_csv(output/'monthly-current.csv',index=False,float_format='%.17g')
    pd.DataFrame(histories).to_csv(output/'annual-historical.csv',index=False,float_format='%.17g')
    pd.DataFrame(months).to_csv(output/'monthly-historical.csv',index=False,float_format='%.17g')
    pd.DataFrame(periods).to_csv(output/'period-summary.csv',index=False,float_format='%.17g')
    (output/'summarize_period_performance.py').write_bytes(Path(__file__).read_bytes())
    record=dict(reference_only=True,current_case=CASE,monthly_year_compounding_verified=True,
        saved_historical_tables_verified=True,sources={str(p.relative_to(REPO)):digest(p) for p in sources},
        created_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    record['hashes']={p.name:digest(p) for p in output.iterdir() if p.is_file()}
    (output/'completion.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    verify_files(output,record['hashes'])
    print(current_annual.to_string(index=False))
    print(output/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    run(parser.parse_args().output)
