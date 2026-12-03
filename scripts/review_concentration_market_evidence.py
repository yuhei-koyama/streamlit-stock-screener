"""根拠解析の保存表・資産接続・別方式DD・月次期間を照合する。"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.analyze_concentration_market_evidence import SOURCE,OUTPUT,SELECTED,write_json
from scripts.run_exit_ef_comparison import verify_files
from scripts.evaluate_whole_share_conditions import checked
from scripts.review_whole_share_comparison import read_table
from stock_screener.exploratory_data import digest


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    verify_files(REPO,state['identity']['inputs']); verify_files(REPO,state['identity']['code'])
    verify_files(OUTPUT/'code',state['identity']['code'])
    risks=pd.read_csv(OUTPUT/'risk_metrics.csv',float_precision='round_trip')
    episodes=read_table(OUTPUT/'drawdown_periods.csv')
    source=pd.read_csv(SOURCE/'all_conditions.csv',float_precision='round_trip')
    checks=[]
    for row in risks.itertuples():
        case_id=row.period+'--'+row.setting_id
        path=SOURCE/'benchmarks'/f'{row.period}.csv' if row.setting_id=='all_country' else SOURCE/'daily_liquidation'/f'{case_id}.csv'
        nav=read_table(path,index=True).nav
        # 独立したループで過去最高値とDDを再構成。
        peak=-np.inf; values=[]
        for value in nav:
            peak=max(peak,float(value)); values.append(value/peak-1)
        checked([min(values),np.mean(values),np.sqrt(np.mean(np.square(values)))],
                [row.max_drawdown,row.average_drawdown,row.ulcer_index])
        es=episodes[episodes.case_id.eq(case_id)]
        for e in es.itertuples():
            start=pd.Timestamp(e.peak_date); end=pd.Timestamp(e.end_date)
            checked(nav.index.get_loc(end)-nav.index.get_loc(start),e.trading_sessions)
            if bool(e.recovered) and nav.loc[end]<nav.loc[start]-1e-6:
                raise ArithmeticError('未回復なのに回復扱い')
        if row.setting_id!='all_country':
            old=source[source.case_id.eq(case_id)].iloc[0]
            checked(row.max_drawdown,old.liquidation_max_drawdown)
        checks.append(dict(case_id=case_id,drawdown=True,duration=True))
    bridge=pd.read_csv(OUTPUT/'wealth_difference_bridge.csv',float_precision='round_trip')
    for (period,sid),g in bridge.groupby(['period','setting_id']):
        a=source[source.period.eq(period)&source.setting_id.eq(sid)].iloc[0]
        b=source[source.period.eq(period)&source.setting_id.eq('baseline')].iloc[0]
        checked(g.change.sum(),a.liquidation_nav-b.liquidation_nav)
    detail=pd.read_csv(OUTPUT/'trade_differences.csv',float_precision='round_trip')
    for filename in ['stock_differences','entry_year_differences','entry_phase_differences']:
        groups=pd.read_csv(OUTPUT/f'{filename}.csv',float_precision='round_trip')
        checked(groups.groupby(['period','setting_id']).difference.sum(),
                detail.groupby(['period','setting_id']).difference.sum())
    windows=read_table(OUTPUT/'rolling_windows.csv')
    for row in windows.itertuples():
        nav=read_table(SOURCE/'daily_liquidation'/f'2019_2025--{row.setting_id}.csv',index=True).nav
        first,last=pd.Timestamp(row.start),pd.Timestamp(row.end)
        months=(last.year-first.year)*12+last.month-first.month
        if months!=row.horizon_months: raise ArithmeticError('12/24か月差ではありません')
        checked(row.total_return,nav.loc[last]/nav.loc[first]-1)
    counts=windows.groupby(['setting_id','horizon_months']).size()
    if not all(counts.loc[s,12]==72 and counts.loc[s,24]==60 for s in SELECTED):
        raise ArithmeticError('重複窓の件数不一致')
    pd.DataFrame(checks).to_csv(OUTPUT/'risk_checks.csv',index=False)
    write_json(OUTPUT/'review.json',dict(status='passed',risk_series=len(risks),wealth_bridges=8,
        rolling_windows=len(windows),independent_drawdown_formula=True,
        source_hashes=True,new_backtests=0,new_downloads=0))
    state['status']='completed_and_reviewed'; write_json(OUTPUT/'run.json',state)
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',
        hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name!='completion.json'}))
    print('16リスク系列・8資産差接続・396重複窓の照合完了。')


if __name__=='__main__': run()
