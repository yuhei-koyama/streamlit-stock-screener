"""期間別54原票の注文照合と、全100株式・4基準系列の集計再確認。"""
import ast
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_fixed_profit_periods import OUTPUT,FULL,PREVIOUS
from scripts.review_fixed_profit_capital import review
from stock_screener.exploratory_data import digest


def check(actual,expected,label):
    if not np.allclose(actual,expected,rtol=1e-10,atol=1e-6,equal_nan=True):
        raise AssertionError(label)


def run(output=OUTPUT):
    started = time.perf_counter()
    state = json.loads((output/'run.json').read_text(encoding='utf-8'))
    frozen = output/'code/scripts/run_fixed_profit_periods.py'
    current = REPO/'scripts/run_fixed_profit_periods.py'
    def functions(path):
        return {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(path.read_text(encoding='utf-8')).body
                if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))}
    a,b = functions(frozen),functions(current)
    for name in ('run','write_report','write_json'):
        if a[name]!=b[name]:
            raise AssertionError('計算・集計関数が実行後に変更されています '+name)
    # 計算完了後、再開時のJSON型比較だけを保守修正した現行版を別途記録する。
    maintenance = output/'maintenance-code'
    for source in [current,REPO/'tests/test_fixed_profit_periods.py']:
        target = maintenance/source.relative_to(REPO)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    maintenance_info = dict(reason='保存後のtuple/listの型差をJSON正規化で防ぐ。売買・集計関数は不変。',
        frozen_driver_sha256=digest(frozen),current_driver_sha256=digest(current),
        unchanged_financial_functions=['run','write_report','write_json'])
    (output/'initialization_maintenance.json').write_text(json.dumps(maintenance_info,ensure_ascii=False,indent=2),encoding='utf-8')
    review(output,include_supplement=False,software_tests=77)
    new = pd.read_csv(output/'all_conditions.csv',float_precision='round_trip')
    fixed = pd.read_csv(output/'fixed_all_periods.csv',float_precision='round_trip')
    comparison = pd.read_csv(output/'comparison_with_existing.csv',float_precision='round_trip')
    ranking = pd.read_csv(output/'ranking_with_all_country.csv',float_precision='round_trip')
    robust = pd.read_csv(output/'robustness.csv',float_precision='round_trip')
    annual = pd.read_csv(output/'annual_wealth.csv',float_precision='round_trip')
    monthly = pd.read_csv(output/'monthly_with_all_country.csv',float_precision='round_trip')
    if (len(new),len(fixed),len(comparison),len(ranking),len(annual),len(monthly))!=(54,72,100,104,364,4368):
        raise AssertionError('新規・再利用・年次月次の件数不一致')
    if comparison.duplicated(['period','setting_id']).any() or annual.duplicated(['period','setting_id','year']).any():
        raise AssertionError('期間別の同じ設定が重複しています')
    bench = ranking[ranking.setting_id.eq('all_country')].set_index('period')
    merged = fixed.merge(bench[['liquidation_nav','liquidation_cagr']],left_on='period',right_index=True,suffixes=('','_fund'))
    check(merged.excess_yen,merged.liquidation_nav-merged.liquidation_nav_fund,'オルカンとの差')
    if not np.array_equal(merged.beats_all_country,merged.liquidation_nav.gt(merged.liquidation_nav_fund)):
        raise AssertionError('超過判定不一致')
    for row in robust.to_dict('records'):
        group = merged[merged.setting_id.eq(row['setting_id'])]
        sub = group[group.period.ne('2019_2025')]
        check(row['subperiod_wins'],sub.beats_all_country.sum(),'3期間の超過数')
        check(row['worst_subperiod_cagr_excess'],(sub.liquidation_cagr-sub.liquidation_cagr_fund).min(),'最悪期間の年率差')
    for source,table in [(FULL,fixed[fixed.period.eq('2019_2025')]),
                         (PREVIOUS,comparison[comparison.is_fixed_profit.eq(False)])]:
        prior = pd.read_csv(source/'all_conditions.csv',float_precision='round_trip')
        checked = table.merge(prior,on=['period','setting_id'],suffixes=('','_source'),validate='one_to_one')
        if len(checked)!=len(table):
            raise AssertionError('既存ケースの対応欠落')
        for col in ['liquidation_nav','liquidation_cagr','liquidation_max_drawdown','average_invested_ratio']:
            check(checked[col],checked[col+'_source'],'保存済み値の一致 '+col)
    reset_count=0
    for row in new.to_dict('records'):
        source = REPO/row['source']
        config = json.loads((source/'config.json').read_text(encoding='utf-8'))
        first = pd.read_csv(source/'daily.csv',nrows=1)
        check(first[['cash','market_value','receivables','tax_liability','positions']].iloc[0],
              [1_000_000,0,0,0,0],'区間初期状態のリセット')
        if str(pd.Timestamp(first.date.iloc[0]).date())!=config['start']:
            raise AssertionError('区間初日の不一致')
        reset_count += 1
    for row in ranking.to_dict('records'):
        key = annual.period.eq(row['period'])&annual.setting_id.eq(row['setting_id'])
        mkey = monthly.period.eq(row['period'])&monthly.setting_id.eq(row['setting_id'])
        check((1+annual.loc[key,'annual_return']).prod(),row['liquidation_nav']/1_000_000,'104系列の年次連結')
        check((1+monthly.loc[mkey,'monthly_return']).prod(),row['liquidation_nav']/1_000_000,'104系列の月次連結')
    for name,value in state['identity']['inputs'].items():
        if digest(REPO/name)!=value:
            raise AssertionError('計算中に元入力が変わっています')
    info = dict(status='passed',new_cases=54,fixed_cases=72,stock_cases=100,benchmark_cases=4,
        reset_checks=reset_count,annual_monthly_curve_checks=208,reused_cases_checked=46,
        financial_function_ast_unchanged=True,software_tests=77,total_review_seconds=time.perf_counter()-started)
    (output/'comparison_checks.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    target = output/'review-code/scripts/review_fixed_profit_periods.py'
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(Path(__file__),target)
    proof = json.loads((output/'completion.json').read_text(encoding='utf-8'))
    proof['comparison_review'] = info
    proof['hashes'] = {str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}
    (output/'completion.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False))


if __name__=='__main__':
    run()
