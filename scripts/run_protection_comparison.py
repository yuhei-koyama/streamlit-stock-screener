#!/usr/bin/env python3
"""承認済み早い建値保護56・ATR追随56を試算し既存175条件と比較する。"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_exit_ef_comparison import (BASELINE,SOURCE,STRATEGIES,configuration,load_case,
                                           analyze_case,verify_files,checked)
from scripts.run_exit_setting_search import label as previous_label
from scripts.evaluate_whole_share_conditions import curve_metrics
from scripts.run_after_tax_search import read_pickle,save_pickle
from scripts.run_whole_share_comparison import dependencies
from scripts.run_finite_capital_backtest import write_json
from scripts.review_whole_share_comparison import read_table
from stock_screener.exploratory_data import digest
from stock_screener.whole_share_backtest import compile_context,compile_trailing_atr,run_whole_share_backtest
from stock_screener.protection_diagnostics import activation_diagnostics,matched_effects,post_exit_paths
from stock_screener.screening_workspace import NAMES

PREVIOUS=REPO/'artifacts/exit-setting-search-20261118-01'


def plan():
    cases=[]
    for strategy in STRATEGIES:
        for trigger in (0.,.005,.01,.02):
            for floor in ('entry','cost'):
                variant=f'rise_{int(round(trigger*10000)):03d}_{floor}'
                cases.append(dict(case_id=f'{strategy}-H-{variant}',strategy=strategy,exit_policy='H',variant=variant,
                    settings=dict(early_trigger=trigger,early_floor=floor),baseline_policy='B'))
        for trigger in (.04,.08):
            for multiple in (2.,3.):
                for with_b in (False,True):
                    variant=f'rise_{int(trigger*100):02d}_atr_{int(multiple)}_b_{int(with_b)}'
                    cases.append(dict(case_id=f'{strategy}-I-{variant}',strategy=strategy,exit_policy='I',variant=variant,
                        settings=dict(atr_trailing_trigger=trigger,atr_trailing_multiple=multiple,atr_trailing_with_b=with_b),
                        baseline_policy='B' if with_b else 'A'))
    if len(cases)!=112 or len({c['case_id'] for c in cases})!=112:
        raise ArithmeticError('新規112条件の構成が不一致です')
    return cases


def initialize(output,cases):
    previous_proof=json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'))
    if previous_proof['cases']!=175 or not previous_proof['final_review_completed']:
        raise ValueError('参照175条件の照合が未完了です')
    verify_files(PREVIOUS,previous_proof['hashes'])
    inputs=json.loads((PREVIOUS/'input_hashes.json').read_text(encoding='utf-8'))
    verify_files(REPO,inputs)
    sources=inputs | {str((PREVIOUS/name).relative_to(REPO)):digest(PREVIOUS/name) for name in
        ['completion.json','all_conditions.csv','annual_wealth.csv','drawdown_periods.csv','accounting_checks.csv']}
    files=[Path(__file__),REPO/'scripts/run_exit_ef_comparison.py',REPO/'scripts/run_exit_setting_search.py',
        REPO/'scripts/evaluate_whole_share_conditions.py',REPO/'scripts/review_whole_share_comparison.py',
        REPO/'docs/specs/early-atr-protection-v1.md',REPO/'tests/test_early_atr_protection.py',
        REPO/'tests/test_protection_diagnostics.py']
    code=dependencies() | {str(p.relative_to(REPO)):digest(p) for p in files}
    identity=dict(code=code,sources=sources,plan=cases,settings=asdict(configuration()),
                  runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))
    output.mkdir(parents=True,exist_ok=True)
    state=dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    if (output/'run.json').exists():
        old=json.loads((output/'run.json').read_text(encoding='utf-8'))
        if old['identity']!=identity:
            raise ValueError('入力・コード・設定が異なります。新しい保存先が必要です')
        state['started_at']=old['started_at']
    for name in code:
        target=output/'code'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/name,target)
    write_json(output/'run.json',state)
    write_json(output/'plan.json',cases)
    write_json(output/'approval.json',dict(call='call_0202c650195745ddb7f79acc6dd40c55',date='2026-11-19',
        answer='両方式112条件の追加検証・保存を承認する',new_cases=112,reused_cases=175,
        specification='docs/specs/early-atr-protection-v1.md'))
    return state


def label(row):
    if row.exit_policy=='H':
        trigger='微上昇' if row.early_trigger==0 else f'+{row.early_trigger:.1%}'
        floor='購入価格' if row.early_floor=='entry' else '費用込み建値'
        return f'{NAMES[row.strategy]}・H {trigger}で{floor}保護'
    if row.exit_policy=='I':
        with_b='あり' if row.atr_trailing_with_b else 'なし'
        return f'{NAMES[row.strategy]}・I 発動{row.atr_trailing_trigger:.0%}・ATR{row.atr_trailing_multiple:g}倍・B併用{with_b}'
    return previous_label(row)


def validate_config(config,case):
    expected=asdict(configuration(**case['settings']))
    common=['start','end','initial_cash','purchase_budget','commission','slippage','initial_stop',
        'ratchet_reference_stop','calendar_policy','tax_rate','allocation','max_positions','atr_multiple',
        'rebalance_monthly','time_exit_enabled']
    for key in common+list(case['settings']):
        if config.get(key)!=expected[key]:
            raise ValueError(f'設定が不一致です {case["case_id"]} {key}')
    if config['strategy']!=case['strategy'] or config['exit_policy']!=case['exit_policy']:
        raise ValueError('入口・出口IDが不一致です')


def report(output,summary,ranking,diagnostics):
    lines=['# 早い建値保護とATR追随の比較','','2019〜2025年、普通株3,641銘柄・全7入口。初期100万円・1銘柄10万円・100株／S株、初期損切り8%、手数料0%・スリッページ0.05%。株式は課税後清算額、オルカンは同額非課税相当。','',
        '新規H56条件とI56条件、保存済み175条件の計287条件を比較した。HはBの売却条件を継承し、終値が微上昇／+0.5%／+1%／+2%で購入価格または費用込み建値を保護する。Iは利益4%／8%到達後、最高終値からATR14の2倍／3倍へ追随し、費用込み建値を下限とする。IのB併用あり／なしを比較した。','',
        '当日の適用済み注文を先に処理し、引け判定による更新を翌営業日から適用する。S株は水準到達を確認して翌売却可能営業日の寄付で売却する。ATR準備不足時は既存ストップを維持し記録する。配当支払日・S株の過去の約定と取扱可否・端株精算に近似を含む。損失繰越と他口座取引は省略する。','',
        f'全287条件の試算額でオルカン超過は{int(summary.beats_all_country.sum())}件、新規112条件では{int(summary.loc[~summary.reused,"beats_all_country"].sum())}件。価格経路・期末売却等を確認可能な設定は{int(summary.price_comparable.sum())}件。','',
        '## 課税後清算額の上位','','|順位|条件|期末資産|年率|清算最大DD|品質|','|---:|---|---:|---:|---:|---|']
    for row in ranking.head(25).itertuples():
        lines.append(f'|{row.wealth_rank}|{label(row)}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|{row.quality_status}|')
    lines+=['','## 新規条件の保護後売却と損益診断','',
        'activation_summary.csvに保護発動後1／3／5営業日以内の売却率とストップ売却率、観測可能な分母、期末保有数を保存した。保護発動は条件が有効化された日とし、Bのストップが既に高く実際の水準が変わらなかった件数も明細に残した。','',
        'matched_summary.csvとmatched_trades.csv.gzに、同じ購入日の対応取引をH対B、IのB併用あり対B、Iの併用なし対Aで比較した。基準より早い売却で回避した基準損失と、減少した基準利益を10万円換算で示す。配当・費用後、譲渡税配賦前の独立した振り返りであり、資金回転・課税を含む運用改善額は全体の清算評価で確認する。','',
        'post_exit_paths.csv.gzは保護後ストップ売却から20営業日後まで保有を続けた1株相当の参考リターン。分割・配当源泉税を反映し、譲渡税・端株整数精算・再投資を省略する。将来の価格は実際の判定には使わない。期間不足と価格・出来高欠損は品質区分へ記録した。','',
        '## 保存先と制約','',
        '- all_conditions.csvに287設定、ranking_with_all_country.csvにオルカン込み288行の資産・最大DD・収益下落比順位。',
        '- BY_ENTRY.mdに入口ごとの全設定。annual_wealth.csvに年別資産・リターン、daily_liquidation/に日次清算評価、drawdown_periods.csvに下落期間。',
        '- cases/に新規112条件の原票、各source列に保存済み175条件を含む原票参照先。diagnostics/に各条件の保護・対応・売却後価格明細。',
        '- accounting_checks.csvに会計照合、atr-input.jsonとtrailing_atr.pickleにATR入力と同一性、run.json・approval.json・plan.json・code/・completion.jsonに承認と完了証跡。','',
        '既存の価格欠損・出来高0、生存者バイアスと同期間の繰り返し探索を引き継ぐ。価格品質区分を伴う参考値として扱い、有望候補は条件を固定した後の新期間で確認する。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=['# 入口ごとの287条件比較','']
    for strategy,group in summary.groupby('strategy',sort=False):
        lines += [f'## {NAMES[strategy]}','','|条件|期末資産|年率|最大DD|','|---|---:|---:|---:|']
        for row in group.sort_values('liquidation_nav',ascending=False).itertuples():
            lines.append(f'|{label(row).split("・",1)[1]}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|')
        lines.append('')
    (output/'BY_ENTRY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output):
    started=time.perf_counter()
    output=Path(output).resolve()
    cases=plan()
    state=initialize(output,cases)
    sources=state['identity']['sources'].copy()
    try:
        market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle')
        fund=read_table(BASELINE/'all_country_daily.csv',index=True).nav
        if len(market)!=3641 or not fund.index.equals(days):
            raise ValueError('対象・営業日が不一致です')
        checked(fund,nav/nav.iloc[0]*1_000_000)
        atr_file=output/'trailing_atr.pickle'
        if not atr_file.exists():
            save_pickle(atr_file,compile_trailing_atr(market,actions,days))
        atr=read_pickle(atr_file)
        write_json(output/'atr-input.json',dict(period=14,method='Wilder',price_basis='past_split_connected_nominal',
            source_nominal_sha256=digest(BASELINE/'nominal.pickle'),cache_sha256=digest(atr_file),
            stocks=len(atr),not_ready_rows=int(sum(np.isnan(v).sum() for v in atr.values()))))
        sources[str(atr_file.relative_to(REPO))]=digest(atr_file)
        previous=pd.read_csv(PREVIOUS/'all_conditions.csv',float_precision='round_trip')
        previous['reused']=True
        rows=previous.to_dict('records')
        annual=pd.read_csv(PREVIOUS/'annual_wealth.csv',float_precision='round_trip').to_dict('records')
        downs=[read_table(PREVIOUS/'drawdown_periods.csv')]
        checks=pd.read_csv(PREVIOUS/'accounting_checks.csv').assign(reused=True).to_dict('records')
        curves=output/'daily_liquidation'
        curves.mkdir(exist_ok=True)
        for file in (PREVIOUS/'daily_liquidation').glob('*.csv'):
            shutil.copyfile(file,curves/file.name)
        activation_rows=[]
        matched_rows=[]
        activation_details=[]
        matched_details=[]
        future_details=[]
        for strategy in STRATEGIES:
            flags=read_pickle(SOURCE/'cache'/f'baseline-2019_2025-{strategy}.pickle')
            if set(flags)!=set(market) or any(not f.strategy_id.eq(strategy).all() for f in flags.values()):
                raise ValueError('入口の対象・IDが不一致です')
            context=compile_context(market,flags,actions,days,strategy)
            context.trailing_atr=atr
            del flags
            bases={p:load_case(REPO/previous.loc[previous.strategy.eq(strategy)&previous.exit_policy.eq(p),'source'].iloc[0]) for p in ('A','B')}
            for case in [c for c in cases if c['strategy']==strategy]:
                case_id=case['case_id']
                path=output/'cases'/case_id
                proof_path=path/'completed.json'
                if proof_path.exists():
                    verify_files(path,json.loads(proof_path.read_text(encoding='utf-8'))['hashes'])
                else:
                    result=run_whole_share_backtest(context,configuration(**case['settings']),case['exit_policy'])
                    path.mkdir(parents=True,exist_ok=True)
                    for name,value in result.items():
                        if isinstance(value,pd.DataFrame):
                            value.to_csv(path/f'{name}.csv',index=name=='daily',float_format='%.17g')
                        else:
                            write_json(path/f'{name}.json',value)
                    del result
                result=load_case(path)
                validate_config(result['config'],case)
                row,years,down,check=analyze_case(output,case_id,strategy,case['exit_policy'],case['variant'],result,context,path,False)
                row.update(case['settings'])
                row['baseline_policy']=case['baseline_policy']
                row['atr_unavailable_events']=int(result['quality_impacts'].reason.eq('trailing_atr_unavailable').sum()) if len(result['quality_impacts']) else 0
                activated,activation=activation_diagnostics(result,days)
                paired,matched=matched_effects(result,bases[case['baseline_policy']],days[-1])
                future=post_exit_paths(result,context)
                activation_rows.append(dict(case_id=case_id,**activation))
                matched_rows.append(dict(case_id=case_id,**matched))
                detail=output/'diagnostics'/case_id
                detail.mkdir(parents=True,exist_ok=True)
                for name,frame,collection in [('activations',activated,activation_details),('matched_trades',paired,matched_details),('post_exit_paths',future,future_details)]:
                    frame.insert(0,'case_id',case_id)
                    frame.to_csv(detail/f'{name}.csv.gz',index=False,float_format='%.17g')
                    collection.append(frame)
                write_json(path/'verification.json',check)
                write_json(proof_path,dict(hashes={p.name:digest(p) for p in path.iterdir() if p.name!='completed.json'}))
                sources[str(proof_path.relative_to(REPO))]=digest(proof_path)
                rows.append(row)
                annual.extend(years)
                checks.append(check)
                if len(down):
                    downs.append(down)
                state['completed_new_cases']=len(activation_rows)
                write_json(output/'run.json',state)
                print(f'{len(activation_rows)}/112 {case_id} {row["liquidation_nav"]:,.0f}円 照合完了',flush=True)
                del result
            del context,bases
            gc.collect()
        summary=pd.DataFrame(rows)
        if len(summary)!=287 or summary.case_id.duplicated().any() or summary.reused.sum()!=175:
            raise ArithmeticError('287条件の件数が不一致です')
        summary['benchmark_final']=float(fund.iloc[-1])
        summary['excess_yen']=summary.liquidation_nav-fund.iloc[-1]
        summary['beats_all_country']=summary.excess_yen>0
        summary.sort_values('liquidation_nav',ascending=False,inplace=True)
        summary.to_csv(output/'all_conditions.csv',index=False,float_format='%.17g')
        risk=curve_metrics(fund,1_000_000)
        benchmark=dict(case_id='all_country',strategy='all_country',exit_policy='',liquidation_nav=float(fund.iloc[-1]),
            liquidation_cagr=risk['cagr'],liquidation_max_drawdown=risk['max_drawdown'],liquidation_score=risk['score'],
            excess_yen=0.,quality_status='同額非課税相当',price_comparable=True)
        ranking=pd.concat([summary,pd.DataFrame([benchmark])],ignore_index=True)
        for name,field in [('wealth_rank','liquidation_nav'),('drawdown_rank','liquidation_max_drawdown'),('score_rank','liquidation_score')]:
            ranking[name]=ranking[field].rank(ascending=False,method='min').astype(int)
        ranking.sort_values('wealth_rank',inplace=True)
        ranking.to_csv(output/'ranking_with_all_country.csv',index=False,float_format='%.17g')
        activations=pd.DataFrame(activation_rows)
        matched=pd.DataFrame(matched_rows)
        activations.to_csv(output/'activation_summary.csv',index=False,float_format='%.17g')
        matched.to_csv(output/'matched_summary.csv',index=False,float_format='%.17g')
        for name,frames in [('activations',activation_details),('matched_trades',matched_details),('post_exit_paths',future_details)]:
            pd.concat(frames,ignore_index=True).to_csv(output/f'{name}.csv.gz',index=False,float_format='%.17g')
        pd.DataFrame(annual).to_csv(output/'annual_wealth.csv',index=False,float_format='%.17g')
        pd.concat(downs,ignore_index=True).to_csv(output/'drawdown_periods.csv',index=False,float_format='%.17g')
        pd.DataFrame(checks).to_csv(output/'accounting_checks.csv',index=False)
        report(output,summary,ranking,activations)
        verify_files(REPO,state['identity']['code'])
        verify_files(REPO,sources)
        write_json(output/'input_hashes.json',sources)
        state.update(status='completed',elapsed_seconds=time.perf_counter()-started,completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(output/'run.json',state)
        write_json(output/'completion.json',dict(cases=287,new_cases=112,reused_cases=175,verified_cases=len(checks),
            all_beaters=int(summary.beats_all_country.sum()),new_beaters=int(summary.loc[~summary.reused,'beats_all_country'].sum()),
            price_comparable=int(summary.price_comparable.sum()),benchmark_final=float(fund.iloc[-1]),
            best_new=summary[~summary.reused].iloc[0].to_dict(),elapsed_seconds=state['elapsed_seconds'],
            hashes={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}))
        print(f'287条件の比較・保存完了 {state["elapsed_seconds"]:.1f}秒',flush=True)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        write_json(output/'run.json',state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    run(parser.parse_args().output)
