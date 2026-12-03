"""開始承認済みの明示計画だけを実行する一般信用の研究用CLI。"""
from pathlib import Path
from dataclasses import asdict
import argparse
import json
import sys

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.prepare_general_margin import OUTPUT as PREPARATION,BASELINE,CACHE,PREVIOUS,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_and_swing_capital import PERIODS,save_case,benchmark_rows
from scripts.review_whole_share_comparison import read_table
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.and_swing import slice_actions
from stock_screener.whole_share_backtest import compile_context
from stock_screener.general_margin import GeneralMarginConfig,simulate_general_margin,MarginInputReviewRequired
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest


def validate_approval(plan):
    if plan.get('status')!='approved' or not plan.get('approval_call'):
        raise ValueError('本試算の開始承認がありません')
    factors=plan.get('dividend_factors')
    if not isinstance(factors,list) or not factors or len(set(factors))!=len(factors) or any(isinstance(x,bool) or x not in [.84685,1.] for x in factors):
        raise ValueError('受取率を84.685%／100%から明示してください')
    if plan.get('repayment_policy') not in ['candidate_deadlines','stop_unconfirmed']:
        raise ValueError('個別返済期限の扱いを明示してください')
    if plan.get('acknowledge_current_rules_proxy') is not True:
        raise ValueError('現在条件の過去適用・費用と配当日の近似を明示承認してください')
    return factors


def reconcile(result):
    """保存後の日次をイベント現金収支・時価と貸付債務から照合する。"""
    events=result['events']; cash=result['config']['initial_cash']; error=0.
    holdings=result['holdings']
    grouped={d:g for d,g in events.groupby('date')} if len(events) else {}
    groups={d:g for d,g in holdings.groupby('date')} if len(holdings) else {}
    for date,row in result['daily'].iterrows():
        flow=grouped.get(date)
        if flow is not None: cash+=flow.amount.sum()
        held=groups.get(date)
        value=float((held.quantity*held.mark).sum()) if held is not None else 0.
        debt=float(held.principal.sum()) if held is not None else 0.
        observed=cash+value-debt+row.refund_receivable-row.accrued_expenses
        error=max(error,abs(cash-row.cash),abs(observed-row.nav))
        if not np.allclose([cash,observed,row.nav-row.hypothetical_sale_cost-row.hypothetical_incremental_tax],
                           [row.cash,row.nav,row.liquidation_nav],rtol=1e-10,atol=1e-5):
            raise ArithmeticError('信用会計の日次接続が不一致')
    return error


def run(approval_file,output):
    plan=json.loads(approval_file.read_text(encoding='utf-8')); factors=validate_approval(plan)
    if output.exists(): raise ValueError('既存の作業先を上書きしません')
    if output.resolve()==REPO or REPO.resolve() not in output.resolve().parents:
        raise ValueError('作業先はプロジェクト内の新しいフォルダーにしてください')
    proof=json.loads((PREPARATION/'completion.json').read_text(encoding='utf-8'))
    if proof['status']!='preparation_complete_backtest_not_started': raise ValueError('準備状態が不一致')
    verify_files(PREPARATION,proof['hashes'])
    state=json.loads((PREPARATION/'run.json').read_text(encoding='utf-8'))
    verify_files(REPO,state['identity']['inputs']); verify_files(REPO,state['identity']['code'])
    output.mkdir(parents=True)
    write_json(output/'approval.json',plan)
    write_json(output/'run.json',dict(status='running',preparation=str(PREPARATION.relative_to(REPO)),
        preparation_sha256=digest(PREPARATION/'completion.json'),approval_sha256=digest(approval_file),
        runner_sha256=digest(Path(__file__)),cases=24*len(factors)))
    market,actions,full_days,nav=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    candidate=read_table(PREPARATION/'repayment_deadline_candidates.csv')
    deadlines={}; blocks={}
    if plan['repayment_policy']=='candidate_deadlines':
        for r in candidate.itertuples():
            date=pd.Timestamp(r.hypothetical_deadline); action=pd.Timestamp(r.action_date)
            if pd.isna(date): continue
            deadlines.setdefault(r.ticker,set()).add(date)
            blocks.setdefault(r.ticker,set()).update(full_days[(full_days>=date)&(full_days<=action)])
    rows=[]; benchmarks=[]
    for period,(start,end) in PERIODS.items():
        days=full_days[(full_days>=start)&(full_days<=end)]
        ctx=compile_context(market,flags,slice_actions(actions,full_days,days),days,ANTI_310)
        _,benchmark,_=benchmark_rows(period,days,nav,output); benchmarks.append(benchmark)
        for factor in factors:
            for mode in ['hybrid','credit_only']:
                for leverage in [1.,1.25,1.5]:
                    key=f'{period}--{mode}--{leverage}--div_{factor}'
                    cfg=GeneralMarginConfig(mode=mode,max_exposure=leverage,dividend_factor=factor)
                    directory=output/'cases'/key
                    try:
                        result=simulate_general_margin(ctx,cfg,repayment_deadlines=deadlines,entry_blocks=blocks)
                    except MarginInputReviewRequired as e:
                        directory.mkdir(parents=True)
                        write_json(directory/'blocked.json',dict(reason=str(e),config=asdict(cfg)))
                        rows.append(dict(case_id=key,period=period,mode=mode,max_exposure=leverage,
                            dividend_factor=factor,status='blocked_input_review',reason=str(e)))
                        continue
                    save_case(directory,result)
                    # CSVを読み戻し、インメモリー値だけの検証にしない。
                    saved={k:read_table(directory/f'{k}.csv',index=k=='daily') for k in ['events','daily','holdings']}
                    saved['config']=result['config']; error=reconcile(saved)
                    curve=result['daily'].liquidation_nav
                    years=(days[-1]-days[0]).days/365.2425
                    final=float(curve.iloc[-1]); positive=bool((curve>0).all())
                    rows.append(dict(case_id=key,period=period,mode=mode,max_exposure=leverage,dividend_factor=factor,
                        status=result['status'],liquidation_nav=final,
                        liquidation_cagr=(final/cfg.initial_cash)**(1/years)-1 if positive else np.nan,
                        max_drawdown=float((curve/curve.cummax()-1).min()),
                        observed_max_exposure=float((result['daily'].gross_exposure/result['daily'].nav).max()),
                        margin_calls=len(result['margin_calls']),purchases=int(result['events'].kind.eq('buy').sum()) if len(result['events']) else 0,
                        trades=len(result['trades']),max_accounting_error=error,
                        benchmark_final=float(benchmark['liquidation_nav']),
                        excess_yen=final-float(benchmark['liquidation_nav']),quality_status='現在制度の過去適用・参考値'))
                    write_json(directory/'completed.json',dict(status='accounting_checked',
                        hashes={p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.name!='completed.json'}))
                    print('完了',len(rows),'/',24*len(factors),key,round(final),flush=True)
    summary=pd.DataFrame(rows); summary.to_csv(output/'summary.csv',index=False,float_format='%.17g')
    pd.DataFrame(benchmarks).to_csv(output/'all_country_comparison.csv',index=False,float_format='%.17g')
    old=pd.read_csv(PREVIOUS/'all_conditions.csv'); old[old.setting_id.eq(ANTI_310)].to_csv(output/'cash_baselines.csv',index=False,float_format='%.17g')
    # 本試算後に原価格・費用・税と注文根拠の追加照合および日本語所見を行う。
    write_json(output/'calculation.json',dict(status='calculated_requires_final_review',cases=len(rows),
        blocked=int(summary.status.eq('blocked_input_review').sum())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--approval',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); run(args.approval,args.output)
