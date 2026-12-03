#!/usr/bin/env python3
"""承認済み出口探索112条件と保存済み63条件を比較・照合・保存する。"""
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_exit_ef_comparison import (
    BASELINE, SOURCE, STRATEGIES, analyze_case, configuration, load_case, verify_files,
)
from scripts.evaluate_whole_share_conditions import curve_metrics
from scripts.run_after_tax_search import read_pickle
from scripts.run_finite_capital_backtest import write_json
from scripts.run_whole_share_comparison import dependencies, checked
from scripts.review_whole_share_comparison import read_table
from stock_screener.exploratory_data import digest
from stock_screener.screening_workspace import NAMES
from stock_screener.whole_share_backtest import compile_context, run_whole_share_backtest
from stock_screener.trading_calendar import calendar_metadata

PREVIOUS = REPO / 'artifacts/exit-ef-comparison-20261118-03'


def plan(previous):
    rows = []
    for strategy in STRATEGIES:
        existing = previous[previous.strategy.eq(strategy)]
        choices = [(p, p, {}) for p in 'ABC']
        choices += [('E', 'E', dict(breakeven_trigger=t)) for t in (.04,.08,.12,.16)]
        choices += [('D' if t == .24 and d == .08 else 'F', 'F',
                     dict(initial_profit=t, progressive_step=d))
                    for t in (.12,.24,.48) for d in (.01,.02,.04,.08)]
        choices += [('G','G',dict(trailing_distance=d,trailing_with_b=b))
                    for b in (False,True) for d in (.04,.08,.12)]
        for policy, family, settings in choices:
            matches = existing[existing.exit_policy.eq(policy)]
            if policy == 'E':
                matches = matches[np.isclose(matches.breakeven_trigger, settings['breakeven_trigger'])]
                variant = f'trigger_{settings["breakeven_trigger"]:.0%}'.replace('%','')
            elif policy == 'F':
                matches = matches[np.isclose(matches.progressive_step,settings['progressive_step'])
                                  & np.isclose(matches.initial_profit,settings['initial_profit'])]
                variant = f'target_{settings["initial_profit"]:.0%}_step_{settings["progressive_step"]:.0%}'.replace('%','')
            elif policy == 'G':
                variant = f'trail_{settings["trailing_distance"]:.0%}_b_{int(settings["trailing_with_b"])}'.replace('%','')
            else:
                variant = 'baseline'
            if len(matches) > 1:
                raise ValueError('既存条件の対応が重複しています')
            reused = len(matches) == 1
            old = matches.iloc[0] if reused else None
            rows.append(dict(strategy=strategy, exit_policy=policy, family=family, settings=settings,
                case_id=old.case_id if reused else f'{strategy}-{policy}-{variant}',
                variant=old.variant if reused else variant, reused=reused,
                source=old.source if reused else None))
    if len(rows) != 175 or sum(r['reused'] for r in rows) != 63 or len({r['case_id'] for r in rows}) != 175:
        raise ArithmeticError('新規112・既存63・計175条件の構成が不一致です')
    return rows


def initialize(output, cases):
    files = [Path(__file__), REPO/'scripts/run_exit_ef_comparison.py',
             REPO/'scripts/evaluate_whole_share_conditions.py', REPO/'scripts/review_whole_share_comparison.py',
             REPO/'docs/specs/exit-setting-search-v1.md', REPO/'tests/test_exit_search.py']
    code = dependencies() | {str(p.relative_to(REPO)):digest(p) for p in files}
    previous_proof = json.loads((PREVIOUS/'completion.json').read_text(encoding='utf-8'))
    if previous_proof['cases'] != 63 or not previous_proof['final_review_completed']:
        raise ValueError('既存63条件の最終照合が未完了です')
    verify_files(PREVIOUS,previous_proof['hashes'])
    inputs = json.loads((PREVIOUS/'input_hashes.json').read_text(encoding='utf-8'))
    verify_files(REPO,inputs)
    sources = inputs | {str((PREVIOUS/name).relative_to(REPO)):digest(PREVIOUS/name)
        for name in ['completion.json','all_conditions.csv','annual_wealth.csv','accounting_checks.csv',
                     'drawdown_periods.csv','input_hashes.json']}
    output.mkdir(parents=True,exist_ok=True)
    identity = dict(code=code,sources=sources,plan=cases,calendar=calendar_metadata(),
                    runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))
    state = dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    if (output/'run.json').exists():
        old = json.loads((output/'run.json').read_text(encoding='utf-8'))
        if old['identity'] != identity:
            raise ValueError('入力・コード・条件が異なります。新しい保存先が必要です')
        state['started_at'] = old['started_at']
    for name in code:
        target = output/'code'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(REPO/name,target)
    write_json(output/'run.json',state)
    write_json(output/'plan.json',cases)
    write_json(output/'approval.json',dict(call='call_7fa52d719a704e88a1d49fcf52398e16',date='2026-11-18',
        answer='この112条件の追加探索・比較・保存を承認する',new_cases=112,reused_cases=63,
        base_settings=asdict(configuration()),specification='docs/specs/exit-setting-search-v1.md'))
    return state


def validate_config(config, case):
    expected = asdict(configuration(**case['settings']))
    common = ['start','end','initial_cash','purchase_budget','commission','slippage','initial_stop',
              'ratchet_reference_stop','calendar_policy','tax_rate','allocation','max_positions',
              'atr_multiple','rebalance_monthly','time_exit_enabled']
    active = {'E':['breakeven_trigger'], 'F':['progressive_step','initial_profit'],
              'G':['trailing_distance','trailing_with_b']}.get(case['exit_policy'],[])
    for name in common+active:
        if config.get(name) != expected[name]:
            raise ValueError(f'条件設定が不一致です {case["case_id"]} {name}')
    if config['strategy'] != case['strategy'] or config['exit_policy'] != case['exit_policy']:
        raise ValueError('入口または出口のIDが不一致です')


def metadata(row, case):
    row.update(family=case['family'],reused=case['reused'])
    row.update(case['settings'])
    return row


def comparisons(summary):
    rows = []
    for strategy, group in summary.groupby('strategy'):
        for row in group.itertuples():
            if row.exit_policy in ('A','B','C','D'):
                continue
            base_policy = 'B' if row.exit_policy == 'E' or (row.exit_policy == 'G' and row.trailing_with_b) else (
                'D' if row.exit_policy == 'F' else 'A')
            base = group[group.exit_policy.eq(base_policy)].iloc[0]
            rows.append(dict(case_id=row.case_id,baseline_case_id=base.case_id,strategy=strategy,
                wealth_difference=row.liquidation_nav-base.liquidation_nav,
                cagr_difference=row.liquidation_cagr-base.liquidation_cagr,
                drawdown_difference=row.liquidation_max_drawdown-base.liquidation_max_drawdown,
                price_comparable=bool(row.price_comparable and base.price_comparable)))
    return pd.DataFrame(rows)


def neighborhood(summary, fund_final):
    rows=[]
    for row in summary.itertuples():
        group=summary[summary.strategy.eq(row.strategy)&summary.family.eq(row.family)]
        neighbors=[]
        if row.family == 'E':
            axes=['breakeven_trigger']
        elif row.family == 'F':
            axes=['initial_profit','progressive_step']
        elif row.family == 'G':
            axes=['trailing_distance']
            group=group[group.trailing_with_b.eq(row.trailing_with_b)]
        else:
            continue
        for axis in axes:
            fixed=group
            for other in axes:
                if other != axis:
                    fixed=fixed[np.isclose(fixed[other],getattr(row,other))]
            values=sorted(fixed[axis].unique())
            center=values.index(getattr(row,axis))
            adjacent=[values[i] for i in (center-1,center+1) if 0 <= i < len(values)]
            neighbors.extend(fixed.loc[fixed[axis].isin(adjacent),'case_id'])
        near=summary[summary.case_id.isin(neighbors)]
        rows.append(dict(case_id=row.case_id,neighbor_count=len(near),neighbor_ids=' / '.join(near.case_id),
            neighbor_min_nav=near.liquidation_nav.min(),neighbor_min_cagr=near.liquidation_cagr.min(),
            neighbor_worst_drawdown=near.liquidation_max_drawdown.min(),
            neighbors_beat_all_country=int((near.liquidation_nav>fund_final).sum())))
    return pd.DataFrame(rows)


def label(row):
    if row.case_id == 'all_country':
        return 'オルカン非課税相当'
    extra=''
    if row.exit_policy == 'E':
        extra=f'発動{row.breakeven_trigger:.0%}'
    elif row.exit_policy == 'F':
        extra=f'利確{row.initial_profit:.0%}・刻み{row.progressive_step:.0%}'
    elif row.exit_policy == 'G':
        use_b='あり' if row.trailing_with_b else 'なし'
        extra=f'戻り{row.trailing_distance:.0%}・B併用{use_b}'
    return f'{NAMES[row.strategy]}・{row.exit_policy}{extra}'


def report(output,summary,ranking,pairs,near):
    lines=['# 出口設定175条件の追加探索', '',
        '普通株3,641銘柄・2019〜2025年・全7入口・初期100万円・1銘柄10万円上限・100株／S株。初期損切り8%、手数料0%・成行スリッページ0.05%。', '',
        '新規112条件と保存済み63条件を比較した。Fの利確12/24/48%と刻み1/2/4/8%、Eの発動4/8/12/16%、最高終値からの追随ストップ4/8/12%とB併用あり／なしを含む。Fの利確24%・刻み8%は既存Dと同じ条件として再利用した。', '',
        '株式は配当課税・受渡年課税・還付・期末全売却費用と清算税額を反映し、同額オルカン非課税相当と比較した。損失繰越と他口座取引は省略し、配当は権利落ち日に税引後額を計上する近似。S株は日足での到達確認後、次の売却可能な寄付で売却する。', '',
        f'全175条件の試算額でオルカン超過は{int(summary.beats_all_country.sum())}件。新規112条件では{int(summary.loc[~summary.reused,"beats_all_country"].sum())}件。価格経路と期末売却を確認可能な設定は{int(summary.price_comparable.sum())}件、その中の超過は{int((summary.price_comparable&summary.beats_all_country).sum())}件。', '',
        '価格欠損・出来高0・端株精算・S株約定と取扱可否の近似、固定一覧の生存者バイアスを引き継ぐ。同じ期間を繰り返し探索しており、有望条件は候補として扱う。条件を固定した後の新期間での確認を採用判断に用いる。', '',
        '## 期末資産の上位', '',
        '|順位|条件|課税後清算額|年率|清算評価最大DD|オルカン差|品質|',
        '|---:|---|---:|---:|---:|---:|---|']
    for row in ranking.head(25).itertuples():
        lines.append(f'|{row.wealth_rank}|{label(row)}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|{row.excess_yen:+,.0f}円|{row.quality_status}|')
    lines+=['', '## 同じ入口での基準出口比較', '']
    for family in ['E','F','G']:
        ids=summary.loc[summary.family.eq(family),'case_id']
        group=pairs[pairs.case_id.isin(ids)]
        lines.append(f'- {family}は基準出口より資産が増えたのが{int((group.wealth_difference>0).sum())}/{len(group)}条件。資産と最大下落の両方で改善したのが{int(((group.wealth_difference>0)&(group.drawdown_difference>0)).sum())}条件。')
    lines+=['', 'EとB、FとD、GのB併用ありとB、GのB併用なしとAを比較した。paired_comparisons.csvに全差額を保存した。', '',
        '## 保存内容', '',
        '- all_conditions.csvに175条件、ranking_with_all_country.csvにオルカン込み176行の資産・最大DD・収益下落比順位。',
        '- neighborhood.csvに入口・他条件を揃えた発動幅・刻み・初期利確・戻り幅の隣接値比較。annual_wealth.csvに全条件とオルカンの年別資産。',
        '- BY_ENTRY.mdに全7入口の25設定。cases/に新規112原票、source列に全175条件の原票保存先。',
        '- daily_liquidation/、drawdown_periods.csv、accounting_checks.csvに日次清算評価、回復期間、独立会計照合。',
        '- run.json、input_hashes.json、approval.json、plan.json、code/、completion.jsonに承認・条件・入力・コード・完了証跡。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=['# 入口ごとの出口設定比較', '', '全条件は課税後清算額と日次清算評価最大DDで比較する。品質区分と制約はREPORT.mdに記載した。','']
    for strategy,group in summary.groupby('strategy',sort=False):
        lines += [f'## {NAMES[strategy]}','','|条件|期末資産|年率|最大DD|品質|','|---|---:|---:|---:|---|']
        for row in group.sort_values('liquidation_nav',ascending=False).itertuples():
            lines.append(f'|{label(row).split("・",1)[1]}|{row.liquidation_nav:,.0f}円|{row.liquidation_cagr:.2%}|{row.liquidation_max_drawdown:.2%}|{row.quality_status}|')
        lines.append('')
    (output/'BY_ENTRY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output):
    started=time.perf_counter()
    output=Path(output).resolve()
    previous=pd.read_csv(PREVIOUS/'all_conditions.csv',float_precision='round_trip')
    cases=plan(previous)
    state=initialize(output,cases)
    sources=state['identity']['sources'].copy()
    try:
        market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle')
        fund=read_table(BASELINE/'all_country_daily.csv',index=True).nav
        if len(market)!=3641 or not days.equals(fund.index):
            raise ValueError('対象数または営業日が不一致です')
        checked(fund,nav/nav.iloc[0]*1_000_000)
        curves=output/'daily_liquidation'
        curves.mkdir(exist_ok=True)
        rows=[]
        annual=pd.read_csv(PREVIOUS/'annual_wealth.csv',float_precision='round_trip').to_dict('records')
        downs=[read_table(PREVIOUS/'drawdown_periods.csv')]
        old_checks=pd.read_csv(PREVIOUS/'accounting_checks.csv').set_index('case_id',drop=False)
        checks=[]
        previous_by_id=previous.set_index('case_id',drop=False)
        for strategy in STRATEGIES:
            flags=read_pickle(SOURCE/'cache'/f'baseline-2019_2025-{strategy}.pickle')
            if set(flags)!=set(market) or any(not f.strategy_id.eq(strategy).all() for f in flags.values()):
                raise ValueError('入口のIDまたは対象が不一致です')
            context=compile_context(market,flags,actions,days,strategy)
            del flags
            for case in [c for c in cases if c['strategy']==strategy]:
                case_id=case['case_id']
                path=REPO/case['source'] if case['reused'] else output/'cases'/case_id
                proof_path=path/'completed.json'
                if proof_path.exists():
                    proof=json.loads(proof_path.read_text(encoding='utf-8'))
                    verify_files(path,proof['hashes'])
                elif case['reused']:
                    raise ValueError('参照原票の完了証跡がありません')
                else:
                    result=run_whole_share_backtest(context,configuration(**case['settings']),case['exit_policy'])
                    path.mkdir(parents=True,exist_ok=True)
                    for name,value in result.items():
                        if isinstance(value,pd.DataFrame):
                            value.to_csv(path/f'{name}.csv',index=name=='daily',float_format='%.17g')
                        else:
                            write_json(path/f'{name}.json',value)
                    del result
                config=json.loads((path/'config.json').read_text(encoding='utf-8'))
                validate_config(config,case)
                if case['reused']:
                    row=metadata(previous_by_id.loc[case_id].to_dict(),case)
                    curve_file=PREVIOUS/'daily_liquidation'/f'{case_id}.csv'
                    shutil.copyfile(curve_file,curves/curve_file.name)
                    check=old_checks.loc[case_id].to_dict()
                    check.update(reused=True,verification_source=str(PREVIOUS.relative_to(REPO)))
                else:
                    result=load_case(path)
                    row,years,down,check=analyze_case(output,case_id,strategy,case['exit_policy'],
                        case['variant'],result,context,path,False)
                    row=metadata(row,case)
                    annual.extend(years)
                    if len(down):
                        downs.append(down)
                    write_json(path/'verification.json',check)
                    write_json(proof_path,dict(hashes={p.name:digest(p) for p in path.iterdir() if p.name!='completed.json'}))
                    del result
                sources[str(proof_path.relative_to(REPO))]=digest(proof_path)
                rows.append(row)
                checks.append(check)
                state['completed_cases']=len(rows)
                write_json(output/'run.json',state)
                print(f'{len(rows)}/175 {case_id} {row["liquidation_nav"]:,.0f}円 照合完了',flush=True)
            del context
            gc.collect()
        summary=pd.DataFrame(rows)
        if len(summary)!=175 or summary.case_id.duplicated().any() or summary.reused.sum()!=63:
            raise ArithmeticError('175条件の完了件数が不一致です')
        summary['benchmark_final']=float(fund.iloc[-1])
        summary['excess_yen']=summary.liquidation_nav-fund.iloc[-1]
        summary['beats_all_country']=summary.excess_yen>0
        summary.sort_values('liquidation_nav',ascending=False,inplace=True)
        summary.to_csv(output/'all_conditions.csv',index=False,float_format='%.17g')
        risk=curve_metrics(fund,1_000_000)
        benchmark=dict(case_id='all_country',strategy='all_country',exit_policy='',
            liquidation_nav=float(fund.iloc[-1]),liquidation_cagr=risk['cagr'],liquidation_max_drawdown=risk['max_drawdown'],
            liquidation_score=risk['score'],excess_yen=0.,quality_status='同額非課税相当',price_comparable=True)
        ranking=pd.concat([summary,pd.DataFrame([benchmark])],ignore_index=True)
        for name,field in [('wealth_rank','liquidation_nav'),('drawdown_rank','liquidation_max_drawdown'),('score_rank','liquidation_score')]:
            ranking[name]=ranking[field].rank(ascending=False,method='min').astype(int)
        ranking.sort_values('wealth_rank',inplace=True)
        ranking.to_csv(output/'ranking_with_all_country.csv',index=False,float_format='%.17g')
        pairs=comparisons(summary)
        pairs.to_csv(output/'paired_comparisons.csv',index=False,float_format='%.17g')
        near=neighborhood(summary,fund.iloc[-1])
        near.to_csv(output/'neighborhood.csv',index=False,float_format='%.17g')
        pd.DataFrame(annual).to_csv(output/'annual_wealth.csv',index=False,float_format='%.17g')
        pd.concat(downs,ignore_index=True).to_csv(output/'drawdown_periods.csv',index=False,float_format='%.17g')
        pd.DataFrame(checks).to_csv(output/'accounting_checks.csv',index=False)
        report(output,summary,ranking,pairs,near)
        verify_files(REPO,state['identity']['code'])
        verify_files(REPO,sources)
        write_json(output/'input_hashes.json',sources)
        state.update(status='completed',elapsed_seconds=time.perf_counter()-started,
                     completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(output/'run.json',state)
        write_json(output/'completion.json',dict(cases=175,new_cases=112,reused_cases=63,
            verified_cases=len(checks),all_beaters=int(summary.beats_all_country.sum()),
            new_beaters=int(summary.loc[~summary.reused,'beats_all_country'].sum()),
            comparable_beaters=int((summary.price_comparable&summary.beats_all_country).sum()),
            price_comparable=int(summary.price_comparable.sum()),benchmark_final=float(fund.iloc[-1]),
            best_new=summary[~summary.reused].iloc[0].to_dict(),elapsed_seconds=state['elapsed_seconds'],
            hashes={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}))
        print(f'175条件の比較・保存完了 {state["elapsed_seconds"]:.1f}秒',flush=True)
    except Exception as exc:
        state.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        write_json(output/'run.json',state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    run(parser.parse_args().output)
