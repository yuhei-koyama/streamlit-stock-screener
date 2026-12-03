"""一般信用24ケースの入力監査・仕様固定・合成動作検算。本試算は行わない。"""
from pathlib import Path
import io
import json
import shutil
import sys
import unittest

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_and_swing_capital import BASELINE,CACHE,PERIODS,save_case
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import verify_files,load_case
from stock_screener.exploratory_data import digest
from stock_screener.linda_versions import ANTI_310
from stock_screener.general_margin import GeneralMarginConfig,simulate_general_margin
from stock_screener.whole_share_backtest import compile_context
from stock_screener.capital_tax import settlement_sessions

OUTPUT=REPO/'artifacts/general-margin-preparation-20261120-03'
PREVIOUS=REPO/'artifacts/and-swing-capital-20261119-01'


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def run():
    if OUTPUT.exists(): raise ValueError('既存保存先は上書きしません')
    OUTPUT.mkdir(parents=True)
    paths=[BASELINE/'nominal.pickle',BASELINE/'nominal.json',BASELINE/'all_conditions.csv',
        PREVIOUS/'all_conditions.csv',PREVIOUS/'completion.json',PREVIOUS/'run.json',
        CACHE/f'baseline-2019_2025-{ANTI_310}.pickle',CACHE/f'baseline-2019_2025-{ANTI_310}.json',
        REPO/'data/screener/calendar.json']
    source=pd.read_csv(PREVIOUS/'all_conditions.csv')
    source=source[source.setting_id.eq(ANTI_310)]
    if len(source)!=4: raise ValueError('基準4ケースが不一致')
    for r in source.itertuples():
        directory=REPO/r.source
        proof=json.loads((directory/'completed.json').read_text(encoding='utf-8'))
        verify_files(directory,proof['hashes'])
        paths.extend([directory/'completed.json',*[directory/n for n in proof['hashes']]])
    code=[Path(__file__),REPO/'stock_screener/general_margin.py',REPO/'tests/test_general_margin.py',
        REPO/'stock_screener/whole_share_backtest.py',REPO/'stock_screener/capital_tax.py',
        REPO/'stock_screener/trading_calendar.py',REPO/'stock_screener/ratchet.py',
        REPO/'docs/specs/general-margin-swing-v1.md']
    identity=dict(inputs={str(p.relative_to(REPO)):digest(p) for p in paths},
                  code={str(p.relative_to(REPO)):digest(p) for p in code})
    write_json(OUTPUT/'run.json',dict(status='preparing',identity=identity,
        scope='仕様・入力監査・合成データの実装検算だけ。本試算は未承認',
        approval='call_e2cfac100a4247d38da752cf76f4dd35'))
    for name in identity['code']:
        target=OUTPUT/'code'/name; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(REPO/name,target)
    shutil.copy2(REPO/'docs/specs/general-margin-swing-v1.md',OUTPUT/'specification.md')
    market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    if len(market)!=3641 or set(flags)!=set(market): raise ValueError('対象不一致')
    plans=[dict(period=period,start=start,end=end,mode=mode,max_exposure=leverage,
        strategy=ANTI_310,exit_policy='B',initial_stop=.08,initial_cash=1_000_000,
        purchase_budget=100_000,interest=.028,dividend_factor='未確定・本試算前に明示')
        for period,(start,end) in PERIODS.items() for mode in ['hybrid','credit_only'] for leverage in [1.,1.25,1.5]]
    pd.DataFrame(plans).to_csv(OUTPUT/'planned_cases.csv',index=False)
    events=[]; deadlines=[]
    for ticker,items in actions.items():
        for i,(ratio,dividend) in items.items():
            unusual=ratio!=1 and (ratio<1 or abs(ratio-round(ratio))>1e-10)
            events.append(dict(ticker=ticker,date=days[i],split=ratio,dividend=dividend,
                               nonstandard_credit_action=unusual))
            if unusual:
                deadlines.append(dict(ticker=ticker,action_date=days[i],ratio=ratio,
                    hypothetical_deadline=days[i-2] if i>=2 else pd.NaT,
                    status='仮日程・実際の告知日とSBI指定期限は未確認'))
    pd.DataFrame(events).to_csv(OUTPUT/'input_corporate_actions.csv',index=False,float_format='%.17g')
    pd.DataFrame(deadlines).to_csv(OUTPUT/'repayment_deadline_candidates.csv',index=False,float_format='%.17g')
    baseline_exposures=[]; baseline_counts=[]
    for row in source.itertuples():
        result=load_case(REPO/row.source); e=result['events']
        buys=e[e.kind.eq('buy')]
        original=buys.set_index('trade_id').quantity
        splits=e[e.kind.eq('split')]
        unusual=splits[splits.ratio.lt(1)|(splits.ratio-splits.ratio.round()).abs().gt(1e-10)] if len(splits) else splits
        for event in unusual.itertuples():
            if original.get(event.trade_id,0)==100:
                baseline_exposures.append(dict(period=row.period,ticker=event.ticker,trade_id=event.trade_id,
                    date=event.date,ratio=event.ratio,original_buy_quantity=100,
                    note='現物基準での保有実績。信用運用での保有を予測するものではない'))
        baseline_counts.append(dict(period=row.period,purchases=len(buys),
            hundred_share_buys=int(buys.quantity.eq(100).sum()),s_share_buys=int(buys.quantity.lt(100).sum())))
    pd.DataFrame(baseline_exposures).to_csv(OUTPUT/'baseline_nonstandard_action_exposures.csv',index=False)
    pd.DataFrame(baseline_counts).to_csv(OUTPUT/'baseline_purchase_types.csv',index=False)
    sys.path.insert(0,str(REPO/'tests'))
    suite=unittest.TestSuite()
    for name in ['test_general_margin','test_capital_tax','test_whole_share_backtest']:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(name))
    stream=io.StringIO(); result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUTPUT/'tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    if not result.wasSuccessful(): raise ArithmeticError(stream.getvalue())
    # 合成価格だけで両購入方式・全3倍率を保存。実銘柄の運用は計算しない。
    synthetic_days=settlement_sessions()
    synthetic_days=synthetic_days[(synthetic_days>='2021-01-04')&(synthetic_days<='2021-03-31')][:40]
    fake={**{f'0S{i:02}':2000. for i in range(4)},**{f'1C{i:02}':500. for i in range(30)}}
    m={}; f={}; a={}
    for t,price in fake.items():
        m[t]=pd.DataFrame(dict(Open=price,High=price,Low=price,Close=price,Volume=1000.,CanBuy=True),index=synthetic_days)
        f[t]=pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=synthetic_days)
        f[t].loc[synthetic_days[0],'buy_signal']=True
        a[t]={}
    ctx=compile_context(m,f,a,synthetic_days,ANTI_310)
    from test_general_margin import reconcile
    synthetic=[]
    for mode in ['hybrid','credit_only']:
        for leverage in [1.,1.25,1.5]:
            cfg=GeneralMarginConfig(mode=mode,max_exposure=leverage,dividend_factor=.84685)
            out=simulate_general_margin(ctx,cfg); reconcile(out)
            target=OUTPUT/'synthetic_only'/f'{mode}_{leverage}'
            save_case(target,out)
            synthetic.append(dict(mode=mode,max_exposure=leverage,status=out['status'],
                positions=len(out['positions']),max_observed_exposure=float((out['daily'].gross_exposure/out['daily'].nav).max()),
                note='架空銘柄・架空価格での検算。実市場の運用結果ではない'))
    pd.DataFrame(synthetic).to_csv(OUTPUT/'synthetic_checks.csv',index=False)
    summary=dict(status='preparation_complete_backtest_not_started',planned_cases=24,source_stocks=len(market),
        observed_sessions=len(days),corporate_events=len(events),nonstandard_action_candidates=len(deadlines),
        baseline_held_nonstandard_exposures=len(baseline_exposures),tests=result.testsRun,
        failures=0,errors=0,synthetic_examples=6,real_market_backtests=0,new_prices=0)
    write_json(OUTPUT/'summary.json',summary)
    sources_note=[
        dict(topic='金利',url='https://search.sbisec.co.jp/v2/popwin/attention/trading/stock_05.html',
             fact='無期限買方の掲載通常金利2.80%。過去一律適用は試算上の仮定。'),
        dict(topic='計算・企業行動',url='https://search.sbisec.co.jp/v2/popwin/attention/trading/stock_06.html',
             fact='受渡両端の暦日金利。整数倍以外の分割等に返済期限設定あり。'),
        dict(topic='保証金',url='https://search.sbisec.co.jp/v2/popwin/help/trade_stock_11_01.html',fact='通常新規保証金31%。'),
        dict(topic='費用',url='https://search.sbisec.co.jp/v2/popwin/help/trade_stock_11_08.html',
             fact='月ごとの管理費と権利処理費55円／売買単位。無配基準日を既存入力では再現できない。'),
        dict(topic='追証',url='https://search.sbisec.co.jp/v2/popwin/help/trade_stock_11_04.html',
             fact='20%を割る等で追証。翌寄付全清算は独自の試算ルールで実際の強制日時ではない。'),
        dict(topic='配当率の相違',url='https://www.sbisec.co.jp/ETGate/WPLETmgR001Control?OutSide=on&burl=search_domestic&cat1=domestic&cat2=info&dir=info&file=domestic_info150403.html&getFlg=on',
             fact='2015年表は一般信用買い84.685%、売り100%。'),
        dict(topic='配当率の別記述',url='https://search.sbisec.co.jp/v2/popwin/info/home/bm/bm_230114_3_margin_others.pdf',
             fact='一般信用を源泉徴収前額とする記述。公開ページ間の説明差は未確定。'),
        dict(topic='配当の課税区分',url='https://faq.sbisec.co.jp/answer/5edde46e878c430011c178d3/',
             fact='配当所得ではなく買建の譲渡益計算に関係する。')]
    write_json(OUTPUT/'official_source_notes.json',dict(checked_on='2026-11-20',notes=sources_note))
    report(summary)
    verify_files(REPO,identity['inputs']); verify_files(REPO,identity['code'])
    write_json(OUTPUT/'run.json',dict(status=summary['status'],identity=identity,
        approval='call_e2cfac100a4247d38da752cf76f4dd35',new_market_backtests=0))
    write_json(OUTPUT/'completion.json',dict(status=summary['status'],
        hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name!='completion.json'}))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def report(s):
    text=f'''# 一般信用・無期限の準備と動作検算

2026年11月20日。call_e2cfac100a4247d38da752cf76f4dd35の承認範囲（仕様・実装・動作検算）を完了。本試算は未開始。

## 準備できたもの

- 信用100株＋現物S株、信用100株のみの2方式。
- 総保有時価上限1／1.25／1.5倍、初期100万円・購入枠10万円・Anti 3/10 B8。
- 連続2019〜2025＋独立3区間の24予定ケース。保存済み現物4とオルカン4を比較する設計。
- 信用元本を貸付債務として分離。受渡日両端の2.80%金利、管理費、権利手数料代理、配当調整金と課税、保証金と追証、S株現金・未来価格非混入に対応。
- 一律6か月返済なし。非標準企業行動は未登録なら停止。事前登録した個別返済期限による処理に対応。

保存入力は普通株{s['source_stocks']:,}銘柄・{s['observed_sessions']:,}営業日。企業行動{s['corporate_events']:,}件、非標準分割等の仮期限候補{s['nonstandard_action_candidates']:,}件を一覧化した。既存の現物基準4ケースで、100株購入から非標準行動をまたいだ参考記録は延べ{s['baseline_held_nonstandard_exposures']}件。信用運用でも同じものを保有するという予測ではない。

## 検算結果

{s['tests']}自動テスト成功、失敗0・エラー0。信用元本の二重控除防止、信用返済の現金増減、受渡休日を含む金利、月末管理費、分割前後の管理費、配当と税の接続、S株での保証金流用禁止、倍率別の受入れ、追証翌寄付・売却不能繰越、6か月超保有、未来価格を変えても過去が変わらないことを確認。

架空価格の6動作例はsynthetic_only/に保存し、日次現金を全イベントの現金収支から、純資産を時価・貸付元本・未払費用・還付から別方式で照合した。架空例を実市場の成績として扱わない。実市場の24ケースの計算0、新規価格取得0。

## 本試算前に扱いを決める点

1. 配当落調整金の受取率：SBI公開資料で84.685%と源泉徴収前額の説明差が残る。コードでは明示必須、84.685%と100%の両方を検算済み。24ケースに片方を使うか、感応度として両方の48ケースにするかを提示する。
2. 非標準行動の返済期限：既存の効力日から2営業日前を仮期限、その日〜効力日を新規停止とする候補一覧を作った。実際の証券会社指定日と公告日は未確認。この仮日程を過去から既知として扱う近似を採用するか、未確認事象で停止するかを提示する。
3. 諸費用・入金等：権利手数料は有配の既存権利落ち日だけ代理計上し、無配の株主確定日等は不足。配当入金は権利落ち日の近似。金利2.80%等の現在条件を過去に固定し、過去の取扱可否・増担保・TOB等を再現しない。これらを明記した参考試算として本実行の開始承認を得る。

SBIの実際の追証強制決済日時とは異なり、今回の承認案どおり翌売却可能日寄付から自主的に全清算する試算ルール。売却不能・不足金・期末未清算を隠さない。清算完了後は新しい引けシグナルから再開する。

## 保存先

仕様specification.md、予定planned_cases.csv、入力input_corporate_actions.csv、非標準期限候補repayment_deadline_candidates.csv、基準の購入方式baseline_purchase_types.csv、基準の参考保有baseline_nonstandard_action_exposures.csv、公式根拠official_source_notes.json、テストtests.txt、架空例synthetic_checks.csv／synthetic_only/。固定コードcode/、入力とコードのハッシュrun.json、完了completion.json。

モデルstock_screener/general_margin.py、準備CLI scripts/prepare_general_margin.py、テストtests/test_general_margin.py。従来の現物売買エンジン・検索画面・保存済み成績は変更していない。
'''
    (OUTPUT/'REPORT.md').write_text(text,encoding='utf-8')


if __name__=='__main__': run()
