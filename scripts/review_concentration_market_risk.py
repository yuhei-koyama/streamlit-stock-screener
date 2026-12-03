"""32新規ケースの売却根拠と保存結果を原価格・元指標へ照合する。"""
from pathlib import Path
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_concentration_market_risk import OUTPUT,BASELINE,CACHE,REFERENCE,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.run_exit_ef_comparison import load_case,verify_files
from scripts.evaluate_whole_share_conditions import checked,curve_metrics
from scripts.review_whole_share_comparison import read_table
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest


def run():
    started=time.perf_counter()
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    verify_files(REPO,state['identity']['inputs']); verify_files(REPO,state['identity']['code'])
    verify_files(OUTPUT/'code',state['identity']['code'])
    market,actions,days,nav=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    summary=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip')
    yearly=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip')
    monthly=pd.read_csv(OUTPUT/'monthly_returns.csv',float_precision='round_trip')
    gates={n:read_table(OUTPUT/f'market_gate_{n}.csv',index=True) for n in (20,200)}
    raw_ref=pd.read_csv(REFERENCE,index_col=0,parse_dates=True).Close
    order_checks=[]; period_checks=[]
    for row in summary.itertuples():
        path=REPO/row.source
        verify_files(path,json.loads((path/'completed.json').read_text(encoding='utf-8'))['hashes'])
        result=load_case(path)
        curve=read_table(OUTPUT/'daily_liquidation'/f'{row.case_id}.csv',index=True)
        risk=curve_metrics(curve.nav,1_000_000)
        checked([curve.nav.iloc[-1],risk['cagr'],risk['max_drawdown']],
                [row.liquidation_nav,row.liquidation_cagr,row.liquidation_max_drawdown])
        if result['daily'].index[0]!=curve.index[0] or result['daily'].index[-1]!=curve.index[-1]:
            raise ArithmeticError('ケースの期間境界不一致')
        if row.setting_id!='baseline':
            expected_cap=None if pd.isna(row.cap) else row.cap
            if result['config'].get('concentration_limit')!=expected_cap or result['config']['market_average_days']!=row.ma:
                raise ArithmeticError('保存条件の不一致')
        for e in result['events'].query("kind=='buy'").itertuples():
            signal=pd.Timestamp(e.signal_date)
            if not bool(flags[e.ticker].loc[signal,'ready']) or not bool(flags[e.ticker].loc[signal,'buy_signal']):
                raise ArithmeticError('元Anti入口が不成立')
            if row.ma:
                g=gates[row.ma].loc[signal]
                # 対応カレンダーの直近n本を原参照系列から直接平均。
                prior=gates[row.ma].index[gates[row.ma].index<=signal][-row.ma:]
                direct=raw_ref.reindex(prior).mean(skipna=False)
                checked(g.average,direct)
                if len(prior)!=row.ma or g.close<direct:
                    raise ArithmeticError('市場条件が不成立')
            order_checks.append(dict(case_id=row.case_id,kind='buy',trade_id=e.trade_id,date=e.date))
        for t in result['trades'].itertuples():
            ticker=t.ticker; exit_date=pd.Timestamp(t.exit_date)
            if t.exit_reason=='concentration_trim':
                checked(t.exit_price,market[ticker].at[exit_date,'Open']*.9995)
                continue
            if t.exit_reason=='opposite_signal' or t.exit_reason.startswith('S_next_open_'):
                trigger=pd.Timestamp(t.trigger_date)
                subsequent=days[(days>trigger)&(days<=exit_date)]
                first=None
                for date in subsequent:
                    f=market[ticker]
                    if date not in f.index: continue
                    vals=f.loc[date,['Open','High','Low','Close','Volume']].to_numpy(float)
                    if np.isfinite(vals).all() and (vals>0).all() and bool(f.at[date,'CanBuy']):
                        first=date; break
                if first!=exit_date: raise ArithmeticError('最初の売却可能日に未売却')
                checked(t.exit_price,market[ticker].at[exit_date,'Open']*.9995)
                if t.exit_reason=='opposite_signal':
                    if not bool(flags[ticker].loc[trigger,'ready']) or not bool(flags[ticker].loc[trigger,'sell_signal']):
                        raise ArithmeticError('Anti売りが不成立')
                else:
                    factor=float(np.prod([ratio for i,(ratio,_) in actions[ticker].items() if trigger<days[i]<=exit_date]))
                    stop=t.adjusted_entry_price*.92*factor
                    bar=market[ticker].loc[trigger]
                    if min(bar.Open,bar.Low)>stop+1e-5:
                        raise ArithmeticError('S株ストップが未到達')
            elif t.exit_reason in ('stop','gap_stop'):
                stop=t.adjusted_entry_price*.92
                bar=market[ticker].loc[exit_date]
                base=bar.Open if bar.Open<=stop else stop
                if min(bar.Open,bar.Low)>stop+1e-5: raise ArithmeticError('ストップ未到達')
                checked(t.exit_price,base*.9995)
            else: raise ArithmeticError('想定外の出口 '+t.exit_reason)
            order_checks.append(dict(case_id=row.case_id,kind=t.exit_reason,trade_id=t.trade_id,date=exit_date))
        ys=yearly[yearly.period.eq(row.period)&yearly.setting_id.eq(row.setting_id)].sort_values('year')
        ms=monthly[monthly.period.eq(row.period)&monthly.setting_id.eq(row.setting_id)].sort_values('month')
        checked(1_000_000*np.prod(1+ys.annual_return),row.liquidation_nav)
        checked(1_000_000*np.prod(1+ms.monthly_return),row.liquidation_nav)
        # 期間途中の年次・月次値も原日次から照合。
        checked(ys.liquidation_nav.to_numpy(),curve.nav.resample('YE').last().to_numpy())
        checked(ms.nav.to_numpy(),curve.nav.resample('ME').last().to_numpy())
        period_checks.append(dict(case_id=row.case_id,annual=True,monthly=True,summary=True))
    pd.DataFrame(order_checks).to_csv(OUTPUT/'execution_checks.csv',index=False)
    pd.DataFrame(period_checks).to_csv(OUTPUT/'aggregation_checks.csv',index=False)
    report(summary,state['seconds'])
    write_json(OUTPUT/'review.json',dict(status='passed',cases=len(summary),execution_checks=len(order_checks),
        aggregation_checks=len(period_checks),source_and_code_hashes=True,seconds=time.perf_counter()-started))
    state['status']='completed_and_reviewed'
    write_json(OUTPUT/'run.json',state)
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',new_cases=32,reused_cases=4,
        hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name!='completion.json'}))
    print('全36ケースの売買根拠・年次月次・ハッシュ照合完了',flush=True)


def report(summary,seconds):
    ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv')
    pairs=pd.read_csv(OUTPUT/'paired_comparisons.csv')
    robust=pd.read_csv(OUTPUT/'robustness.csv')
    text=['# 集中上限・市場条件の課税後比較','',
        '承認範囲：Anti 3/10・B・8%、初期100万円・1銘柄10万円・100株／S株、手数料0%、スリッページ0.05%、従来課税モデル。国内普通株3,641。新規8設定×4期間32ケース＋基準4ケース。価格取得・補正なし。',
        '', '## 連続2019〜2025年','',
        '|条件|課税後清算額|CAGR|清算最大DD|オルカン差|最大1銘柄比率|部分売却等件数|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in ranking[ranking.period.eq('2019_2025')].itertuples():
        if r.setting_id=='all_country':
            text.append(f'|オルカン非課税相当|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|0円|—|—|')
        else:
            text.append(f'|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{r.excess_yen:+,.0f}円|{r.max_position_weight:.2%}|{int(r.partial_or_trim_exits)}|')
    text+=['','## 同じ設定の期間別安定性','',
           '|条件|3独立区間の資産改善|DD改善|両方改善|連続運用の資産差|独立区間の最低年率差|',
           '|---|---:|---:|---:|---:|---:|']
    for r in robust.itertuples():
        text.append(f'|{r.name}|{r.subperiod_wealth_improvements}/3|{r.subperiod_drawdown_improvements}/3|{r.subperiod_both_improvements}/3|{r.continuous_wealth_difference:+,.0f}円|{r.worst_cagr_difference*100:+.2f}ポイント|')
    text+=['','## 全期間の資産比較','', '|期間|条件|課税後清算額|CAGR|清算最大DD|オルカン超過|','|---|---|---:|---:|---:|---|']
    for r in ranking.itertuples():
        text.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{"基準" if r.setting_id=="all_country" else "あり" if r.beats_all_country else "なし"}|')
    text+=['','## 会計・実行ルールと解釈','',
        '集中上限は引けの現金＋保有株時価＋還付待ちを分母に判定し、超過分を整数切上げして翌売却可能日の寄付で売る。分割時には予約株数も調整し、全売却条件を優先する。残りがS株になるとストップの執行が翌寄付へ変わる。税やギャップにより比率は約定後にも一時超過し得る。最大1銘柄比率は各日引けの実測であり、常時上限の保証ではない。',
        '部分売却は親取引IDを維持し、原価・既受領配当・購入費用を株数比で按分。税の実現IDは別にする。trades.csvの行数には部分決済を含むため、購入件数はevents.csvのbuyを数える。',
        '市場条件は判定日終値と当日を含む20/200日移動平均で、新規買いだけを制限。保有の強制売却はしない。準備履歴は区間前を使用するが各独立期間は現金100万円・保有税0から開始。',
        'missed_and_avoided.csvの見送った元損失・元利益は、基準と同じ購入日銘柄の対応による費用・配当源泉税後、譲渡税配賦前の診断。新しい余力・再投資・課税が変わるため、回避損失の足し戻しを運用改善額とはしない。共通購入でも株数・保有期間・分割が変わる影響を含む。',
        '全36ケースは日次現金・株数・原価・配当・受渡年税・還付待ち・清算評価を別再生。基準4ケースの既存金融原票も新コードの上限なし呼出しで再現。市場条件を購入時点の原Anti・参照価格へ照合し、部分売却株数・翌売却可能日・分割調整を確認。',
        '譲渡税20.315%の受渡年内通算・源泉拘束と還付、損失繰越なし、配当権利落ち日入金を継承。オルカンは非課税相当で、当時のNISA枠を再現しない。期末仮清算は当日の保有を終値売却した費用・追加税後。最大DDも同じ日次清算評価を使用する。',
        '価格・出来高欠損、分割端数、期末売却不可はquality_statusへ引継ぎ。参考値は最終採用判断を保留。固定一覧の生存者バイアス、同一期間の繰返し探索、実際のS株取扱・約定時刻・配当日等の近似が残る。',
        'original_drawdown_window.csvは各設定の2020年1月20日〜3月16日の同日付区間を比較する。新しい設定の最高値日・最大DD区間とは限らない。',
        '', '## 保存内容','',
        'all_conditions.csv全36、ranking_with_all_country.csv基準込み40、paired_comparisons.csv、robustness.csv、annual_wealth.csv、monthly_returns.csv、drawdown_periods.csv、missed_and_avoided.csv、original_drawdown_window.csv。',
        'cases/新規32原票、daily_liquidation/全36日次清算、holdings/全36日次保有、trade_comparison/対応取引、market_gate_20/200.csvとmarket_candidate_filters.csv、accounting_checks.csv、trim_order_checks.csv、execution_checks.csv、aggregation_checks.csv、regression_checks.json。',
        'run.json・approval.json・code/・specification.md・各原票のcompleted.json・completion.jsonへ入力とコード、承認・完了証跡。別端末では参照元の名目価格と基準4ケースも必要。',
        f'計算・保存・会計再生・集計は{seconds:.1f}秒。実装・テスト・追加注文照合と所見作成は別。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


if __name__=='__main__': run()
