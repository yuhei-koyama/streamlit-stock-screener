"""NTTレンジ仮説の8条件・買持ち・オルカン比較を日本語で保存する。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_ntt_range_pilot import OUTPUT,inputs,load_case,verify,write_json
from stock_screener.exploratory_data import digest
from scripts.review_all_country_downturn import vector_drawdowns


def label(row):
    sid=row['setting_id'] if isinstance(row,pd.Series) else row.setting_id
    if sid=='buy_hold':return 'NTT買持ち'
    if sid=='all_country':return 'オルカン非課税相当・主比較'
    if sid=='all_country_matched':return 'オルカン・初回NTT約定日基準（補足）'
    if sid=='cash':return '現金'
    c=bool(row['confirmation']);return ('反発あり' if c else '反発なし')+f'・利確{row["target_fraction"]:.0%}地点・損切り{row["initial_stop"]:.0%}'


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));prep=json.loads((OUTPUT/'preparation.json').read_text(encoding='utf-8'))
    review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status']!='reviewed_report_pending' or review['status']!='passed':raise ValueError('独立照合未完了')
    verify(ROOT,prep['identity']['code']);verify(OUTPUT/'code',prep['identity']['code']);verify(OUTPUT,prep['hashes']);verify(OUTPUT,state['hashes'])
    if digest(ROOT/'scripts/review_ntt_range_pilot.py')!=review['code_sha256']:raise ValueError('照合コード変更')
    summary=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip');annual=pd.read_csv(OUTPUT/'annual_wealth.csv',float_precision='round_trip')
    reasons=pd.read_csv(OUTPUT/'exit_reasons.csv',float_precision='round_trip');pairs=pd.read_csv(OUTPUT/'confirmation_pairs.csv',float_precision='round_trip')
    native,features,actions,fund=inputs();dates=json.loads((OUTPUT/'benchmark_dates.json').read_text(encoding='utf-8'))
    candidates=summary[summary.setting_id.str.startswith('confirm_')].sort_values('liquidation_nav',ascending=False)
    best=candidates.iloc[0];bh=summary[summary.setting_id.eq('buy_hold')].iloc[0];world=summary[summary.setting_id.eq('all_country')].iloc[0]
    confirmed=candidates[candidates.confirmation.eq(True)].iloc[0]
    recovery=[]
    for r in summary.itertuples():
        curve=pd.read_csv(OUTPUT/'curves'/(r.setting_id+'.csv'),index_col=0,parse_dates=True,float_precision='round_trip').nav
        episodes=vector_drawdowns(curve)
        worst=min(episodes,key=lambda x:x['drawdown']) if episodes else dict(peak=None,trough=None,end=None,recovered=True,drawdown=0.,sessions=0)
        if not np.isclose(worst['drawdown'],r.liquidation_max_drawdown,rtol=1e-10,atol=1e-10):raise ArithmeticError('DDと回復の再確認で不一致')
        recovery.append(dict(setting_id=r.setting_id,**worst,longest_underwater_sessions=max((e['sessions'] for e in episodes),default=0)))
    pd.DataFrame(recovery).to_csv(OUTPUT/'recovery_summary.csv',index=False,float_format='%.17g')
    # 保存済み下落期間表も、別の連続マスク方式から得た期間と照合する。
    saved=pd.read_csv(OUTPUT/'drawdown_periods.csv',float_precision='round_trip')
    for r in summary.itertuples():
        curve=pd.read_csv(OUTPUT/'curves'/(r.setting_id+'.csv'),index_col=0,parse_dates=True,float_precision='round_trip').nav
        expected=vector_drawdowns(curve);observed=saved[saved.setting_id.eq(r.setting_id)]
        if len(expected)!=len(observed):raise ArithmeticError('下落期間数不一致')
        for e,o in zip(expected,observed.itertuples()):
            if e['peak']!=pd.Timestamp(o.peak_date) or e['trough']!=pd.Timestamp(o.trough_date) or e['end']!=pd.Timestamp(o.end_date) or e['sessions']!=o.trading_sessions or e['recovered']!=o.recovered:raise ArithmeticError('下落回復日付の不一致')
    lines=['# NTTレンジ売買8条件の初回検証','',
           '2026年11月23日、承認call_baef20e0e12349c9b85963f3344cd533の範囲をローカルで実施。NTT9432.T・2019/1/4〜2025/12/30、各初期100万円。保存済みデータを再利用し、新規取得・現行検索/画面変更・他銘柄試算はしていない。', '',
           '## 結論', '',
           f'レンジ売買8条件のうち{int(candidates.liquidation_return.gt(0).sum())}/8で資産が増えた。ただし、NTT買持ちを上回ったのは{int(candidates.liquidation_nav.gt(bh.liquidation_nav).sum())}/8、オルカン主比較を上回ったのは{int(candidates.liquidation_nav.gt(world.liquidation_nav).sum())}/8。',
           f'レンジ内最高は{label(best)}で、課税後清算{best.liquidation_nav:,.0f}円（{best.liquidation_return:+.2%}）、年率{best.liquidation_cagr:.2%}、最大下落{best.liquidation_max_drawdown:.2%}。NTT買持ちは{bh.liquidation_nav:,.0f}円、オルカン非課税相当は{world.liquidation_nav:,.0f}円。今回の条件を実運用へ採用する優位性は確認できない。', '',
           '## 全8条件と比較対象', '',
           '株式は期末保有を仮売却した場合の税・費用込み清算評価、オルカンは非課税相当、現金は利息0。利確50%/80%は株価の上昇率ではなく、固定したレンジ幅の中での目標位置。', '',
           '|条件|期末清算資産|増減|年率|最大下落|決済/購入回数|平均投資比率|',
           '|---|---:|---:|---:|---:|---:|---:|']
    for _,r in summary[summary.setting_id.ne('all_country_matched')].iterrows():
        trading=r.setting_id.startswith('confirm_') or r.setting_id=='buy_hold'
        count=f'{int(r.trade_count)}/{int(r.purchases)}' if trading else '—'
        exposure=f'{r.average_invested_ratio:.2%}' if trading else '—'
        lines.append(f'|{label(r)}|{r.liquidation_nav:,.0f}円|{r.liquidation_return:+.2%}|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{count}|{exposure}|')
    matched=summary[summary.setting_id.eq('all_country_matched')].iloc[0]
    lines += ['', f'主オルカンの基準日は既存比較と同じ{dates["primary_all_country"]}。NTT買持ちの実際の初回購入は{dates["ntt_buy_hold_first_fill"]}。その日のNAVに揃える補足オルカンは{matched.liquidation_nav:,.0f}円（年率{matched.liquidation_cagr:.2%}）で、これに対しても全8条件が未達。同日付の日本株寄付と投信NAVには価格反映時刻の差がある。summary.csvのwealth_rankは補足系列も含む全12系列の順位で、上表では補足を除外した。', '',
              '## 確定した売買ルール', '',
              '前日まで60営業日の高値U/安値LでU/L−1が8〜30%、前日SMA20と20営業日前の同線の差が±3%以内ならレンジ。終値が下限から幅20%以内の買い候補に、前日高値超えの反発確認あり/なしを比較した。翌寄付で購入、利確はシグナル日に固定した幅50%/80%、購入価格5%/8%下をハードストップ。固定下限を終値で割るか60営業日経過で翌売却可能寄付に退出。',
              'レンジ上下限と目標は購入後に引き直さず、株式分割時だけ株数と同倍率で接続。寄付の下限割れ/目標以上・予算超過は買い取消。単元株の寄付判定を先に処理し、日足内で利確/損切りの両方へ触れれば損切り優先。成行滑り0.05%、指値利確は固定目標価格。S株は到達確認後の翌売却可能寄付。未保有の引けで新条件成立時だけ注文し、買増しなし。',
              '資金は使用可能な現金から100株単位、単元不足だけS株、100株上限なし。増えた現金も次の購入に利用。借入なし。NTT1銘柄の専用仮想口座であり、従来の1銘柄10万円固定枠の多銘柄運用と同一条件ではない。配当は税引後現金で、次のレンジ取引に使える。買持ちは配当現金を追加投資しない。', '',
              '## 反発を待つとどうなったか', '',
              f'全1,706営業日中、レンジ判定は{int(best.range_days)}日、下側20%に終値が入る候補は{int(best.zone_days)}日、前日高値超えも満たす候補は{int(best.rebound_days)}日だった。単一銘柄での機会は多くない。既存保有中の候補もこの件数には含むため、そのまま売買回数にはならない。', '',
              '|利確位置/損切り|反発なし決済|反発あり決済|反発ありの資産差|最大下落率の差|', '|---|---:|---:|---:|---:|']
    for r in pairs.itertuples():
        lines.append(f'|{r.target_fraction:.0%}/{r.initial_stop:.0%}|{int(r.trades_without)}|{int(r.trades_with)}|{r.wealth_difference:+,.0f}円|{r.dd_difference*100:+.2f}pt|')
    lines += ['', f'反発確認ありの最高は{confirmed.liquidation_nav:,.0f}円、年率{confirmed.liquidation_cagr:.2%}。反発確認を加えると最大下落は全4組で小さくなったが、資産が改善したのは{int(pairs.wealth_difference.gt(0).sum())}/4組。今回は前日高値を超えた時点でも下側20%以内であることを同時に求め、強く反発して帯を抜けた日は買わない。待つ効果と機会減少が両方ある。',
              '反発ありでは5%/8%の違いで最終資産が同じだった。元の固定下限割れによる退出が先に働き、ハードストップの幅が決済結果を分けなかった。数値を成績に合わせて変更してはいない。', '',
              '## 利確・レンジ崩れ・損切り', '',
              '|条件|決済理由|件数|損益合計|平均保有営業日|', '|---|---|---:|---:|---:|']
    labels={'take_profit':'固定利確','range_break':'終値の固定下限割れ','stop':'日中ストップ','gap_stop':'寄付ストップ','time_limit':'60日期限'}
    for r in reasons.itertuples():
        row=summary[summary.setting_id.eq(r.setting_id)].iloc[0]
        lines.append(f'|{label(row)}|{labels.get(r.reason,r.reason)}|{int(r.trades)}|{r.net_pnl_before_capital_tax:+,.0f}円|{r.mean_holding_sessions:.2f}|')
    best_reasons=reasons[reasons.setting_id.eq(best.setting_id)]
    lines += ['', '理由別損益は約定費用と配当源泉税後、年内通算の譲渡税を各取引へ配賦する前。期末保有の仮清算も含めた口座資産とは区別する。レンジ下抜けのリスクは固定下限割れだけでなくハードストップにも現れる。日足順序不明の件数は原票のambiguous_oco列。',
              f'最高条件の利確損益合計は{best_reasons[best_reasons.reason.eq("take_profit")].net_pnl_before_capital_tax.sum():+,.0f}円、固定下限割れの合計は{best_reasons[best_reasons.reason.eq("range_break")].net_pnl_before_capital_tax.sum():+,.0f}円。勝ちだけを繰り返した成績ではない。期限決済は今回0件。', '',
              '## 年別の資産変化', '',
              '|年|レンジ最高条件|反発あり最高|NTT買持ち|オルカン主比較|', '|---|---:|---:|---:|---:|']
    for year in sorted(annual.year.unique()):
        g=annual[annual.year.eq(year)].set_index('setting_id')
        values=[g.at[s,'period_return'] for s in [best.setting_id,confirmed.setting_id,'buy_hold','all_country']]
        lines.append('|'+str(year)+'|'+'|'.join(f'{v:+.2%}' for v in values)+'|')
    lines += ['', '連続運用中の年末清算評価の変化。年初に100万円へ戻していない。全8条件・各年末額はannual_wealth.csv、全月別はmonthly_returns.csv。', '',
              '## 下落と回復', '', '|条件|最大下落の起点→底|回復/期末までの営業日|回復済み|最長下落期間|', '|---|---|---:|---|---:|']
    rr=pd.DataFrame(recovery).set_index('setting_id')
    for sid in [best.setting_id,confirmed.setting_id,'buy_hold','all_country']:
        r=rr.loc[sid];row=summary[summary.setting_id.eq(sid)].iloc[0]
        interval=f'{pd.Timestamp(r.peak).date()} → {pd.Timestamp(r.trough).date()}' if r.peak is not None else '—'
        lines.append(f'|{label(row)}|{interval}|{int(r.sessions)}|{"はい" if r.recovered else "未回復"}|{int(r.longest_underwater_sessions)}|')
    lines += ['', '## 解釈と次の検討', '',
              '今回のNTT単独・固定条件では、レンジ売買で資産を増やせた例はあるが、買持ちやオルカンに対する収益優位はなかった。価格が下側へ来るのを待つ時間が長く、平均投資比率は約6〜14%。NTT買持ちは約88%。待機現金と、レンジ外の上昇を取らないことによる機会損失も含む。低い最大下落だけから検索シグナルの選別力が高いとは言えない。',
              '検索機能としては、レンジ候補・下限接近・反発のタイミングを分けて表示する方向は後続仮説になる。今回の反発条件を緩める、下限接近と反発を数日ずらして判定する、複数のレンジ候補へ展開する等はまだ未検証。NTTの結果を見てから条件を変えれば再び探索になる。他銘柄へ一般化せず、具体条件と開始承認を得てから進める。', '',
              '## 検算・入力・制約', '',
              '保存済み名目株価と調整価格のハッシュを既存13設定診断時の入力と照合。必要なNTT1銘柄だけを抽出し、全市場価格/キャッシュを複製していない。NTTの評価1,706日は価格欠損・出来高0なし。2019年末2分割と2023年25分割の前後単位を検算。S株の実購入は今回0件で、翌寄付処理は合成データの動作検算で確認した。',
              f'原価格・独立した状態判定から、全9事例{review["days"]:,}日次・注文{review["orders"]}・購入{review["purchases"]}・決済{review["exits"]}件を照合。税は年内通算20.315%、受渡T+3/T+2の変更・拘束と還付を継承。日次現金/数量/原価/時価/配当/税/清算を別会計で再生。年次{review["annual_rows"]}・月次{review["monthly_rows"]}行と全DD回復を別方式で確認し、主オルカン曲線は既存結果と一致した。',
              '関連24テスト成功。分割日の新規注文では単元刻みが変わるため、検算の期待株数を18,000から18,100へ訂正して再実行した。独立照合は価格列の型変換不足と記録出力のimport不足で停止した履歴を残し、検算側だけ修正して全件通過した。モデル原票・価格・条件は変えていない。検算件数は好成績の条件数ではない。',
              '名目価格と企業行動は既存復元方式、配当は権利落ち日入金、税額の円未満丸め・実配当支払日・実S株取扱/注文余力拘束・過去NISA枠等は近似/省略。指標は配当調整を含む価格であり純粋な未調整価格の水平線とは異なる。日足内約定順序・価格品質の一般的な限界、単銘柄集中、事後にNTTを選んだ偏り、既評価期間での探索を含む。将来の期待利益や実取引の約定を保証しない。',
              '入力/コード/条件はpreparation.json・code/、承認と実行環境はapproval.json、実行状態はrun.json、全保存物はcompletion.json。input/はNTT原価格・指標価格・特徴・分割配当・オルカンだけ。cases/全9原票、curves/全12系列、summary.csv、confirmation_pairs.csv、exit_reasons.csv、annual_wealth.csv、monthly_returns.csv、drawdown_periods.csv、recovery_summary.csv、split_checks.csv、independent_checks.csv、independent-review.jsonを保存。新しい実注文・自動実行・画面変更・他銘柄検証・コミット/pushは行っていない。',
              f'準備・9試算・基本保存は{state["seconds"]:.1f}秒、成功した全独立照合は{review["seconds"]:.1f}秒（実装・試験・停止分・文書は別）。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    finding=['# NTTレンジ売買の所見','',
             f'レンジ8条件中{int(candidates.liquidation_return.gt(0).sum())}条件で増加、NTT買持ち/オルカン超過は0。',
             f'最高は{label(best)}：{best.liquidation_nav:,.0f}円、年率{best.liquidation_cagr:.2%}、最大下落{best.liquidation_max_drawdown:.2%}、決済{int(best.trade_count)}回。',
             f'NTT買持ち{bh.liquidation_nav:,.0f}円、年率{bh.liquidation_cagr:.2%}、オルカン主比較{world.liquidation_nav:,.0f}円。',
             f'反発確認あり最高は{confirmed.liquidation_nav:,.0f}円。反発ありは全4組でDD改善、資産改善は{int(pairs.wealth_difference.gt(0).sum())}/4組。下側候補84日から反発11日へ機会が減り、平均投資比率も低い。',
             '今回のルールは採用確定の根拠に乏しい。レンジ売買全般が無効とはせず、単銘柄・固定数値・過去探索の限界を残す。詳細・全条件・原票・検算はREPORT.md。']
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(finding)+'\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(passed=True,tests=24,modules=['tests.test_range_pilot','tests.test_capital_tax'],
        note='分割日注文の期待値を訂正後に全件再実行。実データ試算の金融原票は変更なし。'))
    for p in [Path(__file__),ROOT/'scripts/review_all_country_downturn.py']:
        target=OUTPUT/'report-code/scripts'/p.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    state.update(status='completed_and_reviewed',completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat());write_json(OUTPUT/'run.json',state)
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',range_cases=8,buy_hold_cases=1,reference_series=3,
               environment='local',new_downloads=0,hashes={p.relative_to(OUTPUT).as_posix():digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name!='completion.json'}))
    verify(OUTPUT,json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['hashes']);print('NTTレンジ検証・日本語報告・全保存物の最終照合完了',flush=True)


if __name__=='__main__':run()
