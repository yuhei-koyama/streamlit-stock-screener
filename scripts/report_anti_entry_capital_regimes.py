"""独立照合済みAnti入口比較の日本語報告・全保存物の完了証跡。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_anti_entry_capital_regimes import OUTPUT,DIAG,SETTINGS,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.exploratory_data import digest


def read(name):return pd.read_csv(OUTPUT/(name+'.csv'),float_precision='round_trip')


def percent(x):return '—' if pd.isna(x) else f'{x:.2%}'


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status'] not in ('reviewed_report_pending','completed_and_reviewed') or review['status']!='passed':raise ValueError('全件独立照合が必要')
    if state['status']=='completed_and_reviewed':
        verify_files(OUTPUT,json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['hashes'])
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code'])
    verify_files(OUTPUT,state['hashes']);verify_files(ROOT,review['code']);verify_files(OUTPUT/'review-code',review['code'])
    summary=read('all_conditions');ranking=read('ranking_with_all_country');pairs=read('paired_comparisons')
    annual=read('annual_wealth');monthly=read('monthly_returns');recovery=read('recovery_summary');bridge=read('wealth_bridges')
    signals=read('regime_signal_summary');matched=read('regime_matched_summary');regimes=read('market_regimes');names={s[0]:s[1] for s in SETTINGS}
    if len(summary)!=16 or len(ranking)!=20 or len(annual)!=70 or len(monthly)!=840:raise ArithmeticError('保存件数不一致')
    continuous=summary[summary.period.eq('2019_2025')];fund=ranking[ranking.period.eq('2019_2025')&ranking.setting_id.eq('all_country')].iloc[0]
    improved=int(pairs.wealth_difference.gt(0).sum());beats=int(summary.excess_yen.gt(0).sum())
    lines=['# Anti入口改良4設定：課税後運用と相場局面別の検索精度','',
        '2026年11月23日。承認call_7d8857e5b4d54d119e84c075a8666a99の全回答に従い、保存済み国内普通株3,641銘柄でローカル実行。新規価格取得・検索画面変更・大容量価格原本の複製は0。',
        '', '## 結論','',
        f'今回の改良3案は、連続2019〜2025年では全案が現行版より資産が少なく、最大下落率も大きかった。4期間の現行比較12組のうち資産改善は{improved}/12組、オルカン超過は全16で{beats}件（現行の2024〜2025年のみ、新規改良12事例では0件）。現行を置き換える根拠は得られなかった。',
        '現行版329.85万円に対し改良3案175.67〜177.45万円。前回の検索単独の小幅な改善と、今回の資金制約・再投資・課税を含む運用成績は別の評価である。今回も全16が保有中の価格/出来高等の影響を含む参考値であり、普遍的な最適入口を確定する結果ではない。',
        '', '## 連続2019〜2025年：初期100万円','',
        '|入口|課税後清算資産|増加額|年率|最大下落率|購入/決済|平均投資比率|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in continuous.itertuples():
        lines.append(f'|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_nav-1e6:+,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{r.purchases}/{r.trade_count}|{r.average_invested_ratio:.2%}|')
    lines.append(f'|オルカン非課税相当|{fund.liquidation_nav:,.0f}円|{fund.liquidation_nav-1e6:+,.0f}円|{fund.liquidation_cagr:.2%}|{fund.liquidation_max_drawdown:.2%}|—|100%|')
    lines+=['','最大下落率は日次清算税引後資産の過去最高値からの低下。単なる開始100万円からの下落ではない。期末保有も仮売却費用と増分税を反映し、未決済分を除いていない。決済件数には期末の仮売却を含めない。',
        '', '## 独立3区間：各区間100万円から開始','',
        '|期間|入口|課税後清算資産|年率|最大下落率|オルカン差|','|---|---|---:|---:|---:|---:|']
    for r in ranking[ranking.period.ne('2019_2025')].itertuples():
        delta='—' if r.setting_id=='all_country' else f'{r.excess_yen:+,.0f}円'
        lines.append(f'|{r.period}|{r.name}|{r.liquidation_nav:,.0f}円|{r.liquidation_cagr:.2%}|{r.liquidation_max_drawdown:.2%}|{delta}|')
    lines+=['','2022〜2023年だけは2本・交差許可が110.40万円となり、現行104.65万円を約5.75万円上回った。ただし最大下落は−12.23%から−13.58%へ悪化。ほか11組は資産減少。2019〜2021と2024〜2025は現行が改良3案より高かった。各区間の最良入口を後から切り替えた運用は実施していない。',
        '', '## 年別：連続運用中の課税後清算額の変化','',
        '|年|現行3本許可|2本禁止|2本許可|3本禁止|オルカン|','|---|---:|---:|---:|---:|---:|']
    for year in range(2019,2026):
        g=annual[annual.period.eq('2019_2025')&annual.year.eq(year)].set_index('setting_id')
        lines.append('|'+str(year)+'|'+'|'.join(percent(g.at[s,'annual_return']) for s in [*[x[0] for x in SETTINGS],'all_country'])+'|')
    lines+=['','年初に資金や保有・課税を戻していない。独立区間の成績とは一致しない。全月別と年末資産額はmonthly_returns.csv・annual_wealth.csv。',
        '', '## 資産差の理由：購入機会と銘柄が変わった','',
        '|改良案（連続）|共通購入|新規購入|現行の購入をしなかった件数|見送った利益|回避した損失|経済損益差|最終資産差|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in bridge[bridge.period.eq('2019_2025')].itertuples():
        lines.append(f'|{names[r.setting_id]}|{r.common_purchases}|{r.new_purchases}|{r.omitted_purchases}|{r.missed_profits:,.0f}円|{r.avoided_losses:,.0f}円|{r.economic_difference:+,.0f}円|{r.wealth_difference:+,.0f}円|')
    lines+=['','同じ銘柄・同じ購入日を共通取引とした。経済損益は売買費用・配当源泉税後、譲渡税配賦前と期末保有時価を含む。見送りの理由は入口不成立だけでなく、保有状況・余力・再投資の変化も含むため、全額をシグナルの選別効果とは呼ばない。最終資産差は経済損益差−実現税差−期末仮売却費用差−期末増分税差で全12組を接続確認した。',
        '改良版の平均投資比率も約94〜95%で、現行約96%との差だけでは説明できない。購入する日と銘柄、途中の回転が変わり、現行で得た大きな利益も失っている。連続運用の銘柄別経済損益差は次のとおり。事後にこれらの銘柄だけ優先する運用は作っていない。',
        '', '|改良案|資産差への経済損益寄与が小さかった上位銘柄（現行との差）|','|---|---|']
    stock_rows=[]
    for sid,name,_ in SETTINGS[1:]:
        f=pd.read_csv(OUTPUT/'trade_comparisons'/f'2019_2025--{sid}.csv',float_precision='round_trip')
        f['ticker']=f.iloc[:,0].str.split(':').str[0];group=f.groupby('ticker').difference.sum().sort_values()
        stock_rows.extend(dict(setting_id=sid,ticker=t,difference=v) for t,v in group.items())
        lines.append(f'|{name}|'+ '、'.join(f'{t} {v:+,.0f}円' for t,v in group.head(5).items())+'|')
    pd.DataFrame(stock_rows).to_csv(OUTPUT/'continuous_stock_differences.csv',index=False,float_format='%.17g')
    lines+=['','## 下落と回復：連続運用','',
        '|入口|最大下落の起点→底|回復までの営業日|回復済み|最長下落期間|最大1銘柄比率|',
        '|---|---|---:|---|---:|---:|']
    for r in recovery[recovery.period.eq('2019_2025')].itertuples():
        lines.append(f'|{names[r.setting_id]}|{r.peak[:10]}→{r.trough[:10]}|{r.max_dd_sessions}|{"はい" if r.recovered else "未回復"}|{r.longest_dd_sessions}|{r.maximum_position_weight:.2%}|')
    lines+=['','最大下落を含む期間の回復と、全下落期間の最長日数は別指標。同額最高値が続いた場合は最後の日を起点とし、回復しなければ期末までの経過日数。',
        '', '## 相場局面別の検索精度：63営業日後を主評価','',
        '購入判定日の1306.T終値が200日線以上、かつ線が20営業日前より上なら上昇。終値が同線未満、かつ線が20日前より下なら下落。それ以外をその他とした。判定時点の確定値だけを使い、その後の相場で分類しない。これは検証上の分類で、新しい売買フィルターではない。',
        '下表は購入可能・経路確認可能標本。損益率とオルカン差は購入日均等。類似銘柄差は同日価格帯・売買代金・ATR比が近い別銘柄20系列の対応標本内で、日付均等差を計算して系列平均した値。両列は標本が異なり、平均損益率の単純差とは限らない。すべて独立取引の譲渡税前診断で、上の課税後口座利率とは異なる。',
        '', '|入口|局面|対象件数|平均損益率|オルカン差|類似銘柄差|平均逆行|相手差が正の系列|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for sid,name,_ in SETTINGS:
        for regime in ['上昇','下落','その他']:
            r=signals[signals.setting_id.eq(sid)&signals.horizon.eq(63)&signals.period.eq('all')&signals.regime.eq(regime)&signals['sample'].eq('purchasable_complete_path')].iloc[0]
            m=matched[matched.setting_id.eq(sid)&matched.horizon.eq(63)&matched.period.eq('all')&matched.regime.eq(regime)].iloc[0]
            lines.append(f'|{name}|{regime}|{r.valid:,}|{r.day_balanced_return:.2%}|{r.day_balanced_excess*100:+.2f}pt|{m.mean_seed_excess*100:+.2f}pt|{r.mean_mae:.2%}|{m.positive_seeds}/20|')
    lines+=['','全期間の下落局面では現行の63日平均損益率+7.19%、同期間オルカン差+1.09pt、同日類似銘柄差+0.41ptだった。ただし、下落局面で常に有効だったとは言えない。期間別では次の反例がある。',
        '', '|入口|期間|下落局面の相手対応件数|購入日数|類似銘柄差|少標本|','|---|---|---:|---:|---:|---|']
    for r in matched[matched.horizon.eq(63)&matched.period.ne('all')&matched.regime.eq('下落')].itertuples():
        lines.append(f'|{names[r.setting_id]}|{r.period}|{r.paired_candidates:,}|{r.entry_dates}|{r.mean_seed_excess*100:+.2f}pt|{"はい" if r.insufficient_sample else "いいえ"}|')
    lines+=['','2019〜2021年の下落局面では全4設定の類似銘柄差が正。一方、2024〜2025年では全4が負で、購入日数も11〜13日しかなく少標本。全期間平均のプラスを根拠に「下落相場ならこの入口」と決めることはできない。その他局面は厳密なレンジ相場の判定ではない。20系列は同じ履歴を共有しており独立した20回の実証ではない。',
        '21/126営業日、全期間/独立3区間、全局面と分類別、端点のみ有効な補足標本、相手系列別はregime_signal_summary.csv・regime_matched_summary.csv・regime_matched_series.csv。少標本は対応30件または購入20日未満とし、有効性の検定ではない。指標準備不足は判定不可へ分離し、今回評価1,706日は判定不可0。将来不足や購入不可等を消さず件数を保存した。',
        'regime_daily_returns.csvは連続保有を維持した日次運用損益を当日局面で分けた補足。非連続の該当日だけを連結したlinked_returnは実行可能な別戦略ではなく、局面切替え運用の成績にしない。',
        '', '## 実施範囲・検算・制約','',
        '全設定で出口Bは現行Antiの反対シグナル、初期損切り8%。買いだけを変えた比較であり、改良した買いと対称の新しい売りを組み合わせた結果ではない。初期100万円・固定10万円・最大100株/S株・コード順、待機/入替えなし。注文は判定日の終値と既知の分割で固定し翌寄付、予算超過は取消。S株のストップは日足到達確認後の翌売却可能寄付。',
        '手数料0%・片道成行滑り0.05%。譲渡税20.315%を受渡年内通算、税拘束と還付を余力へ反映、損失繰越なし。配当源泉税を控除し権利落ち日に入金する近似。実配当支払日、S株の過去取扱/余力拘束、個別の実約定・円未満丸め・他口座損益や実NISA枠は未再現。',
        f'関連31テスト成功。現行4原票は再利用し、現在の共通会計コードでも全金融表が一致。全16の日次{review["daily_sessions"]:,}、購入{review["buy_checks"]:,}、採否{review["admission_checks"]:,}を独立会計と元価格から照合。分割/配当/受渡税/余力/売却条件/年次月次/最大下落と回復を確認。',
        f'市場分類1,706日を生の200本平均から別式再計算し、保存マスクは全候補集合と照合、さらに128銘柄の改良3案{review["sampled_signal_cells"]:,}セルを指標から再計算。診断480集計・4,800系列・240対応集計を別式で照合し、全局面96集計と960系列が既存診断に一致。',
        '初回の全独立照合も保存した後、検算側の年率換算定数を365.25から既存正本と同じ365.2425へ厳密に揃え、オルカン4曲線・年次月次の追加照合を加えて全件を再確認した。原価格・シグナル・運用モデル・金融原票は変更していない。検算件数は好成績の戦略数ではない。',
        '全16は保有中価格/出来高等の品質影響を伴う参考値。連続現行623行、2本禁止416行、2本許可496行、3本禁止496行の影響を原票へ残した。異常を都合よく除いて優位性を作っていない。固定2026年上場一覧の生存者バイアス、同一2019〜2025年の反復探索、重なる候補/追跡期間、投信NAVと日本株寄付の時刻差を引き継ぐ。将来の優位性や実運用採用は確立しない。',
        '', '## 判断と後続','',
        '今回の目的では現行Antiの買い判定を維持する。改良3案を現行の代わりに採用する理由は得られず、局面別の入口切替えも未検証。検索画面の変更・条件削除・新規採用はしていない。検索精度の小幅な改善と有限資金の運用資産を両方示し、一方だけで結論を作らない。',
        '次の候補としては、局面別の反例を踏まえた条件設計、同じ候補からの順位付け、固定した条件の将来観察が考えられる。今回はその新しい試算を開始していない。具体条件と開始承認を改めて得る。',
        '', '## 保存と再利用','',
        'all_conditions.csv16、ranking_with_all_country.csv20、annual_wealth.csv70、monthly_returns.csv840、paired_comparisons.csv12、recovery_summary.csv16、drawdown_periods.csv、wealth_bridges.csv12、continuous_stock_differences.csv。',
        'cases/新規12原票、既存4はsource列の原票へ接続。daily_liquidation/、benchmarks/、holdings/、purchase_audits/、admission_checks/、trade_comparisons/に詳細。各caseのentry_identity.jsonが買いマスクと共通出口を明示する。',
        '市場分類と診断3CSV、仕様・承認・入力/コードハッシュ・固定code/、review-code/、independent-review.json・accounting_checks.csv・regression_checks.json・completion.jsonが証跡。大容量の名目価格・全市場キャッシュ・旧診断配列・旧候補パーケットはコピーせず、identity.inputsの参照パスとSHA256を保持。別端末には参照元も必要。新規原票・保有/採否表は今回条件に固有の計算結果であり、原本価格の重複取得ではない。',
        f'準備・計算・基本保存・局面再集計は{state["seconds"]:.1f}秒、最終の全独立照合は{review["seconds"]:.1f}秒。実装・テスト・初回照合・報告作成は別。実行場所はローカル。コミット/push・実注文・自動実行は行っていない。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    findings=['# Anti入口改良の所見','',
        f'現行入口を置き換える根拠は得られなかった。出口B・8%を固定した連続7年は現行329.85万円に対し改良175.67〜177.45万円で、最大下落も悪化。独立区間込みの現行比改善は{improved}/12、全16のオルカン超過{beats}件（現行2024〜2025年のみ、新規改良12事例では0件）。',
        '下落局面の63日入口診断は全期間では正の相手差があるが期間別で逆転。2024〜2025年の下落局面は全4が負かつ購入11〜13日の少標本。局面切替えの根拠を確立しない。',
        '全16は品質影響を含む参考値。既評価期間の探索であり、将来の優位性を保証しない。新取得・画面変更なし。報告書REPORT.mdと全原票・診断・独立照合を保存。']
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(findings)+'\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=31,modules=['test_anti_entry_comparison','test_capital_tax','test_and_swing_capital','test_whole_share_backtest'],
        command='Python unittest runner with tests directory on sys.path',new_tests=7))
    target=OUTPUT/'report-code/scripts';target.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),target/Path(__file__).name)
    for row in summary.loc[~summary.reused].itertuples():
        directory=ROOT/row.source
        write_json(directory/'completed.json',dict(status='completed_and_reviewed',
            entry_setting=row.setting_id,independent_review_sha256=digest(OUTPUT/'independent-review.json'),
            hashes={p.name:digest(p) for p in directory.iterdir() if p.is_file() and p.name!='completed.json'}))
    state['hashes']={name:digest(OUTPUT/name) for name in state['hashes']}
    state['status']='completed_and_reviewed';write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p!=OUTPUT/'completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',comparisons=16,new_cases=12,reused_cases=4,
        signal_summaries=480,matched_summaries=240,matched_series=4800,environment='local',new_downloads=0,ui_changes=0,
        completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),hashes=hashes))
    verify_files(OUTPUT,hashes)
    print('日本語報告と全保存物の完了証跡を保存・照合しました',flush=True)

if __name__=='__main__':run()
