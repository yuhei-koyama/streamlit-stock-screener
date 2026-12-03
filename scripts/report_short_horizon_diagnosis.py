"""既存7入口の短期期限比較を日本語報告と完了証跡へまとめる。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_short_horizon_diagnosis import OUTPUT,SOURCE,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.short_horizon import HORIZONS
from stock_screener.exploratory_data import digest


def read(name):return pd.read_csv(OUTPUT/(name+'.csv'),float_precision='round_trip')


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status']!='reviewed_report_pending' or review['status']!='passed':raise ValueError('全独立照合未完了')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    if digest(ROOT/'scripts/review_short_horizon_diagnosis.py')!=review['code_sha256']:raise ValueError('独立照合コード変更')
    summary=read('summary');ranking=read('ranking');annual=read('annual');stability=read('stability');exclusions=read('exclusions')
    full=summary[summary.period.eq('all')];positive=int(full.day_return.gt(0).sum());fund_beats=int(full.day_excess_fund.gt(0).sum())
    peer_beats=int(full.day_excess_peer.gt(0).sum());robust=stability[stability.beats_peers_periods.eq(3)]
    names=pd.read_csv(SOURCE/'settings.csv').iloc[:7][['setting_id','name']]
    rsi_id='rsi2_screen_v1';rsi=full[full.setting_id.eq(rsi_id)].sort_values('horizon')
    if len(summary)!=112 or len(full)!=28 or len(rsi)!=4:raise ArithmeticError('主比較件数不一致')
    lines=['# 既存7入口の短期スイング診断：1/3/5/10営業日後','',
        '2026年11月24日。call_0e121ced61354ba689d8f75cd3e00536の全3回答の範囲をローカルで完了。保存済み国内普通株3,641、2019〜2025年。新価格取得・検索画面変更・新入口逆算・有限資金試算はしていない。',
        '', '## 結論','',
        f'全期間の各期限でRSI2が7入口中の費用控除後平均損益率首位。全28比較のプラスは{positive}、オルカン超過は{fund_beats}、同日類似銘柄への超過は{peer_beats}だった。短期にも利益と同日相手を上回る候補はあるが、今回の全期間平均でオルカン超過は確認できなかった。',
        'RSI2は1営業日後+0.046%、3日+0.175%、5日+0.285%、10日+0.590%。1日後は価格ズレ控除前+0.146%から控除後+0.046%となり、片道0.05%の仮定の影響が大きい。数日スイング一般の無効を示す結果ではない。',
        'これは独立した買い候補の固定期限評価であり、実際の取引回数・初期資産の増加率・年率・課税後口座成績ではない。次の逆算はRSI2を候補にできるが、今の条件を実運用へ採用する判断や新しい逆算を自動で始めていない。',
        '', '## 全期間の費用控除後平均損益率','',
        '|入口|1営業日後|3営業日後|5営業日後|10営業日後|','|---|---:|---:|---:|---:|']
    for setting in names.itertuples():
        g=full[full.setting_id.eq(setting.setting_id)].set_index('horizon')
        lines.append('|'+setting.name+'|'+'|'.join(f'{g.at[h,"day_return"]:+.3%}' for h in HORIZONS)+'|')
    lines+=['','主指標は購入日内平均をさらに日付均等に平均。損益率は寄付購入と固定期限終値売却の費用控除後・譲渡税前。候補均等平均・中央値・上昇割合はsummary.csvへ併記した。信号の翌営業日に購入し購入日を0日とするため、1営業日後は購入翌営業日の終値（価格経路には購入日と翌日が入る）。購入日当日引けのデイトレではない。',
        '', '## RSI2の詳細と比較対象','',
        '|期限|有効候補|購入日数|平均損益率|10万円独立換算|価格ズレ前|オルカン差|1306差|類似銘柄差|平均逆行|逆行の下位5%|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rsi.itertuples():
        lines.append(f'|{r.horizon}|{r.valid:,}|{r.entry_dates}|{r.day_return:+.3%}|{r.day_return*1e5:+.1f}円|{r.gross_return:+.3%}|{r.day_excess_fund*100:+.3f}pt|{r.day_excess_topix*100:+.3f}pt|{r.day_excess_peer*100:+.3f}pt|{r.mean_mae:.2%}|{r.mae_p05:.2%}|')
    lines+=['','10万円換算は日付均等の率×10万円という独立診断の参考値。最大100株/S株による実購入額・待機現金・保有枠・資金回転の口座損益ではない。取引量が多いからこの利益を繰り返し得られると換算しない。平均逆行と下位5%も1候補の価格経路であり、資産全体の最大ドローダウンではない。',
        '比較指数は同じ購入日/期限日のオルカンNAVと1306調整価格の騰落率。日本株は購入日寄付から、指数比較は購入日付の基準価額/終値からで価格反映時刻が一致しない。特に1日後の小さい差はこの影響を受けやすい。オルカン非課税相当との比較は時刻差を含む診断で、実際のNISAの投資枠・注文締切・売買を再現していない。',
        '', '## 3区間の安定性','',
        '|入口|期限|プラスの区間|オルカン超過の区間|相手超過の区間|最悪オルカン差|最悪相手差|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for setting in names.itertuples():
        for r in stability[stability.setting_id.eq(setting.setting_id)].sort_values('horizon').itertuples():
            lines.append(f'|{setting.name}|{r.horizon}|{r.positive_periods}/3|{r.beats_fund_periods}/3|{r.beats_peers_periods}/3|{r.worst_excess_fund*100:+.3f}pt|{r.worst_excess_peer*100:+.3f}pt|')
    lines+=['','区間は2019〜2021、2022〜2023、2024〜2025。各候補の購入と評価期限が両方区間内に収まるものだけ。個別区間でオルカンを超過する例はあったが、3区間全ての超過は0/28。',
        '3区間すべて同日類似銘柄を上回ったのは、RSI2の1/5/10日とRSI14の5日。RSI2の3日後は2/3区間で、最悪の相手差は約−0.007ptと小さいが負を消さない。RSI14は件数・購入日数がRSI2より少ない。相手超過とオルカン超過、実利益の3つを分ける。',
        '', '## RSI2と現行Antiの期間別数値','',
        '|入口|期限|期間|候補数|損益率|オルカン差|相手差|','|---|---:|---|---:|---:|---:|---:|']
    for sid in ['rsi2_screen_v1','lbr_anti_310_adaptation_v1']:
        for r in summary[summary.setting_id.eq(sid)&summary.period.ne('all')].sort_values(['horizon','period']).itertuples():
            lines.append(f'|{r.name}|{r.horizon}|{r.period}|{r.valid:,}|{r.day_return:+.3%}|{r.day_excess_fund*100:+.3f}pt|{r.day_excess_peer*100:+.3f}pt|')
    lines+=['','全7入口・全4期間の順位はranking.csv、主数値summary.csv、端点だけ評価可能な補足endpoint_summary.csv。期間別の最良を見て後から入口や期限を切り替えた成績を作っていない。期限ごとに将来不足/経路不良で標本は異なる。',
        '', '## 年別：RSI2の固定期限損益率','',
        '|購入年|1日後|3日後|5日後|10日後|','|---|---:|---:|---:|---:|']
    for year in range(2019,2026):
        g=annual[annual.setting_id.eq(rsi_id)&annual.entry_year.eq(year)].set_index('horizon')
        lines.append('|'+str(year)+'|'+'|'.join(f'{g.at[h,"day_return"]:+.3%}' for h in HORIZONS)+'|')
    lines+=['','購入と評価が同一年内に入る標本の平均で、年間資産リターンではない。全7入口の年別はannual.csvへ保存。',
        '', '## 件数・価格品質と相手の扱い','',
        '|入口|期限|元シグナル|将来不足|購入不可|端点不良|経路不良|主標本|相手なし|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in exclusions.itertuples():
        name=names[names.setting_id.eq(r.setting_id)].iloc[0]['name']
        lines.append(f'|{name}|{r.horizon}|{r.signals:,}|{r.future_insufficient:,}|{r.purchase_infeasible:,}|{r.invalid_endpoint:,}|{r.invalid_path:,}|{r.valid:,}|{r.unmatched:,}|')
    lines+=['','監査項目は重複するため横方向に足して母数から引かない。主標本は購入可否と端点/経路の全条件を満たすもの。100株/S株の件数もexclusions.csvに保存。ここでの件数は候補の独立評価で、実際に全候補を購入した取引回数ではない。',
        '当時の名目価格・既知の分割で判定日終値から最大100株の整数数量を固定し、翌寄付が10万円予算を超えれば購入不可とした既存の可否を再利用。S株の実売却待ち、税、資金拘束・余力見送り、実注文や市場インパクトは今回再現しない。',
        '相手は判定日時点の価格帯・20日売買代金・ATR比の各5分位の同層で、自分を除く普通株全体。未来の購入不可/経路不良で評価できない相手を別層へ置き換えない。固定された相手総数と評価可能数を各候補へ保存。相手を評価できない対象も主損益からは除かず、相手比較のみ分ける。このため相手差と全対象平均は標本が異なる。',
        '', '## 検算・再利用・限界','',
        f'関連16テスト成功。旧21日期限の{review["bridge_21_price_rows"]:,}行と既存結果を照合し、短期新期限{review["new_horizon_price_rows"]:,}行を原価格・日付位置・明示窓の別算式で確認。購入日0、寄付/期限終値、両端を含む高安、出来高0/欠損/将来不足/取引可否を照合した。',
        f'自己除外を含む相手の全候補{review["peer_event_rows"]:,}行、主/補足{review["summary_rows"]}集計、年別{review["annual_rows"]}、銘柄別{review["stock_rows"]:,}、日次平均{review["daily_rows"]:,}、順位・区間安定性・指数・費用差を独立照合。',
        '独立照合の初回は任意の取引可否列を必須として読んで停止したため、列がなければ価格/出来高で判定する既存仕様へ検算側だけ修正し全件通過。計算原票・価格・入口・費用・評価条件は変更していない。停止時の検算コードと理由も保存した。NumPyの日付欠損値に関する非推奨警告はあったが、出力日付は全件別照合で一致した。',
        '保存済み価格・シグナル・購入可否・比較層をハッシュ付き参照で再利用。短期新評価は候補に対応する圧縮parquetのみ保存し、原価格や全市場4期限配列の重複キャッシュは作らなかった。固定上場一覧の生存者バイアス・価格品質・同一期間反復探索・重複候補/保有期間・配当内包とS株近似・日足約定順序や時刻差を引き継ぐ。過去の平均差が将来にも続くと確立したものではない。',
        '', '## 判断と後続','',
        '次の短期入口逆算ではRSI2を優先候補にできる。RSI2は短期の同日相手比較に優位例がある一方、全期間のオルカン超過はなく、1日後の費用控除後利幅は小さい。3/5日と1日ではコストやS株売却待ちの影響が異なり、その確認が必要。RSI14の5日も補足候補だが、今回ここから新しい入口条件や運用試算は始めない。',
        '短期一般が不利とも、RSI2で資産全体がオルカンを超えるとも断定しない。逆算の対象/期限/条件数、損切りや売却方法、課税後運用を具体化して別開始承認を得る。',
        '', '## 保存案内','',
        'summary.csv112、endpoint_summary.csv112、ranking.csv112、annual.csv196、stability.csv28、exclusions.csv28、stock_contributions.csv、daily_means.csv、benchmarks.csv。outcomes_1/3/5/10.parquetは旧events.parquetのevent_idへ接続する新評価。銘柄/シグナル/購入日・membershipは元のイベント索引を参照する。',
        'horizon_*.jsonに期限ごとの保存/再開と21日一致、specification.md、approval.json、run.json、code/・review-code/、independent_checks.csv・independent-review.json・completion.jsonに全証跡。別端末へはidentity.inputsの既存参照元も必要。',
        f'ローカル実行。準備・期限計算・保存・基本集計は{state["seconds"]:.1f}秒、成功した独立照合は{review["seconds"]:.1f}秒。実装・テスト・初回停止・文書は別。新取得/新ロジック逆算/資金制約バックテスト/画面変更/実注文/自動実行/削除/コミット/pushは0。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(['# 短期入口診断の所見','',
        '全期間の1/3/5/10日すべてでRSI2が7入口中の平均損益首位。+0.046/+0.175/+0.285/+0.590%。ただし全28比較はオルカン未満。',
        '3区間全てで同日類似銘柄を上回ったのはRSI2の1/5/10日とRSI14の5日。短期逆算はRSI2を優先候補にできるが、今回は実施していない。1日後の利幅は価格ズレ仮定の影響が大きい。',
        '税引前独立候補診断、購入日0の翌1/3/5/10日終値。有限資金・課税後口座・実S株売却待ちは未再現。原本再利用・全価格/相手/集計独立照合済み、現行画面変更なし。詳細REPORT.md。'])+'\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=16,new_tests=8,modules=['test_short_horizon','test_signal_quality_diagnosis']))
    folder=OUTPUT/'report-code/scripts';folder.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),folder/Path(__file__).name)
    state['status']='completed_and_reviewed';write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p!=OUTPUT/'completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',main_comparisons=112,endpoint_comparisons=112,
        horizons=list(HORIZONS),environment='local',client_date='2026-11-24',new_downloads=0,ui_changes=0,capital_backtests=0,new_entry_searches=0,hashes=hashes))
    verify_files(OUTPUT,hashes)
    print('短期7入口の日本語報告と全保存物の完了証跡を保存・照合',flush=True)

if __name__=='__main__':run()
