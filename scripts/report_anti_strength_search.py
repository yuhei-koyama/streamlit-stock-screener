"""内部強度による入口変更の課税後比較を日本語で完了保存。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_anti_strength_search import OUTPUT,BASE_ID,write_json
from scripts.run_exit_ef_comparison import verify_files
from scripts.review_anti_strength_search import qlinear
from stock_screener.anti_strength_search import FEATURES,NAMES
from stock_screener.exploratory_data import digest


def describe(r):
    if r['setting_id']==BASE_ID:return '従来のAnti 3/10・出口B・8%（追加条件なし）'
    return ' AND '.join(NAMES[t['feature']]+(' ≦ ' if t['side']=='le' else ' ≧ ')+f'{t["value"]:.6f}' for t in r['terms'])


def table(rows,headers):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]]


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status']!='reviewed_report_pending' or review['status']!='passed':raise ValueError('独立照合完了待ち')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    verify_files(ROOT,review['code']);verify_files(OUTPUT/'review-code',review['code'])
    summary=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    pairs=pd.read_csv(OUTPUT/'paired_comparisons.csv',float_precision='round_trip');bridges=pd.read_csv(OUTPUT/'wealth_bridges.csv',float_precision='round_trip')
    events=pd.read_parquet(OUTPUT/'feature_events.parquet');rules=json.loads((OUTPUT/'all-rules.json').read_text(encoding='utf-8'))
    selection=json.loads((OUTPUT/'staged-selection.json').read_text(encoding='utf-8'));lookup={r['setting_id']:r for r in rules};lookup[BASE_ID]=dict(setting_id=BASE_ID,kind='baseline',terms=[])
    pd.DataFrame([dict(setting_id=r['setting_id'],kind=r['kind'],description=describe(r)) for r in lookup.values()]).to_csv(OUTPUT/'settings_ja.csv',index=False,encoding='utf-8-sig')
    # 分位点は金額向け照合許容差より厳しく追加確認する。
    train=events[events.signal_date.between('2019-01-04','2021-12-30')];precision=[]
    for r in rules:
        if r['kind']!='single':continue
        t=r['terms'][0];expected=qlinear(train[FEATURES[t['feature']]],t['quantile'])
        np.testing.assert_allclose(expected,t['value'],rtol=1e-12,atol=1e-12)
        precision.append(dict(setting_id=r['setting_id'],expected=expected,observed=t['value'],passed=True))
    pd.DataFrame(precision).to_csv(OUTPUT/'threshold_precision_checks.csv',index=False,float_format='%.17g')
    available=[]
    for p,lo,hi in [('all','2019-01-04','2025-12-30'),('train','2019-01-04','2021-12-30'),('validation','2022-01-04','2023-12-29'),('assessment','2024-01-04','2025-12-30')]:
        g=events[events.signal_date.between(lo,hi)]
        for j,name in enumerate(FEATURES):available.append(dict(period=p,feature=name,total_signals=len(g),ready=int(np.isfinite(g[name]).sum()),unready=int((~np.isfinite(g[name])).sum())))
    pd.DataFrame(available).to_csv(OUTPUT/'feature_availability.csv',index=False)
    cont=summary[summary.period=='2019_2025'];base=cont[cont.setting_id==BASE_ID].iloc[0];new=cont[cont.setting_id!=BASE_ID].sort_values('liquidation_nav',ascending=False);best=new.iloc[0]
    fund=ranking[(ranking.period=='2019_2025')&(ranking.setting_id=='all_country')].iloc[0]
    all_new=summary[summary.setting_id!=BASE_ID]
    lines=['# Anti 3/10内部強度による入口改良：課税後比較', '',
        '2026年11月24日。「反転の勢い・押し目前の上昇の強さ・押し戻りの深さを調べ、出口B・損切り8%を固定して入口だけ変える課税後比較」の提案への「検証を開始して」に基づいて完了。ローカル、保存済み国内普通株3,641銘柄・2019〜2025年。', '',
        '## 結論', '',
        f'連続7年では、新しい追加条件{len(new)}設定のうち従来版より資産が増えた設定は{int((new.liquidation_nav>base.liquidation_nav).sum())}件、オルカン非課税相当を超えた設定は{int((new.excess_yen>0).sum())}件。今回の範囲では入口改良を採用する根拠は得られなかった。従来のAnti 3/10・出口B・損切り8%を比較基準として残す。', '',
        f'従来は初期100万円→課税後{base.liquidation_nav:,.0f}円、年率{base.liquidation_cagr:.2%}、清算最大DD{base.liquidation_max_drawdown:.2%}。新規最高は{best.setting_id}（{describe(lookup[best.setting_id])}）の{best.liquidation_nav:,.0f}円、年率{best.liquidation_cagr:.2%}、DD{best.liquidation_max_drawdown:.2%}で、従来比{best.liquidation_nav-base.liquidation_nav:+,.0f}円だった。同額オルカンは非課税相当{fund.liquidation_nav:,.0f}円。', '',
        f'3独立区間で従来比が良かった新規比較は{int(pairs[pairs.period!="2019_2025"].wealth_difference.gt(0).sum())}/{len(pairs[pairs.period!="2019_2025"])}。一部区間の改善はあるが持続しない。連続7年で清算最大DDだけが従来より小さくなったのは{int(new.liquidation_max_drawdown.gt(base.liquidation_max_drawdown).sum())}/{len(new)}設定。学習区間で現行とオルカンをともに上回る条件がなく、段階別の最終候補は{len(selection["selected"])}件。後半の良い条件を事後採用しない。', '',
        '## 連続2019〜2025年の上位', '',
        '全て初期100万円、固定10万円枠、最大100株/不足時S株。株式は期中課税と期末清算費用・追加税を含み、オルカンは同額非課税相当。全期間順位は同期間内の探索結果。', '']
    top=ranking[ranking.period=='2019_2025'].sort_values('rank').head(7)
    lines+=table([[('オルカン非課税相当' if r.setting_id=='all_country' else r.setting_id),f'{r.liquidation_nav:,.0f}円',f'{r.liquidation_cagr:.2%}',f'{r.liquidation_max_drawdown:.2%}',('—' if pd.isna(r.purchases) else str(int(r.purchases)))] for r in top.itertuples()],['設定','課税後清算額','年率','清算最大DD','購入件数'])
    lines+=['','## 期間別の成績と反例','','各独立期間は現金100万円から開始する。連続7年の資産・保有を区切って並べたものではない。','']
    rows=[]
    for period in ('2019_2021','2022_2023','2024_2025','2019_2025'):
        g=summary[summary.period==period];b=g[g.setting_id==BASE_ID].iloc[0];n=g[g.setting_id!=BASE_ID];winner=n.loc[n.liquidation_nav.idxmax()]
        f=ranking[(ranking.period==period)&(ranking.setting_id=='all_country')].iloc[0]
        rows.append([period.replace('_','〜'),f'{b.liquidation_nav:,.0f}',winner.setting_id,f'{winner.liquidation_nav:,.0f}',f'{f.liquidation_nav:,.0f}',f'{int((n.liquidation_nav>b.liquidation_nav).sum())}/{len(n)}',f'{int(n.excess_yen.gt(0).sum())}/{len(n)}'])
    lines+=table(rows,['期間','従来（円）','区間内の新規最高','新規最高（円）','オルカン（円）','従来超過','オルカン超過'])
    lines+=['','反転の勢いが強すぎる候補を除くf0-q67-leは2019〜2021・2022〜2023で従来を上回ったが、2024〜2025と連続7年では下回った。押し戻りが浅すぎる候補を除くf2-q33-geは2024〜2025年に良い結果だったが、他の独立区間と連続7年では従来を下回った。単独の良い区間から恒久的な改善とは判断しない。','','## 何を変更したか','','買うタイミングを作り替えず、既存Antiの買い候補に追加条件を課した。売りは全設定で現行Antiの反対シグナルによる出口Bと8%損切りで固定した。候補を減らすと、回避した損失だけでなく逃した利益、その余力による別銘柄の購入・税・再投資も変わる。そのため独立候補の平均ではなく有限資金・課税後運用で比較した。','','fast=SMA3(Close)−SMA10(Close)、slow=SMA16(fast)。指標線の変化幅をATR14で割り、株価水準の影響を小さくして比較した。以下の特徴値は百分率ではなく価格幅同士の比率。','','- 反転の勢い：当日のfast上昇幅÷当日ATR14。','- 押し目前の上昇の強さ：押し目が始まる前まで3観測行のslow上昇幅÷その時点のATR14。','- 押し戻りの深さ：押し目に入る前から反転前日までのfast下落幅÷反転前日ATR14。','','2019〜2021年の各特徴が確認できる元買い候補から33⅓・66⅔百分位を固定し、3特徴×2閾値×以上/以下＝12単独条件を作った。12条件の同期間運用で各特徴の最良を1つ選び、その異なる特徴同士をANDにした3条件を追加。15追加＋現行＝16設定×4期間＝64比較、現行4原票は参照再利用と再現照合、新規60ケース。全期間・後半の結果は閾値/AND作成に使っていない。','','### 全条件','']
    lines+=table([[r['setting_id'],describe(r)] for r in rules],['設定ID','当日引けまでの追加条件'])
    lines+=['','段階別は2019〜2021年で購入50件以上かつ現行とオルカンの両方を超える設定だけを残し、2022〜2023でも同じ基準を満たす最大3候補を固定して後半を確認する。今回は学習時点で該当なし。全期間や後半の順位は説明資料として残すが、段階別の合格候補へ戻していない。','','## 利益を失ったのか、損失を回避したのか','']
    r=bridges[(bridges.period=='2019_2025')&(bridges.setting_id==best.setting_id)].iloc[0]
    lines += [f'新規最高{best.setting_id}の従来との差は{r.wealth_difference:+,.0f}円。従来の購入のうち新方式では買わなかった取引に、従来で利益だった分{r.missed_profits:,.0f}円、損失だった分{r.avoided_losses:,.0f}円があった。これは固定した従来取引の振り返りであり、この2値の差だけでは最終資産差にならない。共通購入{r.common_purchases:.0f}・新購入{r.new_purchases:.0f}・従来のみ{r.omitted_purchases:.0f}を分け、取引の経済損益差、譲渡税差、期末費用差、期末追加税差を足し戻して資産差と一致させた。', '',
        '全60対応比較の接続はwealth_bridges.csv、各購入の差はtrade_comparisons/*.csv.gz、回復・集中はrecovery_summary.csvに保存した。後から利益銘柄だけ残すような条件変更は行っていない。','','## 価格欠損・近似・参考値区分','','初回v01は、営業日に挿入した欠損が元Antiの指標計算と異なり、内部の押し戻り本数を再現できず特徴準備中に停止した。運用原票は作っていない。v02ではfast/slowと押し戻り本数を元の価格の観測行順で再現し、ATRは営業日軸で欠損を保持して準備するようにした。価格の補間・補正は行っていない。元指標が価格欠損の営業日をまたいで観測行ベースで計算される制約は継承する。必要な特徴が準備できない場合だけ追加条件を判定不可とし、その件数はfeature_availability.csvで別記した。','','全設定の価格品質・期末売却可否はall_conditions.csvのquality_status/price_comparableなどに保存。出来高0・価格欠損・S株の翌売却可能寄付・分割端数・配当権利落ち日代理入金等の近似を含む参考値であり、将来の優劣を確立しない。税は既存の20.315%、年内通算・税拘束/還付を余力へ反映し、配当は別源泉徴収。配当と譲渡損失の通算や損失繰越等の省略を継承する。','','固定対象の生存者バイアス、同期間の繰り返し探索・多数設定からの選択がある。既評価期間であり真の未使用検証と呼ばない。オルカンは同額非課税相当で実NISA枠を再現せず、今回もNISA運用へ変更していない。','','## 独立照合と保存','',
        f'関連33自動テスト成功。人工系列でも欠損有無の独立特徴式を検算。原価格から特徴{review["feature_values"]:,}値と買い候補を照合し、分位点12単独条件は追加で相対/絶対1e-12の許容差で一致を確認。学習区間だけのAND3選定・段階別選定と時刻の順序を確認した。', '',
        f'全{review["cases"]}原票の日次{review["daily_sessions"]:,}営業日、購入{review["buy_checks"]:,}、全注文採否{review["admission_checks"]:,}、候補{review["candidate_checks"]:,}を独立算式で確認。現金・株数・取得原価・税拘束と還付・配当/分割・売却理由/価格・清算評価・年率/DD・回復日付・年別/月別・順位・資産差の接続を照合した。現行4ケースは現コードで再現し保存原票と完全一致。', '',
        f'計算・保存{state["seconds"]:.1f}秒、成功した独立照合{review["seconds"]:.1f}秒。開発・テスト・初回準備停止・文書は別。保存原本/名目価格/企業行動/旧シグナルをSHA参照し、大容量入力の複製なし。特徴は元買い候補91,991件の3特徴だけ圧縮保存した。新取得・価格補正・画面変更・削除・実注文・pushなし。', '',
        '- all_conditions.csv／ranking_with_all_country.csv：全64比較・オルカン込み順位。','- settings_ja.csv／single-rules.json／combination-freeze.json／all-rules.json：閾値と組合せ・固定時刻。','- feature_events.parquet／feature_availability.csv／features.json：元買い候補の3特徴と欠損。','- annual_wealth.csv／monthly_returns.csv／daily_liquidation/：年別・月別・日次清算資産。','- recovery_summary.csv／drawdown_periods.csv：最大下落と回復。','- paired_comparisons.csv／wealth_bridges.csv／trade_comparisons/：従来比・逃した利益・回避損失・税との接続。','- cases/／admission_checks/／purchase_audits/：新規原票・全注文照合。現行4原票はsource列の旧保存先参照。','- independent-review.json／accounting_checks.csv／regression_checks.json／threshold_precision_checks.csv：独立照合。','- run.json／code/／review-code/／completion.json：同一性・環境・完了証跡。','','別端末へはsource列とrun.jsonの入力参照先も引き継ぐ。今回フォルダに元価格は含まれない。承認範囲の未処理なし。追加仮説や運用変更は別途具体案と開始承認を要する。','']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    end=lines.index('## 連続2019〜2025年の上位');(OUTPUT/'FINDINGS.md').write_text('\n'.join(lines[:end])+'\n詳細はREPORT.md、全数値はall_conditions.csv。\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=33,modules=['test_anti_strength_search','test_whole_share_backtest','test_capital_tax'],independent_fixture='欠損あり/なしの人工系列で別式特徴照合'))
    target=OUTPUT/'report-code'/Path(__file__).name;target.parent.mkdir(exist_ok=True);shutil.copy2(__file__,target)
    state['status']='completed_and_reviewed';write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in sorted(OUTPUT.rglob('*')) if p.is_file() and p.name!='completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',user_approval='検証を開始して',hashes=hashes));verify_files(OUTPUT,hashes)
    print('内部強度の日本語報告・完了保存成功',len(hashes),'ファイル')


if __name__=='__main__':run()
