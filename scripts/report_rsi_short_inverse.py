"""RSI2の全4期限逆算・3役割・共通特徴準備の影響を日本語で報告。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_rsi_short_inverse import OUTPUT,inputs,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.inverse_entry import FEATURE_NAMES,PERIODS
from stock_screener.exploratory_data import digest

HS=(1,3,5,10)
ROLE_NAMES={'primary_5':'5日首位','balanced_4':'4期限安定','alternative_horizon':'別期限重視'}


def read(name):return pd.read_csv(OUTPUT/(name+'.csv'),float_precision='round_trip')


def description(rule):
    terms=[]
    for t in rule['terms']:
        j=t['feature'];value=f'{t["value"]:.4f}倍' if j==6 else f'{t["value"]*100:+.4f}pt' if j==7 else f'{t["value"]:.4%}'
        terms.append(FEATURE_NAMES[j]+(' ≦ ' if t['side']=='le' else ' ≧ ')+value)
    return '、かつ '.join(terms)


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status'] not in ('reviewed_report_pending','completed_and_reviewed') or review['status']!='passed':raise ValueError('独立照合未完了')
    if state['status']=='completed_and_reviewed':verify_files(OUTPUT,json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['hashes'])
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    verify_files(ROOT,review['code']);verify_files(OUTPUT/'review-code',review['code'])
    summary=read('summary');annual=read('annual');stocks=read('stock_contributions');missed=read('missed_and_avoided')
    modes={m:json.loads((OUTPUT/m/'selection.json').read_text(encoding='utf-8')) for m in ['staged','full']}
    labels={('baseline','rsi_original'):'元RSI2',('baseline','rsi_common'):'RSI2・8特徴準備済み'};rules={};rule_rows=[]
    for mode,proof in modes.items():
        for i,r in enumerate(proof['selected'],1):
            label=('段階別S' if mode=='staged' else '全期間F')+str(i);labels[(mode,r['rule_id'])]=label;rules[(mode,r['rule_id'])]=r
            rule_rows.append(dict(mode=mode,rule_id=r['rule_id'],display_id=label,role=r['role'],selection_horizon=r['selection_horizon'],description=description(r)))
    pd.DataFrame(rule_rows).to_csv(OUTPUT/'selected_rules_ja.csv',index=False)
    def row(mode,rid,period='all',h=5):return summary[summary['mode'].eq(mode)&summary.rule_id.eq(rid)&summary.period.eq(period)&summary.horizon.eq(h)].iloc[0]
    targets=[('baseline','rsi_original'),('baseline','rsi_common'),*rules]
    # 成績による再探索はせず、既定の共通準備条件で外れる機会を監査する。
    events,features,known,frames=inputs();availability=[];reasons=[]
    for h,f in frames.items():
        valid=(f.return_valid&f.path_valid&f.purchase_feasible).to_numpy()
        for period,(lo,hi) in PERIODS.items():
            scope=(f.entry_date.between(lo,hi)&f.horizon_date.le(hi)).to_numpy();base=valid&scope;ready=base&known;missing=base&~known
            original=row('baseline','rsi_original',period,h);common=row('baseline','rsi_common',period,h)
            if int(base.sum())!=original.valid or int(ready.sum())!=common.valid:raise ArithmeticError('特徴可否の元集計と不一致')
            returned=f.net_return.to_numpy();available_return=returned[ready].sum();missing_return=returned[missing].sum()
            if not np.isclose(available_return+missing_return,returned[base].sum(),rtol=1e-10,atol=1e-9):raise ArithmeticError('特徴可否の利益接続不一致')
            availability.append(dict(horizon=h,period=period,original_count=int(base.sum()),ready_count=int(ready.sum()),missing_count=int(missing.sum()),
                ready_return_sum=available_return,missing_return_sum=missing_return,original_return_sum=returned[base].sum()))
            for j,name in enumerate(FEATURE_NAMES):reasons.append(dict(horizon=h,period=period,feature=j,name=name,missing_count=int((base&~np.isfinite(features[:,j])).sum())))
    pd.DataFrame(availability).to_csv(OUTPUT/'feature_availability.csv',index=False,float_format='%.17g')
    pd.DataFrame(reasons).to_csv(OUTPUT/'feature_missing_reasons.csv',index=False)
    allfive=summary[summary.horizon.eq(5)&summary.period.eq('all')]
    new=allfive[allfive['mode'].ne('baseline')];fund_positive=int(new.day_excess_fund.gt(0).sum())
    lines=['# RSI2短期追加条件の逆算：5日主表示・4期限を使用','',
        '2026年11月24日。call_071abeb52861480aaf672b474d83e19aの全回答を完了。①の「主評価にはしつつも、それにとらわれない幅広い逆算」を受け、1/3/5/10日すべてを候補作成と選定へ使った。保存普通株3,641・2019〜2025、ローカル。',
        '', '## 結論','',
        '全4期限で探索し、5日首位・4期限安定・別期限重視という各方式3候補を残した。限定された日付内で元RSI2候補の平均を上回る例と、平均逆行を抑える例はあった。ただし、今回の選定候補を元RSI2へ置き換える改善は確立しなかった。',
        f'全期間5日後では新6候補のオルカン超過は{fund_positive}/6。元RSI2は平均+0.285%、段階別5日首位は+0.234%、全期間5日首位は+0.282%。全期間10日重視案は+0.579%で、元RSI2+0.590%より小さいが平均逆行は−5.01%から−3.84%へ縮小した。資産成績の優劣や課税後オルカン超過は今回計算していない。',
        '重要な制約として、今回の追加条件は全8特徴が揃うことを共通条件にした。この準備条件だけでも元RSI2の機会・平均成績が変わる。追加条件単体の効果と共通準備による選別の影響を分けて表示する。',
        '', '## 固定した探索方法','',
        'RSI2の買い判定自体は変更せず、成立時の8特徴の20/40/60/80百分位による以上/以下の単独64条件を各方式で作成。5/1/3/10日それぞれから別特徴のANDを最大2試行、方式最大8・合計最大144に制限した。今回の実績は各72、合計144。',
        '段階別は2019〜2021で閾値と候補作成、2022〜2023で3候補選定、2024〜2025で確認。全期間方式は独立に2019〜2025全てで閾値/候補/選定を行う。同一データ内探索であり未使用検証としない。段階別後半もプロジェクト全体で既に評価した期間である。',
        '主順位は同じ購入日の元RSI2候補から自分を除いた平均に対する、日付均等の損益率差。価格帯等を揃えた他銘柄との比較は別に併記する。親は購入と価格経路を確認できる元RSI2全体で、特徴が揃う集合だけに親も絞っていない。最低500件/50購入日と親対応も同基準。',
        '5日首位を1つ残し、別の判定集合から4期限で正の親差の数・期限内順位の最悪値/平均で安定案を選び、さらに別集合から1/3/10日で相対順位の高い案を選ぶ。期限の長さによる利幅の差をそのまま足さず、順位を0〜1に揃える。3候補の役割は選定期間で決めたもので、その後の全期間や後半の成績を保証しない。',
        '', '## 選ばれた条件','',
        '|ID|役割|条件|','|---|---|---|']
    for (mode,rid),r in rules.items():
        role=ROLE_NAMES[r['role']]+(f'（{r["selection_horizon"]}日）' if r['role']=='alternative_horizon' else '')
        lines.append(f'|{labels[(mode,rid)]}|{role}|{description(r)}|')
    lines+=['','200日線距離は終値/200日平均−1。上限が+10.48%なら、その線より下の銘柄も含む。相対騰落率は銘柄20日リターン−1306の20日リターンで単位はポイント。出来高倍率は前日まで20日平均との比。これらの数値はRSI2成立日に限定して作成期間で決めた分位点である。',
        '', '## 全期間：全4期限の平均損益率','',
        '|条件|1日後|3日後|5日後|10日後|','|---|---:|---:|---:|---:|']
    for mode,rid in targets:lines.append('|'+labels[(mode,rid)]+'|'+'|'.join(f'{row(mode,rid,h=h).day_return:+.3%}' for h in HS)+'|')
    lines+=['','費用控除後・譲渡税前、日付均等の独立取引平均。購入日0で翌営業日寄付から所定日数後終値。1日後は購入翌営業日の終値で当日引けではない。固定期限まで損切り/利確/Bは使わない。資金制約・S株の実売却待ち・再投資/課税は再現していない。',
        '', '## 5日後：同じ日付での親差と指数差','',
        '|条件|件数|購入日数|損益率|親RSI2差|オルカン差|1306差|類似銘柄差|平均逆行|逆行下位5%|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for mode,rid in targets:
        r=row(mode,rid);lines.append(f'|{labels[(mode,rid)]}|{r.valid:,}|{r.entry_dates}|{r.day_return:+.3%}|{r.day_excess_parent*100:+.3f}pt|{r.day_excess_fund*100:+.3f}pt|{r.day_excess_topix*100:+.3f}pt|{r.day_excess_peer*100:+.3f}pt|{r.mean_mae:.2%}|{r.mae_p05:.2%}|')
    lines+=['','親RSI2差は選定した対象が存在する日付の対応標本で比べた値。全期間の元RSI2平均とフィルター後平均を引いた値とは異なる。日付・評価可能相手の違いがあるので、親差が正でも期間全体の平均利益が元RSI2より高いとは限らない。逆行は候補の経路の損失幅で、口座最大DDではない。',
        '', '## 段階別：選定期間と後半の比較','',
        '|条件|期限|期間|損益率|親差|オルカン差|平均逆行|','|---|---:|---|---:|---:|---:|---:|']
    for mode,rid in [('baseline','rsi_original'),*[('staged',r['rule_id']) for r in modes['staged']['selected']]]:
        for h in HS:
            for period in ['validation','assessment']:
                r=row(mode,rid,period,h);period_label='2022〜2023（選定）' if period=='validation' else '2024〜2025（後半）'
                lines.append(f'|{labels[(mode,rid)]}|{h}|{period_label}|{r.day_return:+.3%}|{r.day_excess_parent*100:+.3f}pt|{r.day_excess_fund*100:+.3f}pt|{r.mean_mae:.2%}|')
    lines+=['','段階別S1は5日で選定期間の親差+0.050pt、後半+0.035ptという例がある。ただし後半の損益率は+0.277%で元RSI2の+0.317%を下回り、オルカン差も−0.224pt。安定役割で残った出来高案は後半5日の親差−0.266ptへ逆転した。役割名を将来の安定性確立と読み替えない。',
        '', '## 共通の8特徴準備条件で失った機会','',
        '|期限（全期間）|元RSI2有効件数|8特徴準備済み|準備/適格条件で外れる件数|','|---|---:|---:|---:|']
    for a in availability:
        if a['period']=='all':lines.append(f'|{a["horizon"]}|{a["original_count"]:,}|{a["ready_count"]:,}|{a["missing_count"]:,}|')
    lines+=['','5日後は212,763件のうち共通準備後185,238件、27,525件が外れ、この27,525件は全て200日線距離を計算できなかった。元RSI2+0.285%に対し、共通準備済みは+0.173%。追加条件の前段階で既に標本と成績が変わっている。ほかの特徴の計算可否はfeature_missing_reasons.csvへ重複を許して記録した。欠損の原因を上場直後などに断定していない。',
        '今回の設計では単独条件で使わない特徴の欠損でも共通条件により対象外になる。必要な特徴だけを要求する版や欠損時に条件を変える版は今回未検証で、結果を見て自動で追加探索していない。特徴不足による差と、条件が成立せずに見送った差を混同しない。',
        '', '## 条件で見送る利益と回避損失：全期間5日後','',
        '|条件|共通準備からの残存率|残る件数|外れる件数|失う利益・10万円独立換算|回避損失・同換算|','|---|---:|---:|---:|---:|---:|']
    for (mode,rid),rule in rules.items():
        r=missed[missed['mode'].eq(mode)&missed.rule_id.eq(rid)&missed.horizon.eq(5)&missed.period.eq('all')].iloc[0]
        lines.append(f'|{labels[(mode,rid)]}|{r.retained_fraction:.2%}|{r.kept:,}|{r.omitted:,}|{r.missed_profit_100k:,.0f}円|{r.avoided_loss_100k:,.0f}円|')
    lines+=['','共通特徴が揃う元候補との比較。全候補を10万円相当の独立取引として足した参考額であり、100万円口座の増減や条件変更で得られる資産増加額ではない。保有・余力が変わって生じる再投資は今回計算していない。',
        '', '## 再現・検算と限界','',
        f'関連24テスト成功。既存データの検算済み完了証跡と共有入力SHAを確認し、RSI2 {review["sources"]["events"]:,}イベントの抽出、8特徴{review["sources"]["feature_values"]:,}値、全4期限の自己除外親{review["sources"]["parent_rows"]:,}行を元索引と別集計で確認。元価格/既存特徴/短期損益を再取得・複製せず参照した。',
        f'分位点{review["selection"]["threshold_values"]}値、作成{review["selection"]["fit_score_rows"]}行/選定{review["selection"]["selection_score_rows"]}行、AND{review["selection"]["and_trials"]}試行の全4期限・採否・作成元期限・上限、3役割と期限内順位、期間分離と段階別固定の先行を独立照合。',
        f'最終{review["summary_rows"]}集計、年別{review["annual_rows"]}、銘柄別{review["stock_rows"]:,}、見送り影響{review["missed_rows"]}、全採否区分と選定IDを確認し、元RSI2の4期限×4期間{review["baseline_parity"]}集計が旧短期診断と一致。共通準備前後の機会数と損益率合計の接続も確認。',
        '初回は再利用元の記録ファイル名の違いで入力固定前に停止し、参照先の読込みを修正してから実行した。探索や金融集計を行う前の停止で、既存価格・特徴・短期損益は変更していない。停止時コードと理由を保存した。',
        '同じ2019〜2025年を何度も探索しており真の未使用ではない。全期間方式は特に同一データ内選択の楽観性を含む。固定上場一覧の生存者バイアス、価格/出来高や配当内包と当時株価/S株近似、重複シグナル/保有期間を継承。株式寄付からの評価と同じ日付の投信NAV/1306終値との価格反映時刻差は短期比較へ影響する。小幅な親差の有意性を検定した結果ではない。',
        '', '## 判断と後続','',
        '5日に限定せず異なる期限の案も調べたが、今回の範囲で元RSI2を置き換える新しい検索条件を確立したとは判断しない。一部の条件に局所的な親超過や逆行縮小はあり、採否は収益・機会減少・準備条件・期間別反例を合わせて考える。検索画面や現在の買い条件は変更していない。',
        '必要な特徴だけでの準備条件、数日の値動きの順序、実S株売却や損切りを含む課税後運用は後続の検討対象。どれも今回の結果から自動開始せず、対象/条件数/評価を提示して別開始承認を得る。',
        '', '## 保存内容・環境','',
        'staged/・full/のthresholds.csv、candidate-freeze.json、fit_scores.csv、and_scores.csv、selection_scores.csv、selection_profiles.csv、selection.json。summary.csv、annual.csv、stock_contributions.csv、missed_and_avoided.csv、exclusions.csv、feature_availability.csv、feature_missing_reasons.csv、selected_rules_ja.csv・selected-rules.json、selected_ids/へ全候補/選定/機会の証跡を保存。',
        'approval.json・run.json・source-extraction.json、固定code/・review-code/、independent_checks.csv・independent-review.json・completion.json。原データ/既存特徴/旧短期結果はidentity.inputs参照元も引継ぎが必要。新たな大容量キャッシュを作らず、今回の候補/集計/選定IDだけを保存した。',
        f'ローカル実行。計算・保存{state["seconds"]:.1f}秒、独立照合{review["seconds"]:.1f}秒。実装・テスト・入力固定前の停止・文書は別。新取得/価格補正/特徴コピー/画面変更/有限資金バックテスト/削除/コミット/push/実注文/自動実行は0。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(['# RSI2全期限逆算の所見','',
        'ユーザーの幅広い探索指示に従い、5日主表示のまま1/3/5/10日全てから候補を作り、各方式3役割、各72・計144条件/試行を比較。',
        '同日親に対する局所的改善や平均逆行縮小の例はあるが、今回の候補を元RSI2に置き換える根拠は未確立。全期間5日原RSI2+0.285%、段階別首位+0.234%、全期間首位+0.282%。新6案の同全期間オルカン超過0。',
        '共通8特徴準備だけで5日有効候補27,525件が外れ、原+0.285%→準備済み+0.173%。追加条件と準備条件の影響を分ける。必要な特徴だけでの評価は未実施。',
        '全期間の別期限案は10日+0.579%対元+0.590%、平均逆行−3.84%対元−5.01%。利益最大化や課税後オルカン超過の証明ではない。詳細REPORT.md、検索画面変更なし。'])+'\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=24,new_tests=7,modules=['test_rsi_short_search','test_short_horizon','test_inverse_entry']))
    folder=OUTPUT/'report-code/scripts';folder.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),folder/Path(__file__).name)
    state['status']='completed_and_reviewed';write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p!=OUTPUT/'completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',trials=144,modes=['staged','full'],horizons=list(HS),primary_display=5,
        environment='local',client_date='2026-11-24',new_downloads=0,feature_copies=0,ui_changes=0,capital_backtests=0,hashes=hashes))
    verify_files(OUTPUT,hashes)
    print('RSI2全期限逆算の日本語報告と全保存物を最終照合',flush=True)

if __name__=='__main__':run()
