"""照合済み24形状の結果・候補なしを日本語で保存する。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_price_pattern_search import OUTPUT,metadata,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.price_pattern_search import HORIZONS,settings
from stock_screener.exploratory_data import digest

NAMES={'A':'値動き縮小後の高値更新','B':'急落後の反発','C':'上昇中の押し目回復'}
PERIOD_NAMES={'train':'2019〜2021年','validation':'2022〜2023年','assessment':'2024〜2025年','all':'2019〜2025年全体'}


def describe(s):
    if s['family']=='A':
        return f'前日まで{s["lookback"]}日高値超え、ATRが直前20日中央値の{s["contraction"]:g}倍以下、出来高{s["volume"]:g}倍以上、TOPIX相対20日が正'
    if s['family']=='B':
        return f'5日騰落率≦−{s["drop"]:.0%}、20日安値更新、終値位置≧{s["position"]:.0%}、前日'+('終値' if s['recovery']=='close' else '高値')+'回復'
    return f'上向き200日線より上、直前{s["touch"]}日内に20日線接触、前日高値超え、出来高{s["volume"]:g}倍以上、TOPIX相対条件'+('あり' if s['relative'] else 'なし')


def table(rows,columns):
    return ['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]]


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status']!='reviewed_report_pending' or review['status']!='passed':raise ValueError('独立照合完了待ち')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    verify_files(ROOT,review['code'])
    for relative,sha in review['code'].items():
        if digest(OUTPUT/'review-code'/Path(relative).name)!=sha:raise ValueError('独立照合コード控え不一致')
    summary=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip')
    ranked=summary.copy();ranked['support']=ranked.valid.ge(500)&ranked.entry_dates.ge(50)
    ranked['positive_excess']=ranked.day_excess_fund.gt(0);ranked['positive_return']=ranked.day_return.gt(0)
    ranked['eligible_candidate']=ranked.support&ranked.positive_excess&ranked.positive_return
    ranked['rank']=ranked.groupby(['period','horizon']).day_excess_fund.rank(ascending=False,method='min')
    ranked['matched_fund_return']=ranked.day_return-ranked.day_excess_fund
    ranked=ranked.sort_values(['period','horizon','rank','setting_id'])
    ranked.to_csv(OUTPUT/'ranking.csv',index=False,float_format='%.17g')
    pd.DataFrame([dict(**s,description=describe(s)) for s in settings()]).to_csv(OUTPUT/'settings_ja.csv',index=False,encoding='utf-8-sig')
    tickers,days,bench,arrays=metadata();eligible_count=int(arrays['eligible'].sum())
    with np.load(OUTPUT/'signals.npz') as z:
        mask,ready=z['masks'],z['ready']
        readiness=[dict(setting_id=s['setting_id'],family=s['family'],eligible=eligible_count,ready=int(ready[:,j].sum()),
            missing_used_features=int(eligible_count-ready[:,j].sum()),signals=int(mask[:,j].sum()),ready_not_passing=int((ready[:,j]&~mask[:,j]).sum())) for j,s in enumerate(settings())]
    for r in readiness:
        if r['ready']!=r['signals']+r['ready_not_passing'] or r['eligible']!=r['ready']+r['missing_used_features']:raise ArithmeticError('準備可否の接続不一致')
    pd.DataFrame(readiness).to_csv(OUTPUT/'feature_readiness.csv',index=False)
    selected={m:json.loads((OUTPUT/(m+'-selection.json')).read_text(encoding='utf-8')) for m in ('staged','full')}
    allrows=ranked[ranked.period=='all'];best={h:allrows[(allrows.horizon==h)&allrows.support].sort_values(['day_excess_fund','mean_mae','setting_id'],ascending=[False,False,True]).iloc[0] for h in HORIZONS}
    overall_wins=int(allrows.positive_excess.sum());supported_wins=int(allrows.eligible_candidate.sum())
    text=['# 価格形状からの新入口24設定：逆算診断', '',
        '2026年11月24日。承認call_2cf206b8dc0a48598cd7af2d6c3077a5に沿って、3系統各8設定の実装・診断・独立照合・保存を完了。回答②により、段階別に加えて全期間選択を比較した。保存済み国内普通株3,641・2019〜2025年、ローカル実行。', '',
        '## 結論', '',
        f'全期間の24設定×4期限＝{len(allrows)}比較で、費用後の平均オルカン超過は{overall_wins}件。支持件数・利益・オルカン超過を満たす候補も{supported_wins}件だった。段階別の最終候補{len(selected["staged"]["selected"])}、全期間選択の最終候補{len(selected["full"]["selected"])}。今回の目的に対して、この24設定の採用を進める根拠は得られなかった。', '',
        '段階別は2019〜2021年の作成段階で条件を満たす設定がなく、2022〜2023年の選定へ進める候補はなかった。後から2022〜2023年の良い設定を拾って段階別候補へ戻していない。全期間を使って選んでも候補なしだった。', '',
        '既存RSI2への追加条件だけでなく、価格形状を直接買いシグナルにした今回の範囲でもオルカン超過は確認できなかった。ただし24個の仮説と4期限の診断結果であり、他のあらゆる買い条件や出口運用に一般化しない。検索画面は変更していない。', '',
        '## 期限別：全期間でオルカン差が最も良かった設定', '',
        '最低500件・50購入日を満たす設定の中で表示。損益率は税引前・費用控除後、同じ購入日を均等にした平均。オルカンも各設定の購入日・期限に合わせた値で、候補によって比較する日付が異なる。年率・口座利益ではない。', '']
    text+=table([[f'{h}日後',best[h].setting_id,f'{best[h].valid:,}',f'{best[h].day_return:.3%}',f'{best[h].matched_fund_return:.3%}',f'{best[h].day_excess_fund*100:+.3f}',f'{best[h].mean_mae:.2%}'] for h in HORIZONS],
                ['期限','設定ID','有効候補数','株式平均損益','対応オルカン','差pt','平均最大逆行'])
    text+=['','平均最大逆行は候補ごとの価格下落を平均した値で、資産全体の最大ドローダウンではない。上表は全期間結果を見た事後的な説明用ランキングで、未使用期間での優秀さを示さない。','','## 系統別と期間別','','各系統の8設定×4期限について、オルカン超過した比較数を表示。括弧内は支持500件・50日と平均利益も満たす数。','']
    rows=[]
    for fam in 'ABC':
        row=[NAMES[fam]]
        for p in ('train','validation','assessment','all'):
            g=ranked[(ranked.family==fam)&(ranked.period==p)]
            row.append(f'{int(g.positive_excess.sum())}/{len(g)}（{int(g.eligible_candidate.sum())}）')
        rows.append(row)
    text+=table(rows,['系統','2019〜2021','2022〜2023','2024〜2025','全期間'])
    text+=['','2022〜2023年だけの超過例は、その区間での反例・相場依存を知る資料として全件保存した。全期間や後半でも通じる条件として採用しない。','','## 24設定の買い条件','','同じシグナルが連続する日はそれぞれ別の独立候補。選定設定以外を勝手に除かず、24設定の全結果を残した。','']
    text+=table([[s['setting_id'],describe(s)] for s in settings()],['設定ID','当日引けまでの買い条件'])
    text+=['','高値・安値更新は前日までの窓と比較する。Bの5日下落率は反発当日を含み、終値位置は(終値−安値)/(高値−安値)。Cの接触は前日までの窓で、その日の安値≦その日の20日線≦高値。AのATR14はWilder方式で当日値を直前20日の中央値と比較。使わない200日線などの欠損を、A/Bの判定不可理由にはしない。','','## 選び方と期間の扱い','','段階別は2019〜2021年で各系統・各期限の最良を最大12候補に絞り、2022〜2023年で最大3つの異なる設定を固定し、2024〜2025年で確認する。今回は作成段階で0候補。全期間選択は同じ24設定の2019〜2025年全体の集計から最大3候補を選ぶ方式で、探索や閾値を追加していない。こちらも0候補。','','選定には、件数500以上・購入日50日以上・日付均等平均損益が正・日付均等オルカン差が正のすべてが必要。同点は平均最大逆行が小さい順。設定が複数期限で残る場合は選定期間で最良の期限を残す。段階別を固定してから後半・全期間の成績を集計し、全期間の結果を段階別へ戻さなかった。全384結果の保存は選定とは分離した。','','2019〜2025年は本プロジェクトで既に評価済みの期間。段階別でも真の未使用検証とは呼ばず、全期間選択は同じ期間で探して評価した成績と明記する。','','## データの再利用と保存量','','原本価格・全市場キャッシュは参照のみで複製せず、特徴も一時計算した。signals.npzは準備可否・成立マスク、events.parquetは新24設定の重複をまとめた候補IDで、元価格を含まない。','']
    reuse=[]
    for h in HORIZONS:
        marker=json.loads((OUTPUT/f'horizon_{h}.json').read_text(encoding='utf-8'))
        reuse.append([h,f'{marker["reused"]:,}',f'{marker["new"]:,}', '既存全株全日配列' if h in (21,63) else '既存短期候補＋新規不足分'])
    text+=table(reuse,['期限','再利用候補','追加保存候補','参照方法'])
    text+=['',f'全設定をまとめたユニーク候補は{state["events"]:,}件。新規候補の5日・10日期限だけをnew_outcomes_*.parquetに保存し、旧候補は元ファイルへの参照とした。全候補の入力・結果のハッシュ、コードと実行環境を固定し、不一致のまま再開しない。','','## 条件・解釈の制約','','翌営業日寄付で購入し、購入日を0として5/10/21/63営業日後の終値で評価。株式の手数料0%、成行スリッページ片道0.05%。固定期限まで損切り・利確は置かない。費用後・譲渡税前の独立取引で、資金拘束・保有重複・再投資・年次課税・実際のS株売却待ちは含まない。名目価格/分割を使う10万円・最大100株/不足時S株の購入可否は、既存の全件照合済み配列を継承する。','','当日適格性、必要特徴、翌寄付購入可否、端点と途中の価格経路を分離し、主成績は購入可能かつ経路を確認できる候補で集計した。期限不足・特徴不足・出来高0等の除外件数はexclusions.csvとfeature_readiness.csvへ保存。除外理由は重なる場合があり、各列を足して総除外数にしない。','','株式寄付と投信基準価額、1306.T終値の時刻差があり、同一時刻で取引できる比較ではない。配当内包調整価格、固定対象の生存者バイアス、反復候補・重複期間、同期間の繰り返し探索を引き継ぐ。今回のプラス率を年率や初期100万円の資産増加へ換算しない。','','## 照合と参照先','',
        f'関連23自動テスト成功。人工欠損系列でも別式の24判定・4期限を事前検算。独立照合は全銘柄の準備/成立{review["signal_comparisons"]:,}組、候補の期限価格{review["event_price_rows"]:,}行、基本{review["summary_rows"]}・年別{review["annual_rows"]}・銘柄別{review["stock_rows"]:,}・日次{review["daily_rows"]:,}集計、初期2区間{review["early_matches"]}一致、段階別/全期間の2選定を確認した。購入可否・株数は元の全件照合証跡とSHAを確認して再利用し、全候補で参照一致を再確認した。','',
        f'本計算・保存{state["seconds"]:.1f}秒、成功した独立照合{review["seconds"]:.1f}秒。開発・テスト・文書・再試行前の停止時間は別。照合処理は、全銘柄シグナル一致後に読み込み指定不足、続いて旧価格入力の列省略形式への未対応で停止した。照合処理だけ修正し、旧/新形式の4期限を追加検算して全件を再照合した。2回のコードと理由はreview-attempt-01/02.*に保持し、元計算や価格は変えていない。日時配列を作る際にNumPyの将来仕様変更に関する警告も出たが、現行環境では計算完走し、全候補の日付も別式で一致を確認した。','',
        '- summary.csv／ranking.csv：全384比較と支持条件・オルカン差の順位。',
        '- annual.csv：各年内で購入・期限が完結する672集計。口座年利ではない。',
        '- stock_contributions.csv／daily_means.csv：銘柄・日付の偏りと損益。',
        '- settings_ja.csv／feature_readiness.csv／exclusions.csv：全条件・特徴準備・除外。',
        '- staged-selection.json／full-selection.json／early_summary.csv：選定と事前固定。',
        '- signals.npz／events.parquet／outcome_links_*.parquet／new_outcomes_*.parquet：原票と既存期限参照。',
        '- code/／review-code/／run.json／independent-review.json／completion.json：入力・コード・同一性・完了証跡。','',
        '別端末へはrun.jsonの入力参照先も引き継ぐ。新取得・価格補正・検索画面変更・有限資金試算・削除は実施していない。今回承認範囲の未処理なし。課税後の運用試算や別仮説の追加は別途開始承認が必要。','']
    (OUTPUT/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')
    cut=text.index('## 期限別：全期間でオルカン差が最も良かった設定')
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(text[:cut])+ '\n詳細はREPORT.md、全結果はsummary.csvを参照。\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=23,modules=['test_price_pattern_search','test_entry_horizon_diagnosis','test_short_horizon'],independent_fixture='24シグナル・全特徴・4期限を人工欠損系列で別式照合済み'))
    dest=OUTPUT/'report-code'/Path(__file__).name;dest.parent.mkdir(exist_ok=True);shutil.copy2(__file__,dest)
    state['status']='completed_and_reviewed';write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in sorted(OUTPUT.rglob('*')) if p.is_file() and p.name!='completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',approval='call_2cf206b8dc0a48598cd7af2d6c3077a5',hashes=hashes))
    verify_files(OUTPUT,hashes)
    print('新24設定の日本語報告・完了ハッシュ保存成功',len(hashes),'ファイル')


if __name__=='__main__':run()
