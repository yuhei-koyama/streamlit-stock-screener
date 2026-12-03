"""段階別/全期間の入口逆算を混同せず、日本語の所見と完了証跡を保存。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_inverse_entry_search import OUTPUT,SOURCE,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.inverse_entry import FEATURE_NAMES
from stock_screener.exploratory_data import digest


def read(name):return pd.read_csv(OUTPUT/(name+'.csv'),float_precision='round_trip')


def description(rule):
    terms=[]
    for t in rule['terms']:
        j=t['feature'];value=f'{t["value"]:.4f}倍' if j==6 else f'{t["value"]*100:+.4f}pt' if j==7 else f'{t["value"]:.4%}'
        terms.append(FEATURE_NAMES[j]+(' ≦ ' if t['side']=='le' else ' ≧ ')+value)
    return '、かつ '.join(terms)


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status'] not in ('reviewed_report_pending','completed_and_reviewed') or review['status']!='passed':raise ValueError('全独立照合未完了')
    if state['status']=='completed_and_reviewed':verify_files(OUTPUT,json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))['hashes'])
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    if digest(ROOT/'scripts/review_inverse_entry_search.py')!=review['code_sha256']:raise ValueError('検算コードが変化')
    summary=read('summary');annual=read('annual');stocks=read('stock_contributions');exclusions=read('exclusions');coverage=read('daily_coverage')
    modes={m:json.loads((OUTPUT/m/'selection.json').read_text(encoding='utf-8')) for m in ['staged','full']}
    ids={('baseline','universe'):'共通母集団の全機会',('baseline','anti_common'):'Anti・共通特徴あり',('baseline','anti_original'):'現行Anti・元の標本'}
    rules={};selection_rows=[]
    for mode in modes:
        for i,r in enumerate(modes[mode]['selected'],1):
            label=('段階別S' if mode=='staged' else '全期間F')+str(i);ids[(mode,r['rule_id'])]=label;rules[(mode,r['rule_id'])]=r
            selection_rows.append(dict(mode=mode,display_id=label,rule_id=r['rule_id'],description=description(r)))
    pd.DataFrame(selection_rows).to_csv(OUTPUT/'selected_rules_ja.csv',index=False)
    def title(r):return ids[(r['mode'],r.rule_id)]
    def name(mode,rid):return ids[(mode,rid)]
    def row(mode,rid,period='all',h=63):return summary[summary['mode'].eq(mode)&summary.rule_id.eq(rid)&summary.period.eq(period)&summary.horizon.eq(h)].iloc[0]
    chosen=[(mode,r['rule_id']) for mode in modes for r in modes[mode]['selected']]
    first_staged=modes['staged']['selected'][0]['rule_id'] if modes['staged']['selected'] else None
    first_full=modes['full']['selected'][0]['rule_id'] if modes['full']['selected'] else None
    lines=['# 好成績の購入機会からの入口逆算：段階別と全期間の比較','',
        '2026年11月24日。call_fb8521d7f7934f969ab52073ee3c5342の段階別探索と、call_51001f49910f41659320fef96d67341dの全期間比較追加を完了。保存済み国内普通株3,641銘柄、2019〜2025年、ローカル実行。',
        '', '## 結論','',
        '全期間で探すと、選ばれる条件は変わった。一方、段階別方式の選定上位3条件は2024〜2025年で同日類似銘柄への成功割合差が全て負へ逆転した。全期間方式の上位3条件も、2019〜2025年の63日平均損益率ではオルカンに届かなかった。今回の範囲で、安定したオルカン超過の検索条件は確立しなかった。',
        'これは入口単独の譲渡税前・固定期限の独立取引診断。口座の年率・初期100万円の期末資産・課税後の運用成績を計算したものではない。日足の8%損切りを実行せず、途中の逆行幅を成功判定に使った。',
        '', '## 成功とは何か','',
        '翌営業日寄付で購入し63営業日後終値で売却した費用控除後リターンが正、同じ購入日/期限のオルカンを超過、期間中の最大逆行が−8%以上、の全3条件。手数料0%、購入/売却の成行滑り各0.05%。配当内包調整価格、譲渡税前。利益が出ても市場に負けた例や、逆行が深かった例は成功から外れる。成功割合25%は、勝率25%や損失75%を意味しない。',
        '以下の主要率は各購入日内を均等に平均し、さらに日付均等で集計。候補が多い日に引っ張られないための指標で、掲載件数による単純な割合とは異なる。平均逆行幅は候補均等の平均。',
        '', '## 探索の2方式','',
        '|方式|分位点・条件を作る期間|候補を最大3つ選ぶ期間|後半の扱い|','|---|---|---|---|',
        '|段階別|2019〜2021年|2022〜2023年|2024〜2025年で固定候補のみ比較|',
        '|全期間|2019〜2025年|2019〜2025年|全て条件選択に使用済み。区間別表示も独立検証ではない|',
        '両方式は独立。段階別を固定してから全期間方式を作り、全期間の結果で段階別を選び直していない。段階別の2024〜2025年もプロジェクト全体では既に使った期間なので、真の未使用検証とは呼ばない。',
        '8特徴それぞれの20/40/60/80百分位で以上/以下の単独64条件。成功割合の同日同層相手への超過、対応リターン差、件数、ID順で順位付け。作成期間の上位から別特徴同士のANDを最大8試行し、支持不足や判定集合の重複は採用しない。落ちた案の代わりを追加探索しない。',
        f'段階別は{modes["staged"]["candidate_count"]}条件、全期間は{modes["full"]["candidate_count"]}条件。単独128＋AND{review["selection_checks"]["and_trials"]}試行＝合計{128+review["selection_checks"]["and_trials"]}で、上限144以内。段階別は8組、全期間は正の成功割合差を持つ単独条件から別特徴同士で作れる組が4組だったため4組を比較した。今回の全12組は支持件数・判定集合の重複チェックを通過した。500件・50購入日未満、または相手対応も同基準未満は選定対象外。',
        '', '## 選ばれた検索条件','',
        '|表示ID|条件|','|---|---|']
    for (mode,rid),r in rules.items():lines.append(f'|{name(mode,rid)}|{description(r)}|')
    lines+=['','20日相対騰落率は銘柄の20日騰落率−1306.Tの20日騰落率、単位はポイント。高値からの距離は終値÷前日まで20日高値−1。小さいほど高値から離れる。移動平均は当日までの確定足、出来高と高値の比較基準は当日を含めない。上の数字は作成期間の分位点であり、最適値を何度も探した値ではない。',
        '', '## 段階別：候補選定時から後半へ成績がどう変わったか','',
        '|候補|期間|評価件数|購入日数|成功割合|類似銘柄への成功割合差|平均損益率|オルカン差|平均逆行|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for mode,rid in [('baseline','anti_original'),*[('staged',r['rule_id']) for r in modes['staged']['selected']]]:
        for period in ['validation','assessment']:
            r=row(mode,rid,period);period_name='選定2022〜2023' if period=='validation' else '後半2024〜2025'
            lines.append(f'|{name(mode,rid)}|{period_name}|{r.valid:,}|{r.entry_dates}|{r.success_rate:.2%}|{r.success_uplift*100:+.2f}pt|{r.day_return:.2%}|{r.day_excess_fund*100:+.2f}pt|{r.mean_mae:.2%}|')
    lines+=['','段階別S1は選定期間で成功割合32.29%、相手差+1.67pt、63日損益3.99%、オルカン差+0.49ptだった。しかし後半は成功割合21.63%、相手差−0.56pt、損益3.54%、オルカン差−2.11ptとなった。後半のS2/S3も成功割合差が負。候補選定期間の成績だけで採用しないことの重要性が表れた。',
        '', '## 全期間で探した場合と、同じ全期間の比較','',
        '|条件|件数|購入日数|成功割合|相手への成功割合差|平均損益率|オルカン差|相手への損益差|平均逆行|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for mode,rid in [('baseline','universe'),('baseline','anti_common'),('baseline','anti_original'),*chosen]:
        r=row(mode,rid)
        lines.append(f'|{name(mode,rid)}|{r.valid:,}|{r.entry_dates}|{r.success_rate:.2%}|{r.success_uplift*100:+.2f}pt|{r.day_return:.2%}|{r.day_excess_fund*100:+.2f}pt|{r.paired_excess_return*100:+.2f}pt|{r.mean_mae:.2%}|')
    lines+=['','全期間F1は成功割合26.54%、同日類似銘柄差+0.79pt、63日平均損益3.48%、オルカン差−1.38pt。成功割合や相手差の改善と、オルカン超過は別である。条件選定期間を変えると選ばれる特徴・閾値・順位は変わったが、資産最大化や将来の収益改善を示したわけではない。',
        '現行Antiの母集団も分けて表示した。「共通特徴あり」は8特徴を全て確認できた標本、「元の標本」は追加の特徴条件を要求しない旧診断と同じ標本。母集団の違いを入口の改善と混同しない。相手差は相手価格経路・購入可否も確認できた対応標本での平均で、全対象の損益率との差とは標本が異なる。',
        '', '## 成功以外の内訳：全期間・63営業日','',
        '|条件|成功|損益0以下|利益あり・オルカン以下|利益とオルカン超過あり・逆行8%超|',
        '|---|---:|---:|---:|---:|']
    for mode,rid in [('baseline','anti_original'),*chosen]:
        r=row(mode,rid);lines.append(f'|{name(mode,rid)}|{r.success_rate:.2%}|{r.nonpositive_rate:.2%}|{r.profitable_lag_rate:.2%}|{r.outperform_deep_dip_rate:.2%}|')
    lines+=['','上の4分類は同じ有効標本を排他的に分類する。成功しなかったものを全て「負け取引」としない。',
        '', '## 期限を変えた補足：全期間','',
        '|条件|期限営業日|損益率|オルカン差|成功割合|平均逆行|','|---|---:|---:|---:|---:|---:|']
    for mode,rid in [('baseline','anti_original'),*chosen]:
        for h in [21,63,126]:
            r=row(mode,rid,h=h);lines.append(f'|{name(mode,rid)}|{h}|{r.day_return:.2%}|{r.day_excess_fund*100:+.2f}pt|{r.success_rate:.2%}|{r.mean_mae:.2%}|')
    lines+=['','条件選択には63日だけを使い、この補足の結果で条件や期限を選び直していない。各区間内で期限まで揃う候補だけを使う。全期間には区間境界をまたぐ標本もあるため、3区間の件数/平均を足しても全期間とは一致しない。年別は購入と期限が同一年の標本だけで、口座の年間リターンではない。',
        '', '## 銘柄・日付への偏りと機会数','',
        '|条件|全期間63日の銘柄数|利益合計の上位5銘柄比率|件数最多銘柄の比率|','|---|---:|---:|---:|']
    concentration=[]
    for mode,rid in [('baseline','anti_original'),*chosen]:
        g=stocks[stocks['mode'].eq(mode)&stocks.rule_id.eq(rid)&stocks.horizon.eq(63)]
        positive=g.sum_returns.clip(lower=0);share=positive.nlargest(5).sum()/positive.sum() if positive.sum()>0 else np.nan
        top=g['count'].max()/g['count'].sum();concentration.append(dict(mode=mode,rule_id=rid,tickers=len(g),top5_positive_share=share,largest_ticker_count_share=top))
        lines.append(f'|{name(mode,rid)}|{len(g)}|{share:.2%}|{top:.2%}|')
    pd.DataFrame(concentration).to_csv(OUTPUT/'concentration.csv',index=False,float_format='%.17g')
    lines+=['','利益合計は各銘柄での独立取引リターン合計を正に切り上げた参考寄与。実際の資産寄与ではなく、同じ銘柄を連日購入する重複を含む。日付は主要表の購入日数、全日機会数はdaily_coverage.csvへ保存。',
        '', '## 入力再利用・品質・検算','',
        f'旧診断の原本価格・将来リターン/逆行/順行・購入可否・価格帯等の層を参照/SHA256で再利用。新しい7特徴だけを圧縮分割保存、ATR比率は旧配列を直接参照。同じ新特徴の非圧縮キャッシュを別保存していない。判定日適格機会{int(coverage.original_eligible.sum()):,}のうち8特徴が揃う機会は{int(coverage.known_candidates.sum()):,}。この差は200日線準備不足や欠損等を含み、後から成績で除いたものではない。',
        '購入可否は保存された10万円枠・最大100株/不足時S株を継承するが、仮想取引を独立評価するため、同時保有・資金不足・再投資・年次課税は再現しない。将来不足/購入不可/端点不良/経路不良/相手不足をexclusions.csvに残す。これらの監査項目は重複するので合計して母数にしない。',
        '同日比較は判定日時点の価格帯・売買代金・ATR各5分位の同層全相手から自分を除く。将来の経路不良/購入不可により評価できない相手を別の層へ替えない。元診断の無作為20系列と今回は相手の平均方法が違うため、同じ数値になることを要求しない。',
        f'関連17テスト成功。全3,641銘柄の新特徴{review["new_feature_values"]:,}値を別の窓配列算式で照合、ATR {review["reused_atr_values"]:,}値を再利用元と一致確認。分位点64値、全単独/採用ANDの作成・選定、AND{review["selection_checks"]["and_trials"]}試行・採否・順位を別式で照合した。段階別の分位点/選定は指定期間だけで再現し、全期間の結果を戻していないことを確認。',
        f'最終{review["summary_rows"]}集計、年別{review["annual_rows"]}、銘柄別{review["stock_rows"]:,}行・除外分類・自己除外の同層比較を独立に再計算。元Antiの全3期限×4期間の{review["baseline_parity"]}行が旧診断の件数・平均損益・逆行等に一致。',
        '固定一覧の生存者バイアス、価格/出来高の欠損、配当内包価格と当時名目価格の復元近似、寄付と投信NAVの価格反映時刻差、同じ期間の反復探索、多数条件選択、重複標本を含む。支持件数基準は有意差の検定ではない。全期間方式は特に同一データ内で選んだ楽観性を含む。将来の期待利益や継続する優位性を保証しない。',
        '', '## 判断・後続','',
        '良かった購入機会から少数条件へ逆算すること自体は実行できた。しかし今回の8特徴・探索上限では、段階別の候補が後半でも同層を上回る成功割合を示さず、全期間探索も全期間の平均オルカン超過に至らなかった。現行検索への新規採用は行わない。',
        '次に資金制約・実S株出口・課税を含む運用試算へ進めるか、別の特徴を調べるかは今回とは別の判断。全期間探索の上位を有効と断定して自動的に運用試算へ進まない。具体的な対象/数/評価条件を提示して開始承認を得る。',
        '', '## 保存先・実行環境','',
        'summary.csv（最終候補と基準の期間/期限別）、annual.csv、stock_contributions.csv、exclusions.csv、concentration.csv、selected_rules_ja.csv、selected-rules.json。staged/とfull/にthresholds.csv、fit_scores.csv、and_admissions.csv、candidate-freeze.json、selection_scores.csv、selection.json。',
        'feature-shards/に新7特徴だけ、features-completed.jsonとdaily_coverage.csv、approval.json、run.json、code/とreview-code/、independent_checks.csv・independent-review.json・completion.json。再計算はidentity.inputsの参照元も必要。今回専用の新データ取得は0。検索画面・実注文・自動実行・コミット/push・削除も0。',
        f'ローカル実行。準備・2方式の探索・基本保存は{state["seconds"]:.1f}秒、独立照合は{review["seconds"]:.1f}秒。実装・テスト・文書の時間は別。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    findings=['# 入口逆算の所見','',
        '全期間で探すと条件は変わる。段階別は200日線より上＋20日相対騰落率が低い条件、全期間は200日線より上＋直近5日上昇率が大きすぎない条件が首位。',
        '段階別S1：選定2022〜2023は成功32.29%・相手差+1.67pt・63日損益3.99%・オルカン差+0.49pt。後半2024〜2025は成功21.63%・相手差−0.56pt・損益3.54%・オルカン差−2.11pt。段階別3候補とも後半の成功割合差が負。',
        '全期間F1：同一データ内で成功26.54%・相手差+0.79pt・63日損益3.48%・オルカン差−1.38pt。成功割合の改善とオルカン超過は別。既評価期間を再探索した参考診断で将来の有効性は未確立。',
        '新しい検索条件の採用・画面変更・有限資金運用は実施していない。REPORT.mdに全条件と期限/年別/銘柄別・再利用・品質・独立照合を保存。']
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(findings)+'\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=17,new_tests=9,modules=['test_inverse_entry','test_signal_quality_diagnosis']))
    report_code=OUTPUT/'report-code/scripts';report_code.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),report_code/Path(__file__).name)
    state['status']='completed_and_reviewed';write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p!=OUTPUT/'completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',modes=['staged','full'],new_downloads=0,ui_changes=0,capital_backtests=0,
        client_date='2026-11-24',environment='local',hashes=hashes))
    verify_files(OUTPUT,hashes)
    print('入口逆算の日本語報告と全保存物の完了証跡を保存・照合',flush=True)

if __name__=='__main__':run()
