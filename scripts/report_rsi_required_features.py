"""照合済みの必要特徴別RSI2診断を日本語で保存する。"""
from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from scripts.run_rsi_required_features import OUTPUT
from scripts.run_rsi_short_inverse import write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.exploratory_data import digest
from stock_screener.inverse_entry import FEATURE_NAMES


def describe(rule):
    parts = []
    for t in rule['terms']:
        j, v = t['feature'], t['value']
        value = f'{v:.6f}倍' if j == 6 else f'{v*100:+.6f}ポイント' if j == 7 else f'{v:.6%}'
        parts.append(FEATURE_NAMES[j] + (' ≦ ' if t['side'] == 'le' else ' ≧ ') + value)
    return '、かつ '.join(parts)


def run():
    state = json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    proof = json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status'] != 'reviewed_report_pending' or proof['status'] != 'passed':
        raise ValueError('独立照合完了後に報告する')
    verify_files(ROOT, state['identity']['inputs'])
    verify_files(ROOT, state['identity']['code'])
    verify_files(OUTPUT/'code', state['identity']['code'])
    verify_files(OUTPUT, state['hashes'])
    verify_files(ROOT, proof['code'])
    verify_files(OUTPUT/'review-code', proof['code'])
    summary = pd.read_csv(OUTPUT/'summary.csv', float_precision='round_trip')
    recovery = pd.read_csv(OUTPUT/'fixed_recovery.csv', float_precision='round_trip')
    rules = json.loads((OUTPUT/'selected-rules.json').read_text(encoding='utf-8'))
    labels = {('baseline','rsi_original'):'元RSI2', ('baseline','rsi_eligible'):'RSI2・取引可能性確認済み', ('baseline','rsi_all8'):'RSI2・全8特徴準備済み'}
    roles = {'primary_5':'5日首位', 'balanced_4':'4期限安定', 'alternative_horizon':'別期限重視'}
    rule_rows = []
    for mode in ('staged','full'):
        for i, r in enumerate([r for r in rules if r['mode'] == mode], 1):
            label = ('段階別S' if mode == 'staged' else '全期間F') + str(i)
            labels[(mode,r['rule_id'])] = label
            rule_rows.append(dict(表示名=label, 役割=roles[r['role']], 選定期限=r['selection_horizon'], 条件=describe(r), mode=mode, rule_id=r['rule_id']))
    pd.DataFrame(rule_rows).to_csv(OUTPUT/'selected_rules_ja.csv', index=False, encoding='utf-8-sig')
    def table(rows, columns):
        return ['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |', *['| '+' | '.join(map(str,row))+' |' for row in rows]]
    lines = ['# RSI2：必要な特徴だけでの再評価と再逆算', '',
        '2026年11月24日。承認call_175332b5a98943a1ba9bea99074cd8d3の3回答に沿って完了。保存済み普通株3,641銘柄、2019〜2025年をローカルで診断した。', '',
        '## 結論', '',
        '使わない特徴の欠損による除外をなくすと、固定6候補のうち4候補で5日期限の有効候補が戻り、平均損益率が改善した。200日線を実際に使う2候補は変わらなかった。旧方式の96比較を前回と一致させてから、数値条件を変えずに準備条件の影響を分離した。', '',
        '閾値も作り直すと候補は変わる。全期間で探したF1は5日平均+0.360%となり元RSI2の+0.285%を上回ったが、同じ期間で探して評価した成績である。段階別の5日首位S1は2024〜2025年に+0.173%と元RSI2の+0.317%を下回り、改善の持続を確認できない。段階別の4期限安定S2は同期間+0.337%だった。役割名は選定時の順位であり、後半期間の優秀さを保証しない。', '',
        '今回の新6候補について、全期間・全4期限のオルカン超過件数は後掲する。検索画面への採用、課税後資産の改善、将来の有効性は今回の診断だけでは決めない。', '',
        '## 1．旧6候補を数値固定して準備条件だけ変更', '',
        '全期間・5営業日後。件数は将来価格・価格経路・購入可否も確認できた独立候補数。同じ銘柄の反復候補を含む。', '']
    fixed_rows = []
    for _, r in recovery[(recovery.period=='all') & (recovery.horizon==5)].iterrows():
        fixed_rows.append([('旧段階別' if r.source_mode=='staged' else '旧全期間')+' '+r.rule_id, f'{r.old_count:,}', f'{r.new_count:,}', f'{r.recovered_count:,}', f'{r.old_day_return:.3%}', f'{r.new_day_return:.3%}'])
    lines += table(fixed_rows, ['旧候補ID','旧件数','新件数','回復件数','旧平均損益','新平均損益'])
    lines += ['', '同一候補を新旧で包含確認し、旧・復帰分・新の件数と損益合計を接続した。復帰件数は候補ごとに重複するため合算してユニーク件数とは扱わない。元データ・欠損値・価格は補正していない。', '', '## 2．新しい母集団からの逆算', '',
        '単独条件はその1特徴、ANDはその2特徴が有限であることだけを要求する。ただし元の取引可能性・予算確認は維持する。分位点は各特徴を観測できるRSI2候補から計算し、未来リターンは分位点の母集団選定に使わない。', '',
        '段階別は2019〜2021年で閾値・候補作成、2022〜2023年で選定、2024〜2025年で確認。全期間方式は2019〜2025年で作成・選定する別の探索。いずれも単独64＋AND8試行で72、計144試行。1・3・5・10日すべてを候補作成・選定に用い、各方式で最大3役割を残した。', '']
    lines += table([[r['表示名'],r['役割'],r['条件']] for r in rule_rows], ['候補','選定時の役割','RSI2へ追加する条件'])
    lines += ['', '条件の正確な数値はselected-rules.json、表示用はselected_rules_ja.csv。4期限安定のselection_horizon=0は集約順位の印であり、当日売買を意味しない。', '', '### 全期間・5日後の比較', '']
    five = summary[(summary.period=='all') & (summary.horizon==5)]
    lines += table([[labels[(r['mode'],r.rule_id)],f'{r.valid:,}',f'{r.day_return:.3%}',f'{r.day_excess_parent*100:+.3f}',f'{r.day_excess_fund*100:+.3f}',f'{r.mean_mae:.2%}'] for _,r in five.iterrows()], ['候補','有効件数','平均損益','元RSI2との差pt','オルカン差pt','平均最大逆行'])
    lines += ['', '損益・比較差は購入日ごとの平均をさらに均等平均した値。元RSI2との差は同じ購入日の対応候補との比較で、上表の全体平均同士の単純差ではない。逆行は候補単位での平均で、資産全体の最大ドローダウンではない。', '', '### 全4期限の平均損益', '']
    rows=[]
    for key,label in labels.items():
        g=summary[(summary['mode']==key[0]) & (summary.rule_id==key[1]) & (summary.period=='all')].set_index('horizon')
        rows.append([label,*[f'{g.loc[h,"day_return"]:.3%}' for h in (1,3,5,10)]])
    lines += table(rows,['候補','1日後','3日後','5日後','10日後'])
    allnew=summary[(summary['mode']!='baseline') & (summary.period=='all')]
    lines += ['',f'全期間の新6候補×4期限で、平均オルカン超過は{int((allnew.day_excess_fund>0).sum())}/{len(allnew)}比較。', '', '### 5日後：期間別の平均損益', '']
    rows=[]
    for key,label in labels.items():
        if key==('baseline','rsi_all8') or key==('baseline','rsi_eligible'):continue
        g=summary[(summary['mode']==key[0]) & (summary.rule_id==key[1]) & (summary.horizon==5)].set_index('period')
        rows.append([label,*[f'{g.loc[p,"day_return"]:.3%}' for p in ('train','validation','assessment')]])
    lines += table(rows,['候補','2019〜2021','2022〜2023','2024〜2025'])
    lines += ['', '全期間F案は全3区間を条件作成に使用済み。段階別の後半区間もプロジェクトの過去評価に使った期間であり、真の未使用検証とは呼ばない。', '',
        '## 3．解釈と次の判断', '',
        '準備条件を必要特徴だけにする設計は、無関係な欠損による見送りを防ぐ点で妥当。ただし、それで必ず利益が高まるという一般則ではない。旧候補比較と閾値再学習の結果を混ぜずに参照する。', '',
        '段階別では相対騰落率を使うS2に比較的良い後半結果が残る一方、5日首位の出来高案と別期限の急落案には反例がある。全期間F案の5日騰落率下限は極端な下落候補を減らし逆行も軽くするが、選び過ぎによる過大評価を含む。現時点では追加候補として残す段階で、現行入口を置換しない。', '',
        '各候補の条件不成立による失う利益・回避損失はmissed_and_avoided.csv、必要特徴不足の機会はunprepared_countへ分離した。10万円換算の独立候補の合計は運用資産の改善額ではなく、資金拘束・再投資・税を含まない。候補ごとに必要特徴の母集団が異なる点も比較時に注意する。', '',
        '## 条件と制約', '',
        '翌営業日寄付購入、購入日を0として1・3・5・10営業日後の終値で評価。1日後は購入翌日の終値。各区間の中に購入日と評価日が収まる候補だけを使用。手数料0%、成行スリッページ片道0.05%、税引前。損切り・利確・出口B・資金制約・再投資・年次課税・実際のS株売却待ちは加えない。保存済み10万円枠・最大100株／S株の購入可否を継承。', '',
        '比較先は同日の元RSI2、1306.T、オルカン、価格帯・売買代金・値動きが近い別銘柄群。類似銘柄群と元RSI2は別の比較先。株式寄付と投信基準価額等の時刻差は短期ほど影響し得る。保有期間が重なる反復候補は独立な標本ではない。固定銘柄一覧の生存者バイアス、欠損、配当内包価格、同期間の反復探索を引き継ぐ。', '',
        '## 保存と照合', '',
        f'関連32ソフトウェアテスト成功。独立照合は旧96一致・固定比較192・回復96、分位点{proof["selection"]["threshold_values"]}・特徴母集団{proof["selection"]["threshold_populations"]}・作成{proof["selection"]["fit_rows"]}・選定{proof["selection"]["selection_rows"]}・AND試行{proof["selection"]["and_trials"]}、最終{proof["summary_rows"]}・年別{proof["annual_rows"]}・銘柄別{proof["stock_rows"]:,}・機会接続{proof["missed_rows"]}・旧基準一致{proof["baseline_matches"]}を確認。', '',
        f'計算・保存{state["seconds"]:.1f}秒、独立照合{proof["seconds"]:.1f}秒。開発・テスト・報告時間は別。ローカル実行で既存価格・シグナル・特徴・短期損益を参照再利用。新規取得・既存大容量キャッシュの複製・画面変更・価格補正・削除は行っていない。', '',
        '- fixed_summary.csv／fixed_recovery.csv／fixed_regression_checks.csv：固定6候補の準備条件比較と前回一致。',
        '- summary.csv／annual.csv／stock_contributions.csv：新9対象の全期限・全区間・年別・銘柄別。年別値は候補損益であり口座年利ではない。',
        '- staged/／full/：特徴別分位点・母集団件数・全候補・試行記録・固定時刻・選定。',
        '- missed_and_avoided.csv／exclusions.csv／selected_ids/：条件見送り・準備不足・期限不足・価格経路・選定イベントID。',
        '- code/／review-code/／run.json／independent-review.json／completion.json：固定コード・入力参照・照合・完了のハッシュ。', '',
        '元入力と以前の6候補は../rsi-short-inverse-20261124-01/を参照する。別端末では参照先の完了証跡と共有入力も引き継ぐ。今回フォルダだけでは元価格は含まれない。', '']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(lines[:lines.index('## 1．旧6候補を数値固定して準備条件だけ変更')])+ '\n詳細はREPORT.md、全数値はsummary.csvとfixed_recovery.csvを参照。\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=32,modules=['test_rsi_required_features','test_rsi_short_search','test_short_horizon','test_inverse_entry'],note='診断前に実行済み。運用成績の件数ではなく動作テスト件数。'))
    (OUTPUT/'report-code').mkdir(exist_ok=True)
    shutil.copy2(__file__,OUTPUT/'report-code'/Path(__file__).name)
    state['status']='completed_and_reviewed'
    write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in sorted(OUTPUT.rglob('*')) if p.is_file() and p.name!='completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',approval='call_175332b5a98943a1ba9bea99074cd8d3',hashes=hashes))
    verify_files(OUTPUT,hashes)
    print('日本語報告と完了ハッシュ保存・照合成功',len(hashes),'ファイル')


if __name__=='__main__':
    run()
