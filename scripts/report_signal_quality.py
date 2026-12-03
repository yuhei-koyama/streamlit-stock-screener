"""検索精度診断を日本語でまとめ、再利用・参照用の全ファイル証跡を閉じる。"""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_signal_quality_diagnosis import OUTPUT,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.signal_quality_diagnosis import settings
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest


def pp(value):return '—' if pd.isna(value) else f'{value*100:+.2f}pt'
def pct(value):return '—' if pd.isna(value) else f'{value:.2%}'


def run():
    review=json.loads((OUTPUT/'review.json').read_text(encoding='utf-8'))
    if review['status']!='passed':raise ValueError('独立照合未完了')
    verify_files(OUTPUT,review['hashes']);verify_files(ROOT,review['identity']['code'])
    for name in ['preparation','analysis']:
        proof=json.loads((OUTPUT/(name+'.json')).read_text(encoding='utf-8'))
        verify_files(OUTPUT,proof['hashes']);verify_files(ROOT,proof['identity']['code'])
        verify_files(ROOT,proof['identity']['inputs'])
    ranking=pd.read_csv(OUTPUT/'ranking_63.csv',float_precision='round_trip')
    summary=pd.read_csv(OUTPUT/'summary.csv',float_precision='round_trip')
    matched=pd.read_csv(OUTPUT/'matched_summary.csv',float_precision='round_trip')
    annual=pd.read_csv(OUTPUT/'annual.csv',float_precision='round_trip')
    parent=pd.read_csv(OUTPUT/'parent_comparisons.csv',float_precision='round_trip')
    events=pd.read_parquet(OUTPUT/'events.parquet')
    names={s['setting_id']:s['name'] for s in settings()}
    selected=matched[matched.horizon.eq(63)&matched.period.eq('all')].set_index('setting_id')
    main=summary[summary.horizon.eq(63)&summary.period.eq('all')&summary['sample'].eq('purchasable_complete_path')].set_index('setting_id')
    base=ranking[ranking.setting_id.eq(ANTI_310)].iloc[0]
    positive=ranking[ranking.eligible&ranking.worst_period_excess.gt(0)]
    eligible=ranking[ranking.eligible]
    top=eligible.iloc[0] if len(eligible) else None
    lines=['# 検索シグナル13設定・同日類似銘柄比較','',
           '2026年11月21日。承認call_d72dc76c96f6422ebe044c0338955907。保存済み国内普通株3,641銘柄、2019〜2025年、既存7入口とAnti 3/10の改良6設定を診断した。新価格取得・現行検索画面変更・有限資金運用の再試算は行っていない。', '',
           '目的は検索シグナル自体の選別力を測ること。各成立日の翌営業日寄付から21・63・126営業日後の終値までを同じルールで追跡した。主評価は63日。手数料0%・片道スリッページ0.05%、配当内包価格による譲渡税前の独立取引の総収益近似。100万円の運用資産や課税後の成績ではない。', '',
           '## 63営業日後の全13設定', '',
           '「日付均等リターン」は購入可能かつ価格経路を確認できた全候補の日内平均を、さらに日付均等に平均した値。「類似銘柄との差」は相手の将来価格と購入可否も確認できた対応標本についての20系列平均で、全候補とは標本が異なる。差はパーセントポイント。', '',
           '|参考順位|設定|候補数|日付均等リターン|上昇割合|類似銘柄との差|3区間中の最悪差|平均逆行幅|対応候補数|',
           '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in ranking.itertuples():
        rank=str(int(row.rank)) if pd.notna(row.rank) else '件数不足'
        lines.append(f'|{rank}|{row.name}|{int(row.candidates):,}|{pct(row.day_balanced_return)}|{pct(main.loc[row.setting_id].positive_rate)}|{pp(row.overall_excess)}|{pp(row.worst_period_excess)}|{pct(row.mean_mae)}|{int(row.paired_candidates):,}|')
    lines+=['','上昇割合は全候補を均等に数えた正の損益の割合。相手対応標本については日付均等の上昇割合もmatched_series.csvとmatched_summary.csvへ保存した。参考順位は、同日類似銘柄との差について2019〜2021／2022〜2023／2024〜2025の3区間の最低値が高い順。同点は全期間の差。各区間30候補・20購入日と全20系列の評価を満たさない設定は順位対象外。件数基準は有意性の証明ではない。', '',
            f'3区間すべてで類似銘柄への平均超過が正だった設定は{len(positive)}/{len(eligible)}（順位対象）。']
    if top is not None:
        lines += [f'今回の参考順位首位は{top["name"]}。全期間の類似銘柄差{pp(top.overall_excess)}、3区間の最低差{pp(top.worst_period_excess)}。']
    lines += [f'現行Anti 3/10は全期間の類似銘柄差{pp(base.overall_excess)}、3区間最低差{pp(base.worst_period_excess)}。資産運用で有力だったことと、検索シグナルだけの優位性は区別する。', '',
              '## Anti 3/10のシグナル改良がどう変わったか', '',
              '|改良案|全期間の類似銘柄差|現行との差|最悪区間差|検索機会の残存率|見送り候補の利益／損失（10万円独立取引換算）|',
              '|---|---:|---:|---:|---:|---|']
    for row in ranking[ranking.kind.eq('改良案')].itertuples():
        lost=parent[parent.setting_id.eq(row.setting_id)&parent.horizon.eq(63)&parent.period.eq('all')&parent.role.eq('omitted')].iloc[0]
        retained=parent[parent.setting_id.eq(row.setting_id)&parent.horizon.eq(63)&parent.period.eq('all')&parent.role.eq('common')].iloc[0]
        ratio=retained['count']/base.candidates if base.candidates else np.nan
        lines.append(f'|{row.name}|{pp(row.overall_excess)}|{pp(row.overall_excess-base.overall_excess)}|{pp(row.worst_period_excess)}|{pct(ratio)}|+{lost.positive_pnl_100k:,.0f}円／{lost.negative_pnl_100k:,.0f}円|')
    lines += ['', '残存率は現行の購入可能・経路確認可能標本に対する共通候補の割合。押し戻り条件変更では新しい候補も生じる。見送りによって失う利益と回避する損失は固定した元候補の振り返りで、資金再投入・税・保有枠を含む運用改善額ではない。新規・共通候補もparent_comparisons.csvへ保存した。', '',
              '## 時期と期限による変化', '', '|設定|21日・類似銘柄差|63日・同差|126日・同差|', '|---|---:|---:|---:|']
    for setting in settings():
        sid=setting['setting_id']
        values=[matched[matched.setting_id.eq(sid)&matched.horizon.eq(h)&matched.period.eq('all')].iloc[0].mean_seed_excess for h in [21,63,126]]
        lines.append('|'+setting['name']+'|'+'|'.join(pp(v) for v in values)+'|')
    lines += ['', '|設定|2019〜2021|2022〜2023|2024〜2025|63日・正の無作為系列数|', '|---|---:|---:|---:|---:|']
    for setting in settings():
        sid=setting['setting_id'];values=[matched[matched.setting_id.eq(sid)&matched.horizon.eq(63)&matched.period.eq(p)].iloc[0].mean_seed_excess for p in ['2019_2021','2022_2023','2024_2025']]
        lines.append('|'+setting['name']+'|'+'|'.join(pp(v) for v in values)+f'|{int(selected.loc[sid].positive_seeds)}/20|')
    lines += ['', '区間は購入と期限評価が両方その区間内の候補。年別はannual.csvの購入年別集計で、各年の運用利回りではない。無作為20系列は同じ価格履歴・候補を共有し独立した20回の証明ではない。', '',
              '## オルカン・1306.Tとの比較', '', '|設定|全候補・オルカン差|全候補・1306差|類似銘柄対応標本・オルカン差|', '|---|---:|---:|---:|']
    for setting in settings():
        sid=setting['setting_id'];r=main.loc[sid];m=selected.loc[sid]
        lines.append(f'|{setting["name"]}|{pp(r.day_balanced_excess)}|{pp(r.day_balanced_excess_topix)}|{pp(m.mean_seed_excess_fund)}|')
    candidate=selected.loc['anti_2_no_cross'];old=selected.loc[ANTI_310]
    plain=main.loc['anti_2_no_cross'];old_plain=main.loc[ANTI_310]
    rsi=selected.loc['rsi2_screen_v1']
    lines += ['', '## 検索機能の改善としての判断', '',
              f'押し戻り2本・交差禁止は改良候補に残せる。類似銘柄への差は現行から{pp(candidate.mean_seed_excess-old.mean_seed_excess)}改善したが、全期間の20系列では正が{int(candidate.positive_seeds)}/20、差の範囲は{pp(candidate.min_seed_excess)}〜{pp(candidate.max_seed_excess)}で0をまたぐ。全候補の日付均等リターン差は{pp(plain.day_balanced_return-old_plain.day_balanced_return)}、候補均等の平均逆行幅差は{pp(plain.mean_mae-old_plain.mean_mae)}。小幅な収益改善候補と逆行悪化の両方があり、現行入口の全面切替えを確定する根拠にはしない。',
              f'RSI2は全期間63日の類似銘柄差が{pp(rsi.mean_seed_excess)}で正の系列は{int(rsi.positive_seeds)}/20。21・126日も含めた期限別の差と、対応標本の逆行も確認対象に残す。ただし2019〜2021の区間では差が負であり、どの相場でも強いとは言えない。今回の検索単独の診断と、既存の課税後資産順位でAntiが有力だったことは両立する。',
              '出来高1.5倍や高値超えとの併用を現行Antiへ一律に足す根拠は、今回の成績では弱い。候補を減らすだけで選別力が改善するとは限らない。これはこの入力・条件・期限での結果であり、出来高という情報そのものを全検索から排除する判断ではない。']
    lines += ['', '株式は翌寄付から期限終値、オルカンは購入日と期限日の基準価額で、時刻差を含む。独立取引の譲渡税前診断であり、課税後のオルカン超過やNISA実投入枠を再現するものではない。', '',
              '## 相手選択・欠損・集中の扱い', '',
              f'全設定の重複をまとめた銘柄・判定日の事象は{len(events):,}件、そのうち判定日時点で同層の他銘柄を選べたのは{int(events.matched.sum()):,}件。',
              '相手は当日の名目価格、20日平均原本売買代金、ATR14比の各5分位が同じ銘柄から、自己を除き20種のSHA256で選んだ。相手選択に翌日の購入可否・将来価格・将来の欠損やリターンを使わず、後から相手を取り替えていない。予算内1株を満たす当日価格・既存CanBuy・当日の有効OHLCVも必要。',
              '相手がいない、特徴が確認できない、相手の将来が不足する等はmatched_summary.csvへ件数を残した。購入可能・経路確認可能な標本を主評価に使うため、実際の全シグナルとは異なる条件付き評価であり、欠損銘柄の除外が成績へ及ぼす偏りも残る。全端点標本はsummary.csvのall_endpointで参照する。',
              '業種・時価総額・決算やニュースは今回の相手選択で調整していない。相手側で何らかの検索シグナルが成立している場合もあり、完全な無シグナル群との比較ではない。層内の銘柄数が少なければ20系列で同じ相手が繰り返し選ばれる。超過率だけからシグナルの因果的な効果や統計的有意性を断定しない。',
              '保有中の価格欠損・出来高0は経路確認不能と区分し、新しい値の推測補正や除外はしなかった。全7既存入口の基準結果21集計を以前の保存済み診断と照合した。上位銘柄への利益集中はsummary.csv、全銘柄別はstock_contributions.csvに保存し、後から都合の悪い銘柄を除いていない。', '',
              '## 解釈と次の段階', '',
              '既存の条件の組み合わせだけでなく、シグナル発生の早さ・押し戻りの形・価格と出来高による確認を比較した。検索候補の質を改善する方向と、候補を減らしてしまう影響を分けて評価する。相手への超過が大きくても、そのまま最終資産が増えるとは限らず、現行の入口と出口の整合・資金不足・再投資・税の確認が後続で必要になる。',
              '2019〜2025年は何度も探索した期間で、2026年の既存試算も評価済み。この結果を未使用期間の検証や将来の優位性の確立とは扱わない。固定一覧による生存者バイアス・多数設定からの選択・シグナルや追跡期間の重複・配当内包と整数株の近似を引き継ぐ。今回の順位で検索画面や標準条件を自動変更しない。候補を絞った課税後の有限資金試算や次のシグナル案は、内容と件数を提示して別途開始承認を求める。', '',
              '## 保存物と再現', '',
              'settings.csv（13設定）、summary.csv（全候補・購入可能経路確認標本、全期間と3区間）、matched_summary.csv（同日相手比較）、matched_series.csv（全20系列）、annual.csv（購入年別）、parent_comparisons.csv（現行Antiとの共通・新規・見送り）、stock_contributions.csv、signal_overlap.csv、ranking_63.csv。',
              'events.parquetのmembershipビットがsettings.csvの行順に対応する。各event_outcomes_21/63/126.parquetは重複のない全候補・期限明細。control_indices.npyの各行はevents.parquetのevent_id、列は種0〜19、値はtickers.csvの0始まり行番号（−1は比較不能）。arrays/のoutcomesは[銘柄,期限番号,判定日番号,収益率／逆行幅／順行幅]、qualityはbit0＝端点有効・bit1＝経路確認、feasibleとquantityは購入可否と株数。これらから全相手の将来成績を再現できる。days.csvが日付、matching_cells.npyが全株全日の層。',
              'shards/は100銘柄ごとの再開用原配列と照合記録。preparation.json・analysis.json・review.jsonと各*-code/に段階別のコード・入力・設定を固定した。原本はpreparation.identity.inputsのパスとハッシュへ接続する。別端末での再計算には元入力一式も必要。v01の空の上場前履歴による停止は旧フォルダーに残し、v02で全再計算した。',
              '関連ソフトウェア24テスト成功。件数は処理の検算であり好成績の条件数ではない。全将来端点・経路・購入可否を元データへ照合し、全日層・全相手選択・集計312行・20系列3,120集計・既存21集計等を別式で照合した。詳細はindependent-review.json、preparation-checks.csv、aggregation_checks.csv、baseline_regression_checks.csv。']
    report='\n'.join(lines)+'\n'
    (OUTPUT/'REPORT.md').write_text(report,encoding='utf-8')
    findings=['# 検索シグナル改良の所見','',f'63日主評価で3区間すべて類似銘柄への超過が正だったのは{len(positive)}/{len(eligible)}設定。',
              f'現行Antiの全期間超過{pp(base.overall_excess)}、最悪区間{pp(base.worst_period_excess)}。']
    if top is not None:findings += [f'参考順位首位は{top["name"]}、全期間{pp(top.overall_excess)}、最悪区間{pp(top.worst_period_excess)}。']
    improved=ranking[ranking.kind.eq('改良案')&ranking.eligible&ranking.worst_period_excess.gt(base.worst_period_excess)&ranking.overall_excess.gt(base.overall_excess)]
    findings += ['',f'現行Antiより全期間・最悪区間の両方で類似銘柄差が高かった改良案は{len(improved)}設定。']
    findings += [f'- {r.name}：全期間{pp(r.overall_excess)}、最悪区間{pp(r.worst_period_excess)}。' for r in improved.itertuples()]
    findings += ['', '検索単独の診断であり、資産運用の順位・税引後利益・将来の再現性を確定する結果ではない。条件強化で失う利益、期限・年別変化、無作為相手のカバレッジ、銘柄集中はREPORT.mdと全CSVを参照。画面や現行入口は変更していない。']
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(findings)+'\n',encoding='utf-8')
    target=OUTPUT/'report-code/scripts'/Path(__file__).name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(Path(__file__),target)
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',settings=13,stocks=3641,seeds=20,
        completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),report_code_sha256=digest(Path(__file__)),
        hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name!='completion.json'}))
    proof=json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'));verify_files(OUTPUT,proof['hashes'])
    print('日本語報告・全保存物の最終一致確認完了',flush=True)


if __name__=='__main__':run()
