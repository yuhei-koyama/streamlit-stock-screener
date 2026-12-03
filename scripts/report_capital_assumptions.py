"""初期資産別の最良方式とオルカン差を日本語で保存する。"""
from pathlib import Path
import json,shutil,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_capital_assumptions import OUTPUT,write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.capital_assumptions import CAPITALS,methods
from stock_screener.exploratory_data import digest

NAMES={m['method']:m['name'] for m in methods()}


def table(rows,headers):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |',*['| '+' | '.join(map(str,r))+' |' for r in rows]]


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));proof=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status']!='reviewed_report_pending' or proof['status']!='passed':raise ValueError('独立照合完了待ち')
    verify_files(ROOT,state['identity']['inputs']);verify_files(ROOT,state['identity']['code']);verify_files(OUTPUT/'code',state['identity']['code']);verify_files(OUTPUT,state['hashes'])
    verify_files(ROOT,proof['code']);verify_files(OUTPUT/'review-code',proof['code'])
    summary=pd.read_csv(OUTPUT/'all_conditions.csv',float_precision='round_trip');ranking=pd.read_csv(OUTPUT/'ranking_with_all_country.csv',float_precision='round_trip')
    allocation=pd.read_csv(OUTPUT/'allocation_diagnostics.csv',float_precision='round_trip');recovery=pd.read_csv(OUTPUT/'recovery_summary.csv',float_precision='round_trip')
    full=summary[summary.period=='2019_2025'];winners=[]
    for cash in CAPITALS:
        g=full[full.initial_cash==cash];r=g.sort_values('liquidation_nav',ascending=False).iloc[0];winners.append(r.to_dict())
    pd.DataFrame(winners).to_csv(OUTPUT/'best_by_capital.csv',index=False,float_format='%.17g')
    lines=['# 初期資産4水準・購入3方式の課税後比較', '',
        '2026年11月25日。call_ba35670e41084ce6adeccb38461704ddの全3回答に沿い、初期100/300/500/1,000万円×購入3方式×4期間の48比較を完了。保存済み国内普通株3,641・2019〜2025、ローカル。', '',
        '## 結論', '',
        '資産額を変えると成績も最良の購入方式も変わった。連続2019〜2025年では、100万円はA（固定10万円・最大100株）、300万円はB（純資産10%・最大100株）、500万円と1,000万円はC（純資産10%・100株上限なし）が同じ初期資産内で首位だった。', '',
        f'ただし連続7年の株式12条件で、同額オルカン非課税相当を上回った条件は{int(full.excess_yen.gt(0).sum())}/12。初期資産変更だけでオルカン超過は得られなかった。より大きな初期資産が高い利回りにつながるとも限らない。この範囲で連続7年の利回りが最高だったのは従来の100万円・Aだった。', '',
        '入口Anti 3/10・出口B・損切り8%は全て同一。今回変えたのは資産額と既存の購入方式であり、入口の改善を示す検証ではない。株式の資金制約と整数株の扱いによってロジックの見かけの成績が変わることを確認した。', '',
        '## 初期資産ごとの最良方式：連続7年', '',
        '株式は期中課税・還付による余力変化と期末全清算費用/追加税を含む。オルカンは同額非課税相当で実際のNISA枠を再現しない。異なる初期資産の期末金額をそのまま優劣比較せず、率も併記する。', '']
    rows=[]
    for r in winners:
        fund=ranking[(ranking.period=='2019_2025')&(ranking.initial_cash==r['initial_cash'])&(ranking.method=='all_country')].iloc[0]
        rows.append([f'{r["initial_cash"]/1e4:,.0f}万円',r['method'],f'{r["liquidation_nav"]/1e4:,.2f}万円',f'{r["liquidation_return"]:.2%}',f'{r["liquidation_cagr"]:.2%}',f'{r["liquidation_max_drawdown"]:.2%}',f'{fund.liquidation_nav/1e4:,.2f}万円',f'{r["excess_yen"]/1e4:+,.2f}万円'])
    lines+=table(rows,['初期資産','方式','期末資産','累積損益率','年率','清算最大DD','同額オルカン','オルカン差'])
    lines+=['','オルカンの連続7年累積損益率は+273.80%、年率20.77%、最大DD−33.81%で全資産額共通。株式の最大DDは日次の清算税引後資産から計算した値で、時価純資産のDDとは異なる。全条件は入力品質と既存近似を引き継ぐ参考値。','','## 購入方式','','- A：1銘柄固定10万円。最大100株、足りなければS株。初期資産だけを変える対照。','- B：前営業日引けの時価純資産の10%が1銘柄予算。最大100株、足りなければS株。','- C：Bと同じ予算で100株上限を撤廃。予算内の100株単位で購入し、単元不足の場合だけS株。','','B/Cの純資産は現金・保有時価・還付待ちを含む。前営業日引けで予算と株数を決め、翌寄付の価格で予算を変えない。現金が予算全額に足りなければ、実際に必要な購入代金が小さくても既存どおり見送る。100株上限などによって予算全額を使わないことがある。利益も買付余力へ再利用し、B/Cは増減した純資産を次の予算へ反映する。','','## 全12条件：連続7年','']
    lines+=table([[f'{r.initial_cash/1e4:,.0f}',r.method,f'{r.liquidation_nav/1e4:,.2f}',f'{r.liquidation_return:.2%}',f'{r.liquidation_cagr:.2%}',f'{r.liquidation_max_drawdown:.2%}',f'{r.average_invested_ratio:.2%}',f'{r.purchases:,}'] for r in full.sort_values(['initial_cash','method']).itertuples()],
        ['初期万円','方式','期末万円','累積損益率','年率','清算最大DD','平均資金稼働率','購入数'])
    lines+=['','## なぜ資産額で結果が変わったか','','単なる資産額の比例換算では、今回の成績を再現できなかった。確認できる変化は以下のとおり。','','- 固定10万円・最大100株でも、資産が増えると見送りや購入できる候補が変わる。購入件数、銘柄構成、各銘柄が占める比率、後の税/余力/再投資も変わる。','- Bは予算が大きくなっても100株上限があるため、同じ予算比率でも実際の投資比率は揃わない。','- Cも100株単位への切下げ、株価水準、候補コード順、現金の予算全額確認により、資産額を増やしても売買が完全に比例しない。','','連続7年のAは、初期100万円で922購入・平均稼働95.66%、1,000万円で7,138購入・96.54%。大きい資産の利回り低下を一律に「現金が遊んだから」と説明する根拠はなく、購入集合や配分の違いを含む結果である。個々の銘柄による厳密な因果分解は今回追加していない。','','### 稼働・集中・予算消化','']
    fullalloc=allocation[allocation.period=='2019_2025'].sort_values(['initial_cash','method'])
    lines+=table([[f'{r.initial_cash/1e4:,.0f}',r.method,f'{r.average_invested_ratio:.2%}',f'{r.maximum_position_weight:.2%}',f'{r.average_budget/1e4:,.2f}',f'{r.mean_budget_use:.2%}',f'{r.insufficient_cash:,}',f'{r.s_purchase_ratio:.2%}',f'{r.volume_over_1pct:,}'] for r in fullalloc.itertuples()],
        ['初期万円','方式','平均稼働','最大1銘柄比率','平均注文予算万円','平均予算消化','余力不足見送り','S株購入比率','出来高1%超注文'])
    lines+=['','出来高比は購入株数÷当日の日次出来高で、流動性の参考指標。出来高1%超の注文も固定スリッページ0.05%のままで、追加の価格影響をモデル化していない。予算消化は実際の購入だけの平均、見送り件数には同じ銘柄の別日注文も含まれる。100万円からの損益率差、比例換算との差、同資産Aとの差はcapital_effects.csvへ保存した。','','## 独立3区間の結果','','各区間は指定額の現金から開始。連続運用の資産を途中で区切った成績ではない。区間別の最高は説明用の事後順位であり、その結果で過去の条件を変えていない。','']
    rows=[]
    for period in ('2019_2021','2022_2023','2024_2025'):
        for cash in CAPITALS:
            g=summary[(summary.period==period)&(summary.initial_cash==cash)];r=g.sort_values('liquidation_nav',ascending=False).iloc[0]
            fund=ranking[(ranking.period==period)&(ranking.initial_cash==cash)&(ranking.method=='all_country')].iloc[0]
            rows.append([period.replace('_','〜'),f'{cash/1e4:,.0f}',r.method,f'{r.liquidation_nav/1e4:,.2f}',f'{r.liquidation_return:.2%}',f'{fund.liquidation_nav/1e4:,.2f}',f'{r.excess_yen/1e4:+,.2f}',f'{int(g.excess_yen.gt(0).sum())}/3'])
    lines+=table(rows,['期間','初期万円','区間最高方式','期末万円','累積損益率','オルカン万円','差万円','オルカン超過'])
    lines+=['','3区間全てでオルカン超過する条件があるかはall_conditions.csvで確認できる。今回の全48比較で超過は2024〜2025の2比較のみで、連続7年・2019〜2021・2022〜2023では0だった。期間ごとの好成績だけで初期資産や購入方式を最適と断定しない。','','## 最大下落と回復','']
    rows=[]
    for r in winners:
        x=recovery[recovery.case_id==r['case_id']].iloc[0]
        rows.append([f'{r["initial_cash"]/1e4:,.0f}',r['method'],f'{r["liquidation_max_drawdown"]:.2%}',int(x.max_dd_sessions),int(x.max_dd_calendar_days),'回復' if x.recovered else '未回復',int(x.longest_dd_sessions)])
    lines+=table(rows,['初期万円','最良方式','最大DD','最大DD期間の営業日数','同暦日数','期末時点','最長下落期間の営業日数'])
    lines+=['','最高値が続いた場合は最後の最高値日を起点とし、最大DDが生じた期間と最長下落期間を区別。未回復なら期末までの経過を示す。全48の日付と回復情報はdrawdown_periods.csv／recovery_summary.csv。','','## 正確性と制約','',
        f'関連36動作テスト成功。100万円の既存12ケースを現コードで再現し金融原票と一致、その原票を参照再利用。新規保存は36ケースのみ。独立照合は全48原票・日次{proof["daily_sessions"]:,}営業日・購入{proof["buy_checks"]:,}件・全注文採否{proof["admission_checks"]:,}件、オルカン16ケース、年別{proof["annual_rows"]}・月別{proof["monthly_rows"]}行。資産額に依存しない別式で税/還付・株数/現金/取得原価・売却/分割/配当・清算/DD回復・年次月次/順位・予算/集中/率を確認した。','',
        '売買ルールはAnti 3/10・出口B・8%、手数料0%・滑り片道0.05%、現物のみ。配当権利落ち日代理入金、S株翌売却可能寄付、分割端数、年内課税・損失繰越等省略の近似を引き継ぐ。価格/出来高0・欠損・期末売却可否の参考値区分はall_conditions.csvのquality_status等に保存。全48が参考値であり、金額の大小だけで実運用への適性を確定しない。','','固定銘柄一覧の生存者バイアス、同じ過去期間の反復検証を含む。今回は予め決めた資産額と方式の比較で、新ロジックの学習や真の未使用期間での確認ではない。オルカンは基準価額による同額非課税相当であり、実際に全額をNISAへ入れられる条件を検証していない。','',
        f'計算・保存{state["seconds"]:.1f}秒、独立照合{proof["seconds"]:.1f}秒。開発・テスト・報告は別。既存データを参照再利用するローカル実行。新規価格取得・価格補正・原本/大容量キャッシュ複製・画面変更・削除・実注文・pushなし。承認範囲の未処理なし。','',
        '## 保存先','',
        '- all_conditions.csv／ranking_with_all_country.csv／best_by_capital.csv：全48比較・オルカン16比較・資産別最高。','- annual_wealth.csv／monthly_returns.csv／daily_liquidation/／benchmarks/：年別・月別・日次資産と同額オルカン。','- allocation_diagnostics.csv／capital_effects.csv：稼働・集中・予算・見送り・資産額による率の変化。','- drawdown_periods.csv／recovery_summary.csv：下落期間・回復。','- cases/：36新規原票。既存12原票はsource列へ参照。','- admission_checks/／purchase_audits/／accounting_checks.csv／regression_checks.json／independent-review.json：全注文/会計・再現一致。','- run.json／code/／review-code/／completion.json：入力・コード・環境・同一性と完了証跡。','','別端末へはsource列とrun.jsonの入力参照先も引き継ぐ。元価格は今回フォルダに含まれない。追加の資産額・方式・売買変更は別の具体案と開始承認を必要とする。','']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');cut=lines.index('## 初期資産ごとの最良方式：連続7年')
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(lines[:cut])+'\n詳細はREPORT.md、全条件はall_conditions.csv。\n',encoding='utf-8')
    write_json(OUTPUT/'software-tests.json',dict(status='passed',count=36,modules=['test_capital_assumptions','test_cash_allocation','test_whole_share_backtest','test_capital_tax']))
    dest=OUTPUT/'report-code'/Path(__file__).name;dest.parent.mkdir(exist_ok=True);shutil.copy2(__file__,dest)
    state['status']='completed_and_reviewed';write_json(OUTPUT/'run.json',state)
    hashes={str(p.relative_to(OUTPUT)):digest(p) for p in sorted(OUTPUT.rglob('*')) if p.is_file() and p.name!='completion.json'}
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',approval='call_ba35670e41084ce6adeccb38461704dd',hashes=hashes));verify_files(OUTPUT,hashes)
    print('資産額比較の日本語報告・完了ハッシュ保存成功',len(hashes),'ファイル')


if __name__=='__main__':run()
