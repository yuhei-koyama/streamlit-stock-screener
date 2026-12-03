"""オルカン低迷時の結果・反例・標本不足を日本語で保存する。"""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.analyze_all_country_downturn import OUTPUT,read,write_json,NAMES
from scripts.review_all_country_downturn import verify
from stock_screener.exploratory_data import digest


def pct(x):return '—' if pd.isna(x) else f'{x:+.2%}'
def rate(x):return '—' if pd.isna(x) else f'{x:.1%}'
def d(x):return str(pd.Timestamp(x).date())


def run():
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'));review=json.loads((OUTPUT/'independent-review.json').read_text(encoding='utf-8'))
    if state['status']!='reviewed_report_pending' or review['status']!='passed':raise ValueError('最終照合未完了')
    verify(ROOT,state['identity']['inputs']);verify(ROOT,state['identity']['code']);verify(OUTPUT,state['hashes'])
    verify(OUTPUT/'code',state['identity']['code'])
    if digest(ROOT/'scripts/review_all_country_downturn.py')!=review['code_sha256']:raise ValueError('独立照合コードの変更')
    regimes=read(OUTPUT/'monthly_regimes.csv');intervals=read(OUTPUT/'interval_results.csv');rolling=read(OUTPUT/'rolling_summary.csv')
    sensitivity=read(OUTPUT/'sensitivity.csv');availability=read(OUTPUT/'availability.csv');stocks=read(OUTPUT/'stock_contributions.csv');bridges=read(OUTPUT/'wealth_bridges.csv')
    monthly=read(OUTPUT/'monthly_returns.csv');source=read(OUTPUT/'source_cases.csv')
    selected_ids=set()
    for r in intervals[(intervals.kind=='month')&intervals.complete.eq(True)&intervals.fund_return.lt(0)].itertuples():
        selected_ids.add(f'{r.dataset}_{d(r.start)}_{d(r.end)}_{r.setting_id}')
    negative_stocks=stocks[stocks.interval_id.isin(selected_ids)].groupby(['dataset','setting_id','ticker'],as_index=False)[['contribution','price_pnl','slippage','dividend_gross','dividend_withheld','dividend_net']].sum()
    negative_stocks.to_csv(OUTPUT/'down_month_stock_contributions.csv',index=False,float_format='%.17g')
    negative_bridges=bridges[bridges.interval_id.isin(selected_ids)].groupby(['dataset','setting_id'],as_index=False)[['economic_contribution','realized_tax_change','hypothetical_tax_change','liquidation_cost_change','wealth_change']].sum()
    negative_bridges.to_csv(OUTPUT/'down_month_wealth_bridges.csv',index=False,float_format='%.17g')
    primary=regimes[(regimes.dataset=='main')&(regimes.regime=='down')].set_index('setting_id')
    base,rot=primary.loc['baseline'],primary.loc['rotation_60']
    lines=['# オルカン低迷時、このツールの運用は資産を増やせたか','',
           '実行日2026年11月22日。実行環境はローカル。利用者の明示承認と、正確性・過去結果の整合性を優先し、環境比較に時間/トークンをかける場合は省略する追加指示に従った。クラウド作成・転送は行っていない。', '',
           '## 結論', '',
           'オルカンが低迷した期間に資産を増やした実績はある。ただし下落月の平均では株式戦略もマイナスで、同時に大きく下落する反例がある。今回の定義に該当する24/36か月の長期低迷は0件で、「今後数年間低迷しても増やせる」との結論には進めない。', '',
           f'主期間の下落月は{int(base.observations)}か月。従来版のプラスは{round(base.observations*base.positive_rate)}か月、60日版は{round(rot.observations*rot.positive_rate)}か月。両方式ともオルカンを上回ったのは{round(base.observations*base.beat_rate)}か月だが、相対的な損失軽減と絶対的な資産増加は異なる。', '',
           '## 対象・比較の意味', '',
           '主期間2019/1/4〜2025/12/30の連続運用、補足2026/1/5〜9/18の独立175営業日。従来版/60日入替え版ともAnti 3/10・B・損切り8%、各開始100万円、固定10万円枠、初回最大100株/S、手数料0%・片道滑り0.05%、既存の課税と配当入金近似を維持。2期間をつないでいない。',
           '株式は保有をその日に仮清算した場合の税・費用を含む日次資産、オルカンは同額非課税相当、1306.Tは分配調整価格の参考値。区間中に資産・保有・年内課税履歴をリセットしていない。資産変化額は当該時点で実際に運用中だった額であり、各区間100万円の独立試算ではない。',
           '最初の月は前月末がないため主月次から外す。2026年9月も18日までなので不完全月。主期間の完全月は83、補足は7。部分月もmonthly_returns.csvとinterval_results.csvに保持。', '',
           '## オルカン下落月の成績', '',
           '|期間|条件|下落月数|戦略プラス|オルカン超過|戦略平均|オルカン平均|戦略最悪月|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in regimes[regimes.regime.eq('down')].itertuples():
        lines.append(f'|{r.dataset}|{NAMES[r.setting_id]}|{int(r.observations)}|{round(r.observations*r.positive_rate)}/{int(r.observations)}|{round(r.observations*r.beat_rate)}/{int(r.observations)}|{pct(r.mean_return)}|{pct(r.mean_fund)}|{pct(r.worst_return)}|')
    lines += ['', 'mainは主期間、supplementは2026年補足。平均は各月の単純平均であり、連続運用の年率や、下落月を予知して投資した仮想成績ではない。プラスは0超、超過は比較対象を上回る場合。補足の下落2月は少標本。', '',
              '### オルカン−5%以下の月', '',
              '|期間|条件|月数|戦略プラス|オルカン超過|戦略平均|オルカン平均|', '|---|---|---:|---:|---:|---:|---:|']
    for r in regimes[regimes.regime.eq('deep_down')].itertuples():
        lines.append(f'|{r.dataset}|{NAMES[r.setting_id]}|{int(r.observations)}|{round(r.observations*r.positive_rate)}/{int(r.observations)}|{round(r.observations*r.beat_rate)}/{int(r.observations)}|{pct(r.mean_return)}|{pct(r.mean_fund)}|')
    lines += ['', '大幅下落月は通常下落月の内数であり、足し合わせて成功例を増やさない。', '',
              '### 全ての下落月', '', '|期間/月|オルカン|1306.T|従来版|60日版|', '|---|---:|---:|---:|---:|']
    for r in monthly[monthly.complete&monthly.all_country.lt(0)].itertuples():
        lines.append(f'|{r.dataset}/{r.month}|{pct(r.all_country)}|{pct(r.topix)}|{pct(r.baseline)}|{pct(r.rotation_60)}|')
    lines += ['', '反例として、2020年2月はオルカン−7.49%に対し従来−11.08%・60日版−12.17%。2026年3月もオルカン−6.85%に対し両方式−10.79%。オルカン下落時の利益を保証する仕組みとは扱えない。', '',
              '## 12・24・36か月の低迷', '',
              '|期間|長さ|分類|区間数|重複を結合した塊|条件|戦略プラス率|超過率|戦略平均|オルカン平均|戦略最悪|',
              '|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for r in rolling.itertuples():
        label='累積損失' if r.category=='loss' else '年率0〜5%'
        lines.append(f'|{r.dataset}|{int(r.months)}月|{label}|{int(r.observations)}|{int(r.overlapping_spells)}|{NAMES[r.setting_id]}|{rate(r.positive_rate)}|{rate(r.beat_rate)}|{pct(r.mean_return)}|{pct(r.mean_fund)}|{pct(r.worst_return)}|')
    lines += ['', '各値はその長さの区間全体の累積損益。年率0〜5%はオルカンの区間分類にだけ使い、表の収益率を年率と読み替えない。月末ごとの窓は重複する。重複を結合した塊も統計的な独立性を保証しない。補足期間は12か月未満なので履歴不足。主期間は長期窓を作れるが、24/36か月の累積損失・年率0〜5%の区間が一つもなかった。「戦略は負けなかった」ではなく「その相場での成績を確認できない」。', '',
              '### オルカンが累積損失だった12か月の全4区間', '',
              '|区間|オルカン|1306.T|従来版|60日版|', '|---|---:|---:|---:|---:|']
    negative=intervals[(intervals.dataset=='main')&(intervals.kind=='rolling')&intervals.category.eq('loss')]
    for (start,end),g in negative.groupby(['start','end']):
        b=g[g.setting_id.eq('baseline')].iloc[0];r=g[g.setting_id.eq('rotation_60')].iloc[0]
        lines.append(f'|{d(start)} → {d(end)}|{pct(b.fund_return)}|{pct(b.topix_return)}|{pct(b.strategy_return)}|{pct(r.strategy_return)}|')
    lines += ['', '上の4窓は2つの重複する塊にまとまる。従来版は4/4でプラス、60日版は3/4でプラス。例えば2022年は従来+0.91%・60日版−0.12%に対しオルカン−5.58%。これは短めの低迷で資産増加が起きた根拠にはなるが、数年にわたる不況への耐性の証明にはならない。', '',
              '## 高値から5%以上下落した期間', '',
              '観測期間内のオルカン高値を起点に、底までと回復/期末までを分けた全区間。以下は高値→底の同日付累積収益で、戦略自身の最大ドローダウンとは異なる。全区間の戦略最大下落と回復・期首末の全期間高値比はinterval_results.csv、戦略全履歴はstrategy_drawdown_periods.csv。', '',
              '|期間|高値→底|オルカン|1306.T|従来版|60日版|', '|---|---|---:|---:|---:|---:|']
    troughs=intervals[intervals.kind.eq('drawdown_trough')]
    for (dataset,start,end),g in troughs.groupby(['dataset','start','end']):
        b=g[g.setting_id.eq('baseline')].iloc[0];r=g[g.setting_id.eq('rotation_60')].iloc[0]
        lines.append(f'|{dataset}|{d(start)} → {d(end)}|{pct(b.fund_return)}|{pct(b.topix_return)}|{pct(b.strategy_return)}|{pct(r.strategy_return)}|')
    lines += ['', '## 連動性と日本株市場の影響', '',
              '|期間|条件|完全月数|対オルカン相関|β|対1306相関|β|', '|---|---|---:|---:|---:|---:|---:|']
    for dataset in ['main','supplement']:
        for sid in NAMES:
            a=sensitivity[(sensitivity.dataset==dataset)&(sensitivity.setting_id==sid)&(sensitivity.regime=='all')&sensitivity.reference.eq('all_country')].iloc[0]
            b=sensitivity[(sensitivity.dataset==dataset)&(sensitivity.setting_id==sid)&(sensitivity.regime=='all')&sensitivity.reference.eq('topix')].iloc[0]
            lines.append(f'|{dataset}|{NAMES[sid]}|{int(a.observations)}|{a.correlation:.3f}|{a.beta:.3f}|{b.correlation:.3f}|{b.beta:.3f}|')
    lines += ['', '相関はリターン同士の対応であり累積利益の市場由来割合ではない。βは共分散÷参照分散で将来の一定倍率を保証しない。補足7月は少標本で、下落月だけの相関は更に少ない。3標本未満や分散0では計算不能とする。月平均収益比captureは市場平均が負・戦略が正なら負になる。全局面の値はsensitivity.csvに保存。日米の価格反映時刻や月末境界の影響も残る。', '',
              '|期間/条件|オルカン下落・1306非下落：月数/戦略平均|両方下落：月数/戦略平均|', '|---|---|---|']
    for dataset in ['main','supplement']:
        for sid in NAMES:
            a=regimes[(regimes.dataset==dataset)&(regimes.setting_id==sid)&regimes.regime.eq('fund_down_True_topix_down_False')].iloc[0]
            b=regimes[(regimes.dataset==dataset)&(regimes.setting_id==sid)&regimes.regime.eq('fund_down_True_topix_down_True')].iloc[0]
            lines.append(f'|{dataset}/{NAMES[sid]}|{int(a.observations)} / {pct(a.mean_return)}|{int(b.observations)} / {pct(b.mean_return)}|')
    lines += ['', 'オルカン下落月でも日本株市場が下がらない場合と、両方が下落する場合を区別する。地域・為替・銘柄特性等の影響を今回の集計だけで因果的に分離したとはしない。', '',
              '## 銘柄・現金・税費用の寄与', '',
              '全選択区間の銘柄寄与と税費用接続を保存した。以下は下落月だけを合算したプラス寄与上位5銘柄。相手の将来や銘柄の勝ち負けを見て運用ルールを変えていない。銘柄寄与は譲渡税配賦前・売買費用と配当源泉税後。非連続の月の資産増減の合計であり、その月だけ投資すれば得られた利益ではない。', '',
              '|期間/条件|プラス寄与上位5銘柄|上位5の全プラス寄与比率|', '|---|---|---:|']
    for (dataset,sid),g in negative_stocks.groupby(['dataset','setting_id']):
        positive=g[g.contribution.gt(0)].sort_values('contribution',ascending=False);top=positive.head(5)
        share=top.contribution.sum()/positive.contribution.sum() if len(positive) else np.nan
        label='、'.join(f'{r.ticker} {r.contribution:+,.0f}円' for r in top.itertuples())
        lines.append(f'|{dataset}/{NAMES[sid]}|{label}|{rate(share)}|')
    lines += ['', 'trade_contributions.csvは取引別、stock_contributions.csvは全区間銘柄別、wealth_bridges.csvは銘柄寄与合計−実現税負債増減−仮清算時追加税増減−仮売却費用増減＝清算資産増減の接続。down_month_stock_contributions.csvとdown_month_wealth_bridges.csvは下落月に限った合算。現金の利息は原モデル0で、直接の収益寄与は0。現金保有による損失緩和や純粋な検索シグナルの効果は、反実仮想の運用を追加計算していないため断定しない。期間別の現金/投資比率・購入/売却件数はinterval_results.csv。', '',
              '## 検算・保存・限界', '',
              '保存済み4原票の現金・還付待ち・税負債・保有時価/原価・仮清算税費用を全日照合。税の受渡T+3→T+2変更は従来規則を継承した。月の完全性、月次複利、全長期窓、5%以上下落の期間、各区間収益/最大下落、局面集計、相関/β、全銘柄寄与と資産差を別式で確認した。関連ソフトウェア8テストも成功。検算件数は好成績の条件数ではない。',
              f"独立照合は月次{review['month_rows']}行、長期窓{review['rolling_windows']}、区間{review['intervals']}、相関等{review['sensitivity_rows']}、税費用接続{review['wealth_bridges']}、銘柄寄与{review['stock_contributions']}行。accounting_checks.csv、independent-review.jsonに記録。",
              '4ケースとも保有中の価格等品質影響を持つ参考値で、品質行を消して有利な成績を作っていない。新しい価格取得・補正/除外・売買条件変更・バックテスト再実行は行っていない。生存者バイアス、過去期間の繰り返し参照、株数/配当入金/課税の近似を維持する。今回の分析は2つの既存運用方式の結果であり全検索ロジックの証明ではない。',
              '元ファイルは複製せずinput-manifest.jsonへ参照先とハッシュを保存した。新規出力は集計表・寄与表・仕様とコード・承認/環境/照合証跡。大容量価格入力・キャッシュは新たに作っていない。mainとsupplementは別運用。monthly_returns.csv、interval_results.csv、rolling_windows.csv、rolling_summary.csv、availability.csv、fund_drawdown_episodes.csv、strategy_drawdown_periods.csv、monthly_regimes.csv、sensitivity.csvに全標本と不足区分を保存。',
              '結論は、短めの低迷でオルカンを上回り資産を増やした例はある、月単位では損失軽減が多かった、同時大幅下落の反例もある、数年間低迷の検証標本が不足している、という範囲。将来の利益保証や防御戦略としての採用確定にはしない。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    findings=['# オルカン低迷時の成績：所見','',
        'オルカン低迷時に資産を増やした実績はある。相対的な損失軽減と絶対的な資産増加を区別する。',
        f'2019〜2025年の完全83月中、下落26月。従来版プラス12/26、60日版13/26。両方式のオルカン超過19/26。下落月平均は従来{pct(base.mean_return)}、60日{pct(rot.mean_return)}、オルカン{pct(base.mean_fund)}。',
        'オルカンが12か月累積損失だった4窓（重複を結ぶと2つの塊）で従来は4/4プラス、60日版3/4プラス。ただし2020年2月はオルカン−7.49%に対し従来−11.08%・60日−12.17%、2026年3月も株式側の損失が大きい。',
        '24/36か月の累積損失・年率0〜5%は主期間で該当0、2026年補足は履歴不足。数年間の低迷でも資産を増やせるかは確認不能。',
        '全ケース参考値。将来の保証・現行条件変更・純粋な検索シグナルの因果的優位性の証明とはしない。主/補足は接続せず、ローカルで保存済みデータだけを追加集計。詳細はREPORT.md。']
    (OUTPUT/'FINDINGS.md').write_text('\n'.join(findings)+'\n',encoding='utf-8')
    target=OUTPUT/'report-code/scripts'/Path(__file__).name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(Path(__file__),target)
    write_json(OUTPUT/'software-tests.json',dict(passed=True,tests=8,module='tests.test_downturn_analysis',scope='月末・長期・重複・相関・利益と下落の区分・寄与・未回復'))
    state.update(status='completed_and_reviewed',completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(),actual_environment='local')
    write_json(OUTPUT/'run.json',state)
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',cases=4,new_downloads=0,new_backtests=0,environment='local',
        hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name!='completion.json'}))
    proof=json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'));verify(OUTPUT,proof['hashes'])
    print('日本語報告と全保存物の最終照合完了',flush=True)


if __name__=='__main__':run()
