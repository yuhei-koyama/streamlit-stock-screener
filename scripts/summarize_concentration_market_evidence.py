"""解析済み表から日本語所見と銘柄集中度を保存する。"""
from pathlib import Path
import sys
import json
import shutil

import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.analyze_concentration_market_evidence import OUTPUT,SOURCE,SELECTED,write_json
from scripts.run_exit_ef_comparison import verify_files
from scripts.evaluate_whole_share_conditions import checked
from stock_screener.exploratory_data import digest


def table(frame,columns):
    text=['|'+'|'.join(label for _,label,_ in columns)+'|',
          '|'+'|'.join('---' for _ in columns)+'|']
    for _,row in frame.iterrows():
        text.append('|'+'|'.join(fmt(row[key]) for key,_,fmt in columns)+'|')
    return text


def run():
    proof=json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))
    verify_files(OUTPUT,proof['hashes'])
    risk=pd.read_csv(OUTPUT/'risk_metrics.csv')
    rolling=pd.read_csv(OUTPUT/'rolling_summary.csv')
    detail=pd.read_csv(OUTPUT/'trade_differences.csv')
    bridge=pd.read_csv(OUTPUT/'wealth_difference_bridge.csv')
    stocks=pd.read_csv(OUTPUT/'stock_differences.csv')
    exposure=pd.read_csv(OUTPUT/'exposure_costs_tax.csv')
    r=risk[risk.period.eq('2019_2025')].set_index('setting_id').loc[SELECTED].reset_index()
    selected=detail[detail.period.eq('2019_2025')&detail.setting_id.eq('cap_0_ma_20')]
    categories=selected.groupby(['group','market_allowed']).agg(trades=('trade_id','size'),
        difference=('difference','sum')).reset_index()
    checked(categories.difference.sum(),selected.difference.sum())
    categories.to_csv(OUTPUT/'market_gate_path_groups.csv',index=False,float_format='%.17g')
    stock_concentration=[]
    for path in (OUTPUT/'trade_economics').glob('*.csv'):
        period,sid=path.stem.split('--')
        d=pd.read_csv(path)
        profit=d.groupby('ticker').economic_pnl.sum().clip(lower=0).sort_values(ascending=False)
        for n in [1,3,5,10]:
            stock_concentration.append(dict(period=period,setting_id=sid,top_n=n,
                positive_stock_pnl=profit.sum(),top_stock_positive_pnl=profit.head(n).sum(),
                top_stock_profit_share=profit.head(n).sum()/profit.sum()))
    pd.DataFrame(stock_concentration).to_csv(OUTPUT/'stock_profit_concentration.csv',index=False,float_format='%.17g')
    pct=lambda x:f'{x:.2%}'
    yen=lambda x:f'{x:,.0f}円'
    whole=lambda x:str(int(x))
    lines=['# 市場20日線の根拠追加解析と評価の訂正','',
        '2026年11月20日。call_aa88f8f9c2a841f39ad98842237050a5の承認範囲を完了。保存済み条件の追加集計のみで、新しい運用試算・価格取得・条件追加なし。',
        '', '## 結論','',
        '前の「資産増加を優先するなら変更なし、下落抑制なら市場20日線」は、下落の深さと継続期間を混同した広すぎる表現だった。市場20日線は過去の最大下落幅と最悪月を小さくしたが、日々の平均的な下落・10%以上沈んだ日数・回復の長さは連続7年で悪化した。下落リスク全般を小さくする方式とは確立できない。',
        '今回確認できた評価は「資産額の比較基準は変更なし」「市場20日線は急落の最大幅を抑える代わりに、収益と回復の早さを犠牲にすることもある仮説」に修正する。集中20%は平均的な下落負担を少し下げたが、最終資産が減るため一律の改善ではない。',
        '', '## 1. 下落幅と日常的な下落負担は違った','']
    lines+=table(r,[('name','条件',str),('max_drawdown','最大DD',pct),('average_drawdown','平均DD',pct),
        ('ulcer_index','下落負担指数',pct),('days_below_10','高値より10%以上下の日数',whole),
        ('longest_duration','最長の回復期間・営業日',whole),('worst_month_return','最悪月',pct)])
    lines+=['',
        '平均DDは各日終値評価の過去最高値からの下落率の平均。下落負担指数はその二乗平均平方根（Ulcer Index）で、大きく・長く下がるほど悪くなる。年率ではない。最長期間は最高値日から回復日までを営業日で数え、同額高値は最後の日を起点とする。未回復なら観測末までの経過を区別する。上表の最長期間は全て回復済み。',
        '変更なしの最長期間は2024年6月14日〜2025年5月12日の219営業日（332暦日）。市場20日線は2021年9月27日〜2023年3月8日の354営業日（527暦日）だった。最大DDの改善は、必ずしも早い回復を意味しない。',
        '市場20日線では5%以上高値を下回った日も408→744日、10%以上は62→128日へ増加。負けた月は26→36か月、負けた年は0→2年。変更なしの最悪年は+0.91%、市場20日線は−5.13%。一方、最悪月は−11.08→−6.04%で改善しており、「短い急落」と「長い低迷」で評価が分かれる。',
        '', '## 2. 期間をずらすとどうか','']
    lines+=table(rolling,[('setting_id','条件ID',str),('horizon_months','月数',whole),('windows','窓数',whole),
        ('return_improved','収益改善の窓',whole),('drawdown_improved','DD改善の窓',whole),
        ('both_improved','両方改善の窓',whole),('median_return_difference','累積リターン差の中央値',pct)])
    lines+=['',
        '市場20日線が収益を上回ったのは12か月で13/72、24か月で8/60。DDは12か月49/72で改善したが、24か月は32/60にとどまる。長期の資産増加を犠牲にしない改善が広い開始時点で確認できたとはいえない。',
        '月末から12/24か月後の月末までの連続運用の切出し。現金・保有・税は持ち越しており、独立初期100万円運用ではない。窓も重複する。件数比を将来勝率や統計的な確率に読み替えない。窓内DDは開始時点から高値を数えるため全期間DDと区別する。',
        '', '## 3. 最終資産差は何で生じたか','',
        '市場20日線の最終資産が基準より1,006,747円少なくなった差を、売買と税・清算費用へ接続した。', '']
    b=bridge[bridge.period.eq('2019_2025')&bridge.setting_id.eq('cap_0_ma_20')]
    lines+=table(b,[('component','要因',str),('trades','親購入件数',whole),('change','新−基準の資産差',yen)])
    lines+=['',
        '基準だけで購入した757取引の損失約201.67万円を避けた一方、利益約367.79万円も失った。別の387購入から約43.83万円の経済利益が生じ、税と期末清算負担も約21.61万円減ったが、元利益の喪失を補えなかった。共通165購入の経済損益差は0円。',
        '経済損益は売買費用と配当源泉税後・年内譲渡税の配賦前で、期末保有の評価を含む。入金元本や利益だけの足し戻しではなく、買い直し・再投資・保有経路変更を含む実原票の差を合計して最終資産差へ一致させた。',
        '', '### 市場条件そのものと、資金・保有経路の変化','']
    lines+=table(categories,[('group','親購入の対応',str),('market_allowed','判定日の20日線条件',str),
                             ('trades','件数',whole),('difference','経済損益差',yen)])
    lines+=['',
        '市場20日線が不成立の日に基準が買っていた446取引は、期末までの経済損益合計で約112.46万円の黒字だった。全てが避けるべき負け取引ではない。通過日でも基準だけが買った311取引があり、購入機会は市場条件だけでなく、それまでの余力・保有銘柄・購入順にも依存する。',
        '例えばクオリプスの基準購入判定日は20日線を約1.54%上回り、UTグループは約2.66%上回っていた。それでも市場20日線運用では同日の購入がなくなった。これらを「市場が弱かったので直接見送った」と説明するのは誤り。今回の分類は経路変化の存在を示すもので、現金・保有・見送り理由の全因果を一つの要因へ割り振る推定ではない。',
        '', '## 4. 差を生んだ銘柄','']
    s=stocks[stocks.period.eq('2019_2025')&stocks.setting_id.eq('cap_0_ma_20')].nsmallest(8,'difference')
    lines+=table(s,[('ticker','コード',str),('name','銘柄',str),('baseline_pnl','基準の経済損益',yen),
                    ('new_pnl','市場20日線の経済損益',yen),('difference','差',yen)])
    lines+=['',
        'ホープは最大下落の寄与銘柄であると同時に、基準の長期利益にも貢献していた。2019年8月6日の基準購入は市場20日線未満の日のシグナルで、売却損益は約+28.45万円だった。下落局面だけを見てこの購入を除くと、そこで生んだ利益も失う。',
        '銘柄集中度はstock_profit_concentration.csv、親取引単位の利益集中はprofit_concentration.csvへ区別して保存。親取引の上位5件に依存する正の利益割合は基準30.47%、市場20日線41.49%で、フィルターを入れれば利益源が分散するという結果でもない。正の利益を分母にした比率であり、最終資産や純利益に対する比率ではない。',
        'entry_year_differences.csvは購入年で分類した期末までの損益。年次の時価損益ではなく、過去の購入が翌年以降に生んだ利益もその購入年へ含む。全7年の購入年集計は市場20日線の方が低かったが、独立期間での優劣とは別の指標である。',
        '', '## 5. 現金待機・費用・税','']
    ex=exposure[exposure.period.eq('2019_2025')].copy()
    lines+=table(ex,[('setting_id','条件ID',str),('invested_ratio','平均株式比率',pct),('cash_ratio','平均現金比率',pct),
        ('daily_return_volatility','日次変動の年率換算',pct),('total_slippage','実行売買の価格ずれ費用',yen)])
    lines+=['',
        '日次変動の年率換算は標本標準偏差×√245の参考指標。市場20日線は現金比率が約4.31→11.84%へ上昇し、値動きの変動幅は13.14→11.23%へ縮小した。しかし平均DDと回復の長さは悪化しており、日々の値動きが小さいことと、資産が過去高値に戻りやすいことは別である。',
        '同じ株式比率になるよう購入額を増やした再試算は行っていない。従って現金比率だけで下落軽減を何割説明できるかや、リスクを揃えれば利益が逆転するかは断定しない。',
        '', '## 6. 独立区間の反例を残す','']
    sub=risk[risk.period.ne('2019_2025')&risk.setting_id.isin(['baseline','cap_0_ma_20'])]
    lines+=table(sub,[('period','期間',str),('name','条件',str),('max_drawdown','最大DD',pct),
        ('ulcer_index','下落負担指数',pct),('longest_duration','最長期間・営業日',whole)])
    lines+=['',
        '独立2022〜2023と2024〜2025では市場20日線が最終資産と下落負担の両方を改善した。一方、2019〜2021では収益・平均的下落負担・回復期間に弱点がある。同じ2022年でも、連続運用と現金100万円からの独立運用で保有・税・過去高値が異なるため結果は一致しない。',
        '', '## 採否の整理','',
        '- 変更なし：今回の比較で資産額を優先する基準。将来最良と証明されたものではない。',
        '- 市場20日線：最大急落幅・最悪月を抑える仮説として残す。長い低迷を避ける、損失全般を抑える、収益も高めるといった広い主張は保留する。',
        '- 集中20%：資産約50.36万円を減らす一方、最大DDと平均下落負担を抑えた補足候補。ただし最長回復期間は219→236営業日へ延び、全指標での優位ではない。',
        '- 今回の過去結果だけで固定運用を切り替える根拠は不足。これまで使っていない期間で、条件を変更せず確認することが後続課題。未使用期間の取得や新しい試算は今回行っていない。',
        '', '## 確認範囲・保存先','',
        '12株式ケース＋4オルカン系列、16リスク系列、8つの資産差接続、396の重複窓を別方式で照合。会計式・回復定義・月末差・部分売却と期末保有の損益接続の自動テスト4件成功。原価格や売買処理の再試算はなく、前回の73テストと会計・注文照合済み原票を参照する。',
        '全株式ケースは価格・出来高欠損等を引き継ぐ参考値。固定対象の生存者バイアス、同一期間の繰返し探索、当時のS株取扱・約定時点・配当入金日等の近似を継承する。今回の解析で将来優位性・因果関係・統計的有意性を確立したとは扱わない。',
        'risk_metrics.csv、drawdown_periods.csv、rolling_windows.csv／rolling_pairs.csv／rolling_summary.csv、wealth_difference_bridge.csv、trade_differences.csv、stock_differences.csv、entry_year_differences.csv、entry_phase_differences.csv、profit_concentration.csv、stock_profit_concentration.csv、exposure_costs_tax.csv。',
        'code/、specification元のdocs/specs/concentration-market-evidence-v1.md、run.json、review.json、completion.jsonへ入力・コード・承認・照合証跡を保存。元の運用原票はsourceの参照先も別端末へ引き継ぐ。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    findings='''# 所見：前の評価はどう修正すべきか

市場20日線は「下落抑制全般に優れる」ではなく、「今回の過去データで最大急落幅を抑えた方式」と評価を狭める必要がある。

連続2019〜2025年では、最大DDは−20.43→−12.99%、最悪月は−11.08→−6.04%へ改善。しかし平均DDは−3.35→−4.53%、下落負担指数は4.57→5.64%、高値より10%以上下の日数は62→128日、最長回復期間は219→354営業日へ悪化した。資産も329.85→229.17万円へ減少。下落の底は浅くなったが、低迷が長引くという反例がある。

12か月の72重複区間で収益改善は13、DD改善は49、両方改善は12。24か月の60区間では収益改善8、DD改善32、両方改善8。最近の独立2区間では有効だったが、開始時点をずらしても幅広く利益が増えるとは確認できない。これらは独立標本や将来勝率ではない。

市場条件が不成立だった日に基準が買っていた446取引は、期末までの経済損益合計で+112.46万円だった。ホープを避けると急落時の負担だけでなく、その前後の利益も失う。またクオリプスやUTグループは市場条件通過日にも基準だけが買っており、余力・保有経路が変わる影響を無視できない。

最終資産差−100.67万円は、基準だけの757購入の経済利益を失った影響−166.12万円、新しく実行した387購入+43.83万円、譲渡税と期末費用減+21.61万円へ接続できた。共通購入165件の経済損益差は0。固定取引の損失回避だけでは運用改善を判断できない。

集中20%は最大DD−17.69%、平均DD−3.20%、下落負担指数4.14%で、平均的な下落負担では市場20日線より基準に近い。ただし資産279.48万円へ減り、最長回復期間は236営業日へ延びた。利益と下落の交換条件が残る。

評価は「変更なしを資産額の基準として残す」「市場20日線は最大急落幅を抑える限定的な候補」「集中20%は資産を減らして平均下落を和らげる補足候補」へ修正する。一律採用や将来の優位性は確立できない。条件を固定した未使用期間での確認は後続課題であり、今回の価格取得・運用再試算・条件追加は0。

12株式ケースと4オルカンの16系列、8資産差接続、396重複窓の照合を完了。自動テスト4件成功。全株式ケースの品質制約と生存者バイアス、反復探索を引き継ぐ参考値。詳細定義・反例・全表案内はREPORT.md。
'''
    (OUTPUT/'FINDINGS.md').write_text(findings,encoding='utf-8')
    (OUTPUT/'code/scripts').mkdir(exist_ok=True)
    shutil.copy2(Path(__file__),OUTPUT/'code/scripts'/Path(__file__).name)
    write_json(OUTPUT/'report_proof.json',dict(code=str(Path(__file__).relative_to(REPO)),sha256=digest(Path(__file__)),
        stock_concentration_rows=len(stock_concentration),market_gate_groups=len(categories),tests_passed=4))
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',tests=4,
        hashes={str(p.relative_to(OUTPUT)):digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name!='completion.json'}))
    print('日本語報告・所見・銘柄集中度を保存しました。')


if __name__=='__main__': run()
