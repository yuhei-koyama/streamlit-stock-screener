#!/usr/bin/env python3
"""下落寄与の保存CSVを、日末保有・現金原票から別集計して最終照合する。"""
import json
from pathlib import Path
import shutil
import sys
import unittest

import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.diagnose_max_drawdown import OUTPUT, checked, frame, write_json
from stock_screener.exploratory_data import digest


def run():
    completion=json.loads((OUTPUT/'completion.json').read_text(encoding='utf-8'))
    for name,expected in completion['hashes'].items():
        if digest(OUTPUT/name)!=expected:
            raise ArithmeticError(f'保存結果が不一致: {name}')
    state=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
    for name,expected in state['input_hashes'].items():
        if digest(REPO/name)!=expected:
            raise ArithmeticError(f'元入力が不一致: {name}')
    s=json.loads((OUTPUT/'summary.json').read_text(encoding='utf-8'))
    peak,trough=pd.Timestamp(s['peak']),pd.Timestamp(s['trough'])
    holdings=frame(OUTPUT/'daily_holdings.csv')
    events=frame(OUTPUT/'interval_events.csv')
    observed=frame(OUTPUT/'ticker_contributions.csv',None).set_index('ticker')
    begin=holdings[holdings.date.eq(peak)].groupby('ticker').market_value.sum()
    end=holdings[holdings.date.eq(trough)].groupby('ticker').market_value.sum()
    flows=events[events.kind.isin(['buy','sell','fraction_cash','dividend'])].groupby('ticker').amount.sum()
    direct=end.reindex(observed.index,fill_value=0)-begin.reindex(observed.index,fill_value=0)+flows.reindex(observed.index,fill_value=0)
    checked(direct,observed.contribution)
    trade=frame(OUTPUT/'trade_contributions.csv',None)
    checked(trade.groupby('ticker').contribution.sum().reindex(observed.index),observed.contribution)
    bridge=frame(OUTPUT/'accounting_bridge.csv',None)
    daily=frame(OUTPUT/'original_daily.csv').set_index('date')
    liquidation=frame(OUTPUT/'liquidation_daily.csv').set_index('date')
    taxes=frame(OUTPUT/'interval_tax_events.csv','trade_date')
    checked(direct.sum()-taxes.tax_change.sum(),daily.nav.iloc[-1]-daily.nav.iloc[0])
    checked(bridge.change.sum(),liquidation.nav.iloc[-1]-liquidation.nav.iloc[0])
    checked(liquidation.nav.iloc[-1]/liquidation.nav.iloc[0]-1,s['max_drawdown'])
    # 保存済み日次の税・費用変化を使い、全日を清算評価へ接続。
    checks=frame(OUTPUT/'daily_checks.csv').set_index('date')
    incremental=checks.observed_nav_change-liquidation.hypothetical_incremental_tax.diff().loc[checks.index]-liquidation.sell_cost.diff().loc[checks.index]
    checked(incremental,liquidation.nav.diff().loc[checks.index])
    findings(s,observed,trade)
    test_suite=unittest.defaultTestLoader.discover(str(REPO/'tests'),pattern='test_max_drawdown_attribution.py')
    result=unittest.TextTestRunner(verbosity=1).run(test_suite)
    if not result.wasSuccessful():
        raise ArithmeticError('寄与計算の会計テストが不成功')
    shutil.copy2(Path(__file__),OUTPUT/'review_max_drawdown.py')
    shutil.copy2(REPO/'tests/test_max_drawdown_attribution.py',OUTPUT/'test_max_drawdown_attribution.py')
    write_json(OUTPUT/'review.json',dict(ticker_checks=len(direct),daily_liquidation_checks=len(checks),
        original_price_market_value_checks=state['daily_market_value_checks'],
        source_hashes_rechecked=True,saved_output_hashes_rechecked=True,
        independent_ticker_cash_and_endpoint_check=True,tests=result.testsRun,
        test_failures=len(result.failures),test_errors=len(result.errors),new_backtests=0,
        old_v01='原票のオルカン日付列名の読込で停止。採用結果なし。v02で読込列名を統一して完了。'))
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',
        hashes={p.name:digest(p) for p in OUTPUT.iterdir() if p.is_file() and p.name!='completion.json'}))
    print('銘柄別49件、日次38件、会計テスト3件の最終照合完了。')


def findings(s,tickers,trades):
    top=tickers.sort_values('contribution').iloc[0]
    old=float(trades.loc[trades.held_at_peak,'contribution'].sum())
    new=float(trades.loc[~trades.held_at_peak,'contribution'].sum())
    held=trades[trades.held_at_peak]
    hope=held[held.ticker.eq('6195.T')].iloc[0]
    current_trade=trades[trades.trade_id.eq('6195.T:2019-08-06')].iloc[0]
    text=f'''# 所見：最大下落は1銘柄だけが原因か

Anti 3/10適応版・B・損切り8%の最大下落は、2020年1月20日の清算税引後評価1,414,789.68円から3月16日の1,125,743.80円までの289,045.88円（20.43%）。8月13日に最高値へ回復した。

## 結論

1銘柄だけの失敗ではない。期間の寄与を持つ49銘柄のうち43銘柄が負、6銘柄が正だった。下落寄与最大のホープは70,768.91円で、負の寄与合計377,005.54円の18.77%。上位3銘柄でも34.79%、上位5銘柄で44.86%。広い銘柄の下落に、大きくなった保有の含み益減少が重なっている。

銘柄別は売買費用・配当源泉税後、年内損益通算の譲渡税と仮清算費用の調整前。従って各銘柄の寄与合計と最終の28.90万円はそのまま一致しない。REPORT.mdの会計接続表で全額照合した。

## ホープは取引損失ではなく、含み益の減少が大きい

最高値時のホープ時価は455,040円。保有株時価合計1,441,920円の{hope.start_market_value/s['peak_mv']:.2%}だった。購入時の約95,304円から大きく増えており、購入予算10万円でも保有時価の集中は抑えられていない。

この保有は1月24日に379,825.99円で売却され、購入時からの譲渡損益は+284,522.36円だった。しかし最高値時から売却までの寄与は{current_trade.contribution:,.2f}円。3月の別の新規購入が底までに+4,445.10円となり、銘柄合計は−70,768.91円となった。

出口Bの8%ストップは購入価格基準であり、含み益の最高値から8%下を追随する注文ではない。このため、購入時から大幅な黒字で売れても、その前に作った含み益を大きく減らすことがある。

## 保有の利益減少と、下落中の新規購入の両方

最高値時点から持っていた取引の期間寄与は{old:,.2f}円、期間中に新規購入した取引は{new:,.2f}円だった。後者は売却済みと底の時点で保有中の評価を含む。下落中の購入をすべて禁止すると改善するという代替運用成績は未計算であり、後からの除外による改善額とは解釈しない。

期間内に38購入・39売却。ストップ売却29件のうちS株14件。S株のストップ到達日終値から翌売却寄付への価格差は合計−11,540.01円だった。売却待ちによる悪化もあるが、今回の下落全体を説明する規模ではない。終値で実売却できたとの仮定や代替戦略の再計算ではない。

## 市場全体との比較

同じ1月20日〜3月16日で、戦略−20.43%、オルカン非課税相当−24.28%、1306.T調整終値−29.44%。市場側も大きく下がっていた。少なくとも、特定1銘柄だけが下落した局面とは考えにくい。各銘柄の下落ニュースや因果関係は今回の保存原票だけでは確定しない。基準系列と税・費用・分配処理は同一でなく、同期間の市場環境を示す参考比較である。

## 次に考えられる検証

今回の解析は、個別の1銘柄をブラックリストへ入れる根拠より、①値上がり後の1銘柄時価の集中上限、②含み益を減らしすぎる前の出口、③市場下落中の新規購入抑制を比較する材料になる。ただし過去の出口探索でも早い建値保護・追随ストップは最終資産を減らした設定があり、下落期間だけを見て採用しない。今回、新しい運用条件の試算・価格取得は行っていない。追加検証は具体条件を示して開始承認を得る。

## 品質と確認範囲

元の品質記録は京極運輸商事9073.Tの3月4日・9日の2件。この銘柄の期間寄与は−5,347.95円で、上位寄与銘柄ではない。ただし欠損を含むため今回も参考値。固定一覧の生存者バイアス、S株の過去の取扱・約定時刻、権利落ち日配当入金等の近似も残る。

49銘柄の寄与を、日末保有時価と売買・配当の現金収支から別集計。日次38変化、全下落額、税と清算費用への接続を照合した。原価格からの保有時価再生は2019年初から底までの全営業日に実施。新規運用試算なし。詳細はREPORT.md、全銘柄はticker_contributions.csv、全取引はtrade_contributions.csv。
'''
    (OUTPUT/'FINDINGS.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    run()
