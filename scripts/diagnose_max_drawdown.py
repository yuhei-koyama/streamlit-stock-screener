#!/usr/bin/env python3
"""保存済みAnti 3/10 B8の最大下落を、売買変更なしで原票分解する。"""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_search import read_pickle
from stock_screener.exploratory_data import digest

BASE = REPO / 'artifacts/whole-share-million-20261117-03'
EVAL = REPO / 'artifacts/whole-share-evaluation-20261117-01'
CASE_ID = 'lbr_anti_310_adaptation_v1-B-8'
CASE = BASE / 'cases/lbr_anti_310_adaptation_v1/B_stop_0.08'
OUTPUT = REPO / 'artifacts/max-drawdown-attribution-20261119-02'
REFERENCE = REPO / 'artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01/signals_1306.T.csv'
NAMES = REPO / 'artifacts/trade-improvement-diagnosis-20261117-01/cases/lbr_anti_310_adaptation_v1-B-8/contributions.csv'


def checked(a, b):
    if not np.allclose(a, b, rtol=1e-10, atol=1e-5, equal_nan=True):
        raise ArithmeticError(f'原票との不一致: {a} / {b}')


def frame(path, date='date'):
    result = pd.read_csv(path, float_precision='round_trip')
    if date is not None:
        if date == 'date' and date not in result and result.columns[0].startswith('Unnamed:'):
            result = result.rename(columns={result.columns[0]:date})
        result[date] = pd.to_datetime(result[date])
    return result


def attribution(start_values, end_values, events):
    """開始日引けを起点とする資産変化。開始日の売買を二重計上しない。"""
    keys = sorted(set(start_values) | set(end_values) | set(events.trade_id))
    rows = []
    for key in keys:
        e = events[events.trade_id.eq(key)]
        trading = e[e.kind.isin(['buy', 'sell', 'fraction_cash'])]
        dividends = e[e.kind.eq('dividend')]
        cash = float(trading.amount.sum())
        before_slip = float(sum((-1 if r.kind == 'buy' else 1) * r.quantity * r.base_price
                                for r in trading.itertuples()))
        begin, end = start_values.get(key, 0.), end_values.get(key, 0.)
        gross = float(dividends.gross.sum())
        withholding = float(dividends.withheld.sum())
        rows.append(dict(trade_id=key, ticker=key.split(':')[0], start_market_value=begin,
            end_market_value=end, trading_cash=cash, price_and_trading_pnl=end-begin+before_slip,
            execution_slippage=before_slip-cash, dividend_gross=gross,
            dividend_withholding=withholding, dividend_net=float(dividends.amount.sum()),
            contribution=end-begin+cash+float(dividends.amount.sum())))
    return pd.DataFrame(rows)


def run():
    if OUTPUT.exists():
        raise FileExistsError('保存先が存在します。原本・結果の上書きはしません')
    OUTPUT.mkdir(parents=True)
    paths = [Path(__file__), BASE/'nominal.pickle', BASE/'nominal.json', CASE/'completed.json',
             EVAL/'drawdown_periods.csv', EVAL/f'daily_liquidation/{CASE_ID}.csv',
             BASE/'all_country_daily.csv', REFERENCE, NAMES, *sorted(CASE.glob('*.csv')), CASE/'config.json']
    sources = {str(p.relative_to(REPO)): digest(p) for p in paths}
    proof = json.loads((CASE/'completed.json').read_text(encoding='utf-8'))
    for name, expected in proof.get('hashes', {}).items():
        if digest(CASE/name) != expected:
            raise ArithmeticError(f'既存ケース証跡と不一致: {name}')
    state = dict(status='running', input_hashes=sources,
                 approval='call_621b807d7c474f57a0f81f1d34dd33ac',
                 scope='保存済み最大下落期間の要因分解。価格取得・運用再試算なし')
    write_json(OUTPUT/'run.json', state)
    shutil.copy2(Path(__file__), OUTPUT/'diagnose_max_drawdown.py')
    periods = frame(EVAL/'drawdown_periods.csv', None)
    period = periods[periods.case_id.eq(CASE_ID)].sort_values('max_drawdown').iloc[0]
    peak, trough = pd.Timestamp(period.peak_date), pd.Timestamp(period.trough_date)
    daily = frame(CASE/'daily.csv').set_index('date')
    curve = frame(EVAL/f'daily_liquidation/{CASE_ID}.csv').set_index('date')
    checked(curve.loc[trough,'nav']/curve.loc[peak,'nav']-1, period.max_drawdown)
    events = frame(CASE/'events.csv')
    trades = frame(CASE/'trades.csv', 'exit_date')
    tax = frame(CASE/'tax_events.csv', 'trade_date')
    market, actions, days, _ = read_pickle(BASE/'nominal.pickle')
    # 原票の全売買・分割を起点から再生し、毎日の全保有時価を原価格と照合する。
    active, marks, values, holdings, checks = {}, {}, {}, [], []
    grouped = {d: g for d, g in events.groupby('date')}
    for date in days[days <= trough]:
        for e in grouped.get(date, pd.DataFrame()).itertuples():
            key = e.trade_id
            if e.kind == 'buy':
                active[key] = [e.ticker, e.quantity]
                marks[key] = e.base_price
            elif e.kind == 'split':
                checked(active[key][1], e.quantity_before)
                active[key][1] = e.quantity_after
                marks[key] /= e.ratio
            elif e.kind in ('sell', 'empty_position'):
                active.pop(key)
                marks.pop(key)
        snapshot = {}
        for key, (ticker, quantity) in active.items():
            source = market[ticker]
            close = source.at[date,'Close'] if date in source.index else np.nan
            if np.isfinite(close):
                marks[key] = close
            snapshot[key] = quantity * marks[key]
            if peak <= date:
                holdings.append(dict(date=date, trade_id=key, ticker=ticker, quantity=quantity,
                                     mark=marks[key], market_value=snapshot[key],
                                     finite_current_close=bool(np.isfinite(close))))
        checked(sum(snapshot.values()), daily.at[date,'market_value'])
        values[date] = snapshot
    holdings = pd.DataFrame(holdings)
    interval = events[events.date.gt(peak)&events.date.le(trough)].copy()
    detail = attribution(values[peak], values[trough], interval)
    names = frame(NAMES,None).set_index('ticker').name.to_dict()
    detail['name'] = detail.ticker.map(names)
    totals = detail.groupby('ticker').sum(numeric_only=True).reset_index()
    totals['name'] = totals.ticker.map(names)
    totals = totals.sort_values('contribution').reset_index(drop=True)
    loss = curve.at[peak,'nav'] - curve.at[trough,'nav']
    negative = -totals.loc[totals.contribution.lt(0),'contribution'].sum()
    totals['share_of_gross_negative'] = (-totals.contribution.clip(upper=0))/negative
    totals['share_of_net_liquidation_decline'] = -totals.contribution/loss
    # 銘柄利益は譲渡税配賦前。年内損益通算税と仮清算税はポートフォリオ調整として分離。
    interval_tax = tax[tax.trade_date.gt(peak)&tax.trade_date.le(trough)]
    actual_tax = -float(interval_tax.tax_change.sum())
    hypothetical_tax = -(curve.at[trough,'hypothetical_incremental_tax']-curve.at[peak,'hypothetical_incremental_tax'])
    liquidation_cost = -(curve.at[trough,'sell_cost']-curve.at[peak,'sell_cost'])
    total = float(totals.contribution.sum())
    checked(total+actual_tax, daily.at[trough,'nav']-daily.at[peak,'nav'])
    checked(total+actual_tax+hypothetical_tax+liquidation_cost, -loss)
    for before, after in zip(days[(days>=peak)&(days<trough)], days[(days>peak)&(days<=trough)]):
        e = interval[interval.date.eq(after)]
        a = attribution(values[before],values[after],e).contribution.sum()
        t = tax.loc[tax.trade_date.eq(after),'tax_change'].sum()
        observed = daily.at[after,'nav']-daily.at[before,'nav']
        checked(a-t,observed)
        checks.append(dict(date=after, attributed_before_hypothetical_tax=a-t,
                           observed_nav_change=observed,error=a-t-observed))
    exits = trades[trades.exit_date.gt(peak)&trades.exit_date.le(trough)].copy()
    exits['name'] = exits.ticker.map(names)
    exits['trigger_date'] = pd.to_datetime(exits.trigger_date)
    # S株の売却待ちによる価格差は実取引固定の経路診断。代替戦略の損益ではない。
    delays = []
    for row in exits[exits.exit_order_type.eq('S')].itertuples():
        trigger = row.trigger_date
        if pd.isna(trigger):
            raise ValueError('S株の到達日がありません')
        factor = float(np.prod([ratio for session,(ratio,_) in actions[row.ticker].items()
                               if trigger < days[session] <= row.exit_date]))
        close = market[row.ticker].at[trigger,'Close']/factor
        sell = interval[interval.kind.eq('sell')&interval.trade_id.eq(row.trade_id)].iloc[0]
        sessions = int(days.get_loc(row.exit_date)-days.get_loc(trigger))
        delays.append(dict(trade_id=row.trade_id,ticker=row.ticker,name=row.name,
            trigger_date=trigger,exit_date=row.exit_date,waiting_sessions=sessions,
            exit_reason=row.exit_reason,quantity=row.quantity,trigger_close_exit_units=close,
            actual_base_price=sell.base_price,
            change_from_trigger_close=row.quantity*(sell.base_price-close),
            stop_in_exit_units=row.adjusted_entry_price*.92,
            change_from_initial_stop=row.quantity*(sell.base_price-row.adjusted_entry_price*.92)))
    delays = pd.DataFrame(delays)
    reason = exits.groupby(['exit_order_type','exit_reason']).agg(
        trades=('trade_id','size'),lifetime_capital_pnl=('capital_pnl','sum')).reset_index()
    reason = reason.merge(detail[['trade_id','contribution']].merge(
        exits[['trade_id','exit_order_type','exit_reason']],on='trade_id').groupby(
            ['exit_order_type','exit_reason']).contribution.sum().rename('interval_contribution').reset_index(),
        on=['exit_order_type','exit_reason'])
    # 窓内の過去含み益減少と、窓内新規購入を区分。取引損益と期間寄与の違いを保存。
    detail = detail.merge(trades[['trade_id','entry_date','exit_date','capital_pnl','exit_reason',
                                 'initial_order_type','exit_order_type']],on='trade_id',how='left')
    detail['held_at_peak'] = detail.start_market_value.gt(0)
    detail['held_at_trough'] = detail.end_market_value.gt(0)
    detail['sold_profit_but_negative_period'] = detail.capital_pnl.gt(0)&detail.contribution.lt(0)&detail.exit_date.le(trough)
    reference = frame(REFERENCE,'Date').set_index('Date')
    fund = frame(BASE/'all_country_daily.csv').set_index('date')
    benchmark_rows = []
    for label, series in [('戦略・清算税引後',curve.nav),('オルカン非課税相当',fund.nav),
                          ('1306.T・調整終値',reference.Close)]:
        window = series.loc[peak:trough]
        if peak not in window.index or trough not in window.index or window.isna().any():
            raise ValueError('基準系列に日付または価格欠損があります')
        benchmark_rows.append(dict(series=label,start=peak,end=trough,start_value=window.iloc[0],
            end_value=window.iloc[-1],period_return=window.iloc[-1]/window.iloc[0]-1,
            period_max_drawdown=float((window/window.cummax()-1).min()),
            endpoint_change_if_same_peak_wealth=curve.at[peak,'nav']*(window.iloc[-1]/window.iloc[0]-1)))
    benchmark = pd.DataFrame(benchmark_rows)
    gap = frame(CASE/'quality_impacts.csv')
    gap = gap[gap.date.gt(peak)&gap.date.le(trough)]
    source_rows = []
    for r in holdings.itertuples():
        if r.date <= peak:
            continue
        f = market[r.ticker]
        valid = r.date in f.index and np.isfinite(f.loc[r.date,['Open','High','Low','Close','Volume']].to_numpy(float)).all()
        zero = r.date in f.index and f.at[r.date,'Volume']==0
        if not valid or zero:
            source_rows.append(dict(date=r.date,ticker=r.ticker,trade_id=r.trade_id,
                                    invalid_price_or_volume=not valid,zero_volume=bool(zero),
                                    market_value=r.market_value))
    bridge = pd.DataFrame([
        ('価格変動・売買（約定ずれ控除前）',detail.price_and_trading_pnl.sum()),
        ('実行済み売買のスリッページ',-detail.execution_slippage.sum()),
        ('配当総額',detail.dividend_gross.sum()),('配当源泉税',-detail.dividend_withholding.sum()),
        ('実現譲渡税の増減',actual_tax),('仮清算の追加譲渡税の増減',hypothetical_tax),
        ('仮清算の売却費用の増減',liquidation_cost)],columns=['component','change'])
    checked(bridge.change.sum(),-loss)
    concentration = {f'top_{n}_loss_share':float(-totals.head(n).contribution.clip(upper=0).sum()/negative)
                     for n in [1,3,5,10]}
    summary = dict(peak=str(peak.date()),trough=str(trough.date()),recovery=period.recovery_date,
        peak_wealth=curve.at[peak,'nav'],trough_wealth=curve.at[trough,'nav'],decline=loss,
        max_drawdown=period.max_drawdown,tickers=len(totals),
        negative_tickers=int(totals.contribution.lt(0).sum()),positive_tickers=int(totals.contribution.gt(0).sum()),
        gross_negative_contribution=negative,positive_contribution=totals.contribution.clip(lower=0).sum(),
        ticker_total_before_capital_tax=total,actual_capital_tax_effect=actual_tax,
        hypothetical_capital_tax_effect=hypothetical_tax,liquidation_cost_effect=liquidation_cost,
        peak_holdings=int(daily.at[peak,'positions']),trough_holdings=int(daily.at[trough,'positions']),
        peak_cash=daily.at[peak,'cash'],trough_cash=daily.at[trough,'cash'],
        peak_mv=daily.at[peak,'market_value'],trough_mv=daily.at[trough,'market_value'],
        interval_buys=int(interval.kind.eq('buy').sum()),interval_sells=len(exits),
        stop_exits=int(exits.exit_reason.str.contains('stop').sum()),
        s_stop_exits=int((exits.exit_order_type.eq('S')&exits.exit_reason.str.contains('stop')).sum()),
        s_wait_change=float(delays.change_from_trigger_close.sum()),
        s_stop_wait_change=float(delays.loc[delays.exit_reason.str.contains('stop'),'change_from_trigger_close'].sum()),
        price_quality_events=len(gap),held_invalid_or_zero_volume_rows=len(source_rows),
        positive_lifetime_negative_period=int(detail.sold_profit_but_negative_period.sum()),
        **concentration)
    for name,data in [('ticker_contributions',totals),('trade_contributions',detail),('accounting_bridge',bridge),
                      ('benchmark_comparison',benchmark),('s_share_waiting',delays),('exit_reasons',reason),
                      ('interval_events',interval),('interval_tax_events',interval_tax),('interval_exits',exits),
                      ('daily_holdings',holdings),('daily_checks',pd.DataFrame(checks)),
                      ('quality_impacts',gap),('held_quality_rows',pd.DataFrame(source_rows))]:
        data.to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    daily.loc[peak:trough].to_csv(OUTPUT/'original_daily.csv',float_format='%.17g')
    curve.loc[peak:trough].to_csv(OUTPUT/'liquidation_daily.csv',float_format='%.17g')
    write_json(OUTPUT/'summary.json',summary)
    write_report(summary,totals,detail,bridge,benchmark,delays)
    for name,expected in sources.items():
        if digest(REPO/name)!=expected:
            raise ArithmeticError(f'処理中に入力が変わりました: {name}')
    state['status']='completed_and_reviewed'
    state['daily_accounting_checks']=len(checks)
    state['daily_market_value_checks']=int((days<=trough).sum())
    state['new_backtests']=0
    state['new_price_downloads']=0
    write_json(OUTPUT/'run.json',state)
    write_json(OUTPUT/'completion.json',dict(status='completed_and_reviewed',
        hashes={p.name:digest(p) for p in OUTPUT.iterdir() if p.is_file() and p.name!='completion.json'}))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(totals.head(12).to_string(index=False))
    print(benchmark.to_string(index=False))


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def write_report(s,totals,detail,bridge,benchmark,delays):
    lines=['# 最大下落期間の銘柄別要因解析','',
        '対象：Anti 3/10適応版・出口B・損切り8%、初期100万円・1銘柄10万円・100株／S株。',
        '承認：call_621b807d7c474f57a0f81f1d34dd33ac。保存済み原票の解析のみ。価格取得・運用再試算なし。','',
        f"最高値 {s['peak']} {s['peak_wealth']:,.2f}円 → 底 {s['trough']} {s['trough_wealth']:,.2f}円。減少 {s['decline']:,.2f}円、最大下落率 {s['max_drawdown']:.2%}。回復 {s['recovery']}。",'',
        '## 銘柄別の下落寄与','',
        '開始日引けから終了日引けまでの時価変化＋期間内売買の現金収支＋税引後配当。譲渡税・仮清算費用は下表へ一括分離する。取引の購入時からの通算損益とは異なる。開始日当日の売買は開始時価へ含まれるため期間収支へ加えない。',
        '「負の寄与合計に占める割合」は損失側だけの集中度。「純下落額比」は税効果や他銘柄の利益があるため100%を合計しない。','',
        '|コード|銘柄|期間寄与・円|負の寄与合計に占める割合|純下落額比|','|---|---|---:|---:|---:|']
    for r in totals.head(15).itertuples():
        lines.append(f'|{r.ticker}|{r.name}|{r.contribution:,.2f}|{r.share_of_gross_negative:.2%}|{r.share_of_net_liquidation_decline:.2%}|')
    lines += ['',f"対象{s['tickers']}銘柄、負{s['negative_tickers']}・正{s['positive_tickers']}。負の寄与合計{s['gross_negative_contribution']:,.2f}円、正の寄与{s['positive_contribution']:,.2f}円。上位1／3／5銘柄の負寄与集中度は{s['top_1_loss_share']:.2%}／{s['top_3_loss_share']:.2%}／{s['top_5_loss_share']:.2%}。",'',
        '## 下落額への会計接続','','|要因|資産増減・円|','|---|---:|']
    lines += [f'|{r.component}|{r.change:,.2f}|' for r in bridge.itertuples()]
    lines += [f"|合計|{-s['decline']:,.2f}|",'',
        '実現税の減少は還付待ち債権を含む。仮清算税の増減は、含み益減少と売却による実現税への移動の両方を含み、独立した投資利益ではない。銘柄別の譲渡税配賦は年内損益通算と約定順に依存するため行わない。','',
        '## 市場との比較','','同じ開始日・終了日のリターン。各系列の全期間最大DDとは異なる。1306.Tは保存済み調整終値の参考値で、株式戦略と税・費用・分配処理が揃う運用試算ではない。相関・因果関係の推定は行わない。','',
        '|系列|同期間騰落率|区間内最大DD|最高値の資産額を同額投資した場合の増減・円|','|---|---:|---:|---:|']
    lines += [f'|{r.series}|{r.period_return:.2%}|{r.period_max_drawdown:.2%}|{r.endpoint_change_if_same_peak_wealth:,.2f}|' for r in benchmark.itertuples()]
    lines += ['', '## 損切りとS株の売却待ち','',
        f"期間売却{s['interval_sells']}件、うちストップ{s['stop_exits']}件（S株{s['s_stop_exits']}件）。期間購入{s['interval_buys']}件。最高値時{s['peak_holdings']}保有・現金{s['peak_cash']:,.2f}円、底{s['trough_holdings']}保有・現金{s['trough_cash']:,.2f}円。",'',
        f"S株全売却の到達日終値→売却寄付の価格差額は合計{s['s_wait_change']:,.2f}円。ストップのみに限定すると{s['s_stop_wait_change']:,.2f}円。分割単位を売却日に揃えて計算した。これは固定した実取引の価格経路比較であり、終値で実際に売れたという代替成績や、売却遅延の厳密な因果効果ではない。",'',
        '8%は購入価格基準の初期ストップ。最高値からの8%追随ストップではない。含み益の大きい保有は、初期ストップへ到達する前にも多額の含み益を失える。通常単元も寄付ギャップ、S株は到達確認後の翌売却可能日寄付により8%を超える損失があり得る。','',
        '## 購入時から黒字でも今回の下落へ寄与する取引','',
        '|銘柄|売却日|購入時からの譲渡損益・円|今回期間の寄与・円|','|---|---|---:|---:|']
    for r in detail[detail.sold_profit_but_negative_period].sort_values('contribution').itertuples():
        lines.append(f'|{r.ticker} {r.name}|{r.exit_date.date()}|{r.capital_pnl:,.2f}|{r.contribution:,.2f}|')
    lines += ['', '## 解釈と制約','',
        '市場下落と同じ時期の資産減少であっても、特定ニュースが各銘柄の下落原因だったとはこの原票だけでは断定しない。特定銘柄を事後除外すると資金の再投入・他銘柄の購入・課税も変わるため、寄与額を足し戻して改善成績とは扱わない。',
        f"期間内の元品質記録{s['price_quality_events']}件、日末保有の価格・出来高欠損または出来高0記録{s['held_invalid_or_zero_volume_rows']}行。保有中に売却済みの当日行は日末保有表に含まれないため、品質原票も別保存した。固定銘柄一覧の生存者バイアス、配当権利落ち日入金、S株の過去取扱・約定時刻・分割端数等の近似を引き継ぐ参考値。",'',
        '日次保有時価を原価格から再生し、ピークから底の各日資産増減と最終下落額を照合した。銘柄別原票はticker_contributions.csv、取引別はtrade_contributions.csv、S株待ちはs_share_waiting.csv、品質はquality_impacts.csv／held_quality_rows.csv。',
        '銘柄名は既存一覧の表示名であり当時の社名と異なる場合がある。']
    (OUTPUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    run()
