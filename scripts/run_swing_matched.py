#!/usr/bin/env python3
"""デイトレと同期間のスイング140条件と期末清算税引後概算を保存する。"""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np
import pandas as pd
from curl_cffi import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.prepare_intraday_universe import fetch_interval
from scripts.run_intraday_universe import checked_cache, save_cache, finished_case, close
from stock_screener.backtest_signals import STRATEGIES, screening_signals
from stock_screener.benchmark_comparison import compare_portfolio_nav, load_all_country_nav_content
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import FiniteCapitalConfig, run_finite_capital_backtest
from scripts.run_finite_capital_backtest import write_json
from stock_screener.screening_workspace import valid_prices, acquire_price_lock, release_price_lock
from stock_screener.trading_calendar import POLICY_2026, calendar_metadata, trading_day_mask

START, END, WARMUP = '2026-09-25','2026-11-11','2024-01-04'
STOPS = (.03,.05,.08,.10,.12)
TAX = .20315
TABLES = ('daily','trades','positions','rejections','order_updates','drawdown_periods','contributions')
MARKET_STARTS = REPO/'artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01/approvals/v8/official_market_start_dates.csv'
CONTEXT = None


def identity(output):
    code = {p.relative_to(REPO).as_posix():digest(p) for p in [*REPO.joinpath('stock_screener').glob('*.py'),Path(__file__),REPO/'scripts/prepare_intraday_universe.py',REPO/'scripts/run_finite_capital_backtest.py']}
    return dict(code=code,approval_sha256=digest(output/'approval.json'),
        sources_sha256=digest(output/'source-manifest.json'),calendar=calendar_metadata(POLICY_2026),
        market_starts_sha256=digest(MARKET_STARTS),
        settings=dict(start=START,end=END,warmup=WARMUP,initial_cash=10000000,purchase_budget=100000,
            commission=0,slippage=.0005,ratchet_reference_stop=.08,stops=list(STOPS),cases=140,tax=TAX),
        runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))


def verify_preparation_reuse(output, state, current):
    previous = state['identity']
    if {k:v for k,v in previous.items() if k!='code'} != {k:v for k,v in current.items() if k!='code'}:
        raise ValueError('準備済み入力・設定が変更されています')
    own = Path(__file__).relative_to(REPO).as_posix()
    for name, expected in previous['code'].items():
        if digest(output/'code'/name)!=expected:
            raise ValueError(f'準備時コードが不一致です {name}')
        if name!=own and current['code'].get(name)!=expected:
            raise ValueError(f'価格準備の依存コードが不一致です {name}')
    class RemoveIdentityGuard(ast.NodeTransformer):
        def visit_If(self, node):
            if ast.unparse(node.test)=="state['identity'] != current":
                return None
            return self.generic_visit(node)
    bodies=[]
    for path in (output/'code'/own, Path(__file__)):
        tree=ast.parse(path.read_text(encoding='utf-8'))
        function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='prepare')
        bodies.append(ast.dump(RemoveIdentityGuard().visit(function)))
    if bodies[0]!=bodies[1]:
        raise ValueError('価格準備の処理が変更されています')
    write_json(output/'preparation-reuse.json',dict(preparation_sha256=digest(output/'prepare.json'),
        original_code=previous['code'],execution_code=current['code'],price_preparation_ast_unchanged=True,
        reason='価格準備処理と全保存入力を照合し、日時を含む実行指標のJSON保存処理を更新した実行フェーズへ引き継ぐ'))


def prepare(output):
    approval=json.loads((output/'approval.json').read_text(encoding='utf-8'))
    if approval['status']!='approved' or approval['cases']!=140: raise ValueError('同期間140条件の承認記録が必要です')
    if not (output/'source-manifest.json').exists():
        universe_path = REPO/'artifacts/finite-capital-universe-v8-20261112-01/universe/universe.csv'
        universe = pd.read_csv(universe_path)
        stocks = universe[universe.asset_class.eq('stock')].copy()
        if len(stocks)!=3641: raise ValueError('既存個別株対象数が不一致です')
        stocks.to_csv(output/'universe.csv',index=False)
        records=[]
        for ticker in [*stocks.ticker,'1306.T']:
            source=REPO/'outputs/screener/prices'/f'{ticker}.csv'
            metadata=source.with_suffix('.json')
            expected=digest(source) if source.exists() else None
            if expected and (not metadata.exists() or json.loads(metadata.read_text(encoding='utf-8')).get('price_sha256')!=expected):
                raise ValueError(f'検索用価格の取得記録が不一致です {ticker}')
            records.append(dict(ticker=ticker,source=str(source),sha256=expected,
                metadata=json.loads(metadata.read_text(encoding='utf-8')) if expected else None))
        write_json(output/'source-manifest.json',dict(universe_sha256=digest(universe_path),assets=records))
    current=identity(output)
    state_path=output/'prepare.json'
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity']!=current:
            verify_preparation_reuse(output,state,current)
        if state['status']=='completed':
            for name,expected in state['hashes'].items():
                if digest(output/name)!=expected: raise ValueError(f'準備済み入力が不一致です {name}')
            return state
    else:
        state=dict(status='preparing',identity=current)
        write_json(state_path,state)
        for name in current['code']:
            target=output/'code'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((REPO/name).read_bytes())
    for name in ('original','prepared','raw','prices','records'):
        (output/name).mkdir(exist_ok=True)
    snapshot=json.loads((output/'source-manifest.json').read_text(encoding='utf-8'))
    calendar=pd.date_range(WARMUP,END)
    calendar=calendar[trading_day_mask(calendar,POLICY_2026)]
    pd.DataFrame(dict(Date=calendar)).to_csv(output/'calendar.csv',index=False)
    write_json(output/'calendar.json',calendar_metadata(POLICY_2026))
    audits,excluded,nontrading,before_market=[],[],[],[]
    starts=pd.read_csv(MARKET_STARTS).set_index('ticker').general_market_start.to_dict()
    shutil.copy2(MARKET_STARTS,output/'official_market_start_dates.csv')
    hashes={}
    observed=set()
    session=requests.Session(impersonate='chrome')
    try:
        for number,record in enumerate(snapshot['assets'],1):
            ticker=record['ticker']
            original=output/'original'/f'{ticker}.csv'
            proof_path=output/'records'/f'{ticker}.json'
            if proof_path.exists():
                proof=json.loads(proof_path.read_text(encoding='utf-8'))
                if digest(original)!=proof['original_sha256']: raise ValueError(f'固定原本が不一致です {ticker}')
            elif record['sha256']:
                if digest(record['source'])!=record['sha256']: raise ValueError(f'検索キャッシュが準備中に変更されました {ticker}')
                shutil.copy2(record['source'],original)
                proof=dict(origin=record.get('origin','frozen_search_cache'),original_sha256=digest(original),source=record['source'],source_metadata=record['metadata'])
                write_json(proof_path,proof)
            else:
                result=fetch_interval(session,output,ticker,'1d',dict(start_inclusive=WARMUP+'T00:00:00+09:00',end_exclusive='2026-11-12T00:00:00+09:00'))
                write_json(output/'records'/f'{ticker}-fetch.json',result)
                if result['status']!='saved': raise ValueError(f'不足価格を取得できません {ticker}: {result}')
                raw=pd.read_csv(output/result['file'],index_col=0,parse_dates=True,float_precision='round_trip')
                raw.index=raw.index.tz_localize(None).normalize()
                raw.to_csv(original,index_label='Date',float_format='%.17g')
                proof=dict(origin='Yahoo_native_daily',original_sha256=digest(original),fetch_record=f'records/{ticker}-fetch.json')
                write_json(proof_path,proof)
            raw=pd.read_csv(original,index_col=0,parse_dates=True,float_precision='round_trip')
            if raw.index.tz is not None: raw.index=raw.index.tz_convert('Asia/Tokyo').tz_localize(None)
            raw.index=raw.index.normalize()
            if not raw.index.is_unique or not raw.index.is_monotonic_increasing: raise ValueError(f'価格日付が不正です {ticker}')
            raw=raw.loc[WARMUP:END]
            trading=trading_day_mask(raw.index,POLICY_2026)
            for date in raw.index[~trading]: nontrading.append(dict(ticker=ticker,Date=str(date.date()),source_sha256=proof['original_sha256']))
            raw=raw.loc[trading].copy()
            if ticker in starts:
                earlier=raw.index<pd.Timestamp(starts[ticker])
                for date in raw.index[earlier]: before_market.append(dict(ticker=ticker,Date=str(date.date()),general_market_start=starts[ticker],source_sha256=proof['original_sha256']))
                raw=raw.loc[~earlier].copy()
            factor=raw['Adj Close']/raw.Close
            valid=valid_prices(raw)&np.isfinite(factor)&factor.gt(0)
            for date,row in raw.loc[~valid].iterrows():
                excluded.append(dict(ticker=ticker,Date=str(date.date()),source_sha256=proof['original_sha256'],
                    reason='invalid_OHLCV_or_adjustment_factor',**{c:row[c] for c in ['Open','High','Low','Close','Adj Close','Volume']}))
            frame=raw.loc[valid,['Open','High','Low','Close','Volume']].astype(float).copy()
            frame.loc[:,['Open','High','Low','Close']]=frame[['Open','High','Low','Close']].mul(factor.loc[valid],axis=0)
            frame.index.name='Date'
            prepared=output/'prepared'/f'{ticker}.csv'
            frame.to_csv(prepared,float_format='%.17g')
            hashes[prepared.relative_to(output).as_posix()]=digest(prepared)
            audits.append(dict(ticker=ticker,raw_rows=len(raw),valid_rows=len(frame),excluded_rows=int((~valid).sum()),
                evaluation_rows=len(frame.loc[START:END]),warmup_rows=len(frame.loc[:'2026-09-24']),
                positive_volume_evaluation_rows=int(frame.loc[START:END].Volume.gt(0).sum()),
                maximum_adjusted_close_move=float(frame.Close.pct_change(fill_method=None).abs().max()) if len(frame)>1 else None,
                first=str(frame.index[0].date()) if len(frame) else None,last=str(frame.index[-1].date()) if len(frame) else None))
            if ticker=='1306.T' and len(calendar.difference(frame.index)):
                raise ValueError('RS参照に取引営業日の欠損があります '+str(calendar.difference(frame.index)))
            if ticker!='1306.T': observed.update(frame.index)
            if number%250==0: print(f'入力監査 {number}/{len(snapshot["assets"])}',flush=True)
    finally:
        session.close()
    if len(calendar.difference(pd.DatetimeIndex(sorted(observed)))):
        raise ValueError('全市場共通の営業日価格欠損があります')
    pd.DataFrame(audits).to_csv(output/'quality.csv',index=False)
    pd.DataFrame(excluded,columns=['ticker','Date','source_sha256','reason','Open','High','Low','Close','Adj Close','Volume']).to_csv(output/'excluded_rows.csv',index=False)
    pd.DataFrame(nontrading,columns=['ticker','Date','source_sha256']).to_csv(output/'nontrading_rows.csv',index=False)
    pd.DataFrame(before_market,columns=['ticker','Date','general_market_start','source_sha256']).to_csv(output/'before_market_rows.csv',index=False)
    for name in ('calendar.csv','calendar.json','universe.csv','quality.csv','excluded_rows.csv','nontrading_rows.csv','before_market_rows.csv','official_market_start_dates.csv'):
        hashes[name]=digest(output/name)
    fund=REPO/'artifacts/intraday-universe-20261113-01/all_country_original.csv'
    shutil.copy2(fund,output/'all_country_original.csv')
    hashes['all_country_original.csv']=digest(output/'all_country_original.csv')
    state.update(status='completed',hashes=hashes,asset_count=3641,excluded_rows=len(excluded),nontrading_rows=len(nontrading),total_observed_rows=sum(r['raw_rows'] for r in audits))
    write_json(state_path,state)
    print(f'入力準備完了 {len(audits)-1}銘柄、異常除外{len(excluded)}行、休場日除外{len(nontrading)}行',flush=True)
    return state


def signal_batch(payload):
    prices,reference,strategy=payload
    output={}
    for ticker,frame in prices.items():
        flags=screening_signals(frame,strategy,reference)
        columns=['buy_signal','sell_signal','ready','strategy_id']+(['rsi'] if 'rsi' in flags else [])
        output[ticker]=flags[columns].copy()
    return output


def initialize_context(path,expected):
    global CONTEXT
    if digest(path)!=expected: raise ValueError('約定入力・指標のハッシュが不一致です')
    CONTEXT=pickle.loads(Path(path).read_bytes())


def tax_liquidation(realized,positions,cash,initial,slippage):
    liquidation_value=float(positions.market_value.sum())*(1-slippage)
    liquidation_nav=float(cash)+liquidation_value
    pnl=liquidation_nav-initial
    close(pnl,realized+float(positions.unrealized_pnl.sum())-float(positions.market_value.sum())*slippage)
    tax=max(pnl,0)*TAX
    return dict(liquidation_nav_before_tax=liquidation_nav,liquidation_profit_before_tax=pnl,
        estimated_tax=tax,liquidation_nav_after_tax=liquidation_nav-tax,
        liquidation_profit_after_tax=pnl-tax,liquidation_return_after_tax=(liquidation_nav-tax)/initial-1,
        terminal_sale_cost=float(positions.market_value.sum())*slippage)


def execute_case(strategy,policy,stop,target):
    execution,flags,calendar,nav,all_tickers=CONTEXT
    cfg=FiniteCapitalConfig(start=START,end=END,commission=0,slippage=.0005,initial_stop=stop,calendar_policy=POLICY_2026)
    result=run_finite_capital_backtest(execution,flags,strategy,policy,calendar,dict.fromkeys(execution,'stock'),cfg)
    result.contributions=result.contributions.set_index('ticker').reindex(all_tickers,fill_value=0).reset_index()
    close(result.daily.nav,result.daily.cash+result.daily.market_value)
    close(result.daily.nav.iloc[-1],cfg.initial_cash+result.trades.net_pnl.sum()+result.positions.unrealized_pnl.sum())
    close(result.contributions.total_pnl.sum(),result.metrics['final_nav']-cfg.initial_cash)
    if result.daily.cash.lt(-1e-6).any(): raise ArithmeticError('現金が負です')
    taxes=tax_liquidation(float(result.trades.net_pnl.sum()),result.positions,float(result.daily.cash.iloc[-1]),cfg.initial_cash,cfg.slippage)
    comparison,benchmark=compare_portfolio_nav(result.daily,nav,cfg.initial_cash,result.metrics['valuation_status'])
    target=Path(target)
    target.mkdir(parents=True)
    for name in TABLES:
        getattr(result,name).to_csv(target/f'{name}.csv',index=name=='daily',float_format='%.17g')
    comparison.to_csv(target/'all_country_comparison.csv',float_format='%.17g')
    benchmark_final=float(comparison.all_country_nav.iloc[-1])
    known_quality_exposure=bool(result.trades.ticker.eq('7523.T').any() or result.positions.ticker.eq('7523.T').any())
    terminal_unavailable=[]
    for ticker in result.positions.ticker:
        frame=execution[ticker]
        if pd.Timestamp(END) not in frame.index or not float(frame.loc[END,'Volume'])>0:
            terminal_unavailable.append(ticker)
    comparable=bool(not result.positions.stale_mark.any() and not known_quality_exposure and not terminal_unavailable)
    metrics=dict(asset_class='stock',strategy_id=strategy,exit_policy=policy,initial_stop=stop,**result.metrics,**benchmark,**taxes,
        all_country_final_nav=benchmark_final,after_tax_excess_amount=taxes['liquidation_nav_after_tax']-benchmark_final,
        known_quality_exposure=known_quality_exposure,after_tax_comparable=comparable,
        unavailable_terminal_sale_positions=len(terminal_unavailable),
        after_tax_outperformed=bool(taxes['liquidation_nav_after_tax']>benchmark_final) if comparable else None,
        accounting_passed=True)
    write_json(target/'metrics.json',metrics)
    write_json(target/'config.json',asdict(cfg))
    write_json(target/'completed.json',dict(record=metrics,hashes={p.name:digest(p) for p in target.iterdir() if p.is_file()}))
    return metrics


def run(output):
    prep=prepare(output)
    state_path=output/'run.json'
    current=dict(preparation_sha256=digest(output/'prepare.json'),identity=identity(output))
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding='utf-8'))
        if state['inputs']!=current: raise ValueError('本実行再開の入力・コードが不一致です')
    else:
        state=dict(status='running',inputs=current,completed_cases=0)
        for name in current['identity']['code']:
            path=output/'run-code'/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes((REPO/name).read_bytes())
        write_json(state_path,state)
    calendar=pd.DatetimeIndex(pd.read_csv(output/'calendar.csv',parse_dates=['Date']).Date)
    nav=load_all_country_nav_content((output/'all_country_original.csv').read_bytes())
    universe=pd.read_csv(output/'universe.csv')
    tickers=sorted(universe.ticker)
    prices={t:pd.read_csv(output/'prepared'/f'{t}.csv',index_col=0,parse_dates=True,float_precision='round_trip') for t in [*tickers,'1306.T']}
    execution={}
    for t in tickers:
        frame=prices[t].copy()
        frame['LotSize']=1.
        frame['Split']=1.
        frame['Dividend']=0.
        frame['DividendPayDate']=pd.NaT
        execution[t]=frame
    records=[]
    coverage=[]
    for strategy in STRATEGIES:
        flags={}
        with ProcessPoolExecutor(max_workers=8) as executor:
            pending=[]
            for start in range(0,len(tickers),150):
                selected=tickers[start:start+150]
                path=output/'signals'/strategy/f'{start:04d}.pickle'
                saved=checked_cache(path)
                if saved is None: pending.append((path,executor.submit(signal_batch,({t:prices[t] for t in selected},prices['1306.T'].Close,strategy))))
                else: flags.update(saved)
            for path,future in pending:
                batch=future.result()
                save_cache(path,batch)
                flags.update(batch)
        active=[]
        for t in tickers:
            f=flags[t].loc[START:END]
            buys=f.ready&f.buy_signal
            coverage.append(dict(ticker=t,strategy_id=strategy,ready_rows=int(f.ready.sum()),buy_rows=int(buys.sum())))
            if buys.any(): active.append(t)
        active=active or tickers[:1]
        context=(dict((t,execution[t]) for t in active),dict((t,flags[t]) for t in active),calendar,nav,tickers)
        path=output/'contexts'/f'{strategy}.pickle'
        save_cache(path,context)
        with ProcessPoolExecutor(max_workers=8,initializer=initialize_context,initargs=(str(path),digest(path))) as executor:
            pending={}
            for policy in 'ABCD':
                for stop in STOPS:
                    target=output/'cases'/strategy/f'{policy}_stop_{stop:.2f}'
                    if target.exists() and not (target/'completed.json').exists():
                        if not target.resolve().is_relative_to(output.resolve()): raise ValueError('出力先が範囲外です')
                        shutil.rmtree(target)
                    record=finished_case(target)
                    if record is not None: records.append(record)
                    else: pending[executor.submit(execute_case,strategy,policy,stop,str(target))]=(strategy,policy,stop)
            for future in as_completed(pending):
                records.append(future.result())
                state.update(completed_cases=len(records),current_case=pending[future])
                write_json(state_path,state)
                print(f'保存 {len(records)}/140 {pending[future]}',flush=True)
    pd.DataFrame(records).drop(columns=['max_drawdown_period','longest_drawdown_period'],errors='ignore').to_csv(output/'summary.csv',index=False,float_format='%.17g')
    pd.DataFrame(coverage).to_csv(output/'signal_coverage.csv',index=False)
    state.update(status='completed',completed_cases=len(records))
    write_json(state_path,state)


def analyze(output):
    state=json.loads((output/'run.json').read_text(encoding='utf-8'))
    if state['status']!='completed' or state['completed_cases']!=140: raise ValueError('140条件の完了が必要です')
    if state['inputs']['identity']!=identity(output): raise ValueError('解析時の入力・コードが不一致です')
    frame=pd.read_csv(output/'summary.csv',float_precision='round_trip')
    expected={(s,p,st) for s in STRATEGIES for p in 'ABCD' for st in STOPS}
    if len(frame)!=140 or set(frame[['strategy_id','exit_policy','initial_stop']].itertuples(index=False,name=None))!=expected:
        raise ValueError('140条件の組合せが不一致です')
    checks=[]
    for row in frame.itertuples():
        folder=output/'cases'/row.strategy_id/f'{row.exit_policy}_stop_{row.initial_stop:.2f}'
        finished_case(folder)
        daily=pd.read_csv(folder/'daily.csv',index_col=0,parse_dates=True,float_precision='round_trip')
        trades=pd.read_csv(folder/'trades.csv',float_precision='round_trip')
        held=pd.read_csv(folder/'positions.csv',float_precision='round_trip')
        if len(daily)!=32 or str(daily.index[0].date())!=START or str(daily.index[-1].date())!=END:
            raise ValueError('評価営業日が不一致です')
        close(daily.nav,daily.cash+daily.market_value)
        close(row.final_nav,10000000+trades.net_pnl.sum()+held.unrealized_pnl.sum())
        close(row.final_nav-10000000,pd.read_csv(folder/'contributions.csv').total_pnl.sum())
        close(row.total_costs,trades.costs.sum()+held.entry_costs.sum())
        close(row.final_nav,float(daily.nav.iloc[-1]))
        taxes=tax_liquidation(float(trades.net_pnl.sum()),held,float(daily.cash.iloc[-1]),10000000,.0005)
        for key,value in taxes.items(): close(getattr(row,key),value)
        if len(trades):
            close(trades.net_pnl,trades.quantity*trades.exit_price-trades.entry_cost)
            close(trades.entry_cost,100000)
        if daily.cash.lt(-1e-6).any(): raise ValueError('現金が負です')
        checks.append(dict(strategy_id=row.strategy_id,exit_policy=row.exit_policy,initial_stop=row.initial_stop,passed=True))
    pd.DataFrame(checks).to_csv(output/'accounting_checks.csv',index=False)
    ordered=frame.sort_values('liquidation_nav_after_tax',ascending=False)
    ordered.to_csv(output/'ranking.csv',index=False,float_format='%.17g')
    names={'tv_ema_stoch_v1':'TradingView添付版','lbr_anti_310_adaptation_v1':'Anti 3/10',
        'lbr_anti_stochastic_v1':'Anti 7/4/10','legacy_ema_sma16_v1':'初期試作版',
        'minervini_screen_v1':'ミネルヴィニ派生版','rsi2_screen_v1':'RSI2','rsi14_screen_v1':'RSI14'}
    usable=ordered[ordered.after_tax_comparable]
    fund=float(frame.all_country_final_nav.iloc[0])
    lines=['# デイトレ同期間のスイング140条件', '',
        '評価期間は2026年9月25日〜11月11日の32営業日、普通株3,641銘柄。初日現金1,000万円、1回10万円固定枠、手数料0%・成行スリッページ0.05%、仮想端数株、追加資金・レバレッジなし。初日は引けで判定し、最初の買付可能日は9月28日。保有期限なし。', '',
        '日足の7入口・出口A/B/C/D・初期損切り3/5/8/10/12%を比較した。出口C/Dは基準幅8%・初期利確24%の既存仕様で、利益に応じてストップを切り上げ、Dは利確も切り上げる。指標の準備期間は2024年1月4日から。休場日・欠損は承認済みの約定・評価規則で処理した。', '',
        f'全140条件の原票会計と税引後概算を独立照合して一致した。オルカンの同額非課税運用相当は{fund:,.0f}円、損益{fund-10000000:+,.0f}円（{fund/10000000-1:.3%}）。評価開始日の公式基準価額を1,000万円に規格化した比較。', '',
        f'価格品質の確認を要する条件を除く{len(usable)}条件のうち、期末清算の税引後概算で元本を上回ったのは{int(usable.liquidation_profit_after_tax.gt(0).sum())}条件、オルカン相当額を上回ったのは{int(usable.after_tax_excess_amount.gt(0).sum())}条件。', '',
        '| 入口 | 出口 | 損切り | 含み損益込み資産 | 清算税引後概算 | 税引後損益 | オルカンとの差 | 決済数 | 期末保有数 |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in usable.head(20).itertuples():
        lines.append(f'| {names[row.strategy_id]} | {row.exit_policy} | {row.initial_stop:.0%} | {row.final_nav:,.0f}円 | {row.liquidation_nav_after_tax:,.0f}円 | {row.liquidation_profit_after_tax:+,.0f}円 | {row.after_tax_excess_amount:+,.0f}円 | {row.trade_count} | {row.open_positions} |')
    lines += ['', '## 税金と比較の前提', '',
        '期末保有を全て終値で売却できたと仮定し、追加の片道スリッページ0.05%を差し引いた清算額を計算した。その清算額と初期資金の差が正なら20.315%を課税する概算。実際の特定口座の途中源泉徴収・還付による購入余力の変化、他口座の取引、繰越損失は計算対象に含めていない。利益を年率へ換算して税率を掛ける方法は用いず、損益金額に課税した。', '',
        '調整OHLCの配当内包方式と仮想端数株を使用した。配当課税と譲渡課税の区分、配当支払日、端数株の実際の約定は省略した税引後概算。オルカン側は同額が非課税で運用された仮定で、NISAの年間買付枠や資金投入過程を再現する比較とは区別する。', '',
        '個別株価格は2026年11月13日時点の検索用キャッシュを原本固定し、評価・指標には11月11日までの行を使用した。不足するRS参照1306.TはYahooの指定期間日足を取得した。3月30日・31日の価格5項目10倍・出来高10分の1は、明示承認された元ハッシュ・日付・前後値の2行に限定して反映した。補正前原本・応答は入力v01、補正一覧と新入力の同一性は本入力版のrevision.jsonに保存した。', '',
        '個別異常行の除外一覧はexcluded_rows.csv、休場日除外はnontrading_rows.csv、東証一般市場上場前の除外はbefore_market_rows.csv、採用済み公式上場日はofficial_market_start_dates.csv、銘柄別準備状況はquality.csv。上場前履歴は既存承認済みの開始日を指標準備にも適用した。', '',
        '7523.Tは前回分足監査で価格・出来高の問題が指摘されているため、当該銘柄を取引・保有した条件は参考値として優劣判定を保留する。期末に古い価格を用いた保有、期末の価格行がない保有、出来高0で期末売却を確認できない保有を含む条件も参考値。全数値はsummary.csv、比較可能な条件の期末清算税引後順はranking.csvのafter_tax_comparableで確認できる。', '',
        '32営業日の短期標本、現在の固定上場一覧による生存者・選択バイアス、多数設定からの選択を含む。5年間の成績や将来の継続的な超過収益とは別に、この期間の実数値を確認する試算。', '']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(output/'completion.json',dict(status='completed_with_tax_estimate_limitations',cases=140,accounting_passed=True,
        comparable_cases=len(usable),positive_after_tax_cases=int(usable.liquidation_profit_after_tax.gt(0).sum()),
        outperformed_cases=int(usable.after_tax_excess_amount.gt(0).sum()),
        run_sha256=digest(output/'run.json'),report_sha256=digest(output/'REPORT.md'),
        summary_sha256=digest(output/'summary.csv'),ranking_sha256=digest(output/'ranking.csv'),checks_sha256=digest(output/'accounting_checks.csv')))
    print('140条件の会計・税引後概算照合と日本語報告保存が完了',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--analyze',action='store_true')
    args=parser.parse_args()
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    guard=acquire_price_lock(output/'runner.lock')
    try:
        if args.analyze: analyze(output)
        elif args.prepare_only: prepare(output)
        else: run(output)
    finally: release_price_lock(guard)
