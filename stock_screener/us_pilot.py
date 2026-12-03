"""米国固定20銘柄の円建て・整数株試作。日本株の売買処理は変更しない。"""
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import hashlib
import json
import math
import time

from dateutil.easter import easter
import numpy as np
import pandas as pd

from .backtest import _exit_at_close
from .backtest_signals import STRATEGIES, MINERVINI, RSI2, RSI14, screening_signals
from .capital_tax import CapitalTaxLedger, settlement_sessions
from .finite_capital import Decision, PriceRow
from .linda_versions import VERSIONS
from .ratchet import price_exit
from .whole_share_backtest import compile_context


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def us_sessions(start, end):
    """2017〜2026年のNYSE日次営業日。半日営業も1営業日とする。"""
    if pd.Timestamp(start).year < 2017 or pd.Timestamp(end).year > 2026:
        raise ValueError('米国カレンダーの確認範囲外です')
    closed = {date(2018, 12, 5), date(2025, 1, 9)}
    def observed(d):
        return d + timedelta(days=1) if d.weekday() == 6 else d - timedelta(days=1) if d.weekday() == 5 else d
    def nth(year, month, weekday, n):
        d = date(year, month, 1)
        return d + timedelta(days=(weekday-d.weekday()) % 7 + 7*(n-1))
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year+1):
        new_year = date(year, 1, 1)
        # 元日が土曜のとき、NYSEは前年12月31日を休みにしない。
        closed.add(new_year + timedelta(days=1) if new_year.weekday() == 6 else new_year)
        closed.update([nth(year,1,0,3), nth(year,2,0,3), easter(year)-timedelta(days=2),
                       max(date(year,5,d) for d in range(25,32) if date(year,5,d).weekday()==0),
                       observed(date(year,7,4)), nth(year,9,0,1), nth(year,11,3,4), observed(date(year,12,25))])
        if year >= 2022:
            closed.add(observed(date(year,6,19)))
    days = pd.date_range(start, end)
    return days[(days.dayofweek < 5) & ~days.isin(pd.to_datetime(sorted(closed)))]


class USCapitalTaxLedger(CapitalTaxLedger):
    def settlement_date(self, date):
        # 米国約定日の翌国内営業日が国内約定日。その日を含めて3営業日目。
        i = self.sessions.searchsorted(pd.Timestamp(date), side='right')
        if i+2 >= len(self.sessions):
            raise ValueError('米国株の国内受渡カレンダー不足')
        return self.sessions[i+2]


@dataclass(frozen=True)
class USConfig:
    initial_cash: float = 1_000_000.
    budget: float = 100_000.
    stop: float = .08
    slip: float = .0005
    commission: float = .00495
    commission_cap_usd: float = 22.
    fx_spread: float = .25
    capital_tax: float = .20315
    us_dividend_tax: float = .10

    def money(self, quantity, base, fx, buy):
        """実効約定価格はドル、現金・税務取得原価は円で返す。"""
        fill = base*(1+self.slip if buy else 1-self.slip)
        gross = quantity*fill
        fee = min(gross*self.commission, self.commission_cap_usd) if gross > 2.02 else 0.
        rate = fx+self.fx_spread if buy else fx-self.fx_spread
        amount = (gross+fee if buy else gross-fee)*rate
        return fill, amount, fee*rate

    def quantity(self, base, fx):
        q = math.floor(self.budget/(base*(1+self.slip)*(fx+self.fx_spread)))
        while q and self.money(q, base, fx, True)[1] > self.budget+1e-8:
            q -= 1
        return q


def read_chart(path):
    data = json.loads(path.read_text(encoding='utf-8'))['chart']['result'][0]
    zone = data['meta']['exchangeTimezoneName']
    index = pd.to_datetime(data['timestamp'], unit='s', utc=True).tz_convert(zone).tz_localize(None).normalize()
    quote = data['indicators']['quote'][0]
    frame = pd.DataFrame({name:quote[name.lower()] for name in ['Open','High','Low','Close','Volume']}, index=index)
    frame['AdjClose'] = data['indicators']['adjclose'][0]['adjclose']
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('日付の重複または順序不正 '+str(path))
    actions = {}
    for kind in ('splits', 'dividends'):
        for event in data.get('events', {}).get(kind, {}).values():
            d = pd.Timestamp(event['date'], unit='s', tz='UTC').tz_convert(zone).tz_localize(None).normalize()
            values = actions.setdefault(d, [1., 0.])
            if kind == 'splits':
                values[0] *= float(event['numerator'])/float(event['denominator'])
            else:
                values[1] += float(event['amount'])
    return frame, actions


def prepare(root, tickers):
    manifest = json.loads((root/'collection.json').read_text(encoding='utf-8'))
    for ticker, meta in manifest.items():
        if sha(root/'raw'/f'{ticker}.json') != meta['sha256']:
            raise ValueError('原本変更 '+ticker)
    all_days = us_sessions('2017-01-01','2025-12-29')
    # 日本の初回基準価額と終値の利用可能時刻を揃える。米国1/4終値は日本1/5以降。
    days = all_days[all_days >= '2019-01-04']
    execution, signals, actions, audit, action_rows = {}, {}, {}, [], []
    for ticker in tickers+['SPY']:
        raw, events = read_chart(root/'raw'/f'{ticker}.json')
        missing = all_days.difference(raw.index)
        if len(missing):
            raise ValueError(f'{ticker}に営業日欠損 {list(missing)}')
        raw = raw.reindex(all_days)
        factor = pd.Series(1., index=all_days)
        for d, (ratio, _) in events.items():
            if ratio != 1:
                factor.loc[factor.index < d] *= ratio
        nominal = raw[['Open','High','Low','Close','Volume']].copy()
        nominal[['Open','High','Low','Close']] = nominal[['Open','High','Low','Close']].mul(factor,axis=0)
        nominal['Volume'] /= factor
        valid = np.isfinite(raw.to_numpy()).all(axis=1) & (raw.to_numpy() > 0).all(axis=1)
        valid &= (raw.High >= raw[['Open','Close','Low']].max(axis=1)) & (raw.Low <= raw[['Open','Close','High']].min(axis=1))
        for d in all_days[~valid]:
            audit.append(dict(ticker=ticker,date=d,reason='OHLCV不整合・欠損。補正せず判定と取引から除外',**raw.loc[d].to_dict()))
        if ticker == 'SPY' and not valid.all():
            raise ValueError('RS参照SPYに不正行があります')
        adjusted = raw[['Open','High','Low','Close','Volume']].copy()
        adjusted[['Open','High','Low','Close']] = adjusted[['Open','High','Low','Close']].mul(raw.AdjClose/raw.Close,axis=0)
        adjusted.loc[~valid,:] = np.nan
        nominal.loc[~valid,:] = np.nan
        nominal['CanBuy'] = valid
        execution[ticker] = nominal.reindex(days)
        signals[ticker] = adjusted
        actions[ticker] = {}
        for d,(ratio,dividend) in events.items():
            if d not in all_days:
                continue
            div_native = dividend*factor.loc[d]
            action_rows.append(dict(ticker=ticker,date=d,split=ratio,dividend_native_usd=div_native,
                                    yahoo_dividend=dividend,future_split_factor=factor.loc[d]))
            if d in days:
                actions[ticker][int(days.get_loc(d))] = (ratio,div_native)
    fx_raw,_ = read_chart(root/'raw'/'JPY=X.json')
    fx = fx_raw.Close.where(fx_raw.Close > 0).dropna()
    # 各米国営業日の前日以前の確定日足だけを利用する。
    fx_dates = pd.Series(fx.index,index=fx.index).reindex(days-pd.Timedelta(days=1),method='ffill')
    rates = fx.reindex(days-pd.Timedelta(days=1),method='ffill')
    rates.index = days
    fx_dates.index = days
    if rates.isna().any() or ((days-fx_dates).dt.days > 7).any():
        raise ValueError('為替の準備不足・長期欠損')
    out = root/'prepared'
    out.mkdir(exist_ok=True)
    pd.DataFrame(audit).to_csv(out/'excluded_rows.csv',index=False)
    pd.DataFrame(action_rows).to_csv(out/'corporate_actions.csv',index=False)
    pd.DataFrame(dict(usd_jpy=rates,fx_source_date=fx_dates)).to_csv(out/'fx.csv',index_label='date')
    for ticker,frame in execution.items():
        frame.to_csv(out/f'{ticker}.csv',index_label='date')
    write_json(out/'quality.json',dict(excluded_rows=len(audit),calendar_rows=len(all_days),
        evaluation_sessions=len(days),tickers=tickers,extra_reference='SPY',input_manifest_sha256=sha(root/'collection.json')))
    return days,execution,signals,actions,rates


def run_case(context, rates, config=USConfig(), hold=False):
    """注文は当日引け判定・翌寄付。USDのストップとJPY会計を分離する。"""
    c = config
    days = context.days
    ledger = USCapitalTaxLedger(c.capital_tax,settlement_sessions())
    cash = c.initial_cash
    positions, orders = {}, []
    if hold:
        budget_config = USConfig(**{**c.__dict__,'budget':c.initial_cash})
        for ticker in context.prices:
            orders.append((ticker, days[0], budget_config.quantity(context.prices[ticker][0,0],float(rates.iloc[0]))))
    daily, events, trades, rejections, updates, impacts = [], [], [], [], [], []
    def add(d,kind,ticker,**values):
        events.append(dict(date=d,kind=kind,ticker=ticker,**values))
    def sell(ticker,i,base,reason):
        nonlocal cash
        p = positions.pop(ticker)
        fill,amount,fee = c.money(p['quantity'],base,float(rates.iloc[i]),False)
        pnl = amount-p['basis']
        reserve = ledger.sell(days[i],pnl,p['trade_id'])
        cash += amount-reserve
        add(days[i],'sell',ticker,quantity=p['quantity'],price_usd=fill,base_usd=base,fx=rates.iloc[i],
            amount_jpy=amount,basis_jpy=p['basis'],fee_jpy=fee,tax_reserved=reserve,trade_id=p['trade_id'],reason=reason)
        trades.append(dict(ticker=ticker,trade_id=p['trade_id'],entry_date=p['entry_date'],exit_date=days[i],
            entry_cost_jpy=p['basis'],proceeds_jpy=amount,capital_pnl_jpy=pnl,net_dividends_jpy=p['dividends'],
            pnl_before_capital_tax_jpy=pnl+p['dividends'],holding_sessions=i-p['entry_session'],reason=reason))
    for i,d in enumerate(days):
        refund = ledger.release(d)
        cash += refund
        if refund:
            add(d,'refund','',amount_jpy=refund)
        fx = float(rates.iloc[i])
        for ticker,p in list(positions.items()):
            ratio,dividend = context.actions[ticker].get(i,(1.,0.))
            if ratio != 1:
                quantity = p['quantity']*ratio
                if abs(quantity-round(quantity)) > 1e-6:
                    raise ValueError('分割端数は今回未対応 '+ticker)
                p['quantity'] = int(round(quantity))
                for name in ('entry_price','peak','stop','mark'):
                    p[name] /= ratio
                add(d,'split',ticker,ratio=ratio,quantity=p['quantity'],amount_jpy=0.)
            if dividend:
                gross = p['quantity']*dividend*fx
                net = gross*(1-c.us_dividend_tax)*(1-c.capital_tax)
                cash += net
                p['dividends'] += net
                add(d,'dividend',ticker,quantity=p['quantity'],dividend_usd=dividend,fx=fx,gross_jpy=gross,
                    withheld_jpy=gross-net,amount_jpy=net)
        for ticker,p in list(positions.items()):
            if not context.tradable[ticker][i]:
                continue
            row = PriceRow(*context.prices[ticker][i],True,True)
            if not hold:
                fill = price_exit(p,row)
                if fill:
                    sell(ticker,i,fill.base_price,fill.reason)
                elif p['pending_exit']:
                    sell(ticker,i,float(row.Open),p['pending_exit'])
        for ticker,signal_date,q in orders:
            if ticker in positions:
                continue
            valid = context.tradable[ticker][i]
            base = context.prices[ticker][i,0]
            fill,amount,fee = c.money(q,base,fx,True) if valid else (np.nan,np.nan,np.nan)
            reason = ('not_tradable' if not valid else 'below_one_share_budget' if not q else
                      'insufficient_cash' if cash+1e-8 < (c.initial_cash if hold else c.budget) else
                      'open_exceeds_budget' if amount > (c.initial_cash if hold else c.budget)+1e-8 else None)
            if reason:
                rejections.append(dict(date=d,ticker=ticker,signal_date=signal_date,reason=reason))
                continue
            cash -= amount
            trade_id = f'{ticker}:{d.date()}'
            positions[ticker] = dict(quantity=q,basis=amount,entry_price=fill,peak=fill,stop=fill*(1-c.stop),
                entry_session=i,entry_date=d,mark=base,mark_date=d,pending_exit=None,dividends=0.,trade_id=trade_id)
            add(d,'buy',ticker,quantity=q,price_usd=fill,base_usd=base,fx=fx,amount_jpy=-amount,
                basis_jpy=amount,fee_jpy=fee,trade_id=trade_id,signal_date=signal_date)
            updates.append(dict(date=d,effective_from=d,ticker=ticker,stop_usd=fill*(1-c.stop),kind='entry'))
        orders = []
        for ticker,p in list(positions.items()):
            valid = bool(context.tradable[ticker][i])
            row = PriceRow(*context.prices[ticker][i],valid,valid)
            if valid:
                if not hold:
                    fill = price_exit(p,row,include_intraday=True)
                    if fill:
                        sell(ticker,i,fill.base_price,fill.reason)
                        continue
                p.update(mark=float(row.Close),mark_date=d)
            else:
                impacts.append(dict(date=d,ticker=ticker,reason='保有中価格欠損'))
            if not hold:
                ready,sell_signal,rsi = context.decisions[ticker]
                before = p['stop']
                reason = _exit_at_close(p,row,Decision(bool(ready[i]),bool(sell_signal[i]),float(rsi[i])),
                                        i,context.strategy,'B',time_exit_enabled=False)
                if reason:
                    p['pending_exit'] = reason
                if p['stop'] != before and i+1 < len(days):
                    updates.append(dict(date=d,effective_from=days[i+1],ticker=ticker,stop_usd=p['stop'],kind='update'))
        candidates = context.candidates.get(i,[]) if not hold else []
        for ticker in candidates:
            if ticker in positions or i+1 >= len(days):
                continue
            split = context.actions[ticker].get(i+1,(1.,0.))[0]
            base = context.prices[ticker][i,3]/split
            budget_config = c if not hold else USConfig(**{**c.__dict__,'budget':c.initial_cash})
            q = budget_config.quantity(base,fx) if np.isfinite(base) and base > 0 else 0
            orders.append((ticker,d,q))
        value = sum(p['quantity']*p['mark']*fx for p in positions.values())
        nav = cash+value+ledger.receivable
        proceeds = sum(c.money(p['quantity'],p['mark'],fx,False)[1] for p in positions.values())
        basis = sum(p['basis'] for p in positions.values())
        year = ledger.settlement_date(d).year
        delta_tax = max(ledger.realized_by_year.get(year,0.)+proceeds-basis,0.)*c.capital_tax-ledger.tax_by_year.get(year,0.)
        liquidation = nav-value+proceeds-delta_tax
        if cash < -1e-6 or not np.isfinite(nav):
            raise ArithmeticError('資金会計が不正です')
        daily.append(dict(date=d,cash=cash,market_value=value,receivables=ledger.receivable,nav=nav,
            liquidation_nav=liquidation,tax_liability=ledger.liability,positions=len(positions),
            stale_positions=sum(p['mark_date'] < d for p in positions.values())))
    result = dict(daily=pd.DataFrame(daily).set_index('date'),events=pd.DataFrame(events),trades=pd.DataFrame(trades),
        rejections=pd.DataFrame(rejections),order_updates=pd.DataFrame(updates),quality_impacts=pd.DataFrame(impacts),
        positions=pd.DataFrame([dict(ticker=t,**p) for t,p in positions.items()]),tax_events=pd.DataFrame(ledger.events))
    return result


def review_case(result, context, rates, c=USConfig()):
    """保存する原票を別会計で再生し、全営業日の現金・株数・税・清算額を照合する。"""
    events = result['events']
    by_date = {d:g for d,g in events.groupby('date')} if not events.empty else {}
    cash = c.initial_cash
    holdings, basis, realized, taxes, receivables = {}, {}, {}, {}, []
    sessions = settlement_sessions()
    count = 0
    for i,d in enumerate(context.days):
        fx = float(rates.iloc[i])
        # 還付は売却原票から別計算し、受渡日以降の最初の米国営業日に利用。
        due_refund = sum(x for due,x in receivables if due <= d)
        receivables = [(due,x) for due,x in receivables if due > d]
        cash += due_refund
        for e in by_date.get(d,pd.DataFrame()).to_dict('records'):
            t,kind = e['ticker'],e['kind']
            if kind == 'refund':
                if abs(e['amount_jpy']-due_refund)>1e-6:
                    raise AssertionError('還付金の不一致')
                continue
            if kind == 'split':
                holdings[t] *= e['ratio']
                continue
            if kind in ('buy','sell'):
                price = e['base_usd']*(1+c.slip if kind=='buy' else 1-c.slip)
                usd = e['quantity']*price
                fee = min(usd*c.commission,c.commission_cap_usd) if usd > 2.02 else 0.
                rate = fx+(c.fx_spread if kind=='buy' else -c.fx_spread)
                amount = (usd+fee if kind=='buy' else usd-fee)*rate
                if abs(abs(e['amount_jpy'])-amount)>1e-6:
                    raise AssertionError('約定費用の不一致')
                if kind == 'buy':
                    if t in holdings or e['quantity'] != int(e['quantity']):
                        raise AssertionError('重複保有・非整数株')
                    holdings[t] = e['quantity']
                    basis[t] = amount
                    cash -= amount
                else:
                    if e['quantity'] != holdings[t]:
                        raise AssertionError('売却株数不一致')
                    j = sessions.searchsorted(d,side='right')+2
                    due = sessions[j]
                    y = due.year
                    realized[y] = realized.get(y,0.)+amount-basis.pop(t)
                    tax = max(realized[y],0.)*c.capital_tax
                    change = tax-taxes.get(y,0.)
                    taxes[y] = tax
                    cash += amount-max(change,0.)
                    if change < 0:
                        receivables.append((due,-change))
                    holdings.pop(t)
            elif kind == 'dividend':
                _,native_dividend = context.actions[t][i]
                net = holdings[t]*native_dividend*fx*(1-c.us_dividend_tax)*(1-c.capital_tax)
                if abs(e['amount_jpy']-net)>1e-6:
                    raise AssertionError('配当金不一致')
                cash += net
        market = 0.
        sales = 0.
        for t,q in holdings.items():
            prior = context.prices[t][:i+1,3]
            good = prior[np.isfinite(prior)]
            if not len(good):
                raise AssertionError('評価価格不足')
            mark = good[-1]
            market += q*mark*fx
            usd = q*mark*(1-c.slip)
            fee = min(usd*c.commission,c.commission_cap_usd) if usd > 2.02 else 0.
            sales += (usd-fee)*(fx-c.fx_spread)
        pending = sum(x for _,x in receivables)
        y = sessions[sessions.searchsorted(d,side='right')+2].year
        delta = max(realized.get(y,0.)+sales-sum(basis.values()),0.)*c.capital_tax-taxes.get(y,0.)
        row = result['daily'].loc[d]
        checks = dict(cash=cash,market_value=market,receivables=pending,nav=cash+market+pending,
                      liquidation_nav=cash+pending+sales-delta,tax_liability=sum(taxes.values()),positions=len(holdings))
        for name,value in checks.items():
            if abs(row[name]-value)>max(1e-5,abs(value)*1e-10):
                raise AssertionError(f'{d} {name} 会計再生不一致 {row[name]} {value}')
            count += 1
    return dict(status='passed',daily_checks=count,sessions=len(context.days),event_rows=len(events))


def metrics(series, initial=1_000_000.):
    nav = pd.concat([pd.Series([initial],index=[pd.Timestamp('2019-01-04')-pd.Timedelta(nanoseconds=1)]),series])
    years = (series.index[-1]-pd.Timestamp('2019-01-04')).days/365.2425
    return dict(final_jpy=float(series.iloc[-1]),gain_jpy=float(series.iloc[-1]-initial),
        return_rate=float(series.iloc[-1]/initial-1),cagr=float((series.iloc[-1]/initial)**(1/years)-1),
        max_drawdown=float((nav/nav.cummax()-1).min()))


def execute_pilot(root,tickers):
    start = time.perf_counter()
    root = Path(root)
    completion = root/'completion.json'
    if completion.exists():
        raise ValueError('完了済みです。再計算は新しい保存先を使ってください')
    c = USConfig()
    days,execution,signal_prices,actions,rates = prepare(root,tickers)
    fund_source = Path('artifacts/whole-share-million-20261117-03/all_country_daily.csv')
    fund = pd.read_csv(fund_source,index_col=0,parse_dates=True).nav
    if fund.index[0] != pd.Timestamp('2019-01-04') or fund.index[-1] != pd.Timestamp('2025-12-30'):
        raise ValueError('オルカンの比較期間不一致')
    common = pd.date_range(fund.index[0],fund.index[-1])
    all_daily = pd.DataFrame({'all_country_nontax':fund.reindex(common,method='ffill')})
    rows,checks = [],{}
    names = {**{k:v[0] for k,v in VERSIONS.items()},MINERVINI:'ミネルヴィニ派生版',RSI2:'RSI2',RSI14:'RSI14'}
    for strategy in STRATEGIES+['spy_hold']:
        selected = ['SPY'] if strategy=='spy_hold' else tickers
        flags = {}
        for ticker in selected:
            if strategy == 'spy_hold':
                flags[ticker] = pd.DataFrame(dict(ready=True,buy_signal=False,sell_signal=False),index=days)
            else:
                flags[ticker] = screening_signals(signal_prices[ticker],strategy,signal_prices['SPY'].Close)
        context = compile_context({t:execution[t] for t in selected},flags,
                                  {t:actions[t] for t in selected},days,strategy)
        result = run_case(context,rates,c,hold=strategy=='spy_hold')
        checks[strategy] = review_case(result,context,rates,c)
        out = root/'cases'/strategy
        out.mkdir(parents=True,exist_ok=True)
        for key,value in result.items():
            value.to_csv(out/f'{key}.csv',index=key=='daily',index_label='date' if key=='daily' else None)
        available = result['daily'].liquidation_nav.copy()
        available.index += pd.Timedelta(days=1)
        available.loc[fund.index[0]] = c.initial_cash
        aligned = available.sort_index().reindex(common,method='ffill')
        all_daily[strategy] = aligned
        label = 'SPY買い持ち（課税後）' if strategy=='spy_hold' else names[strategy]+'・B・8%'
        row = dict(strategy=strategy,name=label,**metrics(aligned),
            purchases=int(result['events'].kind.eq('buy').sum()) if not result['events'].empty else 0,
            closed_trades=len(result['trades']),held=int(result['daily'].positions.iloc[-1]),
            mean_holding_sessions=float(result['trades'].holding_sessions.mean()) if not result['trades'].empty else None,
            mean_exposure=float((result['daily'].market_value/result['daily'].nav).mean()),
            held_gap_rows=len(result['quality_impacts']),currency='JPY',capital_tax='20.315%・年内通算・損失繰越なし')
        rows.append(row)
        print(strategy,round(row['final_jpy']),checks[strategy]['status'],flush=True)
    rows.append(dict(strategy='all_country_nontax',name='オルカン・非課税相当',**metrics(all_daily.all_country_nontax)))
    summary = pd.DataFrame(rows).sort_values('final_jpy',ascending=False)
    summary['difference_vs_all_country_jpy'] = summary.final_jpy-metrics(all_daily.all_country_nontax)['final_jpy']
    summary.to_csv(root/'ranking.csv',index=False)
    all_daily.to_csv(root/'daily_comparison.csv',index_label='date')
    annual = all_daily.resample('YE').last()
    annual_returns = annual.pct_change()
    annual_returns.iloc[0] = annual.iloc[0]/c.initial_cash-1
    annual_returns.index = annual_returns.index.year
    annual_returns.to_csv(root/'annual_returns.csv',index_label='year')
    monthly = all_daily.resample('ME').last()
    monthly_returns = monthly.pct_change()
    monthly_returns.iloc[0] = monthly.iloc[0]/c.initial_cash-1
    monthly_returns.to_csv(root/'monthly_returns.csv',index_label='month')
    write_json(root/'accounting_checks.json',checks)
    write_json(root/'run.json',dict(config=c.__dict__,stocks=tickers,strategy_ids=STRATEGIES,exit='B',
        start_japan='2019-01-04',end_japan='2025-12-30',start_us=str(days[0].date()),end_us=str(days[-1].date()),
        warmup='2017-01-03',fund_source=str(fund_source),fund_sha256=sha(fund_source),
        input_manifest_sha256=sha(root/'collection.json'),approval='2026-11-19 ユーザー「まず20銘柄だけで試算」',
        elapsed_seconds=time.perf_counter()-start))
    lines = ['# 米国20銘柄の小規模スイング試算','',
        '2019年1月4日〜2025年12月30日の円建て比較。米国株は12月29日までの終値を日本の翌日へ対応付けた。',
        '初期100万円、1銘柄10万円、整数1株単位。既存7入口・出口B・初期損切り8%、保有期限なし。',
        '','| 条件 | 課税後清算額 | 増加額 | 年率 | 最大下落率 | オルカンとの差 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in summary.to_dict('records'):
        lines.append(f"| {row['name']} | {row['final_jpy']:,.0f}円 | {row['gain_jpy']:+,.0f}円 | {row['cagr']:.2%} | {row['max_drawdown']:.2%} | {row['difference_vs_all_country_jpy']:+,.0f}円 |")
    lines += ['', '## 対象と条件', '', '対象は '+', '.join(tickers)+'。',
        '業種を分けた固定の大型株標本であり、米国全体や当時の全上場銘柄を代表するものではない。現在も履歴を取得できる銘柄を用いており、生存者・選択バイアスがある。結果を見て20銘柄を入れ替えていない。',
        '買い候補は当日引けで判定、翌米国営業日寄付で購入。同時候補はティッカー順。判定日価格で整数株数を決め、翌寄付で予算を超える注文は見送る。1銘柄10万円を全額使えない場合がある。余力10万円未満なら見送る。売却代金は同日買付へ再利用する近似。',
        '出口Bは反対シグナル、RSIの50回復、ミネルヴィニの高値から10%追随を既存実装どおり適用。日中の損切りはS株のように翌日に遅らせず処理する。ギャップは寄付で売却。更新ストップは翌営業日から。RS参照はSPYの調整終値。',
        'SPY買い持ちは初回米国営業日寄付で予算内の整数株を買い、配当を現金で保有。再投資しない。各入口と市場の成長を区別する参考比較。',
        '', '## 費用・税・為替の近似', '',
        '売買手数料は片道0.495%、上限22米ドル。2.02ドル以下の約定は無料。成行スリッページは0.05%。円貨決済の為替幅は片道1ドル0.25円。全期間に同じ費用を適用し、過去の料金改定、取引ごとの端数丸め、別途発生し得る規制関連費用は再現していない。検索画面の国内株手数料0%とは異なる。外貨のまま再投資する運用や無料のリアルタイム両替は今回再現していない。',
        '各米国営業日の前日以前で最後に得られたYahoo円ドル日足終値を、その日の売買・配当・時価に用いた。未来の為替は利用しないが、実際の取引時の為替や国内税務用レートとの誤差がある。為替売買だけの損益・雑所得は別計算していない。',
        '譲渡益は円建てで年内通算20.315%。受渡年を用い、国内約定日は米国約定日の次の国内営業日、国内受渡はその日を含め3営業日目。売却時に税を拘束し、還付は国内受渡日以降に反映する。損失繰越・他口座との通算なし。毎日と期末に全株を清算した仮定で含み益への税も控除する。',
        '配当は米国10%控除後に国内20.315%を控除し、実際の支払日ではなく権利落ち日に円で入金する近似。外国税額控除、配当と譲渡損失との通算は省略。オルカンは保存済み実基準価額による非課税相当。過去のNISA年間枠は再現していない。',
        '株式分割は取得日までのYahooイベントから当時の名目価格・配当を復元して株数と注文を調整。独立した別価格サービスや全公式企業行動との照合は未実施。日足内の値動きの順序は不明。20銘柄とSPYのOHLCV・調整終値は準備期間を含め営業日欠損・基本価格不整合0行だった。',
        '米国の終値は日本の翌日から利用可能として日付をずらし、日本の投信基準価額と同じ暦日の資産を比較。双方とも価格のない日は直前値で据え置く。最大下落率はこの清算税引後の共通日次系列から計算。異なる市場の価格時刻は完全には一致しない。',
        '', '## 保存内容と検算', '',
        'ranking.csvが全順位、daily_comparison.csvが日次清算比較、annual_returns.csvとmonthly_returns.csvが年別・月別損益率。cases/に売買・配当・分割・税・注文更新・見送り・期末保有の原票。raw/が取得応答原本、prepared/が当時の株価と為替・企業行動、collection.jsonが原本ハッシュ。',
        'accounting_checks.jsonに全8ケースの現金・株数・時価・税・清算評価の別会計再生結果を保存。計算処理と入力をcode/・run.jsonへ固定した。',
        'これは米国への拡張価値を確認する小規模な参考試算。20銘柄・出口Bだけの結果から、米国株全体や他の入口・出口の可能性は判定しない。',
        '', '## 参照資料', '',
        '- [SBI証券・外国株式委託手数料](https://search.sbisec.co.jp/v2/popwin/attention/trading/stock_gai_23.html)',
        '- [SBI証券・米国株式取引ルール](https://www.sbisec.co.jp/ETGate/?OutSide=on&_ActionID=DefaultAID&_ControlID=WPLETmgR001Control&_DataStoreID=DSWPLETmgR001Control&_PageID=WPLETmgR001Mdtl20&burl=search_foreign&cat1=foreign&cat2=us&dir=us&file=foreign_us_02.html&getFlg=on)',
        '- [SBI証券・外国株式の取引説明](https://search.sbisec.co.jp/v2/popwin/info/home/kouhu/open_foreign_03.html)',
        '- [三菱UFJ eスマート証券・米国株の税金](https://kabu.com/investment/guide/syoukenzeisei/tax/us_stock.html)',
        '- [NYSE・2025年1月9日の臨時休場](https://ir.theice.com/press/news-details/2024/The-New-York-Stock-Exchange-Will-Close-Markets-on-January-9-to-Honor-the-Passing-of-Former-President-Jimmy-Carter-on-National-Day-of-Mourning/default.aspx)',
        '',f'計算・保存・会計再生の所要時間 {time.perf_counter()-start:.1f}秒。データ取得・実装・別途テストの時間は含まない。']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    code = root/'code'
    code.mkdir(exist_ok=True)
    for relative in ['stock_screener/us_pilot.py','scripts/run_us_twenty_pilot.py','stock_screener/backtest.py',
                     'stock_screener/backtest_signals.py','stock_screener/ratchet.py','stock_screener/whole_share_backtest.py',
                     'stock_screener/capital_tax.py','stock_screener/trading_calendar.py','stock_screener/linda_versions.py',
                     'stock_screener/search.py','stock_screener/anti.py','stock_screener/validation.py']:
        target = code/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(Path(relative).read_bytes())
    paths = [p for p in root.rglob('*') if p.is_file() and p.name!='completion.json']
    write_json(completion,dict(status='completed',cases=8,strategies=7,stocks=20,
        hashes={str(p.relative_to(root)):sha(p) for p in paths},elapsed_seconds=time.perf_counter()-start))
