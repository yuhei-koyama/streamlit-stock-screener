#!/usr/bin/env python3
"""承認済み100万円・100株/S株の140条件を準備、実行、独立照合する。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.audit_after_tax_candidates import source_info
from scripts.run_after_tax_search import DATA, RAW, read_pickle, save_pickle
from scripts.run_finite_capital_backtest import write_json
from stock_screener.backtest import _validate_execution
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.benchmark_comparison import load_all_country_nav_content
from stock_screener.capital_tax import settlement_sessions
from stock_screener.exploratory_data import digest
from stock_screener.finite_capital import FiniteCapitalConfig
from stock_screener.linda_versions import VERSIONS
from stock_screener.trading_calendar import trading_day_mask, calendar_metadata
from stock_screener.whole_share_backtest import compile_context, run_whole_share_backtest

SOURCE = REPO / 'artifacts/after-tax-strategy-search-20261115-01'
START, END = '2019-01-04', '2025-12-30'
STOPS = (.03, .05, .08, .10, .12)
TAX_RATE = .20315


def checked(actual, expected):
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-5, equal_nan=True):
        raise ArithmeticError(f'独立照合の不一致 {actual!r} / {expected!r}')


def dependencies():
    paths = [*sorted((REPO / 'stock_screener').glob('*.py')), Path(__file__),
             REPO / 'scripts/audit_after_tax_candidates.py', REPO / 'scripts/run_after_tax_search.py',
             REPO / 'scripts/run_after_tax_preparation.py', REPO / 'scripts/run_finite_capital_backtest.py',
             REPO / 'tests/test_whole_share_backtest.py']
    return {str(p.relative_to(REPO)): digest(p) for p in paths}


def initialize_run(output):
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(code=dependencies(), source_run=digest(SOURCE / 'run.json'),
        manifest=digest(DATA / 'manifest.json'), collection=digest(RAW / 'collection.json'),
        calendar=calendar_metadata(), runtime=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__),
        specification=digest(REPO / 'docs/specs/whole-share-comparison-v1.md'),
        flag_cache_proofs={s: digest(SOURCE / 'cache' / f'baseline-2019_2025-{s}.json') for s in STRATEGIES})
    path = output / 'run.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous['identity'] != identity:
            raise ValueError('固定コード・入力・仕様が変化しています。新しい保存先が必要です')
        return previous
    state = dict(status='preparing', identity=identity, started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(path, state)
    write_json(output / 'approval.json', dict(approval_call='call_85dca1a0f0b143108be8d18ccb6200bf',
        cases=140, stocks=3641, initial_cash=1_000_000, purchase_budget=100_000,
        start=START, end=END, commission=0, slippage=.0005, tax_rate=TAX_RATE,
        purchase='100株を上限、100株購入不可なら1〜99株',
        s_exit='日足到達確認後の翌営業日寄付。売却不可時は繰越',
        dividends='権利落ち日の前日保有株数へ税引後額を入金する近似'))
    for name in identity['code']:
        target = output / 'code' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
    shutil.copy2(REPO / 'docs/specs/whole-share-comparison-v1.md', output / 'approved-specification.md')
    return state


def prepare(output):
    path = output / 'nominal.pickle'
    if path.exists():
        proof = json.loads((output / 'input-verification.json').read_text(encoding='utf-8'))
        for name, expected in proof['source_hashes'].items():
            if digest(REPO / name) != expected:
                raise ValueError(f'価格準備の参照元が変化しました {name}')
        return read_pickle(path)
    started = time.perf_counter()
    old_run = json.loads((SOURCE / 'run.json').read_text(encoding='utf-8'))['identity']
    for name in ('backtest_signals.py', 'search.py', 'linda_versions.py', 'anti.py', 'validation.py'):
        key = 'stock_screener/' + name
        if digest(REPO / key) != old_run['code'][key]:
            raise ValueError('再利用する入口の計算式が変更されています')
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    assets = pd.DataFrame(manifest['prepared_assets'])
    tickers = sorted(assets.loc[assets.asset_class.eq('stock'), 'ticker'])
    if len(tickers) != 3641:
        raise ValueError('対象銘柄数が不一致です')
    collection = json.loads((RAW / 'collection.json').read_text(encoding='utf-8'))['assets']
    expected = pd.date_range(START, END)
    days = expected[trading_day_mask(expected)]
    market, actions, rows, event_rows, hashes = {}, {}, [], [], {}

    def remember(file, expected_hash=None):
        actual = digest(file)
        if expected_hash is not None and actual != expected_hash:
            raise ValueError(f'価格原本の同一性不一致 {file}')
        hashes[str(file.relative_to(REPO))] = actual
        return actual

    for number, ticker in enumerate(tickers, 1):
        source_file = DATA / f'execution_{ticker}.csv'
        remember(source_file, manifest['file_hashes'][source_file.name])
        prepared = pd.read_csv(source_file, index_col='Date', parse_dates=True, float_precision='round_trip')
        prepared = prepared.loc[START:END].copy()
        raw_file = RAW / 'cache' / f'{ticker}.json'
        raw_hash = remember(raw_file, collection[ticker]['hashes'][raw_file.name])
        native, splits, dividends = source_info(ticker, raw_hash)
        asof = pd.Timestamp(collection[ticker]['retrieved_at']).tz_convert('Asia/Tokyo').tz_localize(None).normalize()
        local = REPO / 'outputs/screener/prices' / f'{ticker}.csv'
        metadata_file = local.with_suffix('.json')
        connected = False
        if local.exists() and metadata_file.exists():
            remember(metadata_file)
            meta = json.loads(metadata_file.read_text(encoding='utf-8'))
            remember(local, meta['price_sha256'])
            recent = pd.read_csv(local, index_col=0, parse_dates=True, float_precision='round_trip')
            if 'Stock Splits' in recent and pd.Timestamp(meta['start']) <= pd.Timestamp('2026-01-01') and pd.Timestamp(meta['end']) > asof:
                for date, ratio in recent.loc['2026-01-01':, 'Stock Splits'].items():
                    if ratio > 0 and date <= asof:
                        splits[date] = float(ratio)
                later = recent.loc[(recent.index > asof) & recent['Stock Splits'].gt(0), 'Stock Splits'].prod()
                common = native.index.intersection(recent.index)
                overlap = pd.DataFrame(dict(old=native.close.reindex(common), new=recent.Close.reindex(common))).dropna().tail(20)
                connected = len(overlap) >= 5 and np.allclose(overlap.old / later, overlap.new, rtol=1e-4, atol=1e-5)
        native = native.reindex(prepared.index)
        if len(prepared) and not (np.isclose(native.adjusted, prepared.Close, rtol=1e-10, atol=1e-8).all()
                                  and np.array_equal(native.volume, prepared.Volume)):
            raise ValueError(f'原本と承認済み入力の接続不一致 {ticker}')
        future = pd.Series(1., index=prepared.index)
        for date, ratio in sorted(splits.items()):
            future.loc[future.index < date] *= ratio
        factor = native.close / native.adjusted * future
        prepared.loc[:, ['Open', 'High', 'Low', 'Close']] = prepared[['Open', 'High', 'Low', 'Close']].mul(factor, axis=0)
        prepared['Volume'] = prepared.Volume / future
        prepared['CanBuy'] = bool(connected)
        prepared['CanSell'] = bool(connected)
        prepared['LotSize'] = 100
        prepared['Split'] = 1.
        prepared['Dividend'] = 0.
        prepared['DividendPayDate'] = pd.NaT
        _validate_execution(prepared)
        if not prepared.index.isin(days).all():
            raise ValueError('価格入力に休場日があります')
        market[ticker] = prepared
        current_actions = {}
        for date in sorted(set(splits).union(date for date, _ in dividends)):
            if not pd.Timestamp(START) <= date <= pd.Timestamp(END):
                continue
            session = days.get_indexer([date])[0]
            if session < 0:
                raise ValueError(f'企業行動日が取引営業日ではありません {ticker} {date}')
            ratio = splits.get(date, 1.)
            after = math_product(r for d, r in splits.items() if d > date)
            dividend = sum(amount for d, amount in dividends if d == date) * after
            current_actions[int(session)] = (ratio, dividend)
            event_rows.append(dict(ticker=ticker, date=date, split=ratio, dividend_per_share=dividend,
                                   later_split_factor=after))
        actions[ticker] = current_actions
        rows.append(dict(ticker=ticker, rows=len(prepared), unit_connected=bool(connected),
                         splits=len(splits), dividends=len(dividends)))
        if number % 500 == 0:
            print(f'名目価格と企業行動の接続 {number}/3641', flush=True)
    observed = pd.DatetimeIndex(sorted(set().union(*(set(f.index) for f in market.values()))))
    if len(days.difference(observed)):
        raise ValueError('全銘柄に共通する価格欠損があります')
    reference_file = DATA / 'signals_1306.T.csv'
    remember(reference_file, manifest['file_hashes'][reference_file.name])
    reference = pd.read_csv(reference_file, index_col=0, parse_dates=True)
    if len(days.difference(reference.index)):
        raise ValueError('RS参照価格が不足しています')
    fund = SOURCE / 'all_country_original.csv'
    remember(fund, old_run['fund'])
    nav = load_all_country_nav_content(fund.read_bytes()).reindex(days)
    if nav.isna().any() or (nav <= 0).any():
        raise ValueError('オルカン基準価額が不足しています')
    save_pickle(path, (market, actions, days, nav))
    pd.DataFrame(rows).to_csv(output / 'nominal_input_summary.csv', index=False)
    pd.DataFrame(event_rows).to_csv(output / 'corporate_actions.csv', index=False, float_format='%.17g')
    write_json(output / 'input-verification.json', dict(source_hashes=hashes,
        unit_connected=sum(r['unit_connected'] for r in rows), stocks=len(tickers),
        price_rows=sum(r['rows'] for r in rows), preparation_seconds=time.perf_counter() - started))
    shutil.copy2(fund, output / 'all_country_original.csv')
    shutil.copy2(SOURCE / 'all_country_source.json', output / 'all_country_source.json')
    assets[assets.asset_class.eq('stock')].to_csv(output / 'universe.csv', index=False)
    return market, actions, days, nav


def math_product(values):
    result = 1.
    for value in values:
        result *= value
    return result


def verify_result(result, context):
    """約定・企業行動を再生し、日次株数、取得原価、税額、現金、時価を照合。"""
    cfg = result['config']
    rate = cfg['tax_rate']
    events = result['events']
    grouped = {date: group.to_dict('records') for date, group in events.groupby('date')} if len(events) else {}
    positions, marks, bases, years, taxes, refunds = {}, {}, {}, {}, {}, []
    tax_records = result['tax_events'].to_dict('records')
    tax_index = 0
    cash = cfg['initial_cash']
    sessions = settlement_sessions()
    rows = []

    def capital_tax(date, pnl, trade_id):
        nonlocal tax_index
        lag = 3 if date < pd.Timestamp('2019-07-16') else 2
        due = sessions[sessions.get_loc(date) + lag]
        year = due.year
        years[year] = years.get(year, 0.) + pnl
        target = max(years[year], 0.) * rate
        change = target - taxes.get(year, 0.)
        taxes[year] = target
        if change < 0:
            refunds.append((due, -change))
        saved = tax_records[tax_index]
        tax_index += 1
        if saved['trade_id'] != trade_id or saved['settlement_date'] != due:
            raise ArithmeticError('税原票の日付または取引IDが不一致です')
        checked(saved['realized_pnl'], pnl)
        checked(saved['tax_change'], change)
        return max(change, 0.)

    for session, date in enumerate(context.days):
        cash += sum(amount for due, amount in refunds if due <= date)
        refunds = [(due, amount) for due, amount in refunds if due > date]
        for e in grouped.get(date, []):
            key, ticker = e['trade_id'], e['ticker']
            kind = e['kind']
            if kind == 'buy':
                if key in positions or not 1 <= e['quantity'] <= 100 or e['quantity'] % 1:
                    raise ArithmeticError('購入株数または重複保有が不正です')
                price = context.prices[ticker][session, 0] * (1 + cfg['slippage'])
                checked(e['price'], price)
                signal_session = context.days.get_loc(e['signal_date'])
                if signal_session + 1 != session:
                    raise ArithmeticError('購入日がシグナルの翌営業日ではありません')
                reference = context.prices[ticker][signal_session, 3] * (1 + cfg['slippage'])
                reference /= context.actions.get(ticker, {}).get(session, (1., 0.))[0]
                quantity = min(100, int(cfg['purchase_budget'] // reference))
                if quantity != e['quantity']:
                    raise ArithmeticError('購入枠と購入株数が不一致です')
                amount = price * quantity
                if amount > cfg['purchase_budget'] + 1e-6 or cash + 1e-6 < cfg['purchase_budget']:
                    raise ArithmeticError('購入枠または現金余力を超過しています')
                positions[key] = (ticker, quantity)
                marks[key] = context.prices[ticker][session, 0]
                bases[key] = amount
                checked(e['amount'], -amount)
                cash -= amount
            elif kind == 'split':
                held_ticker, quantity = positions[key]
                ratio = context.actions[ticker][session][0]
                checked(e['quantity_before'], quantity)
                checked(e['ratio'], ratio)
                whole = int(np.floor(quantity * ratio + 1e-8))
                checked(e['quantity_after'], whole)
                positions[key] = (held_ticker, whole)
                marks[key] /= ratio
            elif kind == 'fraction_cash':
                previous = next(x for x in reversed(grouped[date][:grouped[date].index(e)])
                                if x['trade_id'] == key and x['kind'] == 'split')
                exact = previous['quantity_before'] * previous['ratio']
                fraction = exact - previous['quantity_after']
                basis = bases[key] * fraction / exact
                base = context.prices[ticker][session, 0]
                if not np.isfinite(base):
                    base = marks[key]
                price = base * (1 - cfg['slippage'])
                amount = fraction * price
                checked(e['price'], price)
                checked(e['amount'], amount)
                checked(e['basis'], basis)
                bases[key] -= basis
                cash += amount - capital_tax(date, amount - basis, key + ':fraction')
            elif kind == 'dividend':
                quantity = positions[key][1]
                per_share = context.actions[ticker][session][1]
                gross = quantity * per_share
                checked(e['gross'], gross)
                checked(e['withheld'], gross * rate)
                checked(e['amount'], gross * (1 - rate))
                cash += gross * (1 - rate)
            elif kind == 'sell':
                quantity = positions[key][1]
                checked(e['quantity'], quantity)
                checked(e['basis'], bases[key])
                price = e['base_price'] * (1 - cfg['slippage']) if e['apply_slippage'] else e['base_price']
                checked(e['price'], price)
                amount = quantity * price
                checked(e['amount'], amount)
                cash += amount - capital_tax(date, amount - bases[key], key)
                positions.pop(key)
                marks.pop(key)
                bases.pop(key)
            elif kind == 'empty_position':
                if positions[key][1] != 0:
                    raise ArithmeticError('消滅株数の不一致です')
                positions.pop(key)
                marks.pop(key)
                bases.pop(key)
        for key, (ticker, _) in positions.items():
            close = context.prices[ticker][session, 3]
            if np.isfinite(close):
                marks[key] = close
        value = sum(quantity * marks[key] for key, (_, quantity) in positions.items())
        receivable = sum(amount for _, amount in refunds)
        rows.append((cash, value, receivable, cash + value + receivable, sum(taxes.values()), len(positions)))
    checked(result['daily'][['cash', 'market_value', 'receivables', 'nav', 'tax_liability', 'positions']], rows)
    if tax_index != len(tax_records):
        raise ArithmeticError('税原票件数が一致しません')
    terminal_proceeds = 0.
    final_years = years.copy()
    terminal_sales = result['terminal_sales'].to_dict('records')
    if len(positions) != len(terminal_sales):
        raise ArithmeticError('期末保有件数が不一致です')
    terminal_year = sessions[sessions.get_loc(context.days[-1]) + 2].year
    for entry in terminal_sales:
        key = entry['trade_id']
        quantity = positions[key][1]
        checked(entry['quantity'], quantity)
        checked(entry['basis'], bases[key])
        price = marks[key] * (1 - cfg['slippage'])
        checked(entry['price'], price)
        proceeds = quantity * price
        checked(entry['proceeds'], proceeds)
        final_years[terminal_year] = final_years.get(terminal_year, 0.) + proceeds - bases[key]
        terminal_proceeds += proceeds
    final_tax = sum(max(pnl, 0.) * rate for pnl in final_years.values())
    final = cash + sum(amount for _, amount in refunds) + terminal_proceeds - (final_tax - sum(taxes.values()))
    checked(result['metrics']['liquidation_nav'], final)
    checked(result['metrics']['total_capital_tax'], final_tax)
    return dict(daily_cash=True, daily_holdings=True, daily_marks=True, annual_capital_tax=True,
                dividends=True, splits=True, integer_quantities=True, terminal_liquidation=True,
                event_count=len(events), trading_sessions=len(context.days))


def execute_strategy(payload):
    output_name, strategy = payload
    output = Path(output_name)
    started = time.perf_counter()
    market, actions, days, nav = read_pickle(output / 'nominal.pickle')
    flag_file = SOURCE / 'cache' / f'baseline-2019_2025-{strategy}.pickle'
    flags = read_pickle(flag_file)
    if set(flags) != set(market):
        raise ValueError('指標と約定入力の対象が不一致です')
    for ticker, flag in flags.items():
        if not flag.strategy_id.eq(strategy).all():
            raise ValueError('再利用する入口IDが不一致です')
        for name in ('ready', 'buy_signal', 'sell_signal'):
            if flag[name].isna().any() or not pd.api.types.is_bool_dtype(flag[name]):
                raise ValueError('再利用する判定フラグが不正です')
        if not market[ticker].index.isin(flag.index).all():
            raise ValueError('価格日に対する指標が不足しています')
    context = compile_context(market, flags, actions, days, strategy)
    del market, flags, actions
    records = []
    for policy in 'ABCD':
        for stop in STOPS:
            target = output / 'cases' / strategy / f'{policy}_stop_{stop:.2f}'
            target.mkdir(parents=True, exist_ok=True)
            proof_file = target / 'completed.json'
            if proof_file.exists():
                proof = json.loads(proof_file.read_text(encoding='utf-8'))
                for name, expected in proof['hashes'].items():
                    if digest(target / name) != expected:
                        raise ValueError('保存済みケースのハッシュが不一致です')
                records.append(proof['summary'])
                continue
            case_started = time.perf_counter()
            cfg = FiniteCapitalConfig(start=START, end=END, initial_cash=1_000_000, purchase_budget=100_000,
                commission=0., slippage=.0005, initial_stop=stop, ratchet_reference_stop=.08, tax_rate=TAX_RATE)
            result = run_whole_share_backtest(context, cfg, policy)
            verification = verify_result(result, context)
            fund_final = float(1_000_000 * nav.iloc[-1] / nav.iloc[0])
            record = dict(strategy=strategy, exit_policy=policy, initial_stop=stop,
                **result['metrics'], benchmark_final=fund_final,
                excess_yen=result['metrics']['liquidation_nav'] - fund_final,
                beats_all_country=result['metrics']['liquidation_nav'] > fund_final,
                elapsed_seconds=time.perf_counter() - case_started)
            for name, value in result.items():
                if isinstance(value, pd.DataFrame):
                    value.to_csv(target / f'{name}.csv', index=name == 'daily', float_format='%.17g')
                else:
                    write_json(target / f'{name}.json', value)
            write_json(target / 'verification.json', verification)
            write_json(proof_file, dict(summary=record,
                hashes={p.name: digest(p) for p in target.iterdir() if p.name != 'completed.json'}))
            records.append(record)
            print(f'{strategy} {policy} {stop:.0%} 完了 {record["liquidation_nav"]:,.0f}円', flush=True)
    unknown = pd.read_csv(output / 'nominal_input_summary.csv')
    unknown = unknown.loc[~unknown.unit_connected, 'ticker']
    unknown_candidates = {ticker: int(sum(ticker in candidates for candidates in context.candidates.values()))
                          for ticker in unknown}
    write_json(output / f'{strategy}-completed.json', dict(cases=20,
        elapsed_seconds=time.perf_counter() - started, flags_sha256=digest(flag_file),
        unconnected_ticker_candidate_counts=unknown_candidates))
    return records


def report(output, records, nav):
    summary = pd.DataFrame(records)
    if len(summary) != 140 or summary.duplicated(['strategy', 'exit_policy', 'initial_stop']).any():
        raise ArithmeticError('140条件の完了を確認できません')
    summary = summary.sort_values('liquidation_nav', ascending=False)
    summary.insert(0, 'rank_all', range(1, len(summary) + 1))
    summary['rank_price_comparable'] = summary.liquidation_nav.where(summary.price_comparable).rank(ascending=False, method='min')
    summary.to_csv(output / 'all_conditions.csv', index=False, float_format='%.17g')
    eligible = summary[summary.price_comparable]
    fund_final = summary.benchmark_final.iloc[0]
    years = (nav.index[-1] - nav.index[0]).days / 365.2425
    benchmark = pd.DataFrame(dict(nav=nav / nav.iloc[0] * 1_000_000))
    benchmark.to_csv(output / 'all_country_daily.csv', float_format='%.17g')
    benchmark_row = dict(strategy='all_country_tax_free_equivalent', exit_policy='',
        liquidation_nav=fund_final, liquidation_return=fund_final / 1_000_000 - 1,
        liquidation_cagr=(fund_final / 1_000_000) ** (1 / years) - 1,
        max_drawdown=float((benchmark.nav / benchmark.nav.cummax() - 1).min()),
        price_comparable=True, excess_yen=0.)
    ranking = pd.concat([summary.drop(columns=['rank_all', 'rank_price_comparable']),
                         pd.DataFrame([benchmark_row])], ignore_index=True)
    ranking = ranking.sort_values('liquidation_nav', ascending=False)
    ranking.insert(0, 'rank', range(1, len(ranking) + 1))
    ranking.to_csv(output / 'ranking_with_all_country.csv', index=False, float_format='%.17g')
    annual_rows = []
    for row in summary.itertuples():
        case = output / 'cases' / row.strategy / f'{row.exit_policy}_stop_{row.initial_stop:.2f}'
        daily = pd.read_csv(case / 'daily.csv', index_col=0, parse_dates=True, float_precision='round_trip')
        values = daily.nav.resample('YE').last()
        bases = values.shift(1)
        bases.iloc[0] = 1_000_000
        for date, amount in values.items():
            annual_rows.append(dict(strategy=row.strategy, exit_policy=row.exit_policy, initial_stop=row.initial_stop,
                year=date.year, after_tax_held_nav=amount, annual_return=amount / bases.loc[date] - 1,
                all_country_nav=benchmark.loc[str(date.year)].nav.iloc[-1]))
    pd.DataFrame(annual_rows).to_csv(output / 'annual_wealth.csv', index=False, float_format='%.17g')
    names = {s: VERSIONS[s][0] for s in VERSIONS}
    names.update(minervini_screen_v1='ミネルヴィニ派生版', rsi2_screen_v1='RSI2', rsi14_screen_v1='RSI14')
    lines = ['# 100万円・100株とS株のスイング140条件', '',
        f'対象は普通株3,641銘柄、{START}〜{END}。初期100万円、1銘柄上限10万円、100株を上限に購入し、100株に足りない場合は整数の1〜99株を購入した。', '',
        '## オルカンとの比較', '',
        f'同額オルカンの非課税相当は期末{fund_final:,.0f}円、増加{fund_final - 1_000_000:,.0f}円、年率{((fund_final / 1_000_000) ** (1 / years) - 1):.2%}。', '',
        f'全140条件のうち価格経路・期末評価を確認できる条件は{len(eligible)}件、そのうち課税後清算評価でオルカンを上回った条件は{int(eligible.beats_all_country.sum())}件。参考値を含む140条件では{int(summary.beats_all_country.sum())}件だった。', '',
        '## 課税後清算額の上位', '',
        '|順位|入口|出口|損切り|課税後清算額|増減|年率|オルカン差|価格確認|',
        '|---:|---|:---:|---:|---:|---:|---:|---:|---|']
    for row in summary.head(15).itertuples():
        label = '確認可能' if row.price_comparable else '参考値'
        lines.append(f'|{row.rank_all}|{names[row.strategy]}|{row.exit_policy}|{row.initial_stop:.0%}|'
            f'{row.liquidation_nav:,.0f}円|{row.liquidation_nav - 1_000_000:+,.0f}円|'
            f'{row.liquidation_cagr:.2%}|{row.excess_yen:+,.0f}円|{label}|')
    lines += ['', '## 各入口の最高条件', '',
        '|入口|出口|損切り|課税後清算額|100株購入|S株購入|価格確認|',
        '|---|:---:|---:|---:|---:|---:|---|']
    for row in summary.drop_duplicates('strategy').itertuples():
        lines.append(f'|{names[row.strategy]}|{row.exit_policy}|{row.initial_stop:.0%}|{row.liquidation_nav:,.0f}円|'
            f'{row.lot_purchases}|{row.s_purchases}|{"確認可能" if row.price_comparable else "参考値"}|')
    lines += ['', '## 売買・税・価格の扱い', '',
        '- 入口は既存7方式の確定日足判定を再利用した。指標は2017年から準備した既存系列と同一。流動性・予算フィルターを入口へ追加する変更は含まない。',
        '- 手数料0%、成行スリッページ片道0.05%。100株購入可能な場合も購入は100株までとする。100株より安い銘柄では購入枠の残額が現金に残る。',
        '- 注文株数は判定日の終値にスリッページと翌営業日の既知の分割を見込んで確定する。翌寄付の値上がりで注文額が10万円を超える場合は、試算上の購入制約として見送り記録する。この見送りは実際のS株成行注文の自動取消を再現するものではない。寄付時点の現金が固定購入枠10万円を下回る場合も見送る。購入候補は銘柄コード順、寄付売却代金は同日の寄付購入へ利用する。日中売却代金は当日の寄付購入へ遡って利用しない。',
        '- 100株単位の保有は従来の出口A〜D。S株は価格水準への到達を日足確定後に確認し、次の売却可能な営業日の寄付で成行決済する。単元株と同じ水準で直ちに約定する想定は用いていない。分割後に100株単位へ揃った保有は単元株として扱う。100株部分と端株が混在する保有は全体を翌寄付へ揃えて売却する。',
        '- 出口Aは初期ストップのみ、BはRSI回復・反対シグナル・ミネルヴィニの高値追随を追加。C/Dは基準幅8%の段階切上げ、初期利確24%。Cは利確固定、Dは利確も切上げ。保有期限は全条件で設定しない。',
        '- 原本の分割調整を巻き戻して当時の価格と配当額を復元した。承認済み入力の行除外・高安補正を維持した。Yahooの保存精度による価格復元の微小な数値誤差を含む。',
        '- 売却損益は受渡年内で通算し20.315%を課税する。増税分は売却時に拘束し、還付は受渡日から再利用する。損失繰越・他口座損益・円未満の証券会社固有丸めは省略した。',
        '- 配当は権利落ち日の前日保有分へ20.315%を別途源泉徴収し、権利落ち日に入金する近似。実際の配当支払日による資金拘束や配当と譲渡損失の通算は省略した。調整価格に内包される配当と現金配当を重複加算していない。',
        '- 株式分割・併合で1株未満の端数が生じた場合は当日寄付相当で換金する近似を記録し、その条件は参考値とした。',
        '- 期末は保有分を終値・売却スリッページで全清算した仮定の税引後額で比較する。S株の期末売却も事前に手仕舞い注文を出した仮定。出来高0や価格欠損がある期末保有、保有中の価格・出来高欠損を含む条件は参考値として表示する。',
        '- 当時のS株取扱銘柄・借入不要の現物余力・注文時の値幅上限による買付余力拘束を全件復元したものではない。S株は取扱可能とする近似。NISAの年間枠・過去の制度枠は再現せず、オルカンは同額の非課税相当として比較する。',
        '- 固定対象には過去の上場廃止銘柄を含まない生存者バイアスと多数条件からの選択を含む。価格確認可能という表示は、これらのモデル上の近似を解消する表示ではない。', '',
        '## 保存内容と照合', '',
        'all_conditions.csvに全140条件、annual_wealth.csvに年末保有込み資産、all_country_daily.csvにオルカンの日次評価を保存した。cases/に取引、日次資産、保有、配当、企業行動、税、注文更新、見送り、品質影響、期末清算を保存した。', '',
        '各条件のverification.jsonで、約定・企業行動の再生による日次現金、株数、取得原価、時価、配当、受渡年別税額、期末清算の独立照合を確認できる。code/に固定コード、run.jsonとinput-verification.jsonに入力と参照元、approval.jsonに開始承認、completion.jsonに最終証跡を保存した。', '',
        '[SBI証券のS株取引ルール](https://search.sbisec.co.jp/v2/popwin/attention/trading/stock_07.html)',
        '[JPXの100株単位](https://www.jpx.co.jp/equities/trading/domestic/03.html)', '']
    missing_units = pd.read_csv(output / 'nominal_input_summary.csv')
    missing_units = missing_units[~missing_units.unit_connected]
    lines += ['## 価格入力と見送りの確認', '',
        f'名目価格の単位を接続できた銘柄は{3641 - len(missing_units):,}、接続確認が不足する銘柄は{len(missing_units)}。保有中の価格・出来高欠損がある条件は{int(summary.held_gap_events.gt(0).sum())}、分割端数換金の近似がある条件は{int(summary.fraction_cash_events.gt(0).sum())}、期末価格または出来高が不足する条件は{int((~summary.terminal_available).sum())}。', '']
    for row in missing_units.itertuples():
        counts = {names[strategy]: json.loads((output / f'{strategy}-completed.json').read_text(encoding='utf-8'))
                  ['unconnected_ticker_candidate_counts'][row.ticker] for strategy in STRATEGIES}
        lines.append(f'{row.ticker}は評価期間の価格{row.rows}行。各入口の買い候補数は{counts}。')
    rejection_rows = []
    for row in summary.itertuples():
        target = output / 'cases' / row.strategy / f'{row.exit_policy}_stop_{row.initial_stop:.2f}'
        file = target / 'rejections.csv'
        if file.stat().st_size <= 3:
            continue
        rejected = pd.read_csv(file)
        for reason, count in rejected.reason.value_counts().items():
            rejection_rows.append(dict(strategy=row.strategy, exit_policy=row.exit_policy,
                initial_stop=row.initial_stop, reason=reason, count=int(count)))
    pd.DataFrame(rejection_rows).to_csv(output / 'rejection_summary.csv', index=False)
    lines += ['', 'ranking_with_all_country.csvでオルカンを含む清算額順位、rejection_summary.csvで資金不足・寄付時予算超過等の見送り理由を確認できる。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    return dict(cases=140, price_comparable=len(eligible), comparable_beaters=int(eligible.beats_all_country.sum()),
        all_beaters=int(summary.beats_all_country.sum()), benchmark_final=fund_final,
        best=summary.iloc[0].to_dict(), best_price_comparable=eligible.iloc[0].to_dict() if len(eligible) else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    state = initialize_run(output)
    started = time.perf_counter()
    _, _, _, nav = prepare(output)
    if args.prepare_only:
        return
    state['status'] = 'running'
    write_json(output / 'run.json', state)
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute_strategy, (str(output), strategy)) for strategy in STRATEGIES]
        for future in as_completed(futures):
            records.extend(future.result())
    final = report(output, records, nav)
    state.update(status='completed', completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(output / 'run.json', state)
    write_json(output / 'completion.json', dict(**final, elapsed_seconds=time.perf_counter() - started,
        hashes={name: digest(output / name) for name in ('all_conditions.csv', 'REPORT.md', 'annual_wealth.csv',
                  'all_country_daily.csv', 'ranking_with_all_country.csv', 'rejection_summary.csv',
                  'run.json', 'input-verification.json')}))
    print(json.dumps(final, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
