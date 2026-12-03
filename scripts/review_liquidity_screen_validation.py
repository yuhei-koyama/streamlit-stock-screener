"""流動性の銘柄選定、買い候補と課税後集計を既存入力から照合する。"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
PREPARED = Path('artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01')
ORIGINAL = Path('artifacts/finite-capital-universe-v4-20261107-01/universe/cache')
PROOF = Path('artifacts/after-tax-strategy-search-20261115-01/input-verification.json')
MINIMUM_TURNOVER = 1_000_000_000
CAP = 100
WINDOW = 20
METHODS = ('off', 'threshold', 'top100')
INITIAL_CASH = 1_000_000


def _checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ArithmeticError(f'流動性照合の参照元が変更されています {path.name}')
    return data


def _turnover_history(repo, proof, ticker, calendar):
    prepared_name = f'signals_{ticker}.csv'
    prepared = _checked_bytes(repo / PREPARED / prepared_name, proof['prepared_hashes'][prepared_name])
    bars = pd.read_csv(io.BytesIO(prepared), index_col='Date', parse_dates=True, float_precision='round_trip')
    actual = _checked_bytes(repo / ORIGINAL / f'{ticker}.json', proof['raw_response_hashes'][ticker])
    quote = json.loads(actual)['chart']['result'][0]
    dates = pd.to_datetime(quote['timestamp'], unit='s', utc=True).tz_convert('Asia/Tokyo').tz_localize(None).normalize()
    if not dates.is_unique or not bars.index.is_unique:
        raise ArithmeticError(f'流動性照合の入力日付が重複しています {ticker}')
    indicators = quote['indicators']
    native = indicators['quote'][0]
    prices = pd.DataFrame({'close': native['close'], 'volume': native['volume'],
                           'adj': indicators['adjclose'][0]['adjclose']}, index=dates).reindex(calendar)
    bars = bars.reindex(calendar)
    opening, high, low, close, volume = bars[['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(float).T
    raw_close, raw_volume, adjusted = prices.to_numpy(float).T
    valid_bar = (np.isfinite([opening, high, low, close, volume]).all(axis=0)
                 & (np.minimum.reduce([opening, high, low, close]) > 0) & (volume >= 0)
                 & (np.maximum.reduce([opening, close, low]) <= high)
                 & (np.minimum.reduce([opening, close, high]) >= low))
    linked = (np.isfinite(raw_close) & (raw_close > 0) & (raw_volume == volume)
              & np.isclose(adjusted, close, atol=1e-8, rtol=1e-10))
    raw_turnover = np.where(valid_bar & linked, raw_close * raw_volume, np.nan)
    return raw_turnover, valid_bar & linked & (volume > 0)


def _review_axes(output, calendar, flags, selection):
    dates = pd.DatetimeIndex(pd.read_csv(output / 'days.csv', parse_dates=['date'])['date'])
    tickers = pd.read_csv(output / 'tickers.csv', dtype={'ticker': str})['ticker'].tolist()
    if (not dates.is_unique or not dates.is_monotonic_increasing
            or not calendar.is_unique or not calendar.is_monotonic_increasing
            or sorted(set(tickers)) != tickers or set(tickers) != set(flags)):
        raise ArithmeticError('流動性照合の銘柄・日付軸が不一致です')
    locations = calendar.get_indexer(dates)
    if not len(locations) or locations[0] < WINDOW - 1 or not np.all(np.diff(locations) == 1):
        raise ArithmeticError('連続する営業日と20日窓の事前履歴が必要です')
    for key in ('turnover', 'eligible', 'threshold', 'top100', 'buy'):
        if selection[key].shape != (len(tickers), len(dates)):
            raise ArithmeticError(f'流動性行列の軸が不一致です {key}')
        if key != 'turnover' and selection[key].dtype != np.dtype(bool):
            raise ArithmeticError(f'流動性行列の真偽値が一致しません {key}')
    return tickers, dates, locations


def review_liquidity_selection(output, calendar, flags, *, repo=REPO):
    """原本の日次売買代金と別計算の20日平均から全営業日の選定を再現する。"""
    output, repo = Path(output), Path(repo)
    calendar = pd.DatetimeIndex(calendar)
    proof = json.loads((repo / PROOF).read_text(encoding='utf-8'))
    with np.load(output / 'selection.npz', allow_pickle=False) as stored:
        selection = {key: stored[key] for key in ('turnover', 'eligible', 'threshold', 'top100', 'buy')}
    tickers, dates, locations = _review_axes(output, calendar, flags, selection)
    recent = calendar[locations[0] - WINDOW + 1:locations[-1] + 1]
    averages = np.empty_like(selection['turnover'], dtype=float)
    whole_threshold = np.zeros_like(averages, dtype=bool)
    available_windows = positive_days = 0
    for position, ticker in enumerate(tickers):
        raw_turnover, positive = _turnover_history(repo, proof, ticker, recent)
        expected = sliding_window_view(raw_turnover, WINDOW).mean(axis=1)
        eligible = positive[WINDOW - 1:] & np.isfinite(expected)
        expected_threshold = eligible & (expected >= MINIMUM_TURNOVER)
        flag_rows = flags[ticker].reindex(dates)[['ready', 'buy_signal']]
        expected_buy = flag_rows.eq(True).to_numpy(dtype=bool, na_value=False).all(axis=1)
        expected_saved = np.where(expected_threshold, expected, np.nan)
        np.testing.assert_allclose(selection['turnover'][position], expected_saved,
                                   rtol=1e-12, atol=1e-6, equal_nan=True, err_msg=f'{ticker}の売買代金')
        for key, expected_flags in [('eligible', eligible), ('threshold', expected_threshold), ('buy', expected_buy)]:
            np.testing.assert_array_equal(selection[key][position], expected_flags, err_msg=f'{ticker}の{key}')
        averages[position] = expected_saved
        whole_threshold[position] = expected_threshold
        available_windows += int(np.isfinite(expected).sum())
        positive_days += int(positive[WINDOW - 1:].sum())
    post_filter_additions = 0
    for position, date in enumerate(dates):
        above_minimum = np.flatnonzero(whole_threshold[:, position])
        ranked = sorted(above_minimum, key=lambda i: (-averages[i, position], tickers[i]))
        expected = sorted(ranked[:CAP])
        top100 = np.flatnonzero(selection['top100'][:, position])
        np.testing.assert_array_equal(top100, expected, err_msg=f'{date.date()}の売買代金上位100')
        reordered = [i for i in ranked if selection['buy'][i, position]][:CAP]
        post_filter_additions += len(set(reordered) - set(expected))
    daily = pd.read_csv(output / 'daily_screening.csv', index_col='date', parse_dates=True)
    if not daily.index.equals(dates):
        raise ArithmeticError('日次検索件数の営業日が一致しません')
    for column, mask in (
        ('eligible', selection['eligible']), ('universe_threshold', selection['threshold']),
        ('universe_top100', selection['top100']), ('signals_off', selection['buy']),
        ('signals_threshold', selection['buy'] & selection['threshold']),
        ('signals_top100', selection['buy'] & selection['top100']),
    ):
        np.testing.assert_array_equal(daily[column], mask.sum(axis=0), err_msg=column)
    return dict(tickers=len(tickers), evaluation_days=len(dates), original_hashes=len(tickers),
                rows=len(tickers) * len(dates), complete_windows=available_windows, daily_totals=len(daily),
                positive_current_rows=positive_days,
                extra_candidates_if_ranked_after_signal=post_filter_additions)


def _read_table(path, **kwargs):
    return pd.read_csv(path, float_precision='round_trip', **kwargs)


def _read_nav(path, days):
    curve = _read_table(path, index_col=0, parse_dates=True)['nav']
    if not curve.index.equals(days) or not np.isfinite(curve).all() or (curve <= 0).any():
        raise ArithmeticError(f'清算額と営業日が一致しません {path.name}')
    return curve


def _check_numbers(saved, expected, detail):
    np.testing.assert_allclose(saved, expected, rtol=1e-10, atol=1e-8, err_msg=detail)


def _check_curve(row, curve):
    values = curve.to_numpy()
    elapsed = (curve.index[-1] - curve.index[0]).days
    return_multiple = values[-1] / INITIAL_CASH
    cagr = np.expm1(np.log(return_multiple) * 365.2425 / elapsed)
    drawdown = (values / np.maximum.accumulate(values) - 1).min()
    _check_numbers([row.liquidation_nav, row.liquidation_cagr, row.liquidation_max_drawdown],
                   [values[-1], cagr, drawdown], row.case_id)
    return return_multiple - 1


def _check_period_returns(annual, monthly, period, method, curve):
    months = curve.groupby(curve.index.to_period('M')).last()
    years = curve.groupby(curve.index.year).last()
    saved_months = monthly.loc[(monthly.period == period) & (monthly.setting_id == method)]
    saved_years = annual.loc[(annual.period == period) & (annual.setting_id == method)]
    np.testing.assert_array_equal(pd.PeriodIndex(saved_months.month, freq='M'), months.index)
    np.testing.assert_array_equal(saved_years.year, years.index)
    for saved, expected, amount, change in (
        (saved_months, months, 'nav', 'monthly_return'),
        (saved_years, years, 'liquidation_nav', 'annual_return'),
    ):
        wealth = expected.to_numpy()
        returns = wealth / np.r_[INITIAL_CASH, wealth[:-1]] - 1
        _check_numbers(saved[amount], wealth, f'{period} {method}の清算額')
        _check_numbers(saved[change], returns, f'{period} {method}の損益率')
    return len(years), len(months)


def _case_liquidity_checks(source, row, dates, day_positions, tickers, buy_mask, admissions_path=None):
    order_columns = ['signal_date', 'date', 'ticker']
    events = _read_table(source / 'events.csv', parse_dates=['date', 'signal_date'], dtype={'ticker': str})
    buys = events.loc[events.kind.eq('buy')]
    rejections_path = source / 'rejections.csv'
    try:
        rejects = _read_table(rejections_path, parse_dates=['date', 'signal_date'], dtype={'ticker': str})
    except pd.errors.EmptyDataError:
        rejects = pd.DataFrame(columns=[*order_columns, 'reason'])
    candidate_totals = buy_mask[:, day_positions].sum(axis=0)
    counts = [len(buys), int(rejects.reason.eq('insufficient_cash').sum()),
              int(rejects.reason.eq('not_tradable').sum()), int(candidate_totals.sum()),
              int(np.count_nonzero(candidate_totals)), len(day_positions)]
    np.testing.assert_array_equal([row.purchases, row.cash_skips, row.not_tradable, row.candidates,
                                   row.candidate_days, row.sessions], counts, err_msg=row.case_id)
    stock_positions = pd.Index(tickers).get_indexer(buys.ticker)
    prior_day = dates.get_indexer(buys.date) - 1
    if ((stock_positions < 0).any() or (prior_day < day_positions[0]).any()
            or not buy_mask[stock_positions, prior_day].all()):
        raise ArithmeticError(f'候補外の買付があります {row.case_id}')

    event_days = {day: list(zip(group.kind, group.ticker)) for day, group in events.groupby('date', sort=False)}
    ordered = []
    holding = set()
    for position in day_positions[:-1]:
        day = dates[position]
        for kind, ticker in event_days.get(day, []):
            if kind == 'buy':
                holding.add(ticker)
            elif kind in ('sell', 'empty_position'):
                holding.remove(ticker)
        candidates = tickers[buy_mask[:, position]]
        ordered.extend((day, dates[position + 1], ticker) for ticker in candidates if ticker not in holding)
    observed = pd.concat([buys[order_columns], rejects[order_columns]], ignore_index=True)
    observed = observed.sort_values(['date', 'ticker'])
    if list(observed.itertuples(index=False, name=None)) != ordered:
        raise ArithmeticError(f'保有除外後の注文集合が一致しません {row.case_id}')
    if admissions_path is not None:
        admissions = _read_table(admissions_path, parse_dates=['date', 'signal_date'], dtype={'ticker': str})
        if list(admissions[order_columns].itertuples(index=False, name=None)) != ordered:
            raise ArithmeticError(f'発注候補または銘柄コード順が一致しません {row.case_id}')

    raw_daily = _read_table(source / 'daily.csv', index_col=0, parse_dates=True)
    if not raw_daily.index.equals(dates[day_positions]):
        raise ArithmeticError(f'運用原票の営業日が一致しません {row.case_id}')
    _check_numbers(row.avg_invested_ratio, (raw_daily.market_value / raw_daily.nav).mean(), row.case_id)
    return len(buys), len(ordered)


def review_liquidity_summary(output, periods, reference_nav, *, repo=REPO, selection_source=None, buy_mask=None):
    """全比較の清算額・候補・原票買付・同額オルカン差・期別損益率と順位を照合する。"""
    output, repo = Path(output), Path(repo)
    base = output if selection_source is None else Path(selection_source)
    dates = pd.DatetimeIndex(_read_table(base / 'days.csv', parse_dates=['date'])['date'])
    tickers = _read_table(base / 'tickers.csv', dtype={'ticker': str})['ticker']
    with np.load(base / 'selection.npz', allow_pickle=False) as stored:
        original = stored['buy'] if buy_mask is None else np.asarray(buy_mask)
        if original.shape != (len(tickers), len(dates)) or original.dtype != np.dtype(bool):
            raise ArithmeticError('買い判定の配列が銘柄・日付の軸に沿っていません')
        by_method = {method: original & stored[method] for method in ('threshold', 'top100')}
    by_method['off'] = original
    summary = _read_table(output / 'all_conditions.csv')
    ranking = _read_table(output / 'ranking_with_all_country.csv')
    annual = _read_table(output / 'annual_wealth.csv')
    monthly = _read_table(output / 'monthly_returns.csv', parse_dates=['month'])
    paired_path = output / 'paired_comparisons.csv'
    paired = _read_table(paired_path) if selection_source is None or paired_path.is_file() else None
    archived = None if selection_source is None else _read_table(base / 'all_conditions.csv').set_index('case_id')
    n_cases = len(periods) * len(METHODS)
    if (len(summary) != n_cases or len(ranking) != n_cases + len(periods)
            or (paired is not None and len(paired) != n_cases - len(periods))):
        raise ArithmeticError('流動性三方式の比較表に不足または重複があります')
    yearly_count = monthly_count = purchased = checked_days = checked_orders = 0
    for period, (lower, upper) in periods.items():
        day_positions = np.flatnonzero((dates >= pd.Timestamp(lower)) & (dates <= pd.Timestamp(upper)))
        selected_dates = dates[day_positions]
        fund_path = output / 'benchmarks' / f'{period}.csv'
        if selection_source is not None and not fund_path.is_file():
            fund_path = base / 'benchmarks' / fund_path.name
        fund = _read_nav(fund_path, selected_dates)
        expected_fund = reference_nav.reindex(selected_dates).to_numpy()
        _check_numbers(fund, expected_fund * (INITIAL_CASH / expected_fund[0]), f'{period}のオルカン')
        fund_end = fund.iloc[-1]
        group = ranking.loc[ranking.period.eq(period)].copy()
        group['method'] = group.method.fillna(group.setting_id)
        group['case_id'] = group.case_id.fillna(f'{period}--all_country')
        group = group.set_index('method', verify_integrity=True)
        _check_curve(group.loc['all_country'], fund)
        annual_rows, monthly_rows = _check_period_returns(annual, monthly, period, 'all_country', fund)
        yearly_count += annual_rows
        monthly_count += monthly_rows

        result = summary.loc[summary.period.eq(period)].set_index('method', verify_integrity=True)
        baseline = result.loc['off']
        for method in METHODS:
            row = result.loc[method]
            curve = _read_nav(output / 'daily_liquidation' / f'{row.case_id}.csv', selected_dates)
            return_rate = _check_curve(row, curve)
            score_columns = ['liquidation_nav', 'liquidation_return', 'liquidation_cagr', 'liquidation_max_drawdown']
            _check_numbers(group.loc[method, score_columns].astype(float), row[score_columns].astype(float), row.case_id)
            fund_difference = curve.iloc[-1] - fund_end
            _check_numbers([row.liquidation_return, row.excess_yen, row.excess_return],
                           [return_rate, fund_difference, fund_difference / INITIAL_CASH], row.case_id)
            if archived is not None:
                prior = archived.loc[row.case_id]
                _check_numbers(row.archived_difference_yen, curve.iloc[-1] - prior.liquidation_nav, row.case_id)
                if method == 'top100' and (not row.reused or row.source != prior.source):
                    raise ArithmeticError(f'上位100の原票再利用が一致しません {row.case_id}')
            admissions_path = output / 'admission_checks' / f'{row.case_id}.csv.gz'
            if selection_source is not None and method == 'top100' and not admissions_path.is_file():
                admissions_path = base / 'admission_checks' / admissions_path.name
            if selection_source is None and method == 'off':
                admissions_path = None
            buy_count, order_count = _case_liquidity_checks(repo / row.source, row, dates, day_positions,
                                                           tickers, by_method[method], admissions_path)
            purchased += buy_count
            checked_orders += order_count
            checked_days += len(selected_dates)
            annual_rows, monthly_rows = _check_period_returns(annual, monthly, period, method, curve)
            yearly_count += annual_rows
            monthly_count += monthly_rows
            if method == 'off' or paired is None:
                continue
            pair = paired.loc[(paired.period == period) & (paired.method == method)].iloc[0]
            _check_numbers([pair.wealth_difference, pair.drawdown_difference,
                            pair.candidates_ratio, pair.purchases_difference],
                           [curve.iloc[-1] - baseline.liquidation_nav,
                            row.liquidation_max_drawdown - baseline.liquidation_max_drawdown,
                            row.candidates / baseline.candidates, row.purchases - baseline.purchases],
                           row.case_id)
        wealth = group.liquidation_nav.to_numpy()
        np.testing.assert_array_equal(group['rank'], 1 + (wealth[:, None] < wealth[None, :]).sum(axis=1))
    if yearly_count != len(annual) or monthly_count != len(monthly):
        raise ArithmeticError('年別・月別集計が不足または重複しています')
    return dict(cases=n_cases, benchmarks=len(periods), liquidation_sessions=checked_days,
                purchases=purchased, orders=checked_orders, annual_rows=yearly_count, monthly_rows=monthly_count,
                rank_checks=len(ranking), paired_comparisons=0 if paired is None else len(paired))
