"""保存済み5分足と日足から、前場・大引けの比較入力を用意する。"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .nominal_2026 import future_split_factors
from .screening_workspace import valid_prices


START, END = '2026-09-25', '2026-11-11'
TZ = 'Asia/Tokyo'
OHLC = ['Open', 'High', 'Low', 'Close']
MINUTE_COLUMNS = [*OHLC, 'Volume']
DAILY_COLUMNS = [*MINUTE_COLUMNS, 'Adj Close', 'Dividends', 'Stock Splits']


@dataclass
class StockTimingInput:
    daily: pd.DataFrame
    timing: pd.DataFrame
    source: dict


@dataclass
class EntryTimingInputs:
    dates: pd.DatetimeIndex
    calendar: pd.DatetimeIndex
    assets: pd.DataFrame
    stocks: dict[str, StockTimingInput]
    source: dict


def _verified_bytes(path, expected):
    value = path.read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError(f'保存入力のハッシュが不一致です {path}')
    return value


def _json(path):
    return json.loads(path.read_bytes())


def _verified_csv(root, name, expected, **options):
    return pd.read_csv(BytesIO(_verified_bytes(root / name, expected)), **options)


def _date_index(index):
    if index.tz is not None:
        index = index.tz_convert(TZ).tz_localize(None)
    index = index.normalize().rename('Date')
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError('日足は日付が重複せず昇順である必要があります')
    return index


def _daily_prices(original, prepared, calendar):
    original.index = _date_index(original.index)
    prepared.index = _date_index(prepared.index)
    frozen = original.reindex(prepared.index)
    factor = frozen['Adj Close'] / frozen['Close']
    if (not np.allclose(frozen[OHLC].mul(factor, axis=0), prepared[OHLC], rtol=2e-12)
            or not np.array_equal(frozen['Volume'], prepared['Volume'])):
        raise ValueError('日足原本から保存済みの調整価格を再現できません')

    active_splits = original['Stock Splits'].gt(0) & original['Stock Splits'].ne(1)
    factors = future_split_factors(calendar, original.loc[active_splits, 'Stock Splits'].to_dict())
    raw = frozen.reindex(calendar)
    raw[['Dividends', 'Stock Splits']] = original[['Dividends', 'Stock Splits']].reindex(calendar).fillna(0.)
    adjusted = prepared[OHLC].reindex(calendar).add_prefix('Adj ')
    daily = raw[OHLC].mul(factors, axis=0).join(adjusted)
    daily['Volume'] = raw['Volume'] / factors
    daily['nominal_factor'] = factors
    daily['split_multiplier'] = raw['Stock Splits'].where(raw['Stock Splits'].gt(0), 1.)
    daily['split_normalized_dividend'] = raw['Dividends']
    return daily, raw


def _minute_observations(frame, dates):
    if frame.index.tz is None or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('5分足は時刻が重複せずタイムゾーン付きの昇順である必要があります')
    local = frame.index.tz_convert(TZ).tz_localize(None)
    hhmm = local.hour * 100 + local.minute
    day = local.normalize()
    # 時刻は足の開始ラベル。11:30の補助行は通常30区間と別に扱う。
    on_grid = (local.minute % 5 == 0) & (local.second == 0) & day.isin(dates)
    use = on_grid & (((hhmm >= 900) & (hhmm <= 1130)) | (hhmm == 1230))
    selected = frame.loc[use, MINUTE_COLUMNS].assign(day=day[use], hhmm=hhmm[use])
    valid = valid_prices(selected) & selected['Volume'].gt(0)
    observed_am = selected.loc[valid & selected['hhmm'].lt(1130)].drop_duplicates('day', keep='last')
    last_am = observed_am.set_index('day').reindex(dates)
    auction = selected.loc[valid & selected['hhmm'].eq(1130)].set_index('day').reindex(dates)
    auction_valid = auction['Close'].notna()
    regular_valid = last_am['hhmm'].eq(1125)
    close = auction['Close'].combine_first(last_am['Close'].where(regular_valid))

    after = selected.loc[selected['hhmm'].eq(1230)].set_index('day').reindex(dates)
    after_valid = valid_prices(after) & after['Volume'].gt(0)
    am_quality = np.select([auction_valid, regular_valid, last_am['Close'].notna()],
                           ['auction_1130', 'regular_1125', 'stale_before_1125'], default='missing')
    post_quality = np.select([after_valid, after['Volume'].eq(0), after[MINUTE_COLUMNS].notna().any(axis=1)],
                             ['valid_1230', 'zero_volume_1230', 'invalid_1230'], default='missing_1230')
    result = pd.DataFrame({
        'am_close_provider': close,
        'am_source': am_quality,
        'am_quality': am_quality,
        'am_last_time': auction['hhmm'].combine_first(last_am['hhmm']).astype('Int64'),
        'am_last_close_provider': auction['Close'].combine_first(last_am['Close']),
        'post_open_provider': after['Open'].where(after_valid),
        'post_quality': post_quality,
    }, index=dates)
    return result


def _connect_prices(timing, daily, raw, intraday_daily, splits, market_start):
    dates = timing.index
    intraday_daily.index = _date_index(intraday_daily.index)
    short = intraday_daily.reindex(dates)
    current = raw.reindex(dates)
    price_agreement = pd.Series(np.isclose(short[OHLC], current[OHLC], rtol=5e-6).all(axis=1), index=dates)
    timing['daily_sources_agree'] = price_agreement

    # 二つの取得の分割記録が異なる場合、その境界に依存する名目株価を保留する。
    daily_splits = raw['Stock Splits'].reindex(dates).fillna(0.)
    intraday_splits = splits.reindex(dates).fillna(0.)
    split_matches_day = pd.Series(np.isclose(daily_splits, intraday_splits), index=dates)
    split_mismatch = dates[~split_matches_day]
    nominal_valid = pd.Series(True, index=daily.index)
    if len(split_mismatch):
        nominal_valid.loc[:split_mismatch[-1]] = False
    timing['split_schedule_agrees'] = split_matches_day

    # 終値で保存した調整係数の代わりに、前日係数と当日権利落ち額を使う。
    actual_factor = raw['Adj Close'] / raw['Close']
    previous_raw = raw['Close'].shift().reindex(dates)
    previous_factor = actual_factor.shift().reindex(dates)
    dividend = current['Dividends']
    dividend_scale = 1. - dividend / previous_raw
    causal_factor = (previous_factor / dividend_scale).where(dividend_scale.gt(0))
    factor_finite = np.isfinite(causal_factor) & causal_factor.gt(0)
    factor_agrees = pd.Series(np.isclose(causal_factor, actual_factor.reindex(dates), rtol=5e-6, atol=2e-6), index=dates)
    timing['causal_adjustment_factor'] = causal_factor.where(factor_finite)
    timing['adjustment_factor_agrees'] = factor_agrees

    action_day = daily_splits.ne(0) | intraday_splits.ne(0)
    before_listing = pd.Series(dates < market_start, index=dates) if pd.notna(market_start) else pd.Series(False, index=dates)
    uncertain_scale = (action_day & ~price_agreement) | ~nominal_valid.reindex(dates)
    available_am = timing['am_close_provider'].notna()
    available_post = timing['post_open_provider'].notna()
    am_signal_ok = available_am & ~before_listing & split_matches_day
    am_price_ok = available_am & ~before_listing & ~uncertain_scale
    post_price_ok = available_post & ~before_listing & ~uncertain_scale
    return_factor = actual_factor.reindex(dates)

    timing.loc[am_signal_ok & ~factor_finite, 'am_quality'] = 'adjustment_history_missing'
    timing.loc[available_am & ~split_matches_day, 'am_quality'] = 'split_schedule_unverified'
    timing.loc[available_post & uncertain_scale, 'post_quality'] = 'nominal_scale_unverified'
    timing.loc[before_listing, ['am_quality', 'post_quality']] = 'before_market_start'
    timing['nominal_factor'] = daily['nominal_factor'].reindex(dates).where(nominal_valid.reindex(dates))
    timing['split_multiplier'] = daily['split_multiplier'].reindex(dates)
    timing['am_nominal_scale_verified'] = ~uncertain_scale
    timing['am_close'] = (timing['am_close_provider'] * timing['nominal_factor']).where(am_price_ok)
    timing['am_adjusted_close'] = (timing['am_close_provider'] * causal_factor).where(am_signal_ok & factor_finite)
    timing['post_open'] = (timing['post_open_provider'] * timing['nominal_factor']).where(post_price_ok)
    timing['post_adjusted_open'] = (timing['post_open_provider'] * return_factor).where(post_price_ok)

    daily['nominal_factor'] = daily['nominal_factor'].where(nominal_valid)
    daily.loc[~nominal_valid, [*OHLC, 'Volume']] = np.nan
    daily['SignalVolume'] = raw['Volume']
    trade_day = daily['SignalVolume'].reindex(dates).gt(0)
    timing['eod_close'] = daily['Close'].reindex(dates).where(trade_day)
    timing['eod_adjusted_close'] = daily['Adj Close'].reindex(dates).where(trade_day)
    timing['eod_quality'] = np.select([trade_day, current['Volume'].eq(0)], ['valid', 'zero_volume'], default='missing')
    return timing


def load_entry_timing_inputs(intraday_root: Path, daily_root: Path) -> EntryTimingInputs:
    """採用記録・価格ハッシュ・営業日が一致する普通株の入力を読み込む。"""
    intraday_root, daily_root = Path(intraday_root), Path(daily_root)
    adoption = _json(intraday_root / 'input-adoption-final.json')
    if adoption['status'] != 'approved' or adoption['excluded_reference_bars'] != 13:
        raise ValueError('5分足の確定済み入力採用記録が必要です')
    manifest = json.loads(_verified_bytes(intraday_root / adoption['input_manifest'], adoption['input_manifest_sha256']))
    minute_hashes = manifest['file_hashes']
    prefix = Path(adoption['input_manifest']).parent.as_posix()
    key = f'{prefix}/assets.csv'
    catalogue = _verified_csv(intraday_root, key, minute_hashes[key])
    catalogue = catalogue.loc[catalogue['proposed_status'].eq('include')]
    if catalogue['asset_class'].value_counts().to_dict() != {'stock': adoption['stock_count'], 'etf': adoption['etf_count']}:
        raise ValueError('5分足対象の採用件数が不一致です')
    key = f'{prefix}/corporate_boundaries.csv'
    boundaries = _verified_csv(intraday_root, key, minute_hashes[key], parse_dates=['date'])
    splits = {ticker: group.set_index('date')['new_units_per_old_unit'] for ticker, group in boundaries.groupby('ticker')}

    prepare = _json(daily_root / 'prepare.json')
    if prepare['status'] != 'completed':
        raise ValueError('日足の準備完成記録が必要です')
    day_hashes = prepare['hashes']
    original_manifest = json.loads(_verified_bytes(daily_root / 'source-manifest.json', prepare['identity']['sources_sha256']))
    original_hashes = {row['ticker']: row['sha256'] for row in original_manifest['assets']}
    daily_catalogue = _verified_csv(daily_root, 'universe.csv', day_hashes['universe.csv'])
    daily_catalogue = daily_catalogue.loc[daily_catalogue['asset_class'].eq('stock')]
    minute_stocks = catalogue.loc[catalogue['asset_class'].eq('stock'),
                                  ['ticker', 'minute_file', 'minute_sha256', 'daily_file', 'daily_sha256']]
    assets = daily_catalogue.merge(minute_stocks, on='ticker', validate='one_to_one').sort_values('ticker')
    calendar = _date_index(pd.DatetimeIndex(_verified_csv(daily_root, 'calendar.csv', day_hashes['calendar.csv'],
                                                        parse_dates=['Date'])['Date']))
    dates = calendar[(calendar >= START) & (calendar <= END)]
    collection = _json(intraday_root / 'input-manifest.json')
    intraday_dates = _date_index(pd.DatetimeIndex(_verified_csv(intraday_root, 'sessions.csv', collection['sessions_sha256'],
                                                               parse_dates=['Date'])['Date']))
    if not intraday_dates[5:].equals(dates) or len(dates) != 32:
        raise ValueError('日足と5分足の評価営業日が不一致です')
    key = 'official_market_start_dates.csv'
    market_starts = _verified_csv(daily_root, key, day_hashes[key], parse_dates=['general_market_start'])
    starts = market_starts.set_index('ticker')['general_market_start'].to_dict()

    stocks = {}
    for row in assets.itertuples(index=False):
        ticker = row.ticker
        original_path, prepared_path = f'original/{ticker}.csv', f'prepared/{ticker}.csv'
        proof = _json(daily_root / 'records' / f'{ticker}.json')
        original_sha = proof['original_sha256']
        if original_hashes[ticker] not in (None, original_sha):
            raise ValueError(f'原本記録と準備入力のハッシュが不一致です {ticker}')
        prepared_sha = day_hashes[prepared_path]
        original = _verified_csv(daily_root, original_path, original_sha, index_col=0, parse_dates=True,
                                 float_precision='round_trip', usecols=['Date', *DAILY_COLUMNS])
        prepared = _verified_csv(daily_root, prepared_path, prepared_sha, index_col=0, parse_dates=True,
                                 float_precision='round_trip')
        long_daily, raw_daily = _daily_prices(original, prepared, calendar)
        frame = _verified_csv(intraday_root, row.minute_file, row.minute_sha256, index_col=0, parse_dates=True,
                              float_precision='round_trip', usecols=['Timestamp', *MINUTE_COLUMNS])
        short_daily = _verified_csv(intraday_root, row.daily_file, row.daily_sha256, index_col=0, parse_dates=True,
                                    float_precision='round_trip')
        timing = _connect_prices(_minute_observations(frame, dates), long_daily, raw_daily, short_daily,
                                 splits.get(ticker, pd.Series(dtype=float)), starts.get(ticker, pd.NaT))
        stocks[ticker] = StockTimingInput(long_daily, timing, dict(original_file=original_path,
            original_sha256=original_sha, prepared_file=prepared_path, prepared_sha256=prepared_sha,
            minute_file=row.minute_file, minute_sha256=row.minute_sha256, daily_file=row.daily_file, daily_sha256=row.daily_sha256))

    source = dict(minute_root=str(intraday_root), daily_root=str(daily_root),
                  minute_manifest=adoption['input_manifest'], minute_manifest_sha256=adoption['input_manifest_sha256'],
                  minute_sessions_sha256=collection['sessions_sha256'], daily_calendar_sha256=day_hashes['calendar.csv'],
                  daily_source_manifest_sha256=prepare['identity']['sources_sha256'],
                  minute_stock_count=adoption['stock_count'], daily_stock_count=len(daily_catalogue),
                  common_stock_count=len(assets), maximum_evaluation_date=END)
    return EntryTimingInputs(dates, calendar, assets, stocks, source)
