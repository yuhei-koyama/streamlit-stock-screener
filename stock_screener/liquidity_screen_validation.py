"""保存価格から、日足検索と同じ流動性下限と上位件数を再現する。"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .screening_workspace import valid_prices


WINDOW = 20
MINIMUM_TURNOVER = 1_000_000_000
MAXIMUM_CANDIDATES = 100
PREPARED_PATH = Path('artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01')
RAW_PATH = Path('artifacts/finite-capital-universe-v4-20261107-01/universe')
PROOF_PATH = Path('artifacts/after-tax-strategy-search-20261115-01')


@dataclass
class LiquidityScreen:
    average_turnover: pd.DataFrame
    eligible: pd.DataFrame
    threshold: pd.DataFrame
    top100: pd.DataFrame
    coverage: pd.DataFrame
    source: dict


@dataclass
class LiquidityRawInputs:
    calendar: pd.DatetimeIndex
    evaluation_days: pd.DatetimeIndex
    rows: Iterator[tuple[str, pd.DataFrame, pd.Series]]
    source: dict


def _dates(values):
    index = pd.DatetimeIndex(values, name='Date')
    if (index.empty or index.tz is not None or index.hasnans or not index.is_unique
            or not index.is_monotonic_increasing or not index.equals(index.normalize())):
        raise ValueError('営業日はタイムゾーンなしの日付で、一意かつ昇順で指定してください')
    return index


def _window(calendar, evaluation_days):
    calendar, evaluation_days = _dates(calendar), _dates(evaluation_days)
    positions = calendar.get_indexer(evaluation_days)
    if (positions < 0).any():
        raise ValueError('評価期間に保存カレンダー外の日付があります')
    first = max(0, positions[0] - WINDOW + 1)
    return calendar[first:positions[-1] + 1], evaluation_days


def _screen(rows, calendar, evaluation_days, source):
    averages = {}
    price_count = np.zeros(len(evaluation_days), dtype=int)
    zero_volume = np.zeros(len(evaluation_days), dtype=int)
    for ticker, prices, turnover in rows:
        grid = prices.reindex(calendar)
        valid = valid_prices(grid)
        traded = valid & grid['Volume'].gt(0)
        price_count += valid.reindex(evaluation_days).to_numpy()
        zero_volume += (valid & grid['Volume'].eq(0)).reindex(evaluation_days).to_numpy()
        values = turnover.reindex(calendar)
        # 過去の出来高0日は0円として数え、日足欠損は20日分が揃うまで判定不可とする。
        observed = values.where(valid & np.isfinite(values) & values.ge(0))
        averages[ticker] = observed.rolling(WINDOW).mean().where(traded).reindex(evaluation_days)

    if not averages:
        raise ValueError('流動性を計算する銘柄がありません')
    average = pd.DataFrame(averages, index=evaluation_days).sort_index(axis=1)
    eligible = average.notna()
    threshold = average.ge(MINIMUM_TURNOVER)
    amounts, above_minimum = average.to_numpy(), threshold.to_numpy()
    # 安定ソートに売買代金の降順と、先に揃えた銘柄コードの昇順を反映する。
    winner = np.argsort(-np.where(above_minimum, amounts, -np.inf), axis=1, kind='stable')[:, :MAXIMUM_CANDIDATES]
    selected = np.zeros_like(above_minimum)
    np.put_along_axis(selected, winner, np.take_along_axis(above_minimum, winner, axis=1), axis=1)
    top100 = pd.DataFrame(selected, index=evaluation_days, columns=average.columns)
    coverage = pd.DataFrame(dict(
        stock_count=len(averages), valid_price=price_count, unavailable_price=len(averages) - price_count,
        zero_volume=zero_volume, positive_volume=price_count - zero_volume,
        incomplete_window=price_count - zero_volume - eligible.sum(axis=1), eligible=eligible.sum(axis=1),
        threshold=threshold.sum(axis=1), top100=top100.sum(axis=1),
    ), index=evaluation_days)
    return LiquidityScreen(average, eligible, threshold, top100, coverage, source)


def build_liquidity_screen(prices: Mapping[str, pd.DataFrame], turnover: Mapping[str, pd.Series],
                           calendar, evaluation_days) -> LiquidityScreen:
    """検算済みの日足と原値売買代金を受け取り、評価日×銘柄の採否を返す。"""
    if set(prices) != set(turnover):
        raise ValueError('日足と原値売買代金の銘柄が一致しません')
    window, evaluation_days = _window(calendar, evaluation_days)
    rows = ((ticker, prices[ticker], turnover[ticker]) for ticker in prices)
    return _screen(rows, window, evaluation_days, {})


def _verified_bytes(path, expected):
    value = path.read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError(f'保存価格のハッシュが一致しません {path}')
    return value


def _parse_raw_turnover(raw, prepared, ticker):
    chart = json.loads(raw)['chart']['result'][0]
    dates = pd.to_datetime(chart['timestamp'], unit='s', utc=True).tz_convert('Asia/Tokyo').tz_localize(None).normalize()
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError(f'取得原本の日付が重複または未整列です {ticker}')
    quote = chart['indicators']['quote'][0]
    native = pd.DataFrame(dict(close=quote['close'], volume=quote['volume'],
                               adjusted=chart['indicators']['adjclose'][0]['adjclose']), index=dates)
    native = native.reindex(prepared.index)
    matched = (np.isclose(native['adjusted'], prepared['Close'], rtol=1e-10, atol=1e-8)
               & native['volume'].eq(prepared['Volume']) & native['close'].gt(0) & native['volume'].ge(0))
    if not matched.all():
        raise ValueError(f'原本と採用価格・出来高が一致しません {ticker}')
    return native['close'] * native['volume']


def open_liquidity_inputs(repo, evaluation_days) -> LiquidityRawInputs:
    """採用原本のハッシュを照合し、銘柄単位で再利用する。"""
    repo = Path(repo)
    preparation = repo / PREPARED_PATH
    raw_root = repo / RAW_PATH
    prior = repo / PROOF_PATH
    run_bytes = (prior / 'run.json').read_bytes()
    proof_bytes = (prior / 'input-verification.json').read_bytes()
    run, proof = json.loads(run_bytes), json.loads(proof_bytes)
    identity = run['identity']
    manifest = json.loads(_verified_bytes(preparation / 'manifest.json', identity['prepared_manifest']))
    collection = json.loads(_verified_bytes(raw_root / 'collection.json', identity['raw_collection']))
    if proof['collection_sha256'] != identity['raw_collection'] or proof['liquidity_issue_rows'] != 0:
        raise ValueError('既存の原値売買代金の照合記録を確認できません')
    tickers = sorted(row['ticker'] for row in manifest['prepared_assets'] if row['asset_class'] == 'stock')
    raw_hashes, prepared_hashes = proof['raw_response_hashes'], proof['prepared_hashes']
    if len(tickers) != proof['stocks'] or len(set(tickers)) != len(tickers) or set(tickers) != set(raw_hashes):
        raise ValueError('過去検証の普通株一覧と原本の一覧が一致しません')

    def prepared_file(name):
        expected = manifest['file_hashes'][name]
        if expected != prepared_hashes[name]:
            raise ValueError(f'採用入力と既存照合記録のハッシュが一致しません {name}')
        return pd.read_csv(BytesIO(_verified_bytes(preparation / name, expected)), index_col='Date',
                           parse_dates=True, float_precision='round_trip')

    window, evaluation_days = _window(prepared_file('calendar.csv').index, evaluation_days)

    def inputs_by_ticker():
        for ticker in tickers:
            name = f'{ticker}.json'
            expected_raw = collection['assets'][ticker]['hashes'][name]
            if expected_raw != raw_hashes[ticker]:
                raise ValueError(f'原本一覧と既存照合記録のハッシュが一致しません {ticker}')
            prepared = prepared_file(f'signals_{ticker}.csv').loc[window[0]:window[-1]]
            raw = _verified_bytes(raw_root / 'cache' / name, expected_raw)
            yield ticker, prepared, _parse_raw_turnover(raw, prepared, ticker)

    source = dict(
        prepared_manifest=(PREPARED_PATH / 'manifest.json').as_posix(),
        prepared_manifest_sha256=identity['prepared_manifest'], raw_collection=(RAW_PATH / 'collection.json').as_posix(),
        raw_collection_sha256=identity['raw_collection'], calendar_sha256=prepared_hashes['calendar.csv'],
        source_run=(PROOF_PATH / 'run.json').as_posix(), source_run_sha256=sha256(run_bytes).hexdigest(),
        source_verification=(PROOF_PATH / 'input-verification.json').as_posix(),
        source_verification_sha256=sha256(proof_bytes).hexdigest(),
        stock_count=len(tickers), window=WINDOW, minimum_turnover=MINIMUM_TURNOVER,
        maximum_candidates=MAXIMUM_CANDIDATES, first_input_date=window[0].date().isoformat(),
        last_input_date=window[-1].date().isoformat(), amount_basis='Yahoo原本の未配当調整終値×出来高',
    )
    return LiquidityRawInputs(window, evaluation_days, inputs_by_ticker(), source)


def load_liquidity_screen(repo, evaluation_days) -> LiquidityScreen:
    inputs = open_liquidity_inputs(repo, evaluation_days)
    return _screen(inputs.rows, inputs.calendar, inputs.evaluation_days, inputs.source)
