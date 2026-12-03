#!/usr/bin/env python3
"""ローカルの保存済み確定日足から、ブラウザー用の検索結果を生成する。"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stock_screener.linda_versions import ANTI_310
from stock_screener.screening_catalog import load_catalog_with_metadata
from stock_screener.screening_workspace import (
    REFERENCE, SearchSettings, scan_catalog, screening_code_hash, sessions, valid_prices, write_json,
)


DECISION_DATE = pd.Timestamp('2026-11-11')
MINIMUM_TURNOVER = 1_000_000_000
MAXIMUM_CANDIDATES = 100
WINDOW = 20
PRICE_FOLDER = ROOT / 'outputs/screener/prices'
OUTPUT_PATH = ROOT / 'outputs/browser-screener/snapshot.json'
REQUIRED_COLUMNS = {'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'}
PRICE_DTYPES = dict.fromkeys(('Open', 'High', 'Low', 'Close', 'Adj Close'), 'float64')
MODES = ('off', 'threshold', 'top100')
STATES = {'成立': 'match', '不成立': 'miss', '判定不可': 'unknown', '対象外': 'excluded'}


def saved_price(ticker, confirmation_cutoff):
    path = PRICE_FOLDER / f'{ticker}.csv'
    metadata_path = path.with_suffix('.json')
    if not path.is_file() or not metadata_path.is_file():
        return None, None, '保存済み価格または取得記録がありません'
    try:
        metadata = json.loads(metadata_path.read_bytes())
        retrieved = pd.Timestamp(metadata['retrieved_at'])
        if pd.isna(retrieved) or retrieved.tzinfo is None or retrieved < confirmation_cutoff:
            return None, None, '確定日足を取得した時刻を確認できません'
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        if digest != metadata.get('price_sha256'):
            return None, None, '保存価格と取得記録のハッシュが一致しません'
        frame = pd.read_csv(BytesIO(data), index_col=0, parse_dates=True, dtype=PRICE_DTYPES,
                            float_precision='round_trip')
        index = frame.index
        if (not isinstance(index, pd.DatetimeIndex) or index.tz is not None or index.hasnans
                or not index.is_monotonic_increasing or not index.is_unique or not index.equals(index.normalize())
                or not REQUIRED_COLUMNS.issubset(frame.columns)
                or not all(pd.api.types.is_numeric_dtype(frame[name]) for name in REQUIRED_COLUMNS)):
            return None, None, '保存された日足の形式を確認できません'
    except (OSError, KeyError, TypeError, ValueError):
        return None, None, '保存価格または取得記録を読み込めません'
    return frame.loc[:DECISION_DATE], (digest, retrieved.tz_convert('Asia/Tokyo').isoformat()), None


def independent_turnover(frame, market_start, window):
    """判定日までの20営業日の終値×出来高を別計算する。"""
    if frame is None or frame.empty:
        return False, None
    if pd.notna(market_start):
        frame = frame.loc[pd.Timestamp(market_start):]
    grid = frame.reindex(window)
    valid = valid_prices(grid)
    price_available = bool(valid.iloc[-1] and grid['Volume'].iloc[-1] > 0)
    if not price_available or not valid.all():
        return price_available, None
    value = math.fsum(grid['Close'] * grid['Volume']) / WINDOW
    return price_available, value if math.isfinite(value) else None


def within_threshold(amounts):
    return sorted((ticker for ticker, value in amounts.items() if value is not None and value >= MINIMUM_TURNOVER),
                  key=lambda ticker: (-amounts[ticker], ticker))


def number(value):
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def build_rows(off, top):
    rows = []
    for record in off.itertuples(index=False):
        base = STATES[record.state]
        turnover = number(record.turnover)
        close = number(record.close)
        threshold, top100 = base, base
        reasons = {}
        if close is not None and turnover is None:
            threshold = top100 = 'unknown'
            reasons = dict.fromkeys(('threshold', 'top100'), '平均売買代金の20営業日分が不足')
        elif turnover is not None and turnover < MINIMUM_TURNOVER:
            threshold = top100 = 'excluded'
            reasons = dict.fromkeys(('threshold', 'top100'), '平均売買代金の下限未満')
        elif turnover is not None and record.ticker not in top:
            top100 = 'excluded'
            reasons['top100'] = '売買代金順の件数上限外'
        rows.append(dict(ticker=record.ticker, name=record.name, close=close, turnover=turnover,
                         states=dict(off=base, threshold=threshold, top100=top100), reason=record.reason,
                         **({'reasons': reasons} if reasons else {})))
    return rows


def check_presets(rows, catalog, assets_by_turnover, cutoff):
    # 上位100をすべて入れた確認範囲で、共有検索の絞り込みから判定までを再実行する。
    screen_by_ticker = {row['ticker']: row for row in rows}
    lower_counters = {mode: 0 for mode in STATES.values()}
    other_rows = set()
    for row in rows:
        state = row['states']['threshold']
        if lower_counters[state] < 6:
            other_rows.add(row['ticker'])
            lower_counters[state] += 1
    check_tickers = set(assets_by_turnover[:MAXIMUM_CANDIDATES + 10]) | other_rows
    sample = catalog.loc[catalog['ticker'].isin(check_tickers)]
    prices = {}
    for ticker in sample['ticker']:
        frame, _, _ = saved_price(ticker, cutoff)
        if frame is not None:
            prices[ticker] = frame

    result_counts = {}
    for mode, cap in (('threshold', len(sample)), ('top100', MAXIMUM_CANDIDATES)):
        expected, _ = scan_catalog(sample, prices, DECISION_DATE,
                                   SearchSettings(strategies=[ANTI_310], maximum_candidates=cap))
        for actual in expected.itertuples(index=False):
            row = screen_by_ticker[actual.ticker]
            if STATES[actual.state] != row['states'][mode]:
                raise ArithmeticError(f'共有検索の{mode}判定とデータが一致しません {actual.ticker}')
        result_counts[mode] = len(expected)
    return result_counts


def build(output):
    started = time.perf_counter()
    catalog, metadata = load_catalog_with_metadata()
    catalog = catalog.loc[catalog['asset_class'].eq('stock')].sort_values('ticker')
    if len(catalog) != 3686:
        raise ValueError('固定上場一覧の普通株数が3,686銘柄と一致しません')
    calendar = sessions(DECISION_DATE - pd.Timedelta(45, unit='D'), DECISION_DATE)
    if DECISION_DATE not in calendar or len(calendar) < WINDOW:
        raise ValueError('判定日または直近20営業日を確認できません')
    window = calendar[-WINDOW:]
    cutoff = DECISION_DATE.tz_localize('Asia/Tokyo').replace(hour=16, minute=30)

    off_tables, original_amounts, source_proofs, source_failures = [], {}, {}, {}
    prepared, unavailable_asof = 0, 0
    batch_size = 128
    for start in range(0, len(catalog), batch_size):
        batch = catalog.iloc[start:start + batch_size]
        prices, valid_today = {}, {}
        for row in batch.itertuples(index=False):
            frame, proof, failure = saved_price(row.ticker, cutoff)
            if failure is not None:
                source_failures[row.ticker] = failure
            else:
                prices[row.ticker], source_proofs[row.ticker] = frame, proof
                prepared += DECISION_DATE in frame.index
            valid_today[row.ticker], original_amounts[row.ticker] = independent_turnover(
                frame, getattr(row, 'market_start_date', None), window)

        table, details = scan_catalog(batch, prices, DECISION_DATE,
                                      SearchSettings(strategies=[ANTI_310], liquidity_enabled=False))
        del details
        for row in table.itertuples(index=False):
            ticker = row.ticker
            observed, expected = number(row.turnover), original_amounts[ticker]
            if (number(row.close) is not None) != valid_today[ticker] or (observed is None) != (expected is None):
                raise ArithmeticError(f'有効価格・売買代金の判定が一致しません {ticker}')
            if observed is not None and not math.isclose(observed, expected, rel_tol=1e-13):
                raise ArithmeticError(f'平均売買代金が一致しません {ticker}')
            unavailable_asof += not valid_today[ticker]
        table.loc[table['ticker'].isin(source_failures), 'reason'] = table['ticker'].map(source_failures)
        off_tables.append(table)
        if (start // batch_size) % 4 == 3:
            print(f'保存価格と判定を照合中 {min(start + batch_size, len(catalog)):,}／{len(catalog):,}', flush=True)

    off = pd.concat(off_tables, ignore_index=True).sort_values(['turnover', 'ticker'], ascending=[False, True])
    amounts = {row.ticker: number(row.turnover) for row in off.itertuples(index=False)}
    ranked = within_threshold(amounts)
    independent = within_threshold(original_amounts)
    if set(ranked) != set(independent) or ranked[:MAXIMUM_CANDIDATES] != independent[:MAXIMUM_CANDIDATES]:
        raise ArithmeticError('全銘柄の下限通過・上位100の順位が一致しません')
    rows = build_rows(off, set(ranked[:MAXIMUM_CANDIDATES]))
    verified_modes = check_presets(rows, catalog, ranked, cutoff)
    counts = {mode: {state: 0 for state in STATES.values()} for mode in MODES}
    for row in rows:
        for mode, state in row['states'].items():
            counts[mode][state] += 1
    retrieval_times = sorted(proof[1] for proof in source_proofs.values())
    snapshot = dict(
        schema_version=1, decision_date=DECISION_DATE.date().isoformat(),
        generated_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat(), strategy='Anti 3/10', source_date=metadata['source_date'],
        price_retrieved_at=dict(earliest=retrieval_times[0], latest=retrieval_times[-1]) if retrieval_times else None,
        minimum_turnover=MINIMUM_TURNOVER, maximum_candidates=MAXIMUM_CANDIDATES, turnover_window=WINDOW,
        counts=counts, rows=rows,
    )
    write_json(output, snapshot)
    price_proof = json.dumps(source_proofs, sort_keys=True, separators=(',', ':')).encode('utf-8')
    calendar_path = ROOT / 'outputs/screener/calendar.json'
    if not calendar_path.exists():
        calendar_path = REFERENCE / 'calendar.json'
    payload = output.read_bytes()
    audit = dict(
        status='verified', schema_version=1, decision_date=snapshot['decision_date'], generated_at=snapshot['generated_at'],
        strategy_id=ANTI_310, universe_sha256=metadata['csv_sha256'], calendar_sha256=sha256(calendar_path.read_bytes()).hexdigest(),
        screening_code_sha256=screening_code_hash(), script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        price_proofs_sha256=sha256(price_proof).hexdigest(), stock_count=len(catalog), verified_price_files=len(source_proofs),
        exact_asof_price_rows=int(prepared), unavailable_asof=int(unavailable_asof), source_failures=source_failures,
        verified_asof_amounts=len(amounts), threshold_count=len(ranked), top100_count=len(ranked[:MAXIMUM_CANDIDATES]),
        verified_shared_scan_counts=verified_modes, counts=counts, bytes=len(payload), snapshot_sha256=sha256(payload).hexdigest(),
        seconds=time.perf_counter() - started,
    )
    write_json(output.with_name('audit.json'), audit)
    print(json.dumps({key: audit[key] for key in ('counts', 'bytes', 'seconds', 'snapshot_sha256')}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    build(args.output)


if __name__ == '__main__':
    main()
