#!/usr/bin/env python3
"""確定日足の営業日軸で流動性検証の買いシグナルを独立照合する。"""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stock_screener.backtest_signals import screening_signals
from stock_screener.exploratory_data import digest
from stock_screener.linda_versions import ANTI_310
from stock_screener.liquidity_screen_validation import PREPARED_PATH
from stock_screener.screening_workspace import indicator_prices, sessions, valid_prices, write_json
from stock_screener.trading_calendar import POLICY, trading_day_mask


DEFAULT_OUTPUT = ROOT / 'artifacts/liquidity-screen-validation-20261203-01'
WARMUP, START, END = '2017-01-01', '2019-01-04', '2025-12-30'
PRICE_COLUMNS = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']


def moving_lines(close):
    fast = close.rolling(3).mean() - close.rolling(10).mean()
    return fast, fast.rolling(16).mean()


def detect_buy_matrix(fast, slow):
    """既存の押し戻り3本・交差許可の状態を銘柄ごとに進める。"""
    fast_slope = np.diff(fast, axis=0, prepend=np.nan)
    slow_slope = np.diff(slow, axis=0, prepend=np.nan)
    distance = np.abs(fast - slow)
    count = np.zeros(fast.shape[1], dtype=int)
    direction = np.zeros_like(count)
    start_distance = np.full(fast.shape[1], np.nan)
    setup = np.zeros(fast.shape[1], dtype=bool)
    buy = np.zeros(fast.shape, dtype=bool)
    for day in range(1, len(fast)):
        fs, ss = fast_slope[day], slow_slope[day]
        valid = np.isfinite(fs) & np.isfinite(ss)
        on_long = valid & (direction == 1) & (ss > 0)
        on_short = valid & (direction == -1) & (ss < 0)
        buy[day] = on_long & setup & (fs > 0)

        continued = (on_long & (fs < 0)) | (on_short & (fs > 0))
        idle = valid & (direction == 0)
        begins_long = (idle & (fs < 0) & (ss > 0) & (fast_slope[day - 1] > 0)
                       & (slow_slope[day - 1] > 0) & (fast[day - 1] >= slow[day - 1]))
        begins_short = (idle & (fs > 0) & (ss < 0) & (fast_slope[day - 1] < 0)
                        & (slow_slope[day - 1] < 0) & (fast[day - 1] <= slow[day - 1]))
        begins = begins_long | begins_short
        direction = np.where(continued, direction, np.where(begins_long, 1, np.where(begins_short, -1, 0)))
        count = np.where(continued, count + 1, np.where(begins, 1, 0))
        start_distance = np.where(continued, start_distance, np.where(begins, distance[day - 1], np.nan))
        setup = continued & (count >= 3) & (distance[day] < start_distance)
    return buy


def recreate_masks(prepared, manifest, tickers, full_calendar, dates):
    start_date = full_calendar.get_loc(dates[0])
    eval_idx = full_calendar.get_indexer(dates)
    original = np.zeros((len(tickers), len(dates)), dtype=bool)
    grid_buy = np.zeros_like(original)
    positive_volume = np.zeros_like(original)
    checked_examples = 0
    batch_size = 192
    for start in range(0, len(tickers), batch_size):
        group = tickers[start:start + batch_size]
        fast = np.full((len(full_calendar), len(group)), np.nan)
        slow, observed_fast, observed_slow = fast.copy(), fast.copy(), fast.copy()
        observed_indices = []
        for offset, ticker in enumerate(group):
            name = f'signals_{ticker}.csv'
            source = (prepared / name).read_bytes()
            if sha256(source).hexdigest() != manifest['file_hashes'][name]:
                raise ValueError(f'指標入力のハッシュが一致しません {ticker}')
            frame = pd.read_csv(BytesIO(source), index_col='Date', parse_dates=True, usecols=PRICE_COLUMNS,
                                float_precision='round_trip').loc[WARMUP:END]
            positions = full_calendar.get_indexer(frame.index)
            if not frame.index.is_unique or not frame.index.is_monotonic_increasing or (positions < 0).any():
                raise ValueError(f'入力の銘柄営業日が不正です {ticker}')

            observed_fast[:len(frame), offset], observed_slow[:len(frame), offset] = moving_lines(frame['Close'])
            observed_indices.append(positions)
            grid = frame.reindex(full_calendar)
            valid = valid_prices(grid)
            fast[:, offset], slow[:, offset] = moving_lines(grid['Close'].where(valid))
            positive_volume[start + offset] = (valid & grid['Volume'].gt(0)).to_numpy()[eval_idx]
            if (start + offset) % 179 == 0 and not frame.empty:
                expected = screening_signals(indicator_prices(frame, full_calendar[-1]), ANTI_310)
                actual = detect_buy_matrix(fast[:, offset:offset + 1], slow[:, offset:offset + 1])[:, 0]
                if not np.array_equal(actual[full_calendar.get_indexer(expected.index)], expected['buy_signal']):
                    raise ArithmeticError(f'検索画面の判定と独立実装が一致しません {ticker}')
                checked_examples += 1

        grid_buy[start:start + len(group)] = detect_buy_matrix(fast, slow)[eval_idx].T
        observed_buy = detect_buy_matrix(observed_fast, observed_slow)
        for offset, positions in enumerate(observed_indices):
            in_period = positions >= start_date
            original[start + offset, positions[in_period] - start_date] = observed_buy[:len(positions), offset][in_period]
        if (start // batch_size) % 5 == 4:
            print(f'銘柄別の計算を照合中 {min(len(tickers), start + len(group)):,}／{len(tickers):,}', flush=True)
    return original, grid_buy, positive_volume, checked_examples


def comparison(archived, reconstructed, tickers, dates):
    different = archived ^ reconstructed
    return dict(
        archived=int(archived.sum()), ui=int(reconstructed.sum()), changed=int(different.sum()),
        archived_only=int((archived & ~reconstructed).sum()), ui_only=int((reconstructed & ~archived).sum()),
        affected_tickers=int(different.any(axis=1).sum()), affected_dates=int(different.any(axis=0).sum()),
        differences=[dict(ticker=tickers[i], date=dates[j].date().isoformat(),
                          archived=bool(archived[i, j]), ui=bool(reconstructed[i, j]))
                     for i, j in np.argwhere(different)],
    )


def run(output):
    began = time.perf_counter()
    output = output.resolve()
    selection = output / 'selection.npz'
    ready = output / 'selection_ready.json'
    mask_output = output / 'ui_buy_mask.npz'
    report_output = output / 'ui_signal_audit.json'
    if not ready.is_file() or not selection.is_file():
        raise ValueError('保存済みの候補集合が必要です')

    prepared = ROOT / PREPARED_PATH
    manifest_path = prepared / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    source = json.loads(ready.read_bytes())['input_source']
    if digest(manifest_path) != source['prepared_manifest_sha256']:
        raise ValueError('採用した銘柄・指標入力のハッシュが一致しません')
    tickers = pd.read_csv(output / 'tickers.csv')['ticker'].tolist()
    expected_tickers = sorted(r['ticker'] for r in manifest['prepared_assets'] if r['asset_class'] == 'stock')
    calendar = sessions(WARMUP, END)
    full_range = pd.date_range(WARMUP, END)
    dates = pd.DatetimeIndex(pd.read_csv(output / 'days.csv', parse_dates=['date'])['date'])
    if (tickers != expected_tickers or not calendar.equals(full_range[trading_day_mask(full_range)])
            or not dates.equals(calendar[calendar >= START])):
        raise ValueError('保存済みの銘柄順・営業日が現在の照合条件と一致しません')

    selection_sha = digest(selection)
    with np.load(selection, allow_pickle=False) as arrays:
        archived, threshold, top100 = arrays['buy'], arrays['threshold'], arrays['top100']
    if archived.shape != (len(tickers), len(dates)) or threshold.shape != archived.shape or top100.shape != archived.shape:
        raise ValueError('保存済みの日付・銘柄とシグナル配列の寸法が一致しません')

    reproduced, grid_buy, positive_volume, checked_examples = recreate_masks(prepared, manifest, tickers, calendar, dates)
    if not np.array_equal(archived, reproduced):
        raise ArithmeticError('観測行で計算した買いシグナルが既存の保存値と一致しません')
    if selection_sha != digest(selection):
        raise ValueError('照合中に保存済み候補集合が変更されました')
    ui = grid_buy & positive_volume
    summaries = dict(
        calendar_grid_only=comparison(archived, grid_buy, tickers, dates),
        off=comparison(archived, ui, tickers, dates),
        threshold=comparison(archived & threshold, ui & threshold, tickers, dates),
        top100=comparison(archived & top100, ui & top100, tickers, dates),
    )
    encoded = BytesIO()
    np.savez_compressed(encoded, buy=ui)
    payload = encoded.getvalue()
    temporary = mask_output.with_suffix('.tmp')
    temporary.write_bytes(payload)
    temporary.replace(mask_output)

    source_calendar = ROOT / 'outputs/screener/calendar.json'
    if not source_calendar.exists():
        source_calendar = ROOT / 'data/screener/calendar.json'
    info = dict(
        status='verified', signal='現行Anti 3/10・押し戻り3本・交差許可',
        warmup=WARMUP, start=START, end=END, session_count=len(dates), stock_count=len(tickers),
        rows=len(tickers) * len(dates), calendar_policy=POLICY,
        original_buy_reproduced=int(reproduced.sum()), original_symmetric_difference=0,
        checks_against_shared_screener=checked_examples, full_calendar_bars=len(calendar),
        grid_buy_removed_by_zero_volume=int((grid_buy & ~positive_volume).sum()),
        selection_file=selection.name, selection_sha256=selection_sha,
        ticker_sha256=digest(output / 'tickers.csv'), dates_sha256=digest(output / 'days.csv'),
        input_manifest_sha256=source['prepared_manifest_sha256'],
        calendar_source=source_calendar.relative_to(ROOT).as_posix(), calendar_source_sha256=digest(source_calendar),
        script_sha256=digest(Path(__file__)), output_file=mask_output.name, mask_sha256=sha256(payload).hexdigest(),
        price_basis='承認済み調整済み日足・営業日欠損を保持・判定日の有効価格と正出来高',
        order='selection.npzと同じ銘柄×営業日', comparison=summaries,
        runtime_seconds=time.perf_counter() - began,
    )
    write_json(report_output, info)
    print(json.dumps({name: {key: value for key, value in table.items() if key != 'differences'}
                      for name, table in summaries.items()}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == '__main__':
    main()
