#!/usr/bin/env python3
"""保存済みの日足で朝の銘柄通知をプレビューする。"""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stock_screener.morning_notification import build_morning_preview, format_morning_preview
from stock_screener.screening_catalog import load_catalog_with_metadata
from stock_screener.screening_workspace import screening_code_hash, write_json


OHLC_COLUMNS = ['Open', 'High', 'Low', 'Close']
PRICE_COLUMNS = {*OHLC_COLUMNS, 'Adj Close', 'Volume'}
TIMEZONE = 'Asia/Tokyo'


def read_verified_price(path, asof):
    content = path.read_bytes()
    metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if not isinstance(metadata, dict) or metadata.get('price_sha256') != hashlib.sha256(content).hexdigest():
        raise ValueError('株価ファイルと保存記録が一致しません')
    retrieved_at = pd.Timestamp(metadata.get('retrieved_at'))
    if pd.isna(retrieved_at) or retrieved_at.tzinfo is None:
        raise ValueError('保存記録の取得日時を確認できません')
    retrieved_at = retrieved_at.tz_convert(TIMEZONE)
    frame = pd.read_csv(io.BytesIO(content), index_col=0, parse_dates=True, float_precision='round_trip')
    if (not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is not None
            or frame.index.hasnans or not frame.index.equals(frame.index.normalize())
            or not frame.index.is_unique or not frame.index.is_monotonic_increasing):
        raise ValueError('株価ファイルの日付が不正です')
    if not PRICE_COLUMNS.issubset(frame.columns) or any(
        not pd.api.types.is_numeric_dtype(frame[column]) for column in PRICE_COLUMNS
    ):
        raise ValueError('日足の必須列が不足しているか、価格・出来高の形式が不正です')
    check_after = asof.replace(hour=16, minute=30).tz_localize(TIMEZONE)
    if asof in frame.index and retrieved_at < check_after:
        raise ValueError('判定日の16:30以降に取得した日足を確認できません')
    # 整数だけを含む原本でも、共有処理が端数のある調整価格を格納できるようにする。
    frame[OHLC_COLUMNS] = frame[OHLC_COLUMNS].astype(float)
    return frame, retrieved_at


def parse_run_at(value):
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError('日時はタイムゾーン付きで指定してください。例 2026-11-12T08:00+09:00') from exc
    return timestamp.tz_convert(TIMEZONE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--at', type=parse_run_at, help='日時を指定して判定日を再現する。省略時は現在の日本時間')
    parser.add_argument('--cache-root', type=Path, default=ROOT/'outputs'/'screener', help='保存済み日足の親フォルダ')
    parser.add_argument('--output-dir', type=Path, help='通知文と判定記録を保存するフォルダ')
    args = parser.parse_args()

    try:
        run_at = args.at if args.at is not None else pd.Timestamp.now(tz=TIMEZONE)
        catalog, manifest = load_catalog_with_metadata()
        catalog = catalog.loc[catalog.asset_class.eq('stock')].copy()
        cache_errors = {}
        after_run = 0

        def load_prices(asof):
            nonlocal after_run
            prices = {}
            in_scope = pd.to_datetime(catalog.market_start_date).fillna(asof).le(asof)
            for ticker in catalog.loc[in_scope, 'ticker']:
                path = args.cache_root/'prices'/f'{ticker}.csv'
                try:
                    if not path.is_file():
                        cache_errors[ticker] = '保存済み株価ファイルがありません'
                        continue
                    frame, retrieved_at = read_verified_price(path, asof)
                    if retrieved_at > run_at:
                        if args.at is None:
                            cache_errors[ticker] = '取得日時が実行時刻より未来です'
                            continue
                        after_run += 1
                    prices[ticker] = frame
                except FileNotFoundError:
                    cache_errors[ticker] = '株価または取得記録を確認できません'
                except (OSError, TypeError, ValueError) as exc:
                    cache_errors[ticker] = str(exc)
            return prices

        preview = build_morning_preview(catalog, load_prices, run_at)
        preview['input_audit'] = dict(
            catalog_date=manifest['source_date'], catalog_sha256=manifest['csv_sha256'],
            screening_code_hash=screening_code_hash(), replay=args.at is not None,
            cache_files_retrieved_after_replay_time=after_run,
            cache_errors=cache_errors,
        )
        message = format_morning_preview(preview)
        reason_counts = Counter(cache_errors.values())
        if reason_counts:
            message += '\n保存データの確認で除外したファイル\n' + '\n'.join(
                f'・{reason}　{count:,}銘柄' for reason, count in reason_counts.most_common()
            )
        if after_run:
            message += f'\n指定時刻より後に取得したファイルを{after_run:,}銘柄に使用した再現です。'
        if args.output_dir is not None:
            write_json(args.output_dir/'preview.json', preview)
            (args.output_dir/'preview.txt').write_text(message.rstrip() + '\n', encoding='utf-8')
        print(message)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.exit(2, f'朝の通知を生成できませんでした。{exc}\n')


if __name__ == '__main__':
    main()
