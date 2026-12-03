"""米国20銘柄の固定標本。取得原本を保存し、小規模試算を再開できるようにする。"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import pandas as pd
from curl_cffi import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TICKERS = 'AAPL AXP BA CAT CSCO CVX DIS GS HD INTC JNJ JPM KO MCD MSFT NKE PG V VZ WMT'.split()
ROOT = Path('artifacts/us-twenty-pilot-20261119-01')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def collect(root):
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'collection.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    with requests.Session(impersonate='chrome') as session:
        for ticker in TICKERS + ['SPY', 'JPY=X']:
            path = raw / (ticker + '.json')
            if ticker in manifest:
                if digest(path) != manifest[ticker]['sha256']:
                    raise ValueError('取得済み原本のハッシュ不一致 ' + ticker)
                continue
            response = session.get('https://query2.finance.yahoo.com/v8/finance/chart/' + ticker,
                params=dict(period1=int(pd.Timestamp('2017-01-01', tz='UTC').timestamp()),
                            period2=int(pd.Timestamp('2026-11-19', tz='UTC').timestamp()),
                            interval='1d', events='div,splits'), timeout=45)
            path.write_bytes(response.content)
            response.raise_for_status()
            data = response.json()['chart']
            if data.get('error') or not data.get('result'):
                raise ValueError('Yahooの応答エラー ' + ticker)
            manifest[ticker] = dict(sha256=digest(path), rows=len(data['result'][0].get('timestamp', [])),
                                    retrieved_at=pd.Timestamp.now(tz='UTC').isoformat(), url=response.url)
            write_json(manifest_path, manifest)
            print(ticker, manifest[ticker]['rows'], flush=True)
            time.sleep(.25)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect-only', action='store_true')
    args = parser.parse_args()
    collect(ROOT)
    if not args.collect_only:
        from stock_screener.us_pilot import execute_pilot
        execute_pilot(ROOT, TICKERS)
