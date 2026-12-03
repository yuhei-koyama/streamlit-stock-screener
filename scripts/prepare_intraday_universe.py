#!/usr/bin/env python3
"""承認した全市場の分足原本を再開可能な単位で取得・監査する。"""
import argparse
import csv
from datetime import datetime
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from curl_cffi import requests
import yfinance as yf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from stock_screener.intraday import regular_bar_index, PRICE_COLUMNS
from stock_screener.screening_workspace import acquire_price_lock, release_price_lock, write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_record(root, record):
    for name, expected in record.get('hashes', {}).items():
        if digest(root / name) != expected:
            raise ValueError('保存済み原本のハッシュが不一致です ' + name)


def reuse_pilot(root, ticker, interval, pilot, original):
    asset = original['assets'].get(ticker, {}).get(interval)
    if not asset:
        return None
    names = [asset['file'], asset['events_file']]
    names += [name for name in original['hashes'] if name.startswith(f'raw/{ticker}-{interval}-')]
    hashes = {}
    for name in names:
        if digest(pilot / name) != original['hashes'][name]:
            raise ValueError('試作原本のハッシュが不一致です ' + name)
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pilot / name, target)
        hashes[name] = digest(target)
    return dict(status='saved', file=asset['file'], events_file=asset['events_file'],
                hashes=hashes, origin='fixed_pilot', acquired_at=original['acquired_at'])


def fetch_interval(session, root, ticker, interval, plan):
    url = f'https://query2.finance.yahoo.com/v8/finance/chart/{ticker}'
    params = dict(period1=int(pd.Timestamp(plan['start_inclusive']).timestamp()),
                  period2=int(pd.Timestamp(plan['end_exclusive']).timestamp()),
                  interval=interval, events='div,splits', includePrePost='false')
    last = dict(status='failed', hashes={}, requests=[])
    for attempt in range(1, 4):
        stamp = time.time_ns()
        observation = dict(url=url, params=params, acquired_at=pd.Timestamp.now(tz='UTC').isoformat())
        try:
            response = session.get(url, params=params, timeout=30)
        except requests.RequestsError as exc:
            observation['error'] = str(exc)
            last['requests'].append(observation)
            if attempt < 3:
                time.sleep(5 * attempt)
                continue
            return last
        path = root / 'raw' / f'{ticker}-{interval}-{stamp}.bin'
        path.write_bytes(response.content)
        last['hashes'][path.relative_to(root).as_posix()] = digest(path)
        observation.update(status_code=response.status_code, file=path.relative_to(root).as_posix())
        last['requests'].append(observation)
        if response.status_code == 429 or response.status_code >= 500:
            delay = 10 * attempt
            retry = response.headers.get('Retry-After')
            if retry:
                try:
                    delay = max(delay, float(retry))
                except ValueError:
                    delay = max(delay, parsedate_to_datetime(retry).timestamp() - time.time())
            if attempt == 3:
                last.update(status='rate_limited' if response.status_code == 429 else 'failed',
                            retry_after_epoch=time.time() + max(300, delay))
                return last
            while delay > 0:
                pause = min(60, delay)
                time.sleep(pause)
                delay -= pause
            continue
        if response.status_code != 200:
            last['error'] = f'HTTP {response.status_code}'
            return last
        try:
            chart = response.json()['chart']
            if chart.get('error') or not chart.get('result'):
                raise ValueError(str(chart.get('error')))
            payload = chart['result'][0]
            frame = yf.utils.parse_quotes(payload)
            if frame.empty:
                raise ValueError('価格が空です')
            frame.index = frame.index.tz_localize('UTC').tz_convert('Asia/Tokyo')
            if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
                raise ValueError('時刻が重複または順序不正です')
            price = root / 'prices' / f'{ticker}-{interval}.csv'
            events = root / 'prices' / f'{ticker}-{interval}-events.json'
            frame.to_csv(price, index_label='Timestamp', float_format='%.17g')
            write_json(events, payload.get('events', {}))
            for item in (price, events):
                last['hashes'][item.relative_to(root).as_posix()] = digest(item)
            last.update(status='saved', file=price.relative_to(root).as_posix(),
                        events_file=events.relative_to(root).as_posix(), rows=len(frame),
                        first=frame.index[0].isoformat(), last=frame.index[-1].isoformat(),
                        origin='Yahoo_chart', acquired_at=observation['acquired_at'])
        except (ValueError, KeyError, TypeError) as exc:
            last['error'] = str(exc)
        return last
    return last


def collect(root):
    plan = json.loads((root / 'plan.json').read_text(encoding='utf-8'))
    if plan['status'] != 'preparation_approved':
        raise ValueError('取得・準備の開始承認が必要です')
    code_hash = digest(__file__)
    proof_path = root / 'collection-proof.json'
    identity = dict(plan_sha256=digest(root / 'plan.json'), code_sha256=code_hash,
                    universe_sha256=digest(root / 'universe.csv'),
                    calendar_sha256=digest(root / 'calendar.json'),
                    sessions_sha256=digest(root / 'sessions.csv'),
                    intraday_code_sha256=digest(REPO / 'stock_screener/intraday.py'),
                    yfinance_version=yf.__version__, pandas_version=pd.__version__)
    if identity['calendar_sha256'] != plan['calendar_sha256'] or digest(root / 'approval.json') != plan['approval_sha256']:
        raise ValueError('承認または営業日規則の保存物が異なります')
    if proof_path.exists() and json.loads(proof_path.read_text(encoding='utf-8')) != identity:
        raise ValueError('再開時の計画・コード・一覧が異なります。新しい作業先が必要です')
    write_json(proof_path, identity)
    snapshot = root / 'code'
    snapshot.mkdir(exist_ok=True)
    for source in (Path(__file__), REPO / 'stock_screener/intraday.py'):
        shutil.copyfile(source, snapshot / source.name)
    for name in ('raw', 'prices', 'records'):
        (root / name).mkdir(exist_ok=True)
    pilot = REPO / plan['pilot_collection']
    original = json.loads((pilot / 'collection.json').read_text(encoding='utf-8'))
    tickers = ['1306.T'] + [t for t in pd.read_csv(root / 'universe.csv').ticker if t != '1306.T']
    state = dict(status='collecting', assets=len(tickers), completed_assets=0, failed_intervals=0)
    with requests.Session(impersonate='chrome') as session:
        for number, ticker in enumerate(tickers, 1):
            record_path = root / 'records' / f'{ticker}.json'
            record = json.loads(record_path.read_text(encoding='utf-8')) if record_path.exists() else {}
            for interval in ('5m', '1d'):
                previous = record.get(interval, {})
                verified_record(root, previous)
                if previous.get('status') in ('saved', 'failed'):
                    continue
                wait = previous.get('retry_after_epoch', 0) - time.time()
                while wait > 0:
                    time.sleep(min(60, wait))
                    wait = previous['retry_after_epoch'] - time.time()
                value = reuse_pilot(root, ticker, interval, pilot, original)
                if value is None:
                    value = fetch_interval(session, root, ticker, interval, plan)
                    time.sleep(.8)
                value['hashes'] = previous.get('hashes', {}) | value['hashes']
                value['requests'] = previous.get('requests', []) + value.get('requests', [])
                record[interval] = value
                write_json(record_path, record)
                if value['status'] == 'rate_limited':
                    state.update(status='rate_limited', ticker=ticker, interval=interval,
                                 retry_after_epoch=value['retry_after_epoch'])
                    write_json(root / 'collection.json', state)
                    return False
            state['completed_assets'] = number
            state['failed_intervals'] += sum(v['status'] != 'saved' for v in record.values())
            write_json(root / 'collection.json', state)
            if number % 25 == 0 or number == len(tickers):
                print(f'取得・原本再利用 {number}/{len(tickers)} 失敗区間{state["failed_intervals"]}', flush=True)
    state['status'] = 'collected_pending_quality_audit'
    write_json(root / 'collection.json', state)
    return True


def audit(root):
    plan = json.loads((root / 'plan.json').read_text(encoding='utf-8'))
    proof = json.loads((root / 'collection-proof.json').read_text(encoding='utf-8'))
    for name, key in [('plan.json','plan_sha256'),('universe.csv','universe_sha256'),
                      ('calendar.json','calendar_sha256'),('sessions.csv','sessions_sha256')]:
        if digest(root / name) != proof[key]:
            raise ValueError('監査前の同一性照合が失敗しました ' + name)
    if digest(__file__) != proof['code_sha256']:
        raise ValueError('監査コードが取得開始時の版と異なります')
    days = pd.DatetimeIndex(pd.read_csv(root / 'sessions.csv').Date.map(pd.Timestamp))
    grid = regular_bar_index(days)
    evaluation = days[5:]
    output = root / 'quality-audit-01'
    output.mkdir(exist_ok=True)
    prepared = root / 'prepared-01'
    prepared.mkdir(exist_ok=True)
    universe = pd.read_csv(root / 'universe.csv').set_index('ticker')
    coverage = np.zeros(len(grid), dtype=np.int32)
    reference_valid = np.zeros(len(grid), dtype=bool)
    assets, daily_checks, failures, hashes = [], [], [], {}
    for name in ('all_country_original.csv', 'all_country_nav.csv', 'benchmark_source.json'):
        if (root / name).exists():
            hashes[name] = digest(root / name)
    with (output / 'invalid_bars.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['ticker', 'Timestamp', *PRICE_COLUMNS])
        for number, (ticker, asset) in enumerate(universe.iterrows(), 1):
            record = json.loads((root / 'records' / f'{ticker}.json').read_text(encoding='utf-8'))
            for interval, saved in record.items():
                verified_record(root, saved)
                hashes.update(saved.get('hashes', {}))
                if saved['status'] != 'saved':
                    failures.append(dict(ticker=ticker, interval=interval, reason=saved.get('error', saved['status'])))
            if record['5m']['status'] != 'saved':
                assets.append(dict(ticker=ticker, asset_class=asset.asset_class, status='unavailable', valid_bars=0))
                continue
            frame = pd.read_csv(root / record['5m']['file'], index_col=0, parse_dates=True, float_precision='round_trip')
            frame.index = pd.to_datetime(frame.index, utc=True).tz_convert('Asia/Tokyo')
            frame = frame.loc[(frame.index >= grid[0]) & (frame.index < grid[-1] + pd.Timedelta(10, unit='min'))]
            regular = frame.reindex(grid)
            prices = regular[PRICE_COLUMNS]
            numeric_valid = np.isfinite(prices).all(axis=1) & prices[['Open','High','Low','Close']].gt(0).all(axis=1) & prices.Volume.ge(0)
            valid = numeric_valid & prices.High.ge(prices[['Open','Low','Close']].max(axis=1)) & prices.Low.le(prices[['Open','High','Close']].min(axis=1))
            priced_invalid = ~valid & prices[['Open','High','Low','Close']].notna().any(axis=1)
            for ts, values in prices.loc[priced_invalid].iterrows():
                writer.writerow([ticker, ts.isoformat(), *values.tolist()])
            coverage += valid.to_numpy(dtype=np.int32)
            if ticker == '1306.T':
                reference_valid = valid.to_numpy()
            lengths = valid.groupby((~valid).cumsum()).sum()
            morning = regular.loc[regular.index.strftime('%H:%M') == '09:25']
            part = valid.loc[valid.index.tz_localize(None).normalize().isin(evaluation)]
            assets.append(dict(ticker=ticker, asset_class=asset.asset_class, status='observed',
                valid_bars=int(valid.sum()), evaluation_valid_bars=int(part.sum()), missing_or_invalid_bars=int((~valid).sum()),
                priced_invalid_bars=int(priced_invalid.sum()), zero_volume_bars=int((valid & prices.Volume.eq(0)).sum()),
                maximum_contiguous_valid_bars=int(lengths.max()), morning_terminal_missing=int(morning.Close.isna().sum())))
            target = prepared / f'{ticker}-5m.csv'
            frame.to_csv(target, index_label='Timestamp', float_format='%.17g')
            hashes[target.relative_to(root).as_posix()] = digest(target)
            if record['1d']['status'] == 'saved':
                daily = pd.read_csv(root / record['1d']['file'], index_col=0, parse_dates=True, float_precision='round_trip')
                daily.index = pd.to_datetime(daily.index, utc=True).tz_convert('Asia/Tokyo').tz_localize(None).normalize()
                daily = daily.reindex(days)
                for day, row in daily.iterrows():
                    bars = regular.loc[regular.index.date == day.date()]
                    daily_checks.append(dict(ticker=ticker, Date=day.date().isoformat(), daily_close=row.Close,
                        daily_close_valid=bool(pd.notna(row.Close) and np.isfinite(row.Close) and row.Close > 0 and row.Volume > 0),
                        regular_high=bars.High.max(), regular_low=bars.Low.min(), regular_volume=bars.Volume.sum(),
                        daily_high=row.High, daily_low=row.Low, daily_volume=row.Volume))
                path = prepared / f'{ticker}-1d.csv'
                daily.to_csv(path, index_label='Date', float_format='%.17g')
                hashes[path.relative_to(root).as_posix()] = digest(path)
            if number % 100 == 0:
                print(f'品質監査 {number}/{len(universe)}', flush=True)
    table = pd.DataFrame(assets)
    table.to_csv(output / 'asset_quality.csv', index=False)
    pd.DataFrame(daily_checks).to_csv(output / 'daily_reconciliation.csv', index=False)
    pd.DataFrame(failures, columns=['ticker','interval','reason']).to_csv(output / 'acquisition_failures.csv', index=False)
    pd.DataFrame(dict(Timestamp=grid, observed_assets=coverage, reference_valid=reference_valid)).to_csv(output / 'time_coverage.csv', index=False)
    state = dict(status='prepared_pending_main_run_approval', requested_assets=len(universe),
        observed_assets=int(table.status.eq('observed').sum()), failed_intervals=len(failures),
        priced_invalid_bars=int(table.get('priced_invalid_bars', pd.Series(dtype=float)).sum()),
        all_market_missing_bars=int((coverage == 0).sum()), rs_missing_bars=int((~reference_valid).sum()),
        preparation_start=str(days[0].date()), evaluation_start=str(evaluation[0].date()),
        evaluation_end=str(evaluation[-1].date()), evaluation_sessions=len(evaluation),
        planned_cases=560, commission=0, slippage=.0005,
        limitations=['固定した現在上場一覧の生存者・選択バイアス','取得不能・欠損・価格異常の採否は本試算前に確認','欠損で指標状態を再準備','保有中の欠損を含む成績は参考値','無料Yahooの短期5分足・同一足内の順序と終端価格の近似'])
    write_json(root / 'readiness.json', state)
    hashes.update({p.relative_to(root).as_posix(): digest(p) for p in output.iterdir() if p.is_file()})
    write_json(root / 'input-manifest.json', dict(plan_sha256=digest(root / 'plan.json'),
        universe_sha256=digest(root / 'universe.csv'), sessions_sha256=digest(root / 'sessions.csv'), file_hashes=hashes))
    lines = ['# 全銘柄5分足の取得・品質監査・入力準備', '',
        f'普通株3,686・ETF453の計{len(universe):,}銘柄を取得対象に固定した。観測できた5分足は{state["observed_assets"]:,}銘柄。取得不能・エラー区間は{len(failures):,}件。', '',
        f'共通準備は{state["preparation_start"]}から5営業日。評価候補は{state["evaluation_start"]}〜{state["evaluation_end"]}の{len(evaluation)}営業日。前回の終了日を揃え、取得可能範囲の開始日を全対象で統一した。', '',
        f'有値の価格等不整合は{state["priced_invalid_bars"]:,}足。全市場共通の欠損は{state["all_market_missing_bars"]}足、RS参照の欠損は{state["rs_missing_bars"]}足。', '',
        'Yahoo応答原本と既存21銘柄の固定原本を保存し、取得元・時刻・要求期間・企業行動・ハッシュを記録した。prepared-01の5分足は要求期間で切り出した原価格を保持する。価格補正と取得不能銘柄の除外は未適用。', '',
        'asset_quality.csvに銘柄別の欠損・出来高0・最長連続有効本数、daily_reconciliation.csvに日足価格と分足の高安・出来高、time_coverage.csvに共通欠損、invalid_bars.csvに有値の異常、acquisition_failures.csvに取得失敗を保存した。', '',
        '普通株とETFは独立した初期1,000万円。手数料0%・成行スリッページ0.05%、費用込み10万円購入枠、仮想端数株、通常版と9:30手仕舞い版で計560条件を予定する。開始前に対象・期間・異常と欠損の扱いを提示して本試算の承認を得る。', '',
        '原本時刻は既存1分足照合で確認した開始時刻ラベルを継承する。銘柄拡大後も指標準備不足が生じるため、各入口の判定可能件数を本試算に併記する。']
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(state, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    root = Path(args.root)
    guard = acquire_price_lock(root / 'collector.lock')
    try:
        if args.audit_only or collect(root):
            audit(root)
    finally:
        release_price_lock(guard)
