"""東証の取引日の朝に、前営業日の買いシグナルを表示する。"""

from collections.abc import Callable, Mapping
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from .linda_versions import ANTI_310
from .screening_workspace import NAMES, SearchSettings, decision_date, scan_catalog, sessions, valid_prices


REQUIRED_PRICE_COLUMNS = {'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'}
STATUS_LABELS = {
    'closed': '東証の休場日です。',
    'missing': '判定日に使えるデータが揃っていません。',
    'stale': '保存された日足が判定日より古い銘柄があります。',
    'partial': '一部の銘柄を判定できませんでした。',
    'ready': '選択した範囲の判定が完了しました。',
}


def _japan_time(run_at):
    timestamp = pd.Timestamp(run_at)
    if pd.isna(timestamp):
        raise ValueError('プレビューの実行日時を指定してください')
    if timestamp.tzinfo is None:
        return timestamp.tz_localize('Asia/Tokyo')
    return timestamp.tz_convert('Asia/Tokyo')


def morning_decision_date(run_at):
    now = _japan_time(run_at)
    today = now.date()
    if sessions(today, today).empty:
        return None
    return decision_date(today, use_today=False, now=now)


def default_morning_settings():
    return SearchSettings(strategies=[ANTI_310])


def _price_issue(frame, asof):
    if frame is None or frame.empty:
        return 'missing', '保存済みの日足がありません', None
    if asof not in frame.index:
        earlier = frame.index[frame.index < asof]
        if len(earlier):
            return 'stale', '判定日の日足が保存されていません', earlier.max().date().isoformat()
        return 'missing', '判定日までの日足が保存されていません', None

    last_date = asof.date().isoformat()
    if not REQUIRED_PRICE_COLUMNS.issubset(frame.columns):
        return 'unavailable', '日足の必須項目が不足しています', last_date
    current = frame.loc[[asof]]
    if len(current) != 1 or not valid_prices(current).iloc[0]:
        return 'unavailable', '判定日の株価・出来高を確認できません', last_date
    row = current.iloc[0]
    if row['Volume'] == 0:
        return 'unavailable', '判定日の出来高が0のため取引状態を確認待ち', last_date
    if not np.isfinite(row['Adj Close']) or row['Adj Close'] <= 0:
        return 'unavailable', '判定日の有効な調整終値を確認できません', last_date
    return None


def build_morning_preview(
    catalog: pd.DataFrame,
    prices: Mapping[str, pd.DataFrame] | Callable[[pd.Timestamp], Mapping[str, pd.DataFrame]],
    run_at,
    settings: SearchSettings | None = None,
    *,
    max_hits: int = 20,
) -> dict:
    """指定日の朝の判定と、判定日の価格を確認できなかった銘柄を返す。"""
    if not isinstance(max_hits, int) or isinstance(max_hits, bool) or max_hits < 1:
        raise ValueError('表示上限には1以上の整数を指定してください')
    settings = default_morning_settings() if settings is None else settings
    now = _japan_time(run_at)
    asof = morning_decision_date(now)
    counts = dict(scope=len(catalog), not_yet_listed=0, assessed=0, entry_evaluated=0, filtered_out=0,
                  missing=0, stale=0, unavailable=0, hits=0)
    preview = dict(status='closed', run_at=now.isoformat(), evaluation_date=None, delivery_key=None,
                   settings=asdict(settings), counts=counts, hits=[], unavailable=[],
                   hits_omitted=0, unavailable_omitted=0)
    if asof is None:
        return preview

    evaluation_date = asof.date().isoformat()
    if not catalog.empty and catalog['ticker'].duplicated().any():
        raise ValueError('検索対象に銘柄コードの重複があります')
    scope_codes = [] if catalog.empty else sorted(catalog['ticker'].tolist())
    identity = dict(evaluation_date=evaluation_date, settings=preview['settings'], scope=scope_codes)
    encoded = json.dumps(identity, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8')
    preview.update(status='missing', evaluation_date=evaluation_date,
                   delivery_key=sha256(encoded).hexdigest())

    eligible = catalog
    if 'market_start_date' in catalog.columns:
        market_start = pd.to_datetime(catalog['market_start_date'], errors='raise')
        eligible = catalog.loc[~market_start.gt(asof)]
        counts['not_yet_listed'] = len(catalog) - len(eligible)
    if eligible.empty:
        return preview

    available_prices = prices(asof) if callable(prices) else prices
    usable_prices = {}
    unavailable = []
    for ticker in eligible['ticker']:
        frame = available_prices.get(ticker)
        issue = _price_issue(frame, asof)
        if issue is None:
            usable_prices[ticker] = frame
            continue
        coverage, reason, latest_date = issue
        if coverage in ('missing', 'stale'):
            counts[coverage] += 1
        unavailable.append(dict(ticker=ticker, reason=reason, coverage=coverage, latest_date=latest_date))

    # ミネルヴィニ派生版は対象一覧の外からもRS参照を読み込める。
    if '1306.T' not in usable_prices:
        reference = available_prices.get('1306.T')
        if _price_issue(reference, asof) is None:
            usable_prices['1306.T'] = reference

    usable = eligible.loc[eligible['ticker'].isin(usable_prices)]
    hits, unknown = [], []
    if not usable.empty:
        results, _ = scan_catalog(usable, usable_prices, asof, settings)
        hits = results.loc[results['state'].eq('成立'), ['ticker', 'name', 'close', 'turnover']]
        unknown = results.loc[results['state'].eq('判定不可'), ['ticker', 'reason']]
        counts['filtered_out'] = int(results['state'].eq('対象外').sum())
        unavailable.extend(dict(ticker=row.ticker, reason=row.reason, coverage='unavailable',
                                latest_date=evaluation_date) for row in unknown.itertuples(index=False))
        preview['hits'] = json.loads(hits.head(max_hits).to_json(orient='records', double_precision=15))

    counts.update(assessed=len(usable) - len(unknown), unavailable=len(unavailable), hits=len(hits))
    counts['entry_evaluated'] = counts['assessed'] - counts['filtered_out']
    preview['unavailable'] = sorted(unavailable, key=lambda row: row['ticker'])[:max_hits]
    preview['hits_omitted'] = len(hits) - len(preview['hits'])
    preview['unavailable_omitted'] = len(unavailable) - len(preview['unavailable'])
    if not unavailable:
        preview['status'] = 'ready'
    elif counts['assessed']:
        preview['status'] = 'partial'
    elif counts['stale'] and counts['stale'] + counts['missing'] == len(eligible):
        preview['status'] = 'stale'
    return preview


def format_morning_preview(preview: dict) -> str:
    """朝の検索結果を手元で確認できる短い日本語に整える。"""
    status = preview['status']
    lines = ['朝の買いシグナル', STATUS_LABELS[status]]
    if status == 'closed':
        return '\n'.join(lines)

    counts = preview['counts']
    settings = preview['settings']
    strategy_names = f" {settings['combination']} ".join(NAMES[key] for key in settings['strategies'])
    lines.extend([
        f"判定日 {preview['evaluation_date']}（保存済み日足）",
        f"検索条件 {strategy_names}",
        f"対象 {counts['scope']:,}銘柄・買い条件を判定 {counts['entry_evaluated']:,}銘柄"
        f"・絞り込み対象外 {counts['filtered_out']:,}銘柄"
        f"・判定不可 {counts['unavailable']:,}銘柄",
    ])
    if counts['not_yet_listed']:
        lines.append(f"判定日より後に上場 {counts['not_yet_listed']:,}銘柄")
    if status == 'ready' or counts['hits']:
        label = '買いシグナル' if status == 'ready' else '確認できた買いシグナル（暫定）'
        lines.append(f"{label} {counts['hits']:,}件")
    for hit in preview['hits']:
        lines.append(f"- {hit['ticker']} {hit['name']}　終値 {hit['close']:,.2f}円")
    if preview['hits_omitted']:
        lines.append(f"ほか {preview['hits_omitted']:,}件")
    for row in preview['unavailable']:
        date_note = f"（最新保存日 {row['latest_date']}）" if row['latest_date'] else ''
        lines.append(f"- {row['ticker']}　{row['reason']}{date_note}")
    if preview['unavailable_omitted']:
        lines.append(f"ほか {preview['unavailable_omitted']:,}銘柄が判定不可")
    return '\n'.join(lines)
