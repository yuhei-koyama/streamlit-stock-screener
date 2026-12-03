"""公式開示の照合済みの値と、既存の日足判定を使うローカル試作。"""

from bisect import bisect_right
from collections import Counter
import csv
from datetime import date, time
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_after_tax_search import read_pickle
from stock_screener.earnings_revision_filter import ForecastRevision, assess_revision
from stock_screener.exploratory_data import digest
from stock_screener.linda_versions import ANTI_310
from stock_screener.screening_workspace import combine_states


OUTPUT = ROOT / 'artifacts/earnings-revision-screener-20261127-01'
PREVIOUS = ROOT / 'artifacts/earnings-revision-feasibility-20261125-01/disclosure-samples.json'
SIGNALS = ROOT / 'artifacts/signal-quality-diagnosis-20261121-02'
ANTI_CACHE = ROOT / 'artifacts/after-tax-strategy-search-20261115-01/cache' / f'baseline-2019_2025-{ANTI_310}.pickle'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csv_column(path, column):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return [row[column] for row in csv.DictReader(handle)]


def replay(source, study, sessions, positions, anti, baseline, minimum, max_age):
    ticker, published = source['ticker'], date.fromisoformat(source['disclosure_date'])
    before, after = source['prior_operating_profit'], source['current_operating_profit']
    if any(value is not None and type(value) is not int for value in (before, after)):
        raise ValueError(f'入力単位は百万円の整数です: {ticker}')
    if not source['current_source'] or (before is not None and not source['prior_source']):
        raise ValueError(f'予想値の出典が不足: {ticker}')
    if before is not None and date.fromisoformat(source['prior_forecast_observed_date']) >= published:
        raise ValueError(f'前回予想の公表日が今回より前ではありません: {ticker}')
    if source['disclosure_time'] is not None:
        time.fromisoformat(source['disclosure_time'])
        if not source['disclosure_time_source']:
            raise ValueError(f'開示時刻の出典が不足: {ticker}')

    start = bisect_right(sessions, published)
    if not 0 < start or start + max_age + 1 >= len(sessions):
        raise ValueError(f'利用前と期間満了の比較に必要な営業日が不足: {ticker}')
    first_day = sessions[start]
    if 'next_exchange_session' in source and source['next_exchange_session'] != first_day.isoformat():
        raise ValueError(f'前回確認済みの翌営業日と不一致: {ticker}')
    period = (date.fromisoformat(source['fiscal_year_start']), date.fromisoformat(source['fiscal_year_end']))
    prior_period = period if before is not None else None
    pair = ForecastRevision(published, first_day, period, prior_period, before, after)
    ratio = None if before is None or before <= 0 or after is None else Fraction(after - before, before)
    if source.get('revision_percent') is not None and (
        ratio is None or abs(source['revision_percent'] - float(ratio * 100)) > 1e-10
    ):
        raise ValueError(f'前回照合済みの割合と一致しません: {ticker}')

    anti = anti.reindex(pd.DatetimeIndex(sessions))
    window = sessions[start:start + max_age + 1]
    audit = []
    for index in range(start - 1, start + max_age + 2):
        day = sessions[index]
        decision = assess_revision([pair], day, positions, minimum_percent=minimum, max_age=max_age)
        ready, buy_signal = anti.loc[pd.Timestamp(day), ['ready', 'buy_signal']]
        chart = bool(buy_signal) if pd.notna(ready) and bool(ready) and pd.notna(buy_signal) else None
        combined = combine_states([decision.passes, chart], 'AND')

        if day < first_day or before is None or after is None:
            expected = None
        else:
            expected = ratio is not None and ratio >= Fraction(minimum, 100) and day in window
        expected_chart = bool(baseline[index])
        independent = (False if expected is False or chart is False else
                       expected_chart if expected is True and chart is not None else None)
        if (decision.passes is not expected or (chart is True) != expected_chart
                or combined is not independent):
            raise ValueError(f'独立照合不一致: {ticker} {day}')
        audit.append(dict(study=study, ticker=ticker, date=day.isoformat(),
                          earnings_filter=decision.passes, earnings_reason=decision.reason,
                          business_days_since_available=decision.age_sessions,
                          revision_percent=decision.revision_percent, anti_310=chart, combined=combined))
    return audit


def summarize(sources, daily):
    starts = [row for row in daily if row['business_days_since_available'] == 0]
    return dict(
        disclosures=len(sources),
        filing_times_confirmed=sum(row['disclosure_time'] is not None for row in sources),
        current_forecasts_confirmed=sum(row['current_operating_profit'] is not None for row in sources),
        same_period_forecast_pairs=sum(row['prior_operating_profit'] is not None
                                       and row['current_operating_profit'] is not None for row in sources),
        passes_at_start=[row['ticker'] for row in starts if row['earnings_filter'] is True],
        first_day_reasons=dict(Counter(row['earnings_reason'] for row in starts)),
        tested_company_days=len(daily),
        earnings_only_company_days=sum(row['earnings_filter'] is True for row in daily),
        combined_company_days=sum(row['combined'] is True for row in daily),
        combined_matches=[dict(ticker=row['ticker'], date=row['date']) for row in daily if row['combined'] is True],
        anti_unavailable_days=sum(row['anti_310'] is None for row in daily),
    )


def main():
    scope_path = OUTPUT / 'scope.json'
    quarter_path = OUTPUT / 'quarter-disclosures.json'
    scope = read_json(scope_path)
    histories = {'previous_examples': read_json(PREVIOUS)['samples'], 'quarter': read_json(quarter_path)}
    quarter = histories['quarter']
    if len(quarter) != 20 or {row['ticker'] for row in quarter} != set(scope['cohort']):
        raise ValueError('先に固定した20銘柄と開示一覧が不一致')
    if any(not scope['quarter_start'] <= row['disclosure_date'] <= scope['quarter_end'] for row in quarter):
        raise ValueError('指定四半期と開示一覧が不一致')

    days_path, tickers_path, settings_path = (SIGNALS / name for name in ('days.csv', 'tickers.csv', 'settings.csv'))
    mask_path = SIGNALS / 'arrays/masks.npy'
    marker = SIGNALS / 'arrays/completed.json'
    preparation = SIGNALS / 'preparation.json'
    identities = read_json(marker)
    prepared_inputs = read_json(preparation)['hashes']
    if (digest(preparation) != identities['preparation_sha256']
            or digest(mask_path) != identities['hashes'][mask_path.name]
            or any(digest(path) != prepared_inputs[path.name] for path in (days_path, tickers_path, settings_path))):
        raise ValueError('既存シグナル配列の同一性を確認できません')
    sessions = [date.fromisoformat(day) for day in csv_column(days_path, 'date')]
    positions = {day: index for index, day in enumerate(sessions)}
    if sessions != sorted(positions):
        raise ValueError('既存営業日が重複または日付順でありません')
    tickers = csv_column(tickers_path, 'ticker')
    ticker_positions = {ticker: index for index, ticker in enumerate(tickers)}
    strategies = csv_column(settings_path, 'setting_id')
    strategy_index = strategies.index(ANTI_310)
    baseline = np.load(mask_path, mmap_mode='r', allow_pickle=False)
    if len(tickers) != len(ticker_positions) or baseline.shape != (len(tickers), len(strategies), len(sessions)):
        raise ValueError('既存シグナルの日付・銘柄・設定の次元が不一致')
    anti_cache = read_pickle(ANTI_CACHE)

    all_daily, summary = [], {}
    for study, sources in histories.items():
        daily = []
        for source in sources:
            ticker = source['ticker']
            daily.extend(replay(source, study, sessions, positions, anti_cache[ticker],
                                baseline[ticker_positions[ticker], strategy_index],
                                scope['minimum_revision_percent'], scope['max_session_age']))
        summary[study] = summarize(sources, daily)
        all_daily.extend(daily)

    write_json(OUTPUT / 'daily-screen.json', all_daily)
    inputs = [scope_path, quarter_path, PREVIOUS, days_path, tickers_path, settings_path, preparation, marker,
              mask_path, ANTI_CACHE.with_suffix('.json')]
    code = [Path(__file__), ROOT / 'stock_screener/earnings_revision_filter.py',
            ROOT / 'stock_screener/screening_workspace.py', ROOT / 'tests/test_earnings_revision_filter.py']
    write_json(OUTPUT / 'screen-summary.json', dict(
        status='completed_and_checked',
        studies=summary,
        independent_company_day_checks=len(all_daily),
        price_signal_source_sha256=read_json(ANTI_CACHE.with_suffix('.json'))['sha256'],
        input_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in inputs},
        code_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in code},
    ))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
