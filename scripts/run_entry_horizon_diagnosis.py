#!/usr/bin/env python3
"""承認済み6入口の買い候補と実購入を、固定期限で追跡する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.run_after_tax_search import read_pickle, DATA
from scripts.run_finite_capital_backtest import write_json
from stock_screener.entry_exit_diagnosis import tradable_days
from stock_screener.exploratory_data import digest
from stock_screener.strategy_search import ENTRIES, ENTRY_NAMES, SearchSetting, basic_settings, search_flags
from stock_screener.trading_calendar import validate_execution_calendar

SOURCE = REPO / 'artifacts/after-tax-strategy-search-20261115-01'
HORIZONS = (21, 63, 126, 252)
SLIPPAGE = .0005


def horizon_outcomes(frame, days, nav, horizon):
    """購入日を0とする期限終値評価。途中欠損は端点評価と分離する。"""
    if type(horizon) is not int or horizon < 1:
        raise ValueError('期限は正の営業日数が必要です')
    prices = frame.reindex(days)
    length = horizon + 1
    opening = prices.Open.shift(-1)
    entry_close = prices.Close.shift(-1)
    end = prices.Close.shift(-length)
    sufficient = np.arange(len(days)) + length < len(days)
    buyable = tradable_days(prices, 'CanBuy').shift(-1, fill_value=False)
    sellable = tradable_days(prices, 'CanSell').shift(-length, fill_value=False)
    valid = sufficient & buyable & sellable
    missing = ~prices[['Open', 'High', 'Low', 'Close', 'Volume']].notna().all(axis=1)
    missing_count = missing.rolling(length).sum().shift(-length)
    zero_count = prices.Volume.eq(0).rolling(length).sum().shift(-length)
    path_valid = sufficient & missing_count.eq(0) & zero_count.eq(0)
    fund = nav.reindex(days)
    if fund.isna().any():
        raise ValueError('比較期間のオルカン基準価額が欠損しています')
    benchmark = fund.shift(-length) / fund.shift(-1) - 1
    returned = end * (1 - SLIPPAGE) / (opening * (1 + SLIPPAGE)) - 1
    aligned = end * (1 - SLIPPAGE) / (entry_close * (1 + SLIPPAGE)) - 1
    status = pd.Series('valid', index=days)
    status.loc[~sellable] = 'exit_not_tradable'
    status.loc[~buyable] = 'entry_not_tradable'
    status.loc[~sufficient] = 'insufficient_future'
    dates = pd.Series(days, index=days)
    return pd.DataFrame(dict(signal_date=days, entry_date=dates.shift(-1).to_numpy(),
        horizon=horizon, horizon_date=dates.shift(-length).to_numpy(),
        entry_open=opening, entry_close=entry_close, horizon_close=end,
        gross_return=end / opening - 1, net_return=returned,
        all_country_return=benchmark, excess_return=returned - benchmark,
        close_aligned_return=aligned, close_aligned_excess=aligned - benchmark,
        return_valid=valid, status=status, path_valid=path_valid,
        path_missing_rows=missing_count, path_zero_volume_rows=zero_count,
        mfe=(prices.High.rolling(length).max().shift(-length) / (opening * (1 + SLIPPAGE)) - 1).clip(lower=0),
        mae=(prices.Low.rolling(length).min().shift(-length) / (opening * (1 + SLIPPAGE)) - 1).clip(upper=0)
        ), index=days)


def verify_rows(rows, frames, days, nav):
    """シフト計算と独立した日付添字の直接参照で保存値を照合する。"""
    checked = 0
    for ticker, group in rows.groupby('ticker', sort=False):
        prices = frames[ticker].reindex(days)
        signals = days.get_indexer(pd.to_datetime(group.signal_date))
        entry = signals + 1
        end = entry + group.horizon.to_numpy(int)
        sufficient = end < len(days)
        expected_dates = np.full(len(group), np.datetime64('NaT'), dtype='datetime64[ns]')
        expected_dates[sufficient] = days.to_numpy()[end[sufficient]]
        observed_dates = pd.to_datetime(group.horizon_date).to_numpy(dtype='datetime64[ns]')
        if not np.array_equal(np.isnat(observed_dates), np.isnat(expected_dates)):
            raise ArithmeticError('期限日付の欠損区分が不一致です')
        if not np.array_equal(observed_dates[sufficient], expected_dates[sufficient]):
            raise ArithmeticError('期限日付が不一致です')
        valid = group.return_valid.to_numpy(bool)
        expected_valid = np.zeros(len(group), dtype=bool)
        values = prices[['Open', 'High', 'Low', 'Close', 'Volume']].to_numpy(float)
        eligible = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
        indices = np.flatnonzero(sufficient)
        expected_valid[indices] = eligible[entry[indices]] & eligible[end[indices]]
        if 'CanBuy' in prices:
            expected_valid[indices] &= prices.CanBuy.fillna(False).to_numpy(bool)[entry[indices]]
        if 'CanSell' in prices:
            expected_valid[indices] &= prices.CanSell.fillna(False).to_numpy(bool)[end[indices]]
        np.testing.assert_array_equal(valid, expected_valid)
        if valid.any():
            opening = prices.Open.to_numpy(float)[entry[valid]]
            closing = prices.Close.to_numpy(float)[end[valid]]
            fund = nav.reindex(days).to_numpy(float)
            expected_return = closing * (1 - SLIPPAGE) / (opening * (1 + SLIPPAGE)) - 1
            expected_fund = fund[end[valid]] / fund[entry[valid]] - 1
            np.testing.assert_allclose(group.net_return.to_numpy(float)[valid], expected_return, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(group.all_country_return.to_numpy(float)[valid], expected_fund, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(group.excess_return.to_numpy(float)[valid], expected_return - expected_fund,
                                       rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(group.close_aligned_return.to_numpy(float)[valid],
                closing * (1 - SLIPPAGE) / (prices.Close.to_numpy(float)[entry[valid]] * (1 + SLIPPAGE)) - 1,
                rtol=1e-12, atol=1e-12)
            for index in np.flatnonzero(valid & group.path_valid.to_numpy(bool))[:3]:
                window = values[entry[index]:end[index] + 1]
                expected_mfe = max(window[:, 1].max() / (values[entry[index], 0] * (1 + SLIPPAGE)) - 1, 0)
                expected_mae = min(window[:, 2].min() / (values[entry[index], 0] * (1 + SLIPPAGE)) - 1, 0)
                np.testing.assert_allclose([group.mfe.iloc[index], group.mae.iloc[index]],
                                           [expected_mfe, expected_mae], rtol=1e-12, atol=1e-12)
        checked += len(group)
    return checked


def summarize_rows(rows, entry, market, sample, cohort, case_id=None):
    records = []
    for horizon, group in rows.groupby('horizon'):
        valid = group[group.return_valid]
        if cohort == 'common_all_horizons':
            valid = valid[valid.common_all_horizons]
        day_means = valid.groupby('entry_date').excess_return.mean()
        records.append(dict(entry=entry, market_filter=market, sample=sample, cohort=cohort,
            case_id=case_id, horizon=int(horizon), candidates=len(group), valid=len(valid),
            insufficient_future=int(group.status.eq('insufficient_future').sum()),
            entry_not_tradable=int(group.status.eq('entry_not_tradable').sum()),
            exit_not_tradable=int(group.status.eq('exit_not_tradable').sum()),
            missing_path_but_endpoint_valid=int((valid.path_missing_rows.gt(0)).sum()),
            tickers=valid.ticker.nunique(), entry_dates=valid.entry_date.nunique(),
            mean_return=valid.net_return.mean(), mean_all_country=valid.all_country_return.mean(),
            mean_excess=valid.excess_return.mean(), median_excess=valid.excess_return.median(),
            excess_positive_rate=valid.excess_return.gt(0).mean(),
            mean_close_aligned_excess=valid.close_aligned_excess.mean(),
            day_balanced_excess=day_means.mean(),
            mean_mfe_complete_path=valid.loc[valid.path_valid, 'mfe'].mean(),
            mean_mae_complete_path=valid.loc[valid.path_valid, 'mae'].mean()))
    return records


def actual_entries():
    quality = pd.read_csv(SOURCE / 'analysis/all_conditions.csv').set_index(['period', 'setting_id'])
    rows, proofs = [], {}
    for setting in basic_settings():
        case = SOURCE / 'cases/2019_2025' / setting.id
        completion = json.loads((case / 'completed.json').read_text(encoding='utf-8'))
        for name, expected in completion['hashes'].items():
            if digest(case / name) != expected:
                raise ValueError('元の実購入原票が不一致です')
        proofs[setting.id] = digest(case / 'completed.json')
        closed = pd.read_csv(case / 'trades.csv', parse_dates=['signal_date', 'entry_date', 'exit_date'],
                             float_precision='round_trip')
        opened = pd.read_csv(case / 'positions.csv', parse_dates=['signal_date', 'entry_date'],
                             float_precision='round_trip')
        opened['exit_date'] = pd.NaT
        opened['net_return'] = np.nan
        opened['exit_reason'] = 'open_at_source_end'
        columns = ['ticker', 'trade_id', 'signal_date', 'entry_date', 'entry_price', 'entry_cost',
                   'exit_date', 'exit_reason', 'net_return']
        frame = pd.concat([closed[columns], opened[columns]], ignore_index=True)
        frame = frame.rename(columns={'exit_date': 'original_exit_date', 'exit_reason': 'original_exit_reason',
                                       'net_return': 'original_return', 'entry_price': 'original_entry_price',
                                       'entry_date': 'original_entry_date'})
        frame['case_id'] = setting.id
        frame['entry'] = setting.entry
        frame['market_filter'] = setting.market_filter
        frame['slots'] = setting.slots
        frame['atr_multiple'] = setting.atr_multiple
        frame['original_case_comparable'] = bool(quality.loc[('2019_2025', setting.id), 'comparable'])
        frame['event_id'] = frame.ticker + ':' + frame.signal_date.dt.strftime('%Y-%m-%d')
        rows.append(frame)
    result = pd.concat(rows, ignore_index=True)
    if result.duplicated(['case_id', 'event_id']).any():
        raise ValueError('元の購入が重複しています')
    return result, proofs


def identity(output):
    paths = [Path(__file__), REPO / 'tests/test_entry_horizon_diagnosis.py',
             REPO / 'docs/specs/entry-horizon-diagnosis-v1.md',
             *REPO.joinpath('stock_screener').glob('*.py'),
             REPO / 'scripts/run_after_tax_search.py', REPO / 'scripts/run_after_tax_preparation.py',
             REPO / 'scripts/run_finite_capital_backtest.py']
    return dict(code={p.relative_to(REPO).as_posix(): digest(p) for p in paths},
        approval=digest(output / 'approval.json'), source_run=digest(SOURCE / 'run.json'),
        source_completion=digest(SOURCE / 'completion.json'), source_input=digest(SOURCE / 'input-verification.json'),
        source_context=digest(SOURCE / 'cache/context-2019_2025.pickle'),
        source_prepared=digest(SOURCE / 'prepared.pickle'),
        settings=dict(horizons=HORIZONS, slippage=SLIPPAGE, commission=0, entry_day_zero=True,
                       endpoint='close', start='2019-01-04', end='2025-12-30'),
        runtime=dict(python=sys.version, pandas=pd.__version__, numpy=np.__version__))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    approval = json.loads((output / 'approval.json').read_text(encoding='utf-8'))
    if approval['status'] != 'approved':
        raise ValueError('診断の開始承認が必要です')
    current = json.loads(json.dumps(identity(output)))
    state_path = output / 'run.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['identity'] != current:
            raise ValueError('入力・コード・承認が不一致です。新しい作業先が必要です')
    else:
        state = dict(status='running', identity=current, started_at=pd.Timestamp.now(tz='UTC').isoformat())
        write_json(state_path, state)
        for name in current['code']:
            target = output / 'code' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, target)
    original = json.loads((SOURCE / 'run.json').read_text(encoding='utf-8'))
    for name, expected in original['identity']['code'].items():
        if digest(REPO / name) != expected:
            raise ValueError('元の戦略計算のコードが変更されています')
    proof = json.loads((SOURCE / 'input-verification.json').read_text(encoding='utf-8'))
    for name, expected in proof['prepared_hashes'].items():
        if digest(DATA / name) != expected:
            raise ValueError('元の採用価格が変更されています')
    execution, prices, turnover, calendar, nav, _ = read_pickle(SOURCE / 'prepared.pickle')
    validate_execution_calendar(execution, prices, calendar)
    context_execution, feature, market_pass, _, _, start, end, _ = read_pickle(SOURCE / 'cache/context-2019_2025.pickle')
    days = calendar[(calendar >= start) & (calendar <= end)]
    preparation_grid = next(iter(feature.values())).index
    excluded = [t for t in execution if t not in feature]
    for ticker in excluded:
        if turnover[ticker].reindex(preparation_grid).rolling(20).mean().loc[start:end].ge(1e9).any():
            raise ValueError('指標未作成銘柄に買い候補の可能性があります')
    purchases, source_proofs = actual_entries()
    purchases.to_csv(output / 'actual_entries.csv', index=False, float_format='%.17g')
    write_json(output / 'input-verification.json', dict(stocks=len(execution), feature_stocks=len(feature),
        never_liquid_stocks=len(excluded), source_cases=source_proofs, reused_features=True))
    del prices, turnover, context_execution
    summary, annual, case_summary, paired, checks = [], [], [], [], []
    candidate_count = 0
    for entry in ENTRIES:
        target = output / entry
        marker = target / 'completed.json'
        if marker.exists():
            saved = json.loads(marker.read_text(encoding='utf-8'))
            for name, expected in saved['hashes'].items():
                if digest(target / name) != expected:
                    raise ValueError('保存済み診断が不一致です')
            for name, destination in [('summary', summary), ('annual', annual), ('case_summary', case_summary),
                                      ('paired', paired), ('checks', checks)]:
                destination.extend(saved[name])
            candidate_count += saved['candidate_count']
            continue
        target.mkdir(exist_ok=True)
        triggers = []
        setting = SearchSetting(entry, False, 10, 2)
        for ticker, frame in feature.items():
            flags = search_flags(frame, setting, market_pass).reindex(days)
            choose = flags.buy_signal & flags.ready
            if entry.startswith('momentum'):
                # 入れ替え判定は月末。初日と最終日も元処理に合わせる。
                rebalance = np.r_[days[:-1].month != days[1:].month, True]
                rebalance[0] = True
                choose &= rebalance
            selected = flags.loc[choose, ['candidate_score', 'market_pass']].copy()
            selected['ticker'] = ticker
            selected['signal_date'] = selected.index
            triggers.append(selected)
        triggers = pd.concat(triggers, ignore_index=True)
        triggers = triggers.sort_values(['signal_date', 'candidate_score', 'ticker'], ascending=[True, False, True])
        triggers['candidate_rank'] = triggers.groupby('signal_date').cumcount() + 1
        triggers['event_id'] = triggers.ticker + ':' + triggers.signal_date.dt.strftime('%Y-%m-%d')
        bought = purchases[purchases.entry.eq(entry)]
        counts = bought.groupby('event_id').case_id.nunique()
        triggers['actual_case_count'] = triggers.event_id.map(counts).fillna(0).astype(int)
        if set(bought.event_id) - set(triggers.event_id):
            raise ArithmeticError('元の実購入が買い候補から再現できません')
        rows = []
        for ticker, group in triggers.groupby('ticker', sort=False):
            stock = execution[ticker]
            future = pd.concat([horizon_outcomes(stock, days, nav, h) for h in HORIZONS], ignore_index=True)
            part = group.merge(future, on='signal_date', how='left', validate='one_to_many')
            rows.append(part)
        outcomes = pd.concat(rows, ignore_index=True)
        valid_count = outcomes.groupby('event_id').return_valid.sum()
        outcomes['common_all_horizons'] = outcomes.event_id.map(valid_count).eq(len(HORIZONS))
        path = target / 'candidates.csv.gz'
        outcomes.to_csv(path, index=False, float_format='%.17g', compression={'method': 'gzip', 'compresslevel': 1})
        stored = pd.read_csv(path, parse_dates=['signal_date', 'entry_date', 'horizon_date'], float_precision='round_trip')
        verified = verify_rows(stored, execution, days, nav)
        local_summary, local_annual, local_cases, local_paired = [], [], [], []
        for market in (False, True):
            market_rows = stored[stored.market_pass] if market else stored
            views = {'all_candidates': market_rows}
            actual_ids = set(bought.loc[bought.market_filter.eq(market), 'event_id'])
            views['actual_unique_entries'] = market_rows[market_rows.event_id.isin(actual_ids)]
            if entry.startswith('momentum'):
                for limit in (10, 20):
                    views[f'ranked_{limit}_candidates'] = market_rows[market_rows.candidate_rank.le(limit)]
            for sample, sample_rows in views.items():
                for cohort in ('available_horizon', 'common_all_horizons'):
                    local_summary.extend(summarize_rows(sample_rows, entry, market, sample, cohort))
                    for year, group in sample_rows.groupby(sample_rows.entry_date.dt.year):
                        local_annual.extend([dict(entry_year=int(year), **record) for record in
                            summarize_rows(group, entry, market, sample, cohort)])
        for case_id, buys in bought.groupby('case_id'):
            if buys.market_filter.iloc[0] and not stored[stored.event_id.isin(buys.event_id)].market_pass.all():
                raise ArithmeticError('市場条件付きの元購入が再現できません')
            actual = buys.merge(stored.drop(columns=['ticker', 'signal_date']), on='event_id', validate='one_to_many')
            np.testing.assert_array_equal(actual.original_entry_date.to_numpy(dtype='datetime64[ns]'),
                actual.entry_date.to_numpy(dtype='datetime64[ns]'))
            np.testing.assert_allclose(actual.original_entry_price,
                actual.entry_open * (1 + SLIPPAGE), rtol=1e-12, atol=1e-10)
            actual['original_exited_by_horizon'] = (actual.original_exit_date.notna()
                & actual.original_exit_date.le(actual.horizon_date))
            actual['hold_minus_original_sale_return'] = (actual.net_return - actual.original_return).where(
                actual.original_exited_by_horizon & actual.return_valid)
            actual.to_csv(target / f'{case_id}.csv.gz', index=False, float_format='%.17g',
                          compression={'method': 'gzip', 'compresslevel': 1})
            for cohort in ('available_horizon', 'common_all_horizons'):
                local_cases.extend(summarize_rows(actual, entry, bool(buys.market_filter.iloc[0]),
                                                  'actual_case', cohort, case_id))
            for horizon, group in actual.groupby('horizon'):
                eligible = group[group.return_valid & group.original_exited_by_horizon]
                local_paired.append(dict(case_id=case_id, entry=entry, horizon=int(horizon),
                    count=len(eligible), mean_hold_return=eligible.net_return.mean(),
                    mean_original_sale_return=eligible.original_return.mean(),
                    mean_hold_improvement=eligible.hold_minus_original_sale_return.mean(),
                    hold_improvement_rate=eligible.hold_minus_original_sale_return.gt(0).mean(),
                    original_case_comparable=bool(buys.original_case_comparable.iloc[0])))
        local_checks = [dict(entry=entry, candidate_events=len(triggers), outcome_rows=len(stored),
            verified_rows=verified, actual_case_entries=len(bought), actual_keys_reproduced=True)]
        candidate_count += len(triggers)
        summary.extend(local_summary)
        annual.extend(local_annual)
        case_summary.extend(local_cases)
        paired.extend(local_paired)
        checks.extend(local_checks)
        serialized = {name: json.loads(pd.DataFrame(records).to_json(orient='records', double_precision=15))
            for name, records in [('summary', local_summary), ('annual', local_annual),
                                   ('case_summary', local_cases), ('paired', local_paired), ('checks', local_checks)]}
        write_json(marker, dict(candidate_count=len(triggers), **serialized,
            hashes={p.name: digest(p) for p in target.iterdir() if p.is_file() and p.name != 'completed.json'}))
        print(f'診断・保存 {entry} 候補{len(triggers):,} 明細{len(stored):,}', flush=True)
    for name, records in [('summary', summary), ('annual_summary', annual), ('actual_case_summary', case_summary),
                           ('original_exit_comparison', paired), ('verification', checks)]:
        pd.DataFrame(records).to_csv(output / f'{name}.csv', index=False, float_format='%.17g')
    state.update(status='completed', candidate_events=candidate_count, actual_case_entries=len(purchases),
                 finished_at=pd.Timestamp.now(tz='UTC').isoformat())
    write_json(state_path, state)
    report(output)


def report(output):
    summary = pd.read_csv(output / 'summary.csv')
    state = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    lines = ['# 6入口の固定期限診断', '',
        '2026年11月16日。新しい6入口の買い候補と、基本48設定の実購入を追跡した。', '',
        f'判定対象は普通株3,641銘柄、2019〜2025年。買い候補{state["candidate_events"]:,}件、'
        f'元の48設定の購入延べ{state["actual_case_entries"]:,}件。候補の翌営業日寄付から21・63・126・252営業日後の終値で評価した。', '',
        '## 同じ候補を4期限で追跡した平均超過率', '',
        '市場条件なし。4期限すべての購入・期限売却価格を確認できる共通標本。オルカンとの差をパーセントポイントで示す。', '',
        '|入口|21日後|63日後|126日後|252日後|共通候補数|',
        '|---|---:|---:|---:|---:|---:|']
    for entry in ENTRIES:
        group = summary[(summary.entry.eq(entry)) & ~summary.market_filter & summary['sample'].eq('all_candidates')
                        & summary.cohort.eq('common_all_horizons')].set_index('horizon')
        values = [f'{group.loc[h,"mean_excess"] * 100:+.2f}' if h in group.index and group.loc[h,'valid'] else '算出不可'
                  for h in HORIZONS]
        count = int(group.valid.iloc[0]) if len(group) else 0
        lines.append('|'+ENTRY_NAMES[entry]+'|'+'|'.join(values)+f'|{count:,}|')
    lines += ['', '## 標本と解釈', '',
        '全候補は資金・保有枠による見送り前の標本。上昇率方式は月末判定と初日判定で、全候補と上位10/20を分けている。実購入は元の設定別と、同じ購入を重複集計しない標本を併記した。', '',
        '収益率は売買費用控除後・税引前の独立取引評価。資金拘束、売却資金の再投資、年次課税による有限資金の成績は後続の検証事項。平均騰落率を年率やポートフォリオ資産増加へ換算しない。', '',
        '購入日を0とする取引営業日後の終値評価。オルカンは購入日と期限日の同日付基準価額を使用する。株の寄付との時刻差を確認するため、購入日終値を起点にした超過率も保存した。', '',
        '将来データ不足・購入不可・期限売却不可は理由を保存し、期限を移さない。途中欠損は固定保有の端点収益率と分けて記録し、最大順行・逆行幅は完全な価格窓で集計した。', '',
        '標本には反復シグナルと重なる保有期間があり、件数を独立した観測数として扱わない。判定日均等平均と年別成績を併記した。固定対象一覧による生存者バイアスと、調整価格への配当内包を引き継ぐ。', '',
        '元の出口との比較は、売却後の資金を現金で待機した場合の比較。再投資や課税による効果は別に確認する。', '',
        '## 保存先', '',
        '- summary.csvに期限別・共通標本・市場条件・購入標本の集計。',
        '- annual_summary.csvに年別、actual_case_summary.csvに48設定別、original_exit_comparison.csvに元の売却との比較。',
        '- 各入口フォルダーのcandidates.csv.gzに全候補、設定IDのcsv.gzに実購入の明細と除外理由。',
        '- actual_entries.csvに元の全購入、verification.csvに日付・価格・費用・オルカン値の直接照合。',
        '- code/とrun.jsonに計算コード・承認・入力の同一性。', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(output / 'completion.json', dict(status='completed',
        candidate_events=state['candidate_events'], actual_case_entries=state['actual_case_entries'],
        verified_rows=int(pd.read_csv(output / 'verification.csv').verified_rows.sum()),
        report_sha256=digest(output / 'REPORT.md'),
        hashes={p.name: digest(p) for p in output.iterdir() if p.is_file() and p.name != 'completion.json'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    run(parser.parse_args().output)
