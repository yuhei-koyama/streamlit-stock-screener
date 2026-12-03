"""固定13シグナルと同日類似銘柄20系列を、共通期限で集計する。"""
from pathlib import Path
import gc
import json
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_signal_quality_diagnosis import OUTPUT, BLOCKS, phase, write_json
from scripts.run_exit_ef_comparison import verify_files
from stock_screener.signal_quality_diagnosis import settings, HORIZONS, day_cells, choose_controls
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest


def matrices():
    proof = json.loads((OUTPUT / 'preparation.json').read_text(encoding='utf-8'))
    if proof['status'] != 'completed_and_checked':
        raise ValueError('全銘柄の入力準備が未完了')
    verify_files(OUTPUT, proof['hashes'])
    verify_files(ROOT, proof['identity']['inputs'])
    verify_files(ROOT, proof['identity']['code'])
    tickers = pd.read_csv(OUTPUT / 'tickers.csv').ticker.tolist()
    days = pd.DatetimeIndex(pd.read_csv(OUTPUT / 'days.csv', parse_dates=['date']).date)
    directory = OUTPUT / 'arrays'
    marker = directory / 'completed.json'
    if marker.exists():
        stored = json.loads(marker.read_text(encoding='utf-8'))
        if stored['preparation_sha256'] != digest(OUTPUT / 'preparation.json'):
            raise ValueError('配列の元入力が変化')
        verify_files(directory, stored['hashes'])
    else:
        directory.mkdir(exist_ok=True)
        n, d = len(tickers), len(days)
        shapes = dict(masks=((n, 13, d), bool), features=((n, d, 3), float),
                      outcomes=((n, 3, d, 3), float), quality=((n, 3, d), np.uint8),
                      feasible=((n, d), bool), quantity=((n, d), np.uint8), eligible=((n, d), bool))
        mapped = {name: np.lib.format.open_memmap(directory / (name + '.npy'), mode='w+', dtype=dtype, shape=shape)
                  for name, (shape, dtype) in shapes.items()}
        for path in sorted((OUTPUT / 'shards').glob('*.npz')):
            metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            lo, size = metadata['start'], metadata['count']
            with np.load(path) as block:
                for name, array in mapped.items():
                    array[lo:lo + size] = block[name]
        for array in mapped.values():
            array.flush()
        del mapped
        gc.collect()
        write_json(marker, dict(preparation_sha256=digest(OUTPUT / 'preparation.json'),
                               hashes={p.name: digest(p) for p in directory.glob('*.npy')}))
    return {p.stem: np.load(p, mmap_mode='r') for p in directory.glob('*.npy')}, tickers, days


def controls(arrays, tickers, days):
    marker = OUTPUT / 'control-selection.json'
    if marker.exists():
        stored = json.loads(marker.read_text(encoding='utf-8'))
        verify_files(OUTPUT, stored['hashes'])
        return pd.read_parquet(OUTPUT / 'events.parquet'), np.load(OUTPUT / 'control_indices.npy', mmap_mode='r')
    masks = arrays['masks']
    stock, session = np.where(masks.any(axis=1))
    membership = np.zeros(len(stock), np.uint16)
    for j in range(13):
        membership |= masks[stock, j, session].astype(np.uint16) << j
    events = pd.DataFrame(dict(event_id=np.arange(len(stock)), stock_index=stock, signal_session=session,
                               membership=membership, ticker=np.asarray(tickers)[stock], signal_date=days[session]))
    events['entry_date'] = pd.Series(days, index=np.arange(len(days))).reindex(session + 1).to_numpy()
    choices = np.lib.format.open_memmap(OUTPUT / 'control_indices.npy', mode='w+', dtype=np.int16, shape=(len(stock), 20))
    choices[:] = -1
    cells = np.lib.format.open_memmap(OUTPUT / 'matching_cells.npy', mode='w+', dtype=np.int16, shape=(len(tickers), len(days)))
    sizes = np.zeros(len(stock), np.int16)
    for i, date in enumerate(days):
        cell = day_cells(arrays['features'][:, i], arrays['eligible'][:, i])
        cells[:, i] = cell
        pools = {c: np.flatnonzero(cell == c) for c in np.unique(cell) if c >= 0}
        selected = np.flatnonzero(session == i)
        for event in selected:
            target = stock[event]
            c = cell[target]
            if c < 0:
                continue
            pool = pools[c]
            sizes[event] = len(pool) - 1
            choices[event] = choose_controls(pool, target, tickers[target], str(date.date()))
        if i % 200 == 0:
            print('同日相手の固定', i, '/', len(days), flush=True)
    choices.flush()
    cells.flush()
    events['comparison_pool_size'] = sizes
    events['matched'] = sizes > 0
    events.to_parquet(OUTPUT / 'events.parquet', index=False, compression='zstd')
    write_json(marker, dict(status='selected_without_future_outcomes', events=len(events), matched_events=int(events.matched.sum()),
                            seeds=20, hashes={name: digest(OUTPUT / name) for name in ['events.parquet', 'control_indices.npy', 'matching_cells.npy']}))
    return events, choices


def mean_days(frame, column):
    return float(frame.groupby('entry_date')[column].mean().mean()) if len(frame) else np.nan


def stats(frame):
    complete = frame[frame.path_valid]
    contribution = frame.groupby('ticker').net_return.sum().clip(lower=0).sort_values(ascending=False)
    return dict(valid=len(frame), tickers=frame.ticker.nunique(), entry_dates=frame.entry_date.nunique(),
                mean_return=frame.net_return.mean(), median_return=frame.net_return.median(),
                positive_rate=frame.net_return.gt(0).mean(), day_balanced_return=mean_days(frame, 'net_return'),
                mean_excess=frame.excess_all_country.mean(), day_balanced_excess=mean_days(frame, 'excess_all_country'),
                mean_excess_topix=frame.excess_topix.mean(), day_balanced_excess_topix=mean_days(frame, 'excess_topix'),
                mean_mae=complete.mae.mean(), mae_p05=complete.mae.quantile(.05), mean_mfe=complete.mfe.mean(),
                top5_positive_ticker_share=contribution.head(5).sum()/contribution.sum() if contribution.sum()>0 else np.nan,
                sum_positive_100k=frame.net_return.clip(lower=0).sum()*1e5,
                sum_negative_100k=frame.net_return.clip(upper=0).sum()*1e5)


def period_mask(frame, period):
    if period == 'all':
        return np.ones(len(frame), bool)
    lo, hi = BLOCKS[period]
    return frame.entry_date.between(lo, hi).to_numpy() & frame.horizon_date.le(hi).to_numpy()


def run():
    started = time.perf_counter()
    arrays, tickers, days = matrices()
    code = [Path(__file__), ROOT/'scripts/run_signal_quality_diagnosis.py', ROOT/'stock_screener/signal_quality_diagnosis.py',
            ROOT/'docs/specs/signal-quality-diagnosis-v1.md', ROOT/'tests/test_signal_quality_analysis.py']
    state = phase('analysis', [OUTPUT/'preparation.json', OUTPUT/'arrays/completed.json', OUTPUT/'approval.json'], code,
                  dict(settings=settings(), horizons=HORIZONS, seeds=list(range(20)), matching='当日3特徴の各5分位・自己除外・将来未参照', blocks=BLOCKS))
    if state['status'] == 'completed':
        verify_files(OUTPUT, state['hashes'])
        print('同一入力の集計は完了済み', flush=True)
        return
    events, choices = controls(arrays, tickers, days)
    stock = events.stock_index.to_numpy(int)
    session = events.signal_session.to_numpy(int)
    benchmarks = pd.read_csv(OUTPUT/'benchmarks.csv', index_col=0, float_precision='round_trip')
    summary, annual, matched, series, pairs, contributions = [], [], [], [], [], []
    membership = events.membership.to_numpy(np.uint16)
    base_index = [s['setting_id'] for s in settings()].index(ANTI_310)
    for hindex, horizon in enumerate(HORIZONS):
        frame = events.copy()
        frame['horizon'] = horizon
        frame['horizon_date'] = pd.Series(days, index=np.arange(len(days))).reindex(session + 1 + horizon).to_numpy()
        values = arrays['outcomes'][stock, hindex, session]
        for j, col in enumerate(['net_return', 'mae', 'mfe']):
            frame[col] = values[:, j]
        quality = arrays['quality'][stock, hindex, session]
        frame['return_valid'] = (quality & 1) > 0
        frame['path_valid'] = (quality & 2) > 0
        frame['purchase_feasible'] = arrays['feasible'][stock, session]
        frame['quantity'] = arrays['quantity'][stock, session]
        for col in ['all_country', 'topix']:
            b = benchmarks[col].to_numpy()
            future = np.full(len(days), np.nan)
            count = len(days)-horizon-1
            future[:count] = b[horizon+1:]/b[1:len(days)-horizon]-1
            frame[col+'_return'] = future[session]
            frame['excess_'+col] = frame.net_return-frame[col+'_return']
        frame.to_parquet(OUTPUT/f'event_outcomes_{horizon}.parquet', index=False, compression='zstd')
        safe = np.maximum(choices, 0)
        control_returns = arrays['outcomes'][safe, hindex, session[:, None], 0]
        control_mae = arrays['outcomes'][safe, hindex, session[:, None], 1]
        control_mfe = arrays['outcomes'][safe, hindex, session[:, None], 2]
        control_quality = arrays['quality'][safe, hindex, session[:, None]]
        control_feasible = arrays['feasible'][safe, session[:, None]]
        control_complete = (choices >= 0) & (control_quality == 3) & control_feasible
        target_complete = frame.return_valid.to_numpy() & frame.path_valid.to_numpy() & frame.purchase_feasible.to_numpy()
        for j, setting in enumerate(settings()):
            sid = setting['setting_id']
            selected = ((membership >> j) & 1).astype(bool)
            for period in ['all', *BLOCKS]:
                scope = period_mask(frame, period)
                for sample, valid in [('all_endpoint', frame.return_valid.to_numpy()), ('purchasable_complete_path', target_complete)]:
                    chosen = frame.loc[selected & scope & valid]
                    summary.append(dict(setting_id=sid, horizon=horizon, period=period, sample=sample,
                                        candidates=int((selected & scope).sum()), purchase_infeasible=int((selected & scope & ~frame.purchase_feasible.to_numpy()).sum()),
                                        insufficient_future=int((selected & frame.horizon_date.isna().to_numpy()).sum()) if period=='all' else 0, **stats(chosen)))
                for seed in range(20):
                    pair_mask = selected & scope & target_complete & control_complete[:, seed]
                    pair = frame.loc[pair_mask, ['entry_date', 'net_return', 'all_country_return', 'topix_return', 'mae', 'mfe']].copy()
                    pair['control_return'] = control_returns[pair_mask, seed]
                    pair['control_mae'] = control_mae[pair_mask, seed]
                    pair['control_mfe'] = control_mfe[pair_mask, seed]
                    pair['difference'] = pair.net_return - pair.control_return
                    pair['target_positive'] = pair.net_return.gt(0).astype(float)
                    pair['control_positive'] = pair.control_return.gt(0).astype(float)
                    pair['excess_fund'] = pair.net_return-pair.all_country_return
                    pair['excess_topix'] = pair.net_return-pair.topix_return
                    series.append(dict(setting_id=sid, horizon=horizon, period=period, seed=seed,
                                       pairs=len(pair), entry_dates=pair.entry_date.nunique(),
                                       target_return=mean_days(pair,'net_return'), control_return=mean_days(pair,'control_return'),
                                       excess_control=mean_days(pair,'difference'), excess_fund=mean_days(pair,'excess_fund'),
                                       excess_topix=mean_days(pair,'excess_topix'), target_mae=mean_days(pair,'mae'),
                                       control_mae=mean_days(pair,'control_mae'), target_mfe=mean_days(pair,'mfe'),
                                       control_mfe=mean_days(pair,'control_mfe'), target_positive_rate=mean_days(pair,'target_positive'),
                                       control_positive_rate=mean_days(pair,'control_positive')))
                local = pd.DataFrame(series[-20:])
                any_pair = selected & scope & target_complete & control_complete.any(axis=1)
                matched.append(dict(setting_id=sid, horizon=horizon, period=period,
                                    target_candidates=int((selected & scope & target_complete).sum()),
                                    paired_candidates=int(any_pair.sum()), entry_dates=frame.loc[any_pair,'entry_date'].nunique(),
                                    unmatched_features_or_pool=int((selected & scope & target_complete & ~events.matched.to_numpy()).sum()),
                                    matched_but_no_valid_future=int((selected & scope & target_complete & events.matched.to_numpy() & ~control_complete.any(axis=1)).sum()),
                                    valid_seeds=int(local.excess_control.notna().sum()), mean_seed_excess=local.excess_control.mean(),
                                    min_seed_excess=local.excess_control.min(), max_seed_excess=local.excess_control.max(),
                                    positive_seeds=int(local.excess_control.gt(0).sum()),
                                    mean_seed_target=local.target_return.mean(), mean_seed_control=local.control_return.mean(),
                                    mean_seed_excess_fund=local.excess_fund.mean(), mean_seed_excess_topix=local.excess_topix.mean(),
                                    mean_seed_target_mae=local.target_mae.mean(), mean_seed_control_mae=local.control_mae.mean(),
                                    mean_seed_target_mfe=local.target_mfe.mean(), mean_seed_control_mfe=local.control_mfe.mean(),
                                    mean_seed_target_positive_rate=local.target_positive_rate.mean(), mean_seed_control_positive_rate=local.control_positive_rate.mean()))
            main = frame.loc[selected & target_complete]
            for year in range(2019,2026):
                annual.append(dict(setting_id=sid, horizon=horizon, entry_year=year, **stats(main[main.entry_date.dt.year.eq(year)])))
            for ticker, group in main.groupby('ticker'):
                contributions.append(dict(setting_id=sid, horizon=horizon, ticker=ticker, count=len(group),
                                           mean_return=group.net_return.mean(), pnl_100k=group.net_return.sum()*1e5))
            if j >= 7:
                parent = ((membership >> base_index) & 1).astype(bool)
                for period in ['all', *BLOCKS]:
                    scope = period_mask(frame, period) & target_complete
                    for label, mask in [('common',selected & parent), ('new',selected & ~parent), ('omitted',parent & ~selected)]:
                        group = frame.loc[mask & scope]
                        pairs.append(dict(setting_id=sid, horizon=horizon, period=period, role=label,
                                          count=len(group), mean_return=group.net_return.mean(),
                                          positive_pnl_100k=group.net_return.clip(lower=0).sum()*1e5,
                                          negative_pnl_100k=group.net_return.clip(upper=0).sum()*1e5))
            print('診断集計',horizon,sid,flush=True)
        del frame, safe, control_returns, control_mae, control_mfe, control_quality, control_feasible, control_complete
        gc.collect()
    summary = pd.DataFrame(summary)
    matched = pd.DataFrame(matched)
    ranks = []
    for setting in settings():
        sid = setting['setting_id']
        blocks = matched[matched.setting_id.eq(sid)&matched.horizon.eq(63)&matched.period.ne('all')]
        overall = matched[matched.setting_id.eq(sid)&matched.horizon.eq(63)&matched.period.eq('all')].iloc[0]
        eligible = len(blocks)==3 and bool((blocks.paired_candidates.ge(30)&blocks.entry_dates.ge(20)&blocks.valid_seeds.eq(20)).all())
        original = summary[summary.setting_id.eq(sid)&summary.horizon.eq(63)&summary.period.eq('all')&summary['sample'].eq('purchasable_complete_path')].iloc[0]
        ranks.append(dict(**setting, eligible=eligible, worst_period_excess=blocks.mean_seed_excess.min() if eligible else np.nan,
                          overall_excess=overall.mean_seed_excess, positive_seeds=overall.positive_seeds,
                          paired_candidates=overall.paired_candidates, candidates=original.valid,
                          day_balanced_return=original.day_balanced_return, day_balanced_excess_fund=original.day_balanced_excess,
                          mean_mae=original.mean_mae, mean_mfe=original.mean_mfe))
    ranking = pd.DataFrame(ranks).sort_values(['eligible','worst_period_excess','overall_excess'],ascending=False)
    ranking['rank'] = np.nan
    ranking.loc[ranking.eligible,'rank'] = np.arange(1,int(ranking.eligible.sum())+1)
    for name, table in [('summary',summary), ('annual',pd.DataFrame(annual)), ('matched_summary',matched),
                         ('matched_series',pd.DataFrame(series)), ('parent_comparisons',pd.DataFrame(pairs)),
                         ('stock_contributions',pd.DataFrame(contributions)), ('ranking_63',ranking)]:
        table.to_csv(OUTPUT/(name+'.csv'),index=False,float_format='%.17g')
    overlaps=[]
    for i,a in enumerate(settings()):
        left=((membership>>i)&1).astype(bool)
        for j,b in enumerate(settings()[i+1:],i+1):
            right=((membership>>j)&1).astype(bool)
            overlaps.append(dict(left=a['setting_id'],right=b['setting_id'],intersection=int((left&right).sum()),
                                 union=int((left|right).sum()),identical=bool(np.array_equal(left,right))))
    pd.DataFrame(overlaps).to_csv(OUTPUT/'signal_overlap.csv',index=False)
    state.update(status='completed', seconds=time.perf_counter()-started,
                 hashes={str(p.relative_to(OUTPUT)):digest(p) for p in [*OUTPUT.glob('*.csv'),*OUTPUT.glob('event_outcomes_*.parquet'),
                         OUTPUT/'events.parquet',OUTPUT/'control-selection.json',OUTPUT/'control_indices.npy',OUTPUT/'matching_cells.npy']})
    write_json(OUTPUT/'analysis.json',state)
    print('13設定・同日20系列・全期間と3区間の集計完了',flush=True)


if __name__=='__main__':
    run()
