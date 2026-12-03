"""国内28設定の承認済み一次診断。100銘柄単位で照合・保存し再開する。"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_after_tax_search import read_pickle
from scripts.run_entry_horizon_diagnosis import horizon_outcomes
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.domestic_entry_diagnosis import (NEW_ENTRIES,EXTENDED,HORIZONS,NAMES,VARIANT_NAMES,
    SLIPPAGE,features,settings,variant_masks,purchase_feasibility,direct_verify)
from stock_screener.exploratory_data import digest
from stock_screener.trading_calendar import validate_execution_calendar,calendar_metadata

SOURCE = REPO/'artifacts/after-tax-strategy-search-20261115-01'
NOMINAL = REPO/'artifacts/whole-share-million-20261117-03'
DEFAULT = REPO/'artifacts/domestic-entry-diagnosis-20261119-02'
BLOCKS = {'2019_2021':('2019-01-04','2021-12-31'),
          '2022_2023':('2022-01-01','2023-12-31'),
          '2024_2025':('2024-01-01','2025-12-30')}


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def initialize(output):
    input_files = [SOURCE/'prepared.pickle',SOURCE/'prepared.json',SOURCE/'input-verification.json',
                   SOURCE/'run.json',NOMINAL/'nominal.pickle',NOMINAL/'nominal.json',
                   NOMINAL/'input-verification.json',REPO/'data/screener/calendar.json']
    for strategy in STRATEGIES:
        input_files.extend(SOURCE/'cache'/f'baseline-2019_2025-{strategy}.{ext}' for ext in ('pickle','json'))
    code = [Path(__file__),REPO/'scripts/run_entry_horizon_diagnosis.py',REPO/'scripts/run_after_tax_search.py',
            REPO/'docs/specs/domestic-entry-diagnosis-v1.md',REPO/'tests/test_domestic_entry_diagnosis.py',
            *REPO.joinpath('stock_screener').glob('*.py')]
    identity = dict(inputs={str(p.relative_to(REPO)):digest(p) for p in input_files},
                    code={str(p.relative_to(REPO)):digest(p) for p in code},plan=settings(),
                    horizons=HORIZONS,calendar=calendar_metadata(),blocks=BLOCKS,slippage=SLIPPAGE,
                    runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))
    identity = json.loads(json.dumps(identity))
    output.mkdir(parents=True,exist_ok=True)
    state_file = output/'run.json'
    if state_file.exists():
        state = json.loads(state_file.read_text(encoding='utf-8'))
        if state['identity'] != identity:
            raise ValueError('入力・コード・設定が変わっています。新しい保存先で再計算が必要です')
        if (output/'completion.json').exists():
            raise ValueError('完了済みです。保存結果を参照してください')
    else:
        state = dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(state_file,state)
        write_json(output/'approval.json',dict(call='call_fedb4242a9174096bfb126c7a523de1f',
            answers=['この候補構成を承認する','28設定で比較する案を承認する','一次診断の実装・検算・保存を承認する'],
            scope='保存データ・28設定・入口一次診断。有限資金の課税後運用は後続承認'))
        pd.DataFrame(settings()).to_csv(output/'settings.csv',index=False)
        for name in identity['code']:
            destination = output/'code'/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(REPO/name,destination)
    return state


def check_purchase_rows(rows,native,actions,days):
    if rows.empty:
        return 0
    unique = rows.drop_duplicates('signal_date')
    a = native.reindex(days)
    sig = days.get_indexer(pd.to_datetime(unique.signal_date))
    next_index = sig+1
    ratio = np.array([actions.get(int(i),(1.,0.))[0] for i in next_index])
    expected = a.Close.to_numpy(float)[sig]/ratio*(1+SLIPPAGE)
    quantities = np.zeros(len(unique),int)
    usable = np.isfinite(expected)&(expected>0)
    quantities[usable] = np.minimum(100,np.floor(100_000/expected[usable])).astype(int)
    quantities[(quantities*expected)>100_000] -= 1
    quantities[next_index>=len(days)] = 0
    np.testing.assert_array_equal(unique.quantity.to_numpy(int),quantities)
    valid = np.zeros(len(unique),bool)
    costs = np.full(len(unique),np.nan)
    enough = next_index<len(days)
    selected = next_index[enough]
    vals = a[['Open','High','Low','Close','Volume']].to_numpy(float)[selected]
    tradable = np.isfinite(vals).all(axis=1)&(vals>0).all(axis=1)&a.CanBuy.eq(True).to_numpy()[selected]
    costs[enough] = quantities[enough]*vals[:,0]*(1+SLIPPAGE)
    valid[enough] = tradable&(quantities[enough]>0)&(costs[enough]<=100_000+1e-8)
    np.testing.assert_array_equal(unique.purchase_feasible.to_numpy(bool),valid)
    np.testing.assert_allclose(unique.next_open_cost.to_numpy(float),costs,rtol=1e-12,atol=1e-8,equal_nan=True)
    return len(unique)


def make_stock(ticker,number,execution,prices,turnover,native,actions,days,grid,fund,reference,base_masks):
    feature = features(prices[ticker].reindex(grid),turnover[ticker],reference)
    checks = dict(ticker=ticker,endpoint_and_path_rows=0,purchase_rows=0,prefix_feature_checks=0)
    if number%100 == 0:
        cutoff = pd.Timestamp('2022-06-30')
        prefix = features(prices[ticker].reindex(grid).loc[:cutoff],turnover[ticker].loc[:cutoff],reference.loc[:cutoff])
        pd.testing.assert_frame_equal(feature.loc[prefix.index].tail(50),prefix.tail(50))
        checks['prefix_feature_checks'] = len(prefix.tail(50))*len(prefix.columns)
    chosen = {strategy:base_masks[ticker][i] for i,strategy in enumerate(STRATEGIES)}
    for family in NEW_ENTRIES:
        chosen[family] = feature[family].reindex(days).eq(True).to_numpy()
    if not any(x.any() for x in chosen.values()):
        return pd.DataFrame(),checks
    feasibility = purchase_feasibility(native[ticker],actions[ticker],days)
    filters = feature.reindex(days)
    futures = []
    validity = []
    path_validity = []
    for horizon in HORIZONS:
        outcome = horizon_outcomes(execution[ticker],days,fund,horizon)
        outcome['topix_return'] = reference.reindex(days).shift(-horizon-1)/reference.reindex(days).shift(-1)-1
        outcome['excess_topix'] = outcome.net_return-outcome.topix_return
        outcome['close_aligned_excess_topix'] = outcome.close_aligned_return-outcome.topix_return
        for col in ['trend_pass','quality_pass','trend_ready','quality_ready','turnover20','atr_ratio','relative63']:
            outcome[col] = filters[col].to_numpy()
        for col in feasibility:
            outcome[col] = feasibility[col].to_numpy()
        validity.append(outcome.return_valid.to_numpy())
        path_validity.append(outcome.path_valid.to_numpy())
        futures.append(outcome)
    common = np.logical_and.reduce(validity)
    common_path = np.logical_and.reduce(path_validity)&common
    result = []
    for family,mask in chosen.items():
        if not mask.any():
            continue
        for outcome in futures:
            part = outcome.loc[mask].copy()
            part['common_all_horizons'] = common[mask]
            part['common_complete_path'] = common_path[mask]
            part['family'] = family
            part['ticker'] = ticker
            result.append(part)
    rows = pd.concat(result,ignore_index=True)
    checks['endpoint_and_path_rows'] = direct_verify(rows,execution[ticker],days,fund,reference)
    checks['purchase_rows'] = check_purchase_rows(rows,native[ticker],actions[ticker],days)
    return rows,checks


def summarize_group(group,**metadata):
    valid = group[group.return_valid]
    daily = valid.groupby('entry_date')[['net_return','excess_return','excess_topix']].mean()
    complete = valid[valid.path_valid]
    contributions = valid.assign(profit=valid.net_return*100_000).groupby('ticker').profit.sum()
    positive = contributions.clip(lower=0).sort_values(ascending=False)
    return dict(**metadata,candidates=len(group),valid=len(valid),tickers=valid.ticker.nunique(),
        entry_dates=valid.entry_date.nunique(),mean_return=valid.net_return.mean(),
        mean_all_country=valid.all_country_return.mean(),mean_topix=valid.topix_return.mean(),
        mean_excess=valid.excess_return.mean(),mean_excess_topix=valid.excess_topix.mean(),
        day_balanced_return=daily.net_return.mean(),day_balanced_excess=daily.excess_return.mean(),
        day_balanced_excess_topix=daily.excess_topix.mean(),median_return=valid.net_return.median(),
        positive_rate=valid.net_return.gt(0).mean(),excess_positive_rate=valid.excess_return.gt(0).mean(),
        mean_close_aligned_excess=valid.close_aligned_excess.mean(),
        mean_close_aligned_excess_topix=valid.close_aligned_excess_topix.mean(),
        complete_path_rows=len(complete),mean_mae=complete.mae.mean(),mae_p05=complete.mae.quantile(.05),
        mean_mfe=complete.mfe.mean(),sum_positive_100k=valid.net_return.clip(lower=0).sum()*100_000,
        sum_negative_100k=valid.net_return.clip(upper=0).sum()*100_000,
        top5_positive_ticker_share=positive.head(5).sum()/positive.sum() if positive.sum()>0 else None,
        insufficient_future=int(group.status.eq('insufficient_future').sum()),
        purchase_infeasible=int((~group.purchase_feasible).sum()),
        missing_path_endpoint_valid=int((valid.path_valid.eq(False)).sum()))


def analyze(output):
    summary,annual,blocks,strengthening,purchase,contributions = [],[],[],[],[],[]
    files = sorted((output/'shards').glob('*.parquet'))
    for family in [*STRATEGIES,*NEW_ENTRIES]:
        rows = pd.concat([pd.read_parquet(p,filters=[('family','==',family)]) for p in files],ignore_index=True)
        if rows.empty:
            # 空標本も計画から削除しない。
            template = pd.read_parquet(files[0]).iloc[:0]
            rows = template
        print('集計',family,len(rows),flush=True)
        for setting in [x for x in settings() if x['family']==family]:
            variant = setting['variant']
            mask = pd.Series(True,index=rows.index)
            if variant in ('trend','both'):
                mask &= rows.trend_pass.eq(True)
            if variant in ('quality','both'):
                mask &= rows.quality_pass.eq(True)
            selected = rows.loc[mask]
            for horizon in HORIZONS:
                selected_h = selected[selected.horizon.eq(horizon)]
                for cohort in ('available','common_all_horizons'):
                    group = selected_h if cohort=='available' else selected_h[selected_h.common_all_horizons]
                    for sample in ('all','purchasable','purchasable_complete_path'):
                        sample_rows = group if sample=='all' else group[group.purchase_feasible]
                        if sample=='purchasable_complete_path':
                            sample_rows = sample_rows[sample_rows.path_valid]
                        meta = dict(**setting,horizon=horizon,cohort=cohort,sample=sample)
                        summary.append(summarize_group(sample_rows,**meta))
                        if cohort=='available' and sample=='purchasable_complete_path':
                            for year in range(2019,2026):
                                part = sample_rows[sample_rows.entry_date.dt.year.eq(year)]
                                annual.append(summarize_group(part,entry_year=year,**meta))
                            for period,(start,end) in BLOCKS.items():
                                part = sample_rows[sample_rows.entry_date.between(start,end)&sample_rows.horizon_date.le(end)]
                                blocks.append(summarize_group(part,period=period,**meta))
                            for ticker,part in sample_rows.groupby('ticker'):
                                contributions.append(dict(setting_id=setting['setting_id'],horizon=horizon,ticker=ticker,
                                    candidates=len(part),sum_return_100k=part.net_return.sum()*100_000,
                                    mean_excess=part.excess_return.mean()))
                base_h = rows[rows.horizon.eq(horizon)&rows.common_all_horizons&rows.purchase_feasible&rows.path_valid]
                for kind,part in [('kept',base_h.loc[mask.reindex(base_h.index)]),
                                  ('removed',base_h.loc[~mask.reindex(base_h.index)])]:
                    strengthening.append(summarize_group(part,**setting,horizon=horizon,selection=kind))
                candidate_h = selected_h.drop_duplicates(['ticker','signal_date'])
                for reason,part in candidate_h.groupby('purchase_status'):
                    purchase.append(dict(setting_id=setting['setting_id'],horizon=horizon,status=reason,candidates=len(part),
                        hundred_share=int(part.order_type.eq('100株').sum()),s_share=int(part.order_type.eq('S株').sum())))
        del rows
        gc.collect()
    tables = dict(summary=pd.DataFrame(summary),annual=pd.DataFrame(annual),blocks=pd.DataFrame(blocks),
                  strengthening=pd.DataFrame(strengthening),purchase=pd.DataFrame(purchase),contributions=pd.DataFrame(contributions))
    for name,table in tables.items():
        table.to_csv(output/(name+'.csv'),index=False,float_format='%.17g')
    b = tables['blocks']
    ranking = []
    for setting in settings():
        group = b[b.setting_id.eq(setting['setting_id'])&b.horizon.eq(63)]
        full = tables['summary']
        full = full[full.setting_id.eq(setting['setting_id'])&full.horizon.eq(63)&
                    full.cohort.eq('available')&full['sample'].eq('purchasable_complete_path')].iloc[0]
        row = dict(**setting,eligible=bool(len(group)==3 and group.valid.ge(30).all() and group.entry_dates.ge(20).all()),
            worst_block_excess=group.day_balanced_excess.min(),overall_excess=full.day_balanced_excess,
            overall_excess_topix=full.day_balanced_excess_topix,mean_return=full.mean_return,
            mean_mae=full.mean_mae,valid=int(full.valid),entry_dates=int(full.entry_dates),
            positive_blocks=int(group.day_balanced_excess.gt(0).sum()),
            positive_topix_blocks=int(group.day_balanced_excess_topix.gt(0).sum()))
        for record in group.to_dict('records'):
            row[record['period']+'_excess'] = record['day_balanced_excess']
            row[record['period']+'_valid'] = record['valid']
        ranking.append(row)
    ranking = pd.DataFrame(ranking).sort_values(['eligible','worst_block_excess','overall_excess'],ascending=False)
    ranking['reference_rank'] = np.nan
    ranking.loc[ranking.eligible,'reference_rank'] = np.arange(1,int(ranking.eligible.sum())+1)
    ranking.to_csv(output/'ranking.csv',index=False,float_format='%.17g')
    return tables,ranking


def report(output,tables,ranking,seconds,checks):
    available = tables['summary']
    view = available[available.horizon.eq(63)&available.cohort.eq('available')&available['sample'].eq('purchasable_complete_path')]
    npositive = int(ranking.overall_excess.gt(0).sum())
    robust = int((ranking.eligible&ranking.positive_blocks.eq(3)).sum())
    lines = ['# 国内株28設定の入口候補・条件強化診断','',
        '普通株3,641銘柄、2019〜2025年。全買い候補を独立した仮想取引として診断した。',
        '**この損益率は、課税後100万円の資産運用成績ではない。** 配当込み調整価格の期限収益率であり、資金拘束・再投資・年次課税・S株売却待ちは後続検証事項。',
        '',f'主表示の63営業日後で、購入可能・経路確認可能な候補の日付均等平均がオルカンを上回る設定は{npositive}/28。3期間すべてで正かつ標本数基準を満たす設定は{robust}/28。',
        '', '## 63営業日後の比較', '',
        '表の超過率は購入日ごとに平均してから日付間を均等集計した値。平均損益率は各候補の単純平均なので、列同士の単純な引き算では一致しない。逆行幅も確認できた経路だけの平均。',
        '', '| 条件 | 候補数 | 平均損益率 | オルカン超過 | 1306超過 | 平均最大逆行 | 3期間の最低超過 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in ranking.to_dict('records'):
        lines.append(f"| {row['name']} | {row['valid']:,} | {row['mean_return']:.2%} | {row['overall_excess']:+.2%} | {row['overall_excess_topix']:+.2%} | {row['mean_mae']:.2%} | {row['worst_block_excess']:+.2%} |")
    lines += ['', '## 解釈と次の判断', '',
        '参考順位は、2019〜2021年・2022〜2023年・2024〜2025年それぞれの63日超過率の最低値を重視する。購入と期限評価が同じ期間内にある候補に限定し、各期間30候補・20購入日以上を要求。件数不足は候補不足として保存し、収益性の証明とは扱わない。',
        '期間はすでに繰り返し参照した過去データで、未使用期間での検証ではない。大量の重複シグナル・重なる保有期間は独立した観測ではなく、有意差の検定や将来利益の保証は行っていない。',
        '条件を厳しくして平均が改善しても、購入機会が減り、利益を生む銘柄も失う。strengthening.csvのkept／removedを対照し、残した候補の平均と、除いた候補の利益・損失を両方確認する。10万円換算の利益合計は独立候補の合計で、運用資産の改善額ではない。',
        '新しい入口の売却側の反対シグナルは今回定義していない。有限資金の出口B比較へ進める際は、この売却条件を具体化して開始確認する。既存入口のBは従来条件を継承できる。今回の結果だけで課税後オルカン超過の戦略を発見したとは判定しない。',
        '', '## データ・購入単位・品質', '',
        'シグナル準備2017年、評価2019年1月4日〜2025年12月30日。買い判定の翌営業日寄付から21／63／126営業日後の終値で評価し、手数料0%・片道スリッページ0.05%。オルカンは実基準価額、1306は配当込み調整終値。寄付と投信の基準価額の時刻差を補足するため、購入日終値起点の超過率もsummary.csvへ保存。',
        '実株価での買付確認は、判定日の名目終値と翌日の分割から10万円以内・100株以下の整数を指定し、翌寄付で予算超過なら見送る。100株未満はS株。現金総額の制約は課さない。調整価格による損益率へ整数株の配当源泉税・分割端数・実売却遅延を反映したわけではない。',
        '全期限で評価できる共通標本と期限ごとの評価可能標本、購入不可、将来不足、経路欠損を分けた。年別表は購入年ごとの候補成績であり、その年の資産収益率ではない。期末近くの候補は長い期限で評価不能となる。',
        '固定対象一覧の生存者バイアスと既存入力の価格欠損・出来高0を引き継ぐ。指標は欠損を埋めず、新規方式・強化条件では非正・無出来高足も無効化する。既存7入口の基準は元の計算キャッシュを保持する。購入可否は当時のS株取扱可否や実注文取消を保証しない。財務・ニュースの判断は行っていない。',
        '', '## 保存と照合', '',
        'settings.csvに28設定、specification.mdに固定数式、summary.csvに期限・標本別、annual.csvに購入年別、blocks.csvに期間内完結比較、ranking.csvに参考順位、purchase.csvに購入可否、strengthening.csvに条件強化、contributions.csvに銘柄別の参考寄与を保存。',
        'shards/*.parquetに全候補・全期限と追加条件の合否。familyとtrend_pass／quality_passから各設定を再現でき、同じ候補を4回保存する重複を避けた。ファイルは100銘柄ずつハッシュと照合結果付きで保存。末尾の少数銘柄を含む。',
        f'保存明細の全端点・全逆行／順行窓 {int(checks.endpoint_and_path_rows.sum()):,}行と、重複を除く銘柄内購入判定 {int(checks.purchase_rows.sum()):,}行を直接照合。各100銘柄の先頭で入力を2022年6月末で打ち切り、特徴量末尾50行を確認。',
        f'今回の実行所要時間 {seconds:.1f}秒。入力の読込み・計算・保存・照合・集計を含む。実装・動作テスト・報告後の追加確認時間は含まない。',
        '日本語報告・入力ハッシュ・固定コードを保存。後続の有限資金・課税後の試算は未着手で、別途開始承認が必要。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    shutil.copy2(REPO/'docs/specs/domestic-entry-diagnosis-v1.md',output/'specification.md')


def run(output,limit_batches=None):
    started = time.perf_counter()
    state = initialize(output)
    execution,prices,turnover,calendar,_,_ = read_pickle(SOURCE/'prepared.pickle')
    native,actions,days,fund = read_pickle(NOMINAL/'nominal.pickle')
    if len(execution)!=3641 or set(execution)!=set(native):
        raise ValueError('対象3,641銘柄が不一致です')
    validate_execution_calendar(execution,prices,calendar)
    grid = calendar[(calendar>='2017-01-01')&(calendar<='2025-12-30')]
    if not days.equals(grid[grid>='2019-01-04']):
        raise ValueError('評価営業日が不一致です')
    reference = prices['1306.T'].Close.reindex(grid)
    if reference.isna().any() or (reference<=0).any() or fund.isna().any():
        raise ValueError('ベンチマーク価格が不足しています')
    reference.to_csv(output/'reference_1306.csv',index_label='date')
    fund.to_csv(output/'all_country_nav.csv',index_label='date')
    original = json.loads((SOURCE/'run.json').read_text(encoding='utf-8'))['identity']['code']
    for name in ('backtest_signals.py','linda_versions.py','search.py','anti.py','validation.py'):
        relative = 'stock_screener/'+name
        if digest(REPO/relative)!=original[relative]:
            raise ValueError('再利用する既存シグナルの計算式が変わっています '+name)
    base_masks = {t:np.zeros((len(STRATEGIES),len(days)),bool) for t in execution}
    for i,strategy in enumerate(STRATEGIES):
        flags = read_pickle(SOURCE/'cache'/f'baseline-2019_2025-{strategy}.pickle')
        if set(flags)!=set(execution):
            raise ValueError('既存入口の対象銘柄が不一致')
        for ticker,frame in flags.items():
            aligned = frame.reindex(days)
            base_masks[ticker][i] = (aligned.ready.eq(True)&aligned.buy_signal.eq(True)).to_numpy()
        del flags
        gc.collect()
    shard_dir = output/'shards'
    shard_dir.mkdir(exist_ok=True)
    tickers = sorted(execution)
    for batch,start in enumerate(range(0,len(tickers),100)):
        if limit_batches is not None and batch>=limit_batches:
            print('指定バッチ数まで保存。未完了のまま停止します',flush=True)
            return
        path = shard_dir/f'{batch:03d}.parquet'
        marker = path.with_suffix('.json')
        if marker.exists():
            proof = json.loads(marker.read_text(encoding='utf-8'))
            if digest(path)!=proof['sha256']:
                raise ValueError('保存済み明細が変わっています')
            continue
        parts,checks = [],[]
        for number in range(start,min(start+100,len(tickers))):
            ticker = tickers[number]
            part,checked = make_stock(ticker,number,execution,prices,turnover,native,actions,days,grid,fund,reference,base_masks)
            if not part.empty:
                parts.append(part)
            checks.append(checked)
        if not parts:
            raise ValueError('バッチ全体で買い候補0。空明細スキーマの確認が必要です')
        combined = pd.concat(parts,ignore_index=True)
        combined.to_parquet(path,index=False,compression='zstd')
        stored = pd.read_parquet(path)
        if not stored.equals(combined):
            raise AssertionError('保存明細が計算結果と一致しません')
        write_json(marker,dict(sha256=digest(path),rows=len(stored),checks=checks,tickers=tickers[start:start+100]))
        state.update(last_completed_batch=batch,updated_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(output/'run.json',state)
        print(f'保存・照合 {min(start+100,len(tickers))}/3641 明細{len(stored):,}行 経過{time.perf_counter()-started:.1f}秒',flush=True)
        del combined,stored,parts
        gc.collect()
    del execution,prices,turnover,native,actions,base_masks
    gc.collect()
    all_checks = pd.DataFrame([x for p in sorted(shard_dir.glob('*.json'))
                              for x in json.loads(p.read_text(encoding='utf-8'))['checks']])
    all_checks.to_csv(output/'verification.csv',index=False)
    tables,ranking = analyze(output)
    seconds = time.perf_counter()-started
    report(output,tables,ranking,seconds,all_checks)
    state.update(status='completed',elapsed_seconds_this_invocation=time.perf_counter()-started,
                 completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(output/'run.json',state)
    paths = [p for p in output.rglob('*') if p.is_file() and p.name!='completion.json']
    write_json(output/'completion.json',dict(status='completed',stocks=3641,settings=28,
        detail_rows=int(all_checks.endpoint_and_path_rows.sum()),input_hashes=state['identity']['inputs'],
        hashes={str(p.relative_to(output)):digest(p) for p in paths},elapsed_seconds_this_invocation=time.perf_counter()-started))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--limit-batches',type=int)
    args = parser.parse_args()
    run(args.output,args.limit_batches)
