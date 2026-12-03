"""承認済み49設定。同じ価格明細を再利用し、同日シグナルを全件照合する。"""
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
from scripts.run_domestic_entry_diagnosis import summarize_group,BLOCKS
from scripts.review_domestic_entry_diagnosis import weighted_day_average
from stock_screener.backtest_signals import STRATEGIES
from stock_screener.domestic_entry_diagnosis import HORIZONS
from stock_screener.entry_combinations import combination_settings,membership_mask
from stock_screener.exploratory_data import digest

SOURCE = REPO/'artifacts/domestic-entry-diagnosis-20261119-02'
CACHE = REPO/'artifacts/after-tax-strategy-search-20261115-01/cache'
DEFAULT = REPO/'artifacts/entry-combinations-20261119-01'
KEYS = ['ticker','signal_date','horizon']


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def initialize(output):
    proof = json.loads((SOURCE/'completion.json').read_text(encoding='utf-8'))
    if proof['status']!='completed_and_reviewed' or proof['settings']!=28:
        raise ValueError('前回診断の最終照合が完了していません')
    for name,value in proof['hashes'].items():
        if digest(SOURCE/name)!=value:
            raise ValueError('再利用する元明細が変更されています '+name)
    for name,value in proof['input_hashes'].items():
        if digest(REPO/name)!=value:
            raise ValueError('元の価格・シグナル入力が変更されています '+name)
    code = [Path(__file__),REPO/'scripts/run_domestic_entry_diagnosis.py',
        REPO/'scripts/review_domestic_entry_diagnosis.py',REPO/'scripts/run_after_tax_search.py',
        REPO/'docs/specs/entry-combinations-v1.md',REPO/'tests/test_entry_combinations.py',
        *REPO.joinpath('stock_screener').glob('*.py')]
    identity = dict(source_completion=digest(SOURCE/'completion.json'),inputs=proof['input_hashes'],
        source_shards={str(p.relative_to(REPO)):digest(p) for p in sorted((SOURCE/'shards').glob('*.parquet'))},
        code={str(p.relative_to(REPO)):digest(p) for p in code},plan=combination_settings(),horizons=HORIZONS,
        blocks=BLOCKS,runtime=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__))
    identity = json.loads(json.dumps(identity))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'run.json').exists():
        state = json.loads((output/'run.json').read_text(encoding='utf-8'))
        if state['identity']!=identity:
            raise ValueError('入力・コード・設定が違います。新しい作業先が必要です')
        if (output/'completion.json').exists():
            raise ValueError('完了済みです。保存結果を参照してください')
    else:
        state = dict(status='running',identity=identity,started_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
        write_json(output/'run.json',state)
        write_json(output/'approval.json',dict(call='call_5419465d493a493291b0df20d5ed8772',
            answers=['49設定で比較する','同じ方法で入口の組み合わせを診断する','実装・診断・照合・保存を承認する'],
            scope='既存7入口の同日ペアAND／OR。入口診断のみ。新規価格取得なし'))
        pd.DataFrame(combination_settings()).to_csv(output/'settings.csv',index=False)
        for name in identity['code']:
            target = output/'code'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(REPO/name,target)
        shutil.copy2(REPO/'docs/specs/entry-combinations-v1.md',output/'specification.md')
    return state


def merge_memberships(frame):
    """同じ銘柄・判定日・期限は1行。全金融値の一致を確認してからまとめる。"""
    frame = frame[frame.family.isin(STRATEGIES)].copy()
    if frame.duplicated(KEYS+['family']).any():
        raise AssertionError('元の単独候補が重複しています')
    frame['source_bit'] = frame.family.map({s:1<<i for i,s in enumerate(STRATEGIES)}).astype('uint16')
    drop = ['family','source_bit','trend_pass','quality_pass','trend_ready','quality_ready',
            'turnover20','atr_ratio','relative63']
    first = frame.drop_duplicates(KEYS).drop(columns=drop,errors='ignore')
    masks = frame.groupby(KEYS,sort=False).source_bit.sum().astype('uint8').rename('signal_mask')
    result = first.set_index(KEYS).join(masks).reset_index()
    observed = frame.merge(first,on=KEYS,how='left',suffixes=('_old','_canonical'),validate='many_to_one')
    for column in first.columns.difference(KEYS):
        a,b = observed[column+'_old'],observed[column+'_canonical']
        if not ((a==b)|(a.isna()&b.isna())).all():
            raise AssertionError('同一候補の金融値が入口により異なります '+column)
    return result.sort_values(KEYS).reset_index(drop=True),len(frame)


def verify_memberships(rows,signals,days,tickers):
    """元7キャッシュと全日を照合。存在する候補だけでなく、欠落候補も検出する。"""
    if rows.groupby(['ticker','signal_date']).signal_mask.nunique().gt(1).any():
        raise AssertionError('同じ判定日のシグナルが期限で変わっています')
    counts = rows.groupby(['ticker','signal_date']).size()
    if not counts.eq(len(HORIZONS)).all():
        raise AssertionError('3期限の候補が揃っていません')
    checked = 0
    for ticker in tickers:
        part = rows[rows.ticker.eq(ticker)].drop_duplicates('signal_date').set_index('signal_date')
        expected = pd.Series(signals[ticker],index=days)
        expected = expected[expected>0]
        actual = part.signal_mask.sort_index()
        pd.testing.assert_index_equal(actual.index,expected.index.rename('signal_date'))
        np.testing.assert_array_equal(actual.to_numpy(),expected.to_numpy())
        checked += len(days)
    return checked


def build_shards(output,state):
    days = pd.read_csv(SOURCE/'all_country_nav.csv',index_col=0,parse_dates=True).index
    signals = None
    for i,strategy in enumerate(STRATEGIES):
        flags = read_pickle(CACHE/f'baseline-2019_2025-{strategy}.pickle')
        if signals is None:
            signals = {t:np.zeros(len(days),dtype=np.uint8) for t in flags}
        if set(signals)!=set(flags) or len(signals)!=3641:
            raise ValueError('元シグナルの対象一覧が不一致です')
        for ticker,frame in flags.items():
            aligned = frame.reindex(days)
            signals[ticker] |= (aligned.ready.eq(True)&aligned.buy_signal.eq(True)).to_numpy(np.uint8)*(1<<i)
        del flags
        gc.collect()
    shard_dir = output/'shards'
    shard_dir.mkdir(exist_ok=True)
    for number,parent in enumerate(sorted((SOURCE/'shards').glob('*.parquet'))):
        path = shard_dir/parent.name
        marker = path.with_suffix('.json')
        if marker.exists():
            saved = json.loads(marker.read_text(encoding='utf-8'))
            if saved['parent_sha256']!=digest(parent) or saved['sha256']!=digest(path):
                raise ValueError('保存済みの組合せ明細が変更されています')
            continue
        source_proof = json.loads(parent.with_suffix('.json').read_text(encoding='utf-8'))
        rows,original_rows = merge_memberships(pd.read_parquet(parent))
        checked = verify_memberships(rows,signals,days,source_proof['tickers'])
        rows.to_parquet(path,index=False,compression='zstd')
        if not pd.read_parquet(path).equals(rows):
            raise AssertionError('保存した共通明細が不一致です')
        write_json(marker,dict(sha256=digest(path),parent=str(parent.relative_to(REPO)),
            parent_sha256=digest(parent),original_rows=original_rows,unique_rows=len(rows),
            ticker_day_signal_checks=checked,tickers=source_proof['tickers']))
        state.update(last_shard=number)
        write_json(output/'run.json',state)
        if number%5==0 or number==36:
            print('同日シグナル・元明細照合',number+1,'/37',flush=True)
    return sorted(shard_dir.glob('*.parquet'))


def select(rows,setting):
    return rows.loc[membership_mask(rows.signal_mask.to_numpy(),setting)]


def pair_comparisons(rows):
    records = []
    for h in HORIZONS:
        pool = rows[rows.horizon.eq(h)&rows.return_valid&rows.purchase_feasible&rows.path_valid]
        for setting in [s for s in combination_settings() if s['mode']!='single']:
            cmask = membership_mask(pool.signal_mask,setting)
            child = pool.loc[cmask]
            left = membership_mask(pool.signal_mask,dict(mode='single',left=setting['left']))
            right = membership_mask(pool.signal_mask,dict(mode='single',left=setting['right']))
            overlap = int((left&right).sum())
            union = int((left|right).sum())
            for side in ('left','right'):
                pmask = left if side=='left' else right
                parent = pool.loc[pmask]
                added = pool.loc[cmask&~pmask]
                removed = pool.loc[pmask&~cmask]
                common_dates = np.intersect1d(child.entry_date.unique(),parent.entry_date.unique())
                child_same = child[child.entry_date.isin(common_dates)]
                parent_same = parent[parent.entry_date.isin(common_dates)]
                child_excess = weighted_day_average(child,'excess_return')
                parent_excess = weighted_day_average(parent,'excess_return')
                same = weighted_day_average(child_same,'excess_return')-weighted_day_average(parent_same,'excess_return')
                records.append(dict(**setting,horizon=h,parent_side=side,parent=setting[side],
                    child_candidates=len(child),parent_candidates=len(parent),added=len(added),removed=len(removed),
                    parent_identical=not len(added) and not len(removed),child_dates=child.entry_date.nunique(),
                    overlap=overlap,union=union,jaccard_overlap=overlap/union if union else np.nan,
                    child_day_excess=child_excess,parent_day_excess=parent_excess,
                    overall_difference=child_excess-parent_excess,same_date_difference=same,
                    added_mean_excess=added.excess_return.mean(),removed_mean_excess=removed.excess_return.mean(),
                    added_positive_100k=added.net_return.clip(lower=0).sum()*100_000,
                    removed_positive_100k=removed.net_return.clip(lower=0).sum()*100_000,
                    removed_negative_100k=-removed.net_return.clip(upper=0).sum()*100_000))
    return pd.DataFrame(records)


def analyze(output,files):
    rows = pd.concat([pd.read_parquet(p) for p in files],ignore_index=True)
    summary,annual,blocks,purchase,contributions = [],[],[],[],[]
    for number,setting in enumerate(combination_settings()):
        selected = select(rows,setting)
        for horizon in HORIZONS:
            current = selected[selected.horizon.eq(horizon)]
            for cohort in ('available','common_all_horizons'):
                cohort_rows = current if cohort=='available' else current[current.common_all_horizons]
                for sample in ('all','purchasable','purchasable_complete_path'):
                    part = cohort_rows if sample=='all' else cohort_rows[cohort_rows.purchase_feasible]
                    if sample=='purchasable_complete_path':
                        part = part[part.path_valid]
                    meta = dict(**setting,horizon=horizon,cohort=cohort,sample=sample)
                    summary.append(summarize_group(part,**meta))
                    if cohort=='available' and sample=='purchasable_complete_path':
                        for year in range(2019,2026):
                            annual.append(summarize_group(part[part.entry_date.dt.year.eq(year)],entry_year=year,**meta))
                        for period,(start,end) in BLOCKS.items():
                            block = part[part.entry_date.between(start,end)&part.horizon_date.le(end)]
                            blocks.append(summarize_group(block,period=period,**meta))
                        totals = part.groupby('ticker').net_return.agg(['size','sum'])
                        leaders = pd.concat([totals.nlargest(10,'sum').assign(side='上位'),
                                             totals.nsmallest(10,'sum').assign(side='下位')])
                        for ticker,value in leaders.iterrows():
                            contributions.append(dict(setting_id=setting['setting_id'],horizon=horizon,ticker=ticker,
                                side=value['side'],candidates=int(value['size']),sum_return_100k=value['sum']*100_000))
            for reason,part in current.groupby('purchase_status'):
                purchase.append(dict(setting_id=setting['setting_id'],horizon=horizon,status=reason,candidates=len(part),
                    hundred_share=int(part.order_type.eq('100株').sum()),s_share=int(part.order_type.eq('S株').sum())))
        print('49設定の集計',number+1,setting['name'],len(selected),flush=True)
        del selected
        gc.collect()
    tables = dict(summary=pd.DataFrame(summary),annual=pd.DataFrame(annual),blocks=pd.DataFrame(blocks),
                  purchase=pd.DataFrame(purchase),contributions=pd.DataFrame(contributions))
    for name,table in tables.items():
        table.to_csv(output/(name+'.csv'),index=False,float_format='%.17g')
    rankings = []
    for setting in combination_settings():
        b = tables['blocks']
        b = b[b.setting_id.eq(setting['setting_id'])&b.horizon.eq(63)]
        s = tables['summary']
        s = s[s.setting_id.eq(setting['setting_id'])&s.horizon.eq(63)&s.cohort.eq('available')&s['sample'].eq('purchasable_complete_path')].iloc[0]
        rankings.append(dict(**setting,eligible=bool(len(b)==3 and b.valid.ge(30).all() and b.entry_dates.ge(20).all()),
            valid=int(s.valid),entry_dates=int(s.entry_dates),mean_return=s.mean_return,
            day_balanced_return=s.day_balanced_return,overall_excess=s.day_balanced_excess,
            overall_excess_topix=s.day_balanced_excess_topix,mean_mae=s.mean_mae,
            worst_block_excess=b.day_balanced_excess.min(),positive_blocks=int(b.day_balanced_excess.gt(0).sum()),
            insufficient_sample=bool(b.valid.lt(30).any() or b.entry_dates.lt(20).any())))
    ranking = pd.DataFrame(rankings).sort_values(['eligible','worst_block_excess','overall_excess'],ascending=False)
    ranking['reference_rank'] = np.nan
    ranking.loc[ranking.eligible,'reference_rank'] = np.arange(1,int(ranking.eligible.sum())+1)
    ranking.to_csv(output/'ranking.csv',index=False,float_format='%.17g')
    paired = pair_comparisons(rows)
    paired.to_csv(output/'paired_comparisons.csv',index=False,float_format='%.17g')
    del rows
    gc.collect()
    return tables,ranking,paired


def report(output,tables,ranking,paired,seconds):
    summary = tables['summary']
    primary = summary[summary.cohort.eq('available')&summary['sample'].eq('purchasable_complete_path')]
    lines = ['# 既存7入口の同日AND／OR・49設定診断','',
        '普通株3,641銘柄、2019〜2025年。既存7入口の単独7設定と、全21ペアのAND／OR42設定を比較した。',
        '**譲渡税前・独立候補の入口診断であり、100万円の資金制約・売却資金再投資・年次課税を含む運用成績ではない。**',
        '', '## 期限ごとの確認', '', '| 期限 | オルカン超過 | 1306超過 | 63日順位の標本基準を満たす設定のオルカン超過 |',
        '|---|---:|---:|---:|']
    qualified = set(ranking.loc[ranking.eligible,'setting_id'])
    for h in HORIZONS:
        group = primary[primary.horizon.eq(h)]
        positive = group.day_balanced_excess.gt(0)
        lines.append(f'| {h}営業日 | {int(positive.sum())}/49 | {int(group.day_balanced_excess_topix.gt(0).sum())}/49 | {int((positive&group.setting_id.isin(qualified)).sum())}/{len(qualified)} |')
    lines += ['', '## 63営業日後の全49設定', '',
        '購入日内で平均してから日付間を均等に集計する。以下の平均は年率ではない。基準未達は3期間それぞれの30候補・20購入日条件を満たさず、参考順位から除いた設定。全体件数が多くても特定期間だけ少ない場合は未達となる。',
        '', '| 条件 | 候補数 | 購入日数 | 日付均等損益 | オルカン差 | 1306差 | 3期間の最低オルカン差 | 標本基準 |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in ranking.to_dict('records'):
        label = '充足' if r['eligible'] else '不足'
        lines.append(f"| {r['name']} | {r['valid']:,} | {r['entry_dates']:,} | {r['day_balanced_return']:.2%} | {r['overall_excess']:+.2%} | {r['overall_excess_topix']:+.2%} | {r['worst_block_excess']:+.2%} | {label} |")
    lines += ['', '## 組み合わせと評価上の注意', '',
        'ANDは同日の両入口がreadyかつbuy、ORはいずれかがreadyかつbuy。ORで他方が未準備でも、判定できた側が成立すれば候補とする。同じ銘柄・判定日はORでも1件。数日以内の成立や3入口以上、前回の追加トレンド・流動性条件は今回組み合わせていない。',
        '両方が成立した候補は親の単独候補にも含まれる。同じ取引を独立した観測として数えず、多数設定の最高値を将来利益の証明にしない。候補0や件数不足も削除せず表に残す。',
        'paired_comparisons.csvは各組み合わせと両親を同じ期限・購入可否・価格経路条件で対照。追加・除外件数、親と候補集合が同じ設定、両親の重複率、購入日を揃えた選別差を保存。利益・損失の10万円換算合計は、有限資金の資産改善額ではない。',
        '候補が少ないANDの高い平均、ORの件数増加だけで採用しない。2019〜2021／2022〜2023／2024〜2025年の期間内完結、年別、最大逆行、利益の銘柄集中も確認。これらの期間は参照済みで、未使用期間の検証ではない。',
        '買い判定の翌営業日寄付から21／63／126営業日後の終値評価。手数料0%、スリッページ片道0.05%。配当込み調整価格の総収益近似で、配当源泉税・S株売却待ち・分割端数の運用会計は再現しない。名目株価による10万円枠・100株以下／S株の買付可否を別に確認している。',
        'オルカンは購入日と期限日の実基準価額、1306は調整終値。寄付との時刻差を補足する終値起点の比較も保存。年別は購入年ごとの候補損益であり、資産の年次運用収益率ではない。生存者バイアス、価格欠損・出来高0、当時のS株取扱可否を引き継ぐ。',
        '', '## 保存と照合', '',
        'settings.csvに49設定、summary.csvに全期限・全標本、annual.csvに購入年別、blocks.csvに期間内完結、ranking.csvに参考順位、purchase.csvに購入可否、contributions.csvに各設定・期限の銘柄別参考寄与の上位／下位10件ずつ。',
        'shards/*.parquetは既存7入口の候補をまとめた共通明細。signal_maskの各ビットはsettingsの元となるSTRATEGIES順（run.jsonと固定コード）を示す。AND／ORはmembership_maskで抽出でき、49設定に価格情報を重複保存していない。',
        '前回の全明細・入力ハッシュ・価格照合証跡を確認し、再利用した各金融値が全親入口で完全一致することを照合。同日シグナルは元の7入口キャッシュから全対象・全日で照合し、候補の欠落と重複も検査した。新しい価格取得は行っていない。',
        f'今回の計算・保存・一次照合・集計時間 {seconds:.1f}秒。実装・動作テスト・後続の保存集計照合は別。',
        '現在フォルダで結果を参照可能。入力から再計算する際はrun.jsonが示す前回診断・元7キャッシュ等も必要。後続の有限資金・課税後試算や組み合わせ出口は未実施で、別途条件提示と開始承認が必要。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run(output):
    started = time.perf_counter()
    state = initialize(output)
    files = build_shards(output,state)
    checks = pd.DataFrame([json.loads(p.with_suffix('.json').read_text(encoding='utf-8')) for p in files])
    checks.drop(columns='tickers').to_csv(output/'membership_checks.csv',index=False)
    tables,ranking,paired = analyze(output,files)
    report(output,tables,ranking,paired,time.perf_counter()-started)
    state.update(status='completed',elapsed_seconds=time.perf_counter()-started,
                 completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(output/'run.json',state)
    write_json(output/'completion.json',dict(status='completed',settings=49,stocks=3641,
        unique_detail_rows=int(checks.unique_rows.sum()),source_detail_memberships=int(checks.original_rows.sum()),
        ticker_day_signal_checks=int(checks.ticker_day_signal_checks.sum()),elapsed_seconds=state['elapsed_seconds'],
        hashes={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file() and p.name!='completion.json'}))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args = parser.parse_args()
    run(args.output)
