"""条件を固定した後、保存済み評価の期間と価格入力の日付だけを監査する。"""
from pathlib import Path
import csv,hashlib,json,sys,time
from collections import Counter
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from stock_screener.unused_period_audit import csv_dates,day,ignored,merged,overlaps,interval_status
from stock_screener.exploratory_data import digest
from stock_screener.trading_calendar import trading_day_mask,POLICY_2026

OUTPUT=REPO/'artifacts/unused-period-audit-20261120-01'
def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def rel(path):return str(path.relative_to(REPO))
def write_csv(name,rows):pd.DataFrame(rows).to_csv(OUTPUT/f'{name}.csv',index=False)
def dates(a,b):
    days=pd.date_range(a,b);return days[trading_day_mask(days,policy=POLICY_2026)]

def run():
    started=time.perf_counter()
    if (OUTPUT/'completion.json').exists():raise ValueError('完了済み。保存結果を参照')
    freeze=json.loads((OUTPUT/'candidate-freeze.json').read_text(encoding='utf-8'));freeze_hash=digest(OUTPUT/'candidate-freeze.json')
    configs=[];results=[];manifests=[];errors=[];screens=[];fingerprints={}
    roots=[REPO/'artifacts',REPO/'outputs',REPO/'data/screener']
    all_files=[]
    for root in roots:
        all_files.extend(p for p in root.rglob('*') if p.is_file() and not ignored(p) and OUTPUT not in p.parents)
    # ケースの設定値は実行済み成果物が同じ場所にある場合だけ評価の証拠へ加える。
    for p in all_files:
        if p.name=='config.json':
            try:
                d=json.loads(p.read_text(encoding='utf-8'));a=day(d.get('start'));b=day(d.get('end'))
                has_result=any((p.parent/n).exists() for n in ['metrics.json','daily.csv','summary.json','trades.csv'])
                synthetic='synthetic' in rel(p).lower();status='synthetic' if synthetic else 'evaluation_with_outputs' if has_result else 'planned_or_unknown'
                configs.append(dict(path=rel(p),start=a,end=b,status=status,strategy=d.get('strategy',d.get('strategy_id')),sha256=digest(p)))
                fingerprints[rel(p)]=digest(p)
            except Exception as e:errors.append(dict(path=rel(p),error=str(e)))
        elif p.name in ['run.json','source.json']:
            try:
                d=json.loads(p.read_text(encoding='utf-8'))
                manifests.append(dict(path=rel(p),status=d.get('status','記載なし'),sha256=digest(p),top_keys=','.join(d.keys())))
                fingerprints[rel(p)]=digest(p)
            except Exception as e:errors.append(dict(path=rel(p),error=str(e)))
        elif p.parent==REPO/'outputs/screener/results' and p.suffix=='.json':
            d=json.loads(p.read_text(encoding='utf-8'));screens.append(dict(path=rel(p),date=day(d.get('date')),completed_at=d.get('completed_at'),kind='screening_only_not_portfolio_evaluation',sha256=digest(p)))
    # 全日次ポートフォリオ、清算系列、比較基準の結果系列を読む。原本基準価額はここには含めない。
    names={'daily.csv','daily_nav.csv','equity.csv','equity_curve.csv','daily_liquidation.csv'}
    parents={'daily_liquidation','benchmarks'}
    for p in all_files:
        if p.suffix!='.csv' or not (p.name in names or p.parent.name in parents):continue
        try:
            edge=csv_dates(p);columns={c.lower() for c in edge['columns']}
            actual='nav' in columns or 'equity' in columns or 'cash' in columns
            synthetic='synthetic' in rel(p).lower()
            if edge['first'] and edge['last']:
                kind='synthetic' if synthetic else 'benchmark_result' if p.parent.name=='benchmarks' else 'portfolio_result' if actual else 'unknown_daily'
                results.append(dict(path=rel(p),start=edge['first'],end=edge['last'],kind=kind,size=edge['size'],edge_sha256=edge['edge_sha256']))
                fingerprints[rel(p)]=dict(size=edge['size'],edge_sha256=edge['edge_sha256'])
        except Exception as e:errors.append(dict(path=rel(p),error=str(e)))
    write_csv('evaluation_configs',configs);write_csv('result_date_evidence',results);write_csv('run_manifests',manifests);write_csv('screening_history',screens);write_csv('unreadable_evidence',errors)
    used=[(r['start'],r['end']) for r in configs if r['status']=='evaluation_with_outputs' and r['start'] and r['end']]
    used.extend((r['start'],r['end']) for r in results if r['kind'] in ['portfolio_result','benchmark_result'])
    used=merged(used);write_csv('used_intervals',[dict(start=a,end=b) for a,b in used])
    # 運用結果を計算せず、現行2方式の対象と共通RS参照・投信価格の保存日付を確認する。
    with (OUTPUT/'frozen-universe.csv').open(encoding='utf-8') as f:universe={r['ticker'] for r in csv.DictReader(f)}
    groups=[('prepared_2026',REPO/'artifacts/swing-matched-20261115-02/prepared'),('ui_raw_cache',REPO/'outputs/screener/prices')]
    input_rows=[];availability=[]
    for label,folder in groups:
        paths={p.stem:p for p in folder.glob('*.csv')};count=0
        for t in sorted(universe|{'1306.T'}):
            p=paths.get(t)
            if p is None:
                input_rows.append(dict(group=label,ticker=t,present=False,start=None,end=None,path=None));continue
            edge=csv_dates(p);count+=1
            input_rows.append(dict(group=label,ticker=t,present=True,start=edge['first'],end=edge['last'],path=rel(p),size=edge['size'],edge_sha256=edge['edge_sha256']))
            fingerprints[rel(p)]=dict(size=edge['size'],edge_sha256=edge['edge_sha256'])
        group=[r for r in input_rows if r['group']==label and r['ticker'] in universe and r.get('start')]
        availability.append(dict(group=label,stock_files=len(group),earliest=min(r['start'] for r in group),latest=max(r['end'] for r in group),note='日付範囲だけ。全営業日の有効OHLC・単位・出来高を確認したという意味ではない'))
    for label,p in [('rs_2014_2025',REPO/'artifacts/finite-capital-universe-v8-20261112-01/prepared-primary-01/signals_1306.T.csv'),
        ('all_country_saved',REPO/'artifacts/swing-matched-20261115-02/all_country_original.csv')]:
        edge=csv_dates(p);input_rows.append(dict(group=label,ticker='1306.T' if 'rs_' in label else 'all_country',present=True,start=edge['first'],end=edge['last'],path=rel(p),size=edge['size'],edge_sha256=edge['edge_sha256']))
        fingerprints[rel(p)]=dict(size=edge['size'],edge_sha256=edge['edge_sha256'])
    write_csv('input_date_evidence',input_rows);write_csv('input_availability',availability)
    year2026=[(a,b) for a,b in used if a.startswith('2026')];first_used=min(a for a,b in year2026);last_used=max(b for a,b in year2026)
    unseen_days=dates('2026-01-01',str(pd.Timestamp(first_used)-pd.Timedelta(days=1)))
    a=str(unseen_days[0].date());b=str(unseen_days[-1].date())
    rows=[dict(period='2014〜2015',start='2014-01-01',end='2015-12-31',status='主検証に不採用',reason='準備価格として閲覧済み。既存探索より過去で、実オルカン設定前。現物整数株入力も今回の固定実行範囲外'),
        dict(period='2016〜2025',start='2016-01-04',end='2025-12-30',status='使用済み',reason='実際の運用・診断と条件探索の保存成果がある'),
        dict(period='2026年前半〜秋の直前',start=a,end=b,status='保存履歴上の未評価候補・外部利用は確認待ち',reason='価格と指標準備には使用済み。保存された運用成績の期間とは重ならないが、別端末・別チャット等の未記録利用は証明できない'),
        dict(period='2026年秋',start=first_used,end=last_used,status='使用済み',reason='分足試作と全市場分足、同期間スイングの保存結果がある')]
    frozen_day=pd.Timestamp(freeze['frozen_at']).tz_localize(None).normalize();later_start=pd.Timestamp(last_used)+pd.Timedelta(days=1)
    rows.append(dict(period='秋の試算後〜条件固定日',start=str(later_start.date()),end=str(frozen_day.date()),status='未使用と確定しない・入力と利用記録が不足',reason='新しい価格があっても投信価格・全営業日・価格品質を未確認。短期であり外部利用も不明'))
    future=dates(str((frozen_day+pd.Timedelta(days=1)).date()),'2026-12-31');first_future=str(future[0].date())
    rows.append(dict(period='条件固定後の将来',start=first_future,end=None,status='前向き評価の案・まだ未実行',reason='候補とコードを固定してから発生する期間。新データ取得と評価開始の承認を別途要する'))
    if interval_status(a,b,used,[(r['start'],r['end']) for r in input_rows if r.get('start')])!='no_saved_evaluation_external_use_unknown':raise ArithmeticError('未評価候補が既使用期間と重なる')
    write_csv('period_decisions',rows)
    coverage=[]
    for label,_ in groups:
        members=[r for r in input_rows if r['group']==label and r['ticker'] in universe]
        cover=[r for r in members if r.get('start') and r['start']<=a and r['end']>=b]
        coverage.append(dict(group=label,candidate_start=a,candidate_end=b,files_covering_endpoints=len(cover),fixed_stock_count=len(universe),reference_present=any(r['group']==label and r['ticker']=='1306.T' and r.get('start') and r['start']<=a and r['end']>=b for r in input_rows)))
    write_csv('candidate_input_coverage',coverage)
    write_csv('evaluation_range_counts',[dict(start=a,end=b,count=count) for (a,b),count in Counter((r['start'],r['end']) for r in configs if r['status']=='evaluation_with_outputs').items()])
    identity=dict(candidate_freeze_sha256=freeze_hash,freeze_dependencies_sha256=digest(OUTPUT/'freeze-dependencies.json'),frozen_universe_sha256=digest(OUTPUT/'frozen-universe.csv'),
        audit_code={rel(Path(__file__)):digest(Path(__file__)), 'stock_screener/unused_period_audit.py':digest(REPO/'stock_screener/unused_period_audit.py')},source_fingerprints=fingerprints)
    if (OUTPUT/'run.json').exists():
        previous=json.loads((OUTPUT/'run.json').read_text(encoding='utf-8'))
        if previous['identity']!=identity:raise ValueError('監査入力・コードが変わったため別保存先が必要')
    summary=dict(config_files=len(configs),result_files=len(results),run_source_manifests=len(manifests),screening_records=len(screens),unreadable_files=len(errors),
        used_intervals=used,retrospective_candidate_start=a,retrospective_candidate_end=b,retrospective_candidate_sessions=len(unseen_days),
        first_forward_signal=first_future,first_forward_possible_buy=str(future[1].date()),confirmed_unused_past_periods=0,
        external_use_confirmed=False,new_backtests=0,new_price_downloads=0,automation_created=False,seconds=time.perf_counter()-started)
    write_json(OUTPUT/'audit-summary.json',summary);write_json(OUTPUT/'run.json',dict(status='audited_report_pending',identity=identity,summary=summary))
    for name in identity['audit_code']:
        p=REPO/name;t=OUTPUT/'audit-code'/name;t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes(p.read_bytes())
    print(json.dumps({k:v for k,v in summary.items() if k!='used_intervals'},ensure_ascii=False),flush=True)

if __name__=='__main__':run()
