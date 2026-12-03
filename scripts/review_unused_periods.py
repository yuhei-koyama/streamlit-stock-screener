"""監査の元ファイル指紋、日付だけの証拠、条件固定と期間境界を再確認する。"""
from pathlib import Path
import csv,hashlib,json,re,sys,time
from collections import Counter
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from stock_screener.exploratory_data import digest
from stock_screener.trading_calendar import trading_day_mask,POLICY_2026

OUTPUT=REPO/'artifacts/unused-period-audit-20261120-01'
def read(name):return json.loads((OUTPUT/name).read_text(encoding='utf-8'))
def verify_files(base,mapping):
    for name,expected in mapping.items():
        if digest(base/name)!=expected:raise ArithmeticError('ファイル変更 '+name)

def run():
    start=time.perf_counter();state=read('run.json');identity=state['identity'];freeze=read('candidate-freeze.json');dependencies=read('freeze-dependencies.json')
    if digest(OUTPUT/'candidate-freeze.json')!=identity['candidate_freeze_sha256']:raise ArithmeticError('候補固定の変更')
    verify_files(REPO,dependencies['source_code']);verify_files(OUTPUT/'frozen-code',dependencies['source_code']);verify_files(REPO,identity['audit_code']);verify_files(OUTPUT/'audit-code',identity['audit_code'])
    if freeze['candidates'][0]['rotation_min_sessions'] is not None or freeze['candidates'][1]['rotation_min_sessions']!=60:raise ArithmeticError('候補の変更')
    for candidate in freeze['candidates']:
        if (candidate['initial_cash'],candidate['purchase_budget'],candidate['initial_stop'],candidate['commission'],candidate['slippage'])!=(1e6,1e5,.08,0.,.0005):raise ArithmeticError('条件固定不一致')
    # CSV日付証拠を再読込。価格の値や損益は計算しない。
    date_checks=0;file_checks=0
    for name,expected in identity['source_fingerprints'].items():
        path=REPO/name
        if isinstance(expected,str):
            if digest(path)!=expected:raise ArithmeticError('元メタデータ変更 '+name)
        else:
            size=path.stat().st_size
            with path.open('rb') as f:
                head=f.read(8192);f.seek(max(0,size-8192));tail=f.read()
            if size!=expected['size'] or hashlib.sha256(head+tail).hexdigest()!=expected['edge_sha256']:raise ArithmeticError('日付証拠の変更 '+name)
            date_checks+=1
        file_checks+=1
    evidence=pd.read_csv(OUTPUT/'result_date_evidence.csv');configs=pd.read_csv(OUTPUT/'evaluation_configs.csv');inputs=pd.read_csv(OUTPUT/'input_date_evidence.csv')
    # 別の大きさの先頭末尾を使い、証拠表の端点を再確認する。
    direct_checks=0
    for table in [evidence,inputs[inputs.present.eq(True)]]:
        for r in table.itertuples():
            path=REPO/r.path
            with path.open('rb') as f:
                head=f.read(16384);f.seek(max(0,path.stat().st_size-16384));tail=f.read()
            h=head.decode('utf-8-sig',errors='replace').splitlines();t=tail.decode('utf-8-sig',errors='replace').splitlines()
            header=next(csv.reader([h[0]]));column=next((i for i,v in enumerate(header) if v.lower() in ['date','datetime','timestamp','session','time','基準日','年月日']),0)
            def labels(lines):
                values=[]
                for cells in csv.reader(lines):
                    if len(cells)>column:
                        m=re.match(r'^\s*(\d{4})[-/](\d{2})[-/](\d{2})',cells[column])
                        if m:values.append('-'.join(m.groups()))
                return values
            first=labels(h[1:]);last=labels(t[1:] if path.stat().st_size>16384 else h[1:])
            a=first[0] if first else None;b=last[-1] if last else first[-1] if first else None
            if a!=(None if pd.isna(r.start) else r.start) or b!=(None if pd.isna(r.end) else r.end):raise ArithmeticError('端点再確認不一致 '+str(path))
            direct_checks+=1
    summaries=[]
    names={'all_conditions.csv','summary.csv','case_summary.csv','annual_summary.csv','annual_wealth.csv'}
    for root in [REPO/'artifacts',REPO/'data/screener/research',REPO/'data/screener/reports']:
        for path in root.rglob('*.csv'):
            if path.name not in names or OUTPUT in path.parents or any(p in path.parts for p in ['code','run-code','frozen-code']):continue
            with path.open(encoding='utf-8-sig',errors='replace',newline='') as f:
                reader=csv.DictReader(f);fields=[v for v in (reader.fieldnames or []) if v in ['period','start','end','year','month']]
                labels_byfield={field:set() for field in fields}
                for row in reader:
                    for field in fields:
                        if row.get(field):labels_byfield[field].add(row[field])
            for field,values in labels_byfield.items():
                for value in sorted(values):summaries.append(dict(path=str(path.relative_to(REPO)),field=field,label=value))
    pd.DataFrame(summaries).to_csv(OUTPUT/'summary_time_labels.csv',index=False)
    summary=read('audit-summary.json')
    periods=pd.read_csv(OUTPUT/'used_intervals.csv')
    target_a=summary['retrospective_candidate_start'];target_b=summary['retrospective_candidate_end']
    if any(r.start<=target_b and r.end>=target_a for r in periods.itertuples()):raise ArithmeticError('候補と使用済み期間の重複')
    days=pd.date_range(target_a,target_b);days=days[trading_day_mask(days,policy=POLICY_2026)]
    if len(days)!=175 or days[0].strftime('%Y-%m-%d')!=target_a or days[-1].strftime('%Y-%m-%d')!=target_b:raise ArithmeticError('175営業日の境界不一致')
    if summary['confirmed_unused_past_periods']!=0 or summary['external_use_confirmed']:raise ArithmeticError('外部利用を未確認のまま断定')
    if summary['new_backtests'] or summary['new_price_downloads'] or summary['automation_created']:raise ArithmeticError('今回の範囲外処理')
    result=dict(status='passed',source_fingerprints=file_checks,date_fingerprints=date_checks,direct_date_endpoint_checks=direct_checks,
        summary_time_labels=len(summaries),frozen_candidates=2,fixed_stocks=3641,candidate_sessions=175,
        historical_unused_certified=False,new_backtests=0,new_price_downloads=0,seconds=time.perf_counter()-start,code_sha256=digest(Path(__file__)))
    (OUTPUT/'independent-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    p=OUTPUT/'audit-code/scripts'/Path(__file__).name;p.write_bytes(Path(__file__).read_bytes())
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
