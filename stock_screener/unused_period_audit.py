"""評価履歴と価格入力を混同しない、日付だけの監査用関数。"""
import csv,hashlib,io,re
from pathlib import Path

def day(value):
    match=re.match(r'^\s*(\d{4})[-/](\d{2})[-/](\d{2})',str(value).lstrip('\ufeff'))
    return '-'.join(match.groups()) if match else None

def ignored(path):
    return any(p in {'code','run-code','frozen-code','__pycache__','.venv','.git','tests'} for p in Path(path).parts)

def csv_dates(path):
    """OHLCや損益の値を計算せず、日付列の先頭末尾と小さな指紋だけ読む。"""
    path=Path(path);size=path.stat().st_size
    with path.open('rb') as f:
        head=f.read(8192);f.seek(max(0,size-8192));tail=f.read()
    lines=head.decode('utf-8-sig',errors='replace').splitlines()
    if not lines:return dict(first=None,last=None,columns=[],size=size,edge_sha256=hashlib.sha256(head+tail).hexdigest())
    columns=next(csv.reader([lines[0]]));index=next((i for i,c in enumerate(columns) if c.lower() in ['date','datetime','timestamp','session','time','基準日','年月日']),0)
    def dates(rows):
        result=[]
        for row in csv.reader(rows):
            if len(row)>index:
                value=day(row[index])
                if value:result.append(value)
        return result
    first=dates(lines[1:]);last=dates(tail.decode('utf-8-sig',errors='replace').splitlines()[1:] if size>8192 else lines[1:])
    return dict(first=first[0] if first else None,last=last[-1] if last else first[-1] if first else None,
        columns=columns,size=size,edge_sha256=hashlib.sha256(head+tail).hexdigest())

def overlaps(first,last,a,b):return first<=b and last>=a

def interval_status(first,last,evaluation_intervals,input_intervals=()):
    if any(overlaps(first,last,a,b) for a,b in evaluation_intervals):return 'used_or_overlapping'
    if any(overlaps(first,last,a,b) for a,b in input_intervals):return 'no_saved_evaluation_external_use_unknown'
    return 'availability_or_use_unknown'

def merged(intervals):
    result=[]
    for a,b in sorted(set(intervals)):
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(b,result[-1][1]))
        else:result.append((a,b))
    return result
