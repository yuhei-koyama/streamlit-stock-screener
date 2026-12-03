"""新規取得せず、固定2方式の175営業日用の整数株入力を準備・検算する。"""
from pathlib import Path
import json,pickle,shutil,sys,time
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from stock_screener.exploratory_data import digest
from stock_screener.nominal_2026 import restore_nominal
from stock_screener.backtest import _validate_execution
from stock_screener.backtest_signals import screening_signals
from stock_screener.linda_versions import ANTI_310
from stock_screener.trading_calendar import POLICY_2026,trading_day_mask,calendar_metadata
from stock_screener.benchmark_comparison import load_all_country_nav_content

AUDIT=REPO/'artifacts/unused-period-audit-20261120-01'
SOURCE=REPO/'artifacts/swing-matched-20261115-02'
OUTPUT=REPO/'artifacts/unseen-2026-swing-20261120-01'
START,END,WARMUP='2026-01-05','2026-09-18','2024-01-04'
def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def verify(base,hashes):
    for name,value in hashes.items():
        if digest(base/name)!=value:raise ValueError('固定ファイル不一致 '+str(name))

def prepare():
    started=time.perf_counter()
    if OUTPUT.exists():raise ValueError('入力準備の既存作業先は上書きしません')
    OUTPUT.mkdir(parents=True)
    freeze=json.loads((AUDIT/'candidate-freeze.json').read_text(encoding='utf-8'));deps=json.loads((AUDIT/'freeze-dependencies.json').read_text(encoding='utf-8'))
    verify(REPO,deps['source_code']);verify(AUDIT/'frozen-code',deps['source_code'])
    if digest(AUDIT/'candidate-freeze.json')!=deps['candidate_freeze_sha256']:raise ValueError('候補固定の変更')
    spec=REPO/'docs/specs/unseen-2026-swing-v1.md'
    code={str(p.relative_to(REPO)):digest(p) for p in [Path(__file__),REPO/'stock_screener/nominal_2026.py',REPO/'tests/test_nominal_2026.py',spec]}
    write_json(OUTPUT/'approval.json',dict(call='call_7ae8fda1a75b434d92c95d6b69524928',answers=['成績比較・条件選択には使っていない','175営業日の予備検証として扱う','この条件に沿った準備・試算・保存を承認する'],start=START,end=END,cases=2,stocks=3641,initial_cash=1_000_000,new_downloads=0))
    write_json(OUTPUT/'external-use-confirmation.json',dict(call='call_7ae8fda1a75b434d92c95d6b69524928',user_confirmed_no_performance_selection_use=True,scope=[START,END],note='以前の先行監査を上書きせず、その後の利用者回答として保存。前向き評価とは区別'))
    for name in code:
        t=OUTPUT/'preparation-code'/name;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(REPO/name,t)
    shutil.copy2(spec,OUTPUT/'specification.md');shutil.copy2(AUDIT/'candidate-freeze.json',OUTPUT/'candidate-freeze.json');shutil.copy2(AUDIT/'frozen-universe.csv',OUTPUT/'universe.csv')
    fingerprints={};issues=[];quality=[];events=[];anchors=[];jumps=[]
    def remember(path,expected=None):
        value=digest(path)
        if expected is not None and value!=expected:raise ValueError('元入力のハッシュ不一致 '+str(path))
        fingerprints[str(path.relative_to(REPO))]=value;return value
    remember(AUDIT/'completion.json');remember(AUDIT/'candidate-freeze.json');remember(AUDIT/'freeze-dependencies.json');remember(REPO/'data/screener/calendar.json')
    parent=SOURCE/'prepare.json';auditmeta=json.loads((AUDIT/'additional_evidence_sources.json').read_text(encoding='utf-8'))
    expected=next(v for k,v in auditmeta.items() if Path(k)==parent.relative_to(REPO));remember(parent,expected)
    preparation=json.loads(parent.read_text(encoding='utf-8'));manifest=SOURCE/'source-manifest.json';remember(manifest,preparation['identity']['sources_sha256'])
    assets={r['ticker']:r for r in json.loads(manifest.read_text(encoding='utf-8'))['assets']}
    tickers=pd.read_csv(OUTPUT/'universe.csv').ticker.tolist()
    if len(tickers)!=3641 or len(set(tickers))!=3641:raise ValueError('固定対象不一致')
    nominal=REPO/'artifacts/whole-share-million-20261117-03/nominal.pickle';oldproof=json.loads((AUDIT/'freeze-clarifications.json').read_text(encoding='utf-8'));remember(nominal,oldproof['source_nominal_sha256'])
    with nominal.open('rb') as f:old_market,_,_,_=pickle.load(f)
    if set(old_market)!=set(tickers):raise ValueError('旧名目価格の対象不一致')
    days=pd.date_range(START,END);days=days[trading_day_mask(days,POLICY_2026)]
    warm_days=pd.date_range(WARMUP,END);warm_days=warm_days[trading_day_mask(warm_days,POLICY_2026)]
    if len(days)!=175:raise ValueError('175営業日と不一致')
    market={};actions={};flags={};observed=set();signal_observed=set();reference=None
    write_json(OUTPUT/'preparation.json',dict(status='preparing',code=code,candidate_freeze_sha256=digest(AUDIT/'candidate-freeze.json'),source_manifest_sha256=digest(manifest),calendar=calendar_metadata(POLICY_2026)))
    for number,ticker in enumerate([*tickers,'1306.T'],1):
        asset=assets[ticker];rawpath=Path(asset['source'])
        if not rawpath.exists():rawpath=SOURCE/'original'/f'{ticker}.csv'
        rawhash=remember(rawpath,asset['sha256'])
        raw=pd.read_csv(rawpath,index_col=0,parse_dates=True,float_precision='round_trip')
        if raw.index.tz is not None:raw.index=raw.index.tz_convert('Asia/Tokyo').tz_localize(None)
        raw.index=raw.index.normalize()
        if not raw.index.is_unique or not raw.index.is_monotonic_increasing:raise ValueError('原価格日付不正 '+ticker)
        pp=SOURCE/'prepared'/f'{ticker}.csv';remember(pp,preparation['hashes'][f'prepared/{ticker}.csv'])
        frame=pd.read_csv(pp,index_col=0,parse_dates=True,float_precision='round_trip').loc[WARMUP:END]
        if not trading_day_mask(frame.index,POLICY_2026).all():raise ValueError('休場日混入 '+ticker)
        native=raw.reindex(frame.index);factor=native['Adj Close']/native.Close
        expected=native[['Open','High','Low','Close']].mul(factor,axis=0)
        if not np.allclose(expected,frame[['Open','High','Low','Close']],rtol=1e-10,atol=1e-8,equal_nan=True) or not np.array_equal(native.Volume,frame.Volume):raise ValueError('承認済み調整入力と原本の接続不一致 '+ticker)
        if ticker=='1306.T':reference=frame;continue
        restored,all_actions,future=restore_nominal(raw,frame.index)
        overlap=old_market[ticker].loc['2025-01-01':'2025-12-30'].index.intersection(restored.index)
        common=pd.DataFrame({'old':old_market[ticker].Close.reindex(overlap),'new':restored.Close.reindex(overlap)}).dropna().tail(5)
        connected=len(common)>=5 and np.allclose(common.old,common.new,rtol=1e-4,atol=1e-5)
        previous_connected=bool(old_market[ticker].CanBuy.any())
        maxdiff=float((common.new/common.old-1).abs().max()) if len(common) else None
        anchors.append(dict(ticker=ticker,overlap_rows=len(common),previous_connected=previous_connected,connected=connected,maximum_relative_close_difference=maxdiff))
        if not connected and previous_connected:issues.append(dict(ticker=ticker,reason='名目価格単位の既存確認と矛盾',overlap_rows=len(common),maximum_relative_difference=maxdiff))
        restored['CanBuy']=bool(connected);restored['CanSell']=bool(connected);restored['LotSize']=100;restored['Split']=1.;restored['Dividend']=0.;restored['DividendPayDate']=pd.NaT
        try:_validate_execution(restored)
        except Exception as e:issues.append(dict(ticker=ticker,reason='名目OHLCV検算',detail=str(e)))
        local=restored.loc[START:END].copy();market[ticker]=local;observed.update(local.index)
        action={}
        for date,(ratio,dividend) in all_actions.items():
            if not pd.Timestamp(START)<=date<=pd.Timestamp(END):continue
            ix=days.get_indexer([date])[0]
            if ix<0:issues.append(dict(ticker=ticker,date=date,reason='企業行動日が取引営業日でない'));continue
            action[int(ix)]=(ratio,dividend);events.append(dict(ticker=ticker,date=date,split=ratio,dividend_per_share=dividend))
        actions[ticker]=action
        signal=screening_signals(frame,ANTI_310)
        flags[ticker]=signal[['buy_signal','sell_signal','ready','strategy_id']].copy()
        signal_observed.update(frame.index)
        change=frame.Close.pct_change(fill_method=None)
        for date in frame.index[change.abs().gt(.5)]:jumps.append(dict(ticker=ticker,date=date,adjusted_close_change=float(change.loc[date]),volume=float(frame.at[date,'Volume']),scope='評価' if date>=pd.Timestamp(START) else '準備',source_sha256=rawhash))
        quality.append(dict(ticker=ticker,source_sha256=rawhash,warmup_rows=len(frame),evaluation_rows=len(local),zero_volume_rows=int(local.Volume.eq(0).sum()),missing_sessions=len(days.difference(local.index)),unit_connected=connected))
        if number%300==0:print('入力接続',number,'/3641',flush=True)
    if reference is None or len(warm_days.difference(reference.index)):
        issues.append(dict(ticker='1306.T',reason='準備・評価期間のRS参照価格欠損',dates=','.join(str(d.date()) for d in warm_days.difference(reference.index)) if reference is not None else '参照なし'))
    for name,observations in [('約定価格',observed),('指標価格',signal_observed)]:
        missing=warm_days.difference(pd.DatetimeIndex(sorted(observations))) if name=='指標価格' else days.difference(pd.DatetimeIndex(sorted(observations)))
        if len(missing):issues.append(dict(reason='全市場共通欠損',kind=name,dates=','.join(str(d.date()) for d in missing)))
    fund=SOURCE/'all_country_original.csv';remember(fund,preparation['hashes']['all_country_original.csv']);nav=load_all_country_nav_content(fund.read_bytes()).reindex(days)
    if nav.isna().any() or nav.le(0).any():issues.append(dict(reason='オルカン基準価額欠損',dates=','.join(str(d.date()) for d in nav.index[nav.isna()|nav.le(0)])))
    for name,rows in [('quality',quality),('unit_anchors',anchors),('corporate_actions',events),('continuity_candidates',jumps),('input_issues',issues)]:pd.DataFrame(rows).to_csv(OUTPUT/f'{name}.csv',index=False,float_format='%.17g')
    days.to_series().to_csv(OUTPUT/'calendar.csv',index=False,header=['date']);write_json(OUTPUT/'calendar.json',calendar_metadata(POLICY_2026))
    state=dict(status='needs_input_review' if issues else 'prepared_and_checked',code=code,source_hashes=fingerprints,
        candidate_freeze_sha256=digest(AUDIT/'candidate-freeze.json'),stocks=3641,sessions=len(days),start=START,end=END,warmup=WARMUP,
        corporate_events=len(events),unit_connected=sum(r['connected'] for r in anchors),blocking_issues=len(issues),new_downloads=0,seconds=time.perf_counter()-started)
    if not issues:
        path=OUTPUT/'inputs.pickle';path.write_bytes(pickle.dumps((market,actions,days,nav,flags),protocol=pickle.HIGHEST_PROTOCOL));write_json(path.with_suffix('.json'),dict(sha256=digest(path)))
        state['input_sha256']=digest(path)
    write_json(OUTPUT/'preparation.json',state)
    print(json.dumps({k:v for k,v in state.items() if k not in ['code','source_hashes']},ensure_ascii=False),flush=True)
    if issues:raise ValueError('入力の確認事項を保存。本試算は未実行')

if __name__=='__main__':prepare()
