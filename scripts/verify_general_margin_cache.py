"""準備時の未最適化コードと最適化後の金融値を実入力40営業日で比較する。"""
from pathlib import Path
import importlib.util
import json
import sys
import time
import pandas as pd

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_after_tax_search import read_pickle
from scripts.run_and_swing_capital import BASELINE,CACHE
from stock_screener.general_margin import GeneralMarginConfig,simulate_general_margin
from stock_screener.whole_share_backtest import compile_context
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest


def run():
    old_path=REPO/'artifacts/general-margin-preparation-20261120-02/code/stock_screener/general_margin.py'
    spec=importlib.util.spec_from_file_location('stock_screener._margin_original',old_path)
    old=importlib.util.module_from_spec(spec); sys.modules[spec.name]=old; spec.loader.exec_module(old)
    market,actions,days,_=read_pickle(BASELINE/'nominal.pickle')
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    days=days[:40]
    ctx=compile_context(market,flags,actions,days,ANTI_310)
    config=dict(mode='hybrid',max_exposure=1.25,dividend_factor=.84685)
    start=time.perf_counter(); a=old.simulate_general_margin(ctx,old.GeneralMarginConfig(**config)); original_seconds=time.perf_counter()-start
    start=time.perf_counter(); b=simulate_general_margin(ctx,GeneralMarginConfig(**config)); optimized_seconds=time.perf_counter()-start
    compared={}
    for key,value in a.items():
        if isinstance(value,pd.DataFrame):
            pd.testing.assert_frame_equal(value,b[key],check_exact=True); compared[key]=len(value)
        elif value!=b[key]: raise ArithmeticError('設定または状態不一致 '+key)
    proof=dict(status='all_financial_tables_identical',original_sha256=digest(old_path),
        optimized_sha256=digest(REPO/'stock_screener/general_margin.py'),sessions=len(days),
        start=str(days[0].date()),end=str(days[-1].date()),compared=compared,
        original_seconds=original_seconds,optimized_seconds=optimized_seconds,
        note='承認済み48条件の1条件の冒頭40営業日の回帰検算。新条件の探索ではない。')
    path=REPO/'artifacts/general-margin-cache-parity-20261120.json'
    path.write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(proof,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__': run()
