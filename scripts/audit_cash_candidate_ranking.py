"""候補集合を元指標、上昇率を調整終値2点、優先順位を別ソートで再照合。"""
import gc,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_cash_allocation_search import OUTPUT,PREPARED,CACHE,PERIODS,write_json
from scripts.run_after_tax_search import read_pickle
from scripts.review_whole_share_comparison import read_table
from stock_screener.linda_versions import ANTI_310
from stock_screener.exploratory_data import digest

def run():
    data=read_pickle(PREPARED); prices=data[1]; calendar=data[3]
    tables={period:read_table(OUTPUT/'candidate_order'/f'{period}.csv.gz') for period in PERIODS}
    source_checks=0; ranking_checks=0; missing=[]
    for period,table in tables.items():
        table['direct']=np.nan
        for ticker,group in table.groupby('ticker'):
            close=prices[ticker].Close.reindex(calendar).to_numpy(float)
            ix=calendar.get_indexer(pd.DatetimeIndex(group.signal_date))
            if (ix<20).any(): raise ArithmeticError('20取引営業日の準備不足')
            now,prior=close[ix],close[ix-20]
            good=np.isfinite(now)&np.isfinite(prior)&(now>0)&(prior>0)
            direct=np.full(len(ix),np.nan); direct[good]=now[good]/prior[good]-1
            np.testing.assert_allclose(direct,group.score.to_numpy(),rtol=1e-12,atol=1e-12,equal_nan=True)
            np.testing.assert_array_equal(good,group.score_available)
            table.loc[group.index,'direct']=direct; source_checks+=len(group)
            for j in np.flatnonzero(~good):
                missing.append(dict(period=period,ticker=ticker,signal_date=group.signal_date.iloc[j],
                    close=now[j],lag20_close=prior[j],
                    reason='判定日価格が欠損または非正' if not np.isfinite(now[j]) or now[j]<=0 else '20営業日前価格が欠損または非正'))
        for date,g in table.groupby('signal_date'):
            expected=g.sort_values(['direct','ticker'],ascending=[False,True],na_position='last')
            actual=g.sort_values('rank')
            if expected.ticker.tolist()!=actual.ticker.tolist(): raise ArithmeticError('独立順位の不一致')
            np.testing.assert_array_equal(actual['rank'],np.arange(1,len(g)+1)); ranking_checks+=1
    del data,prices;gc.collect()
    flags=read_pickle(CACHE/f'baseline-2019_2025-{ANTI_310}.pickle')
    membership=0
    for period,(first,last) in PERIODS.items():
        expected=set()
        for ticker,frame in flags.items():
            sub=frame.loc[first:last]; mask=sub.ready.eq(True)&sub.buy_signal.eq(True)
            expected.update((date,ticker) for date in sub.index[mask])
        table=tables[period]
        actual=set(zip(table.signal_date,table.ticker))
        if actual!=expected or len(actual)!=len(table): raise ArithmeticError('候補集合と元指標の不一致')
        membership+=len(actual)
    pd.DataFrame(missing).to_csv(OUTPUT/'candidate_missing_scores.csv',index=False,float_format='%.17g')
    write_json(OUTPUT/'candidate-ranking-review.json',dict(status='passed',source_price_pairs=source_checks,
        candidate_membership=membership,signal_date_rankings=ranking_checks,missing_scores=sum(int(t.score.isna().sum()) for t in tables.values()),
        code_sha256=digest(Path(__file__))))
    target=OUTPUT/'code/scripts'/Path(__file__).name; target.write_bytes(Path(__file__).read_bytes())
    print('元候補・2点価格・全順位照合',membership,ranking_checks,flush=True)

if __name__=='__main__':run()
