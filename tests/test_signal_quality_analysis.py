"""実データと分離した小規模系列で、診断全経路と将来非依存を検算する。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts import analyze_signal_quality as analysis

ROOT=Path(__file__).resolve().parents[1]


class AnalysisTests(unittest.TestCase):
    def data(self):
        n,d=6,150
        days=pd.bdate_range('2019-01-04',periods=d)
        tickers=[str(1000+i)+'.T' for i in range(n)]
        a=dict(masks=np.ones((n,13,d),bool),features=np.tile([100.,1e8,.03],(n,d,1)),
               outcomes=np.full((n,3,d,3),np.nan),quality=np.zeros((n,3,d),np.uint8),
               feasible=np.ones((n,d),bool),quantity=np.full((n,d),100,np.uint8),eligible=np.ones((n,d),bool))
        for j,h in enumerate([21,63,126]):
            a['outcomes'][:,j,:d-h-1]=[.05,-.03,.1]
            a['quality'][:,j,:d-h-1]=3
        return a,tickers,days

    def directory(self):
        # TemporaryDirectoryの再帰後始末が意図したworkspace配下だけへ向くことを確認。
        temporary=tempfile.TemporaryDirectory(prefix='signal-quality-test-',dir=ROOT/'artifacts')
        self.assertTrue(Path(temporary.name).resolve().is_relative_to((ROOT/'artifacts').resolve()))
        return temporary

    def test_whole_analysis_handles_short_and_insufficient_periods(self):
        a,tickers,days=self.data()
        # 全銘柄を同じ損益にせず、銘柄添字・日付添字の取り違えも検出する。
        for j,h in enumerate([21,63,126]):
            for t in range(len(tickers)):
                for i in range(len(days)-h-1):
                    a['outcomes'][t,j,i,0]=.01+.005*t+.0001*i
        with self.directory() as tmp:
            output=Path(tmp)
            pd.DataFrame(dict(ticker=tickers)).to_csv(output/'tickers.csv',index=False)
            pd.Series(days,name='date').to_csv(output/'days.csv',index=False)
            pd.DataFrame(dict(all_country=np.linspace(100,110,len(days)),topix=np.linspace(100,105,len(days))),index=days).to_csv(output/'benchmarks.csv')
            with patch.object(analysis,'OUTPUT',output),patch.object(analysis,'matrices',return_value=(a,tickers,days)),patch.object(analysis,'phase',return_value={'status':'running'}):
                analysis.run()
            summary=pd.read_csv(output/'summary.csv')
            matched=pd.read_csv(output/'matched_summary.csv')
            ranking=pd.read_csv(output/'ranking_63.csv')
            self.assertEqual(len(summary),312)
            self.assertEqual(len(matched),156)
            self.assertFalse(ranking.eligible.any())
            self.assertTrue(ranking['rank'].isna().all())
            for h in [21,63,126]:
                expected=.01+.005*(len(tickers)-1)/2+.0001*(len(days)-h-2)/2
                take=summary[(summary.horizon==h)&(summary.period=='all')]
                np.testing.assert_allclose(take.mean_return,expected,atol=1e-12)
            events=pd.read_parquet(output/'events.parquet')
            chosen=np.load(output/'control_indices.npy')
            sufficient=events.signal_session.to_numpy()<len(days)-64
            expected=((events.stock_index.to_numpy()[sufficient]-chosen[sufficient,0])*.005).mean()
            series=pd.read_csv(output/'matched_series.csv')
            take=series[(series.horizon==63)&(series.period=='all')&(series.seed==0)]
            np.testing.assert_allclose(take.excess_control,expected,atol=1e-12)

    def test_future_outcomes_do_not_change_any_selected_control(self):
        a,tickers,days=self.data()
        saved=[]
        for change in [False,True]:
            with self.directory() as tmp:
                if change:a['outcomes'][:]=np.random.default_rng(12).normal(size=a['outcomes'].shape)
                with patch.object(analysis,'OUTPUT',Path(tmp)):
                    _,c=analysis.controls(a,tickers,days)
                    saved.append(np.array(c))
                    del c
        np.testing.assert_array_equal(saved[0],saved[1])


if __name__=='__main__':unittest.main()
