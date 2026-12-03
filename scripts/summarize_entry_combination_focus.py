"""少標本のAND2候補を参照しやすい形へ保存する。新しい運用試算はしない。"""
from pathlib import Path
import sys
import json

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from scripts.run_entry_combinations import DEFAULT
from stock_screener.entry_combinations import combination_settings,membership_mask
from stock_screener.backtest_signals import STRATEGIES,RSI2
from stock_screener.linda_versions import ANTI_310,ANTI_STOCH


def summarize(output=DEFAULT):
    proof = json.loads((output/'completion.json').read_text(encoding='utf-8'))
    if proof['status']!='completed_and_reviewed':
        raise ValueError('最終照合前です')
    summary = pd.read_csv(output/'summary.csv')
    frames,stats = [],[]
    for setting in [x for x in combination_settings() if x['mode']=='and' and x['left'] in (ANTI_310,ANTI_STOCH) and x['right']==RSI2]:
        allowed = [v for v in range(1,128) if membership_mask([v],setting)[0]]
        frame = pd.concat([pd.read_parquet(p,filters=[('signal_mask','in',allowed)])
                           for p in sorted((output/'shards').glob('*.parquet'))],ignore_index=True)
        frame['setting_id'] = setting['setting_id']
        frames.append(frame)
        for horizon in (21,63,126):
            rows = frame[frame.horizon.eq(horizon)]
            eligible = rows[rows.return_valid&rows.purchase_feasible&rows.path_valid]
            reference = summary[summary.setting_id.eq(setting['setting_id'])&summary.horizon.eq(horizon)&
                summary.cohort.eq('available')&summary['sample'].eq('purchasable_complete_path')].iloc[0]
            if len(eligible)!=reference.valid:
                raise AssertionError('主要2候補の抽出件数不一致')
            dipped = eligible.mae.le(-.08)
            stats.append(dict(**setting,horizon=horizon,raw_candidates=len(rows),evaluated=len(eligible),
                day_balanced_return=reference.day_balanced_return,day_balanced_excess=reference.day_balanced_excess,
                mean_mae=eligible.mae.mean(),dip_8pct=int(dipped.sum()),dip_8pct_rate=dipped.mean(),
                dip_8pct_but_positive_at_endpoint=int((dipped&eligible.net_return.gt(0)).sum())))
    pd.concat(frames,ignore_index=True).to_csv(output/'focus_candidates.csv',index=False,float_format='%.17g')
    pd.DataFrame(stats).to_csv(output/'focus_risk.csv',index=False,float_format='%.17g')
    print(pd.DataFrame(stats)[['name','horizon','raw_candidates','evaluated','dip_8pct','dip_8pct_rate']].to_string(index=False))


if __name__=='__main__':
    summarize()
