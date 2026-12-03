"""未評価期間の入力を企業行動周辺で再点検。価格・取引条件は変更しない。"""
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stock_screener.exploratory_data import digest
from stock_screener.backtest_signals import screening_signals
from stock_screener.linda_versions import ANTI_310


def main():
    output = ROOT / 'artifacts/unseen-2026-swing-20261120-01'
    source = ROOT / 'artifacts/swing-matched-20261115-02'
    preparation = json.loads((output / 'preparation.json').read_text(encoding='utf-8'))
    universe = set(pd.read_csv(output / 'universe.csv').ticker)
    assets = json.loads((source / 'source-manifest.json').read_text(encoding='utf-8'))['assets']
    rows, events = [], 0
    for asset in assets:
        if asset['ticker'] not in universe:
            continue
        path = Path(asset['source'])
        if digest(path) != asset['sha256']:
            raise ValueError('原本の変更 ' + asset['ticker'])
        frame = pd.read_csv(path, index_col=0, parse_dates=True, float_precision='round_trip')
        changes = frame['Adj Close'].pct_change(fill_method=None)
        dates = frame.index[frame['Stock Splits'].gt(0) & frame['Stock Splits'].ne(1)
                            & (frame.index >= pd.Timestamp('2024-01-04'))
                            & (frame.index <= pd.Timestamp('2026-09-18'))]
        for date in dates:
            events += 1
            i = frame.index.get_loc(date)
            window = changes.iloc[max(0, i - 2):i + 3]
            for jump in window.index[window.abs().gt(.3)]:
                rows.append(dict(ticker=asset['ticker'], split_date=str(date.date()),
                                 split=float(frame.at[date, 'Stock Splits']), jump_date=str(jump.date()),
                                 adjusted_return=float(changes.at[jump]), source_sha256=asset['sha256'],
                                 window=frame.iloc[max(0, i - 2):i + 3][['Close', 'Adj Close', 'Volume', 'Stock Splits']].to_json(date_format='iso')))
    pd.DataFrame(rows, columns=['ticker', 'split_date', 'split', 'jump_date', 'adjusted_return', 'source_sha256', 'window']).to_csv(output / 'split_continuity_review.csv', index=False, float_format='%.17g')
    frame = pd.read_csv(source / 'prepared/3134.T.csv', index_col=0, parse_dates=True, float_precision='round_trip').loc[:'2026-09-18']
    columns = ['buy_signal', 'sell_signal', 'ready']
    original = screening_signals(frame.loc['2024-01-04':], ANTI_310).loc['2026-01-05':, columns]
    truncated = screening_signals(frame.loc['2025-11-04':], ANTI_310).loc['2026-01-05':, columns]
    if not original.equals(truncated) or len(original) != 175:
        raise ValueError('3134の準備期間影響を切り分けられない')
    comparison = original.add_suffix('_original').join(truncated.add_suffix('_after_event'))
    comparison.to_csv(output / '3134_warmup_signal_check.csv', index_label='date')
    evidence = ROOT / 'artifacts/finite-capital-universe-v7-20261107-01/sources/price_3134.T_2025.html'
    state = dict(status='awaiting_input_decision_before_backtest',
                 approval_call='call_7ae8fda1a75b434d92c95d6b69524928',
                 split_events_checked=events, split_neighborhood_candidates=len(rows),
                 blocking_tickers=['8227.T'],
                 other_candidate_note='3671.Tは240円から320円への上昇。30%超だけでは価格不正とは断定しない。',
                 warmup_3134=dict(unchanged_signal_sessions=175,
                                 saved_alternate_source=str(evidence.relative_to(ROOT)),
                                 saved_alternate_sha256=digest(evidence),
                                 note='保存別資料に2025/10/30の1→2.20分割。評価期間前で、当該日以前を使わない計算との全判定一致。補正・除外は適用していない。'),
                 inputs_sha256=digest(output / 'inputs.pickle'),
                 preliminary_preparation_sha256=digest(output / 'preparation.json'),
                 phase_code_sha256=digest(Path(__file__)),
                 backtests_started=0, new_downloads=0, price_changes=0,
                 proposed_action='8227.Tは固定一覧に保持し、今回の両方式の全評価期間で新規購入不可とする。承認前は適用しない。')
    if state['inputs_sha256'] != preparation['input_sha256']:
        raise ValueError('準備済み入力の変更')
    (output / 'input-review-hold.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(state, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
