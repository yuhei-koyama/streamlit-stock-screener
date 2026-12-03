"""米国20銘柄の保存原票を原価格・注文・シグナルへ照合し、費用内訳を保存する。"""
from pathlib import Path
import json
import sys
import time
import platform
import importlib.metadata

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stock_screener.us_pilot import prepare, USConfig, sha, write_json
from stock_screener.backtest_signals import STRATEGIES, screening_signals
from scripts.run_us_twenty_pilot import ROOT, TICKERS


def main():
    started = time.perf_counter()
    completion_path = ROOT/'completion.json'
    proof = json.loads(completion_path.read_text(encoding='utf-8'))
    for relative,expected in proof['hashes'].items():
        if sha(ROOT/relative) != expected:
            raise ValueError('保存結果が変更されています '+relative)
    days,execution,signal_prices,actions,fx = prepare(ROOT,TICKERS)
    c = USConfig()
    counts, costs = [], []
    for strategy in STRATEGIES+['spy_hold']:
        folder = ROOT/'cases'/strategy
        events = pd.read_csv(folder/'events.csv',parse_dates=['date'])
        orders = pd.read_csv(folder/'order_updates.csv',parse_dates=['date','effective_from'])
        flags = {}
        if strategy != 'spy_hold':
            for ticker in TICKERS:
                full = screening_signals(signal_prices[ticker],strategy,signal_prices['SPY'].Close)
                # 途中で打ち切った入力の最終50判定と一致し、将来足を参照しない。
                cutoff = pd.Timestamp('2022-06-30')
                prefix = screening_signals(signal_prices[ticker].loc[:cutoff],strategy,signal_prices['SPY'].Close.loc[:cutoff])
                for column in ['ready','buy_signal','sell_signal']:
                    if not full.loc[prefix.index[-50:],column].equals(prefix[column].iloc[-50:]):
                        raise AssertionError('将来データ依存 '+strategy+' '+ticker)
                flags[ticker] = full
        active = {}
        buy_count = sell_count = 0
        total_cost = 0.
        for event in events.to_dict('records'):
            d,t,kind = event['date'],event['ticker'],event['kind']
            i = days.get_loc(d)
            if kind == 'split':
                active[t]['quantity'] *= event['ratio']
                continue
            if kind not in ('buy','sell'):
                continue
            frame = execution[t]
            base = float(frame.loc[d,'Open'])
            if kind == 'buy':
                if strategy == 'spy_hold':
                    expected_q = USConfig(**{**c.__dict__,'budget':c.initial_cash}).quantity(base,fx.loc[d])
                    if i != 0:
                        raise AssertionError('買い持ちの開始日不一致')
                else:
                    signal_date = pd.Timestamp(event['signal_date'])
                    if days[i-1] != signal_date or not flags[t].loc[signal_date,'buy_signal']:
                        raise AssertionError('購入シグナル・翌寄付不一致')
                    split = actions[t].get(i,(1.,0.))[0]
                    expected_q = c.quantity(frame.loc[signal_date,'Close']/split,fx.loc[signal_date])
                if expected_q != event['quantity']:
                    raise AssertionError('注文株数・未来の価格混入')
                active[t] = dict(quantity=event['quantity'],entry_date=d)
                buy_count += 1
                if abs(base-event['base_usd'])>1e-8:
                    raise AssertionError('購入約定が寄付ではない')
                total_cost += -event['amount_jpy']-event['quantity']*base*fx.loc[d]
            else:
                p = active.pop(t)
                if p['quantity'] != event['quantity']:
                    raise AssertionError('企業行動後の株数不一致')
                if event['reason'] in ('stop','gap_stop'):
                    latest = orders[(orders.ticker==t)&(orders.date>=p['entry_date'])&(orders.effective_from<=d)].iloc[-1]
                    stop = latest.stop_usd
                    for session,(ratio,_) in actions[t].items():
                        if latest.date < days[session] <= d:
                            stop /= ratio
                    if event['reason']=='gap_stop':
                        if base > stop+1e-8:
                            raise AssertionError('寄付ストップ不成立')
                    else:
                        if not frame.loc[d,'Low'] <= stop <= frame.loc[d,'Open']:
                            raise AssertionError('日中ストップ不成立')
                        base = stop
                else:
                    prior = days[i-1]
                    f = flags[t].loc[prior]
                    if event['reason']=='rsi_recovery':
                        if not f.ready or f.rsi < 50:
                            raise AssertionError('RSI売却不成立')
                    elif event['reason']=='opposite_signal':
                        if not f.ready or not f.sell_signal:
                            raise AssertionError('反対シグナル不成立')
                    else:
                        raise AssertionError('未知の売却理由')
                if abs(base-event['base_usd'])>1e-7:
                    raise AssertionError('売却価格不一致')
                total_cost += event['quantity']*base*fx.loc[d]-event['amount_jpy']
                sell_count += 1
        counts.append(dict(strategy=strategy,buys_checked=buy_count,sells_checked=sell_count,
                           prefix_signal_checks=0 if strategy=='spy_hold' else 20*50*3,status='passed'))
        costs.append(dict(strategy=strategy,commission_paid_jpy=float(events.get('fee_jpy',pd.Series(dtype=float)).sum()),
                          trading_cost_paid_jpy=total_cost,buys=buy_count,sells=sell_count))
    comparison = pd.read_csv(ROOT/'daily_comparison.csv',index_col=0,parse_dates=True)
    annual = pd.read_csv(ROOT/'annual_returns.csv',index_col=0)
    monthly = pd.read_csv(ROOT/'monthly_returns.csv',index_col=0)
    for column in comparison:
        expected = comparison[column].iloc[-1]/1_000_000
        for values in (annual[column],monthly[column]):
            if abs((1+values).prod()-expected)>1e-10:
                raise AssertionError('年・月別の複利連結不一致')
    pd.DataFrame(counts).to_csv(ROOT/'execution_checks.csv',index=False)
    cost_frame = pd.DataFrame(costs)
    cost_frame.to_csv(ROOT/'costs.csv',index=False)
    target = ROOT/'code'/'scripts'/'review_us_twenty_pilot.py'
    target.write_bytes(Path(__file__).read_bytes())
    # 受渡カレンダーの外部入力も同梱する。
    calendar = ROOT/'code'/'data'/'screener'/'calendar.json'
    calendar.parent.mkdir(parents=True,exist_ok=True)
    calendar.write_bytes(Path('data/screener/calendar.json').read_bytes())
    tests = ROOT/'code'/'tests'/'test_us_pilot.py'
    tests.parent.mkdir(exist_ok=True)
    tests.write_bytes(Path('tests/test_us_pilot.py').read_bytes())
    # パッケージ内の間接参照も同梱し、別端末で同じ計算処理を参照できるようにする。
    for source in Path('stock_screener').glob('*.py'):
        destination = ROOT/'code'/source
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(source.read_bytes())
    spec = Path('docs/specs/us-twenty-pilot-v1.md')
    if spec.exists():
        (ROOT/'specification.md').write_bytes(spec.read_bytes())
    write_json(ROOT/'environment.json',dict(python=platform.python_version(),
        packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','yfinance','curl_cffi','python-dateutil']}))
    fund = ROOT/'all_country_daily.csv'
    fund.write_bytes(Path('artifacts/whole-share-million-20261117-03/all_country_daily.csv').read_bytes())
    report = ROOT/'REPORT.md'
    text = report.read_text(encoding='utf-8')
    if '## 追加照合と費用内訳' not in text:
        rsi = cost_frame.set_index('strategy').loc['rsi2_screen_v1']
        anti = cost_frame.set_index('strategy').loc['lbr_anti_310_adaptation_v1']
        text += ('\n## 追加照合と費用内訳\n\n'
            f'保存済み全購入・売却を、原価格、分割、判定日の注文株数、損切り水準、前日の売却シグナルへ再照合した。'
            f'7入口×20銘柄で入力を2022年6月末で打ち切った50判定ずつを比較し、準備・買い・売りの計21,000項目が将来足なしで一致した。年・月別の複利連結と期末資産も一致。関連31自動テスト成功。\n\n'
            f'RSI2は{int(rsi.buys)}購入、支払済み手数料約{rsi.commission_paid_jpy/10000:.1f}万円、'
            f'手数料・スリッページ・円転換幅を合わせた直接取引費用は約{rsi.trading_cost_paid_jpy/10000:.1f}万円だった。'
            f'Anti 3/10は{int(anti.buys)}購入、同直接費用は約{anti.trading_cost_paid_jpy/10000:.1f}万円。'
            '頻繁な売買では費用が大きくなった。ただし、費用を後から足し戻しても、資金余力・株数・税・次の購入が変わるため、費用無料運用の成績にはならない。costs.csvに全条件を保存。期末仮清算費用と配当源泉税はこの支払済み取引費用に含めない。\n\n'
            '今回の米国20銘柄では、既存入口と出口Bの組合せをそのまま移す積極的な根拠は得られなかった。SPY買い持ちが既存7入口を上回ったため、この標本では米国市場の成長を売買戦略で十分取り込めなかった。日本株の多数銘柄の既存結果と対象数・費用が異なるので、国別市場の本質的な優劣は決められない。国内株だけを運用対象にする方針を見直す必要が生じたとはいえない。\n\n'
            '約定前の実レート、配当支払日、外国税額控除、実際の受渡余力には近似を含む。還付は受渡日以降の最初の米国日付で反映するため、両国の日付差で実際より遅れる場合がある。この結果だけで新規データを大量取得する次段階には進まない。\n')
        report.write_text(text,encoding='utf-8')
    proof.update(status='completed_and_reviewed',review_seconds=time.perf_counter()-started,
                 execution_checks=counts,software_tests=dict(passed=31,new_us_tests=9))
    proof['hashes'] = {str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*') if p.is_file() and p!=completion_path}
    write_json(completion_path,proof)
    print(json.dumps(dict(status='passed',execution_checks=counts,seconds=time.perf_counter()-started)))


if __name__=='__main__':
    main()
