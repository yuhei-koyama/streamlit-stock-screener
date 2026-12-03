"""固定2方式の原票・入力・保存集計を別式で照合し、日本語結果を保存する。"""
from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_unseen_2026 import OUTPUT, AUDIT, PERIOD, SETTINGS, configuration
from scripts.run_after_tax_search import read_pickle
from scripts.run_and_swing_capital import write_json
from scripts.run_exit_ef_comparison import load_case, verify_files
from scripts.review_cash_allocation import replay, checked
from scripts.review_holding_rotation import audit_rotation
from scripts.review_whole_share_comparison import read_table
from scripts.evaluate_whole_share_conditions import curve_metrics
from stock_screener.whole_share_backtest import compile_context
from stock_screener.linda_versions import ANTI_310
from stock_screener.finite_capital import drawdown_periods
from stock_screener.exploratory_data import digest


def review_input():
    old_market, old_actions, old_days, old_nav, old_flags = read_pickle(OUTPUT / 'inputs.pickle')
    market, actions, days, nav, flags = read_pickle(OUTPUT / 'approved-input/inputs.pickle')
    if set(old_market) != set(market) or len(market) != 3641 or old_actions != actions:
        raise ArithmeticError('対象または企業行動が変化')
    pd.testing.assert_index_equal(old_days, days)
    pd.testing.assert_series_equal(old_nav, nav)
    for ticker in market:
        expected_frame = old_market[ticker].copy()
        expected_flags = old_flags[ticker].copy()
        if ticker == '8227.T':
            expected_frame['CanBuy'] = False
            expected_flags['buy_signal'] = False
        pd.testing.assert_frame_equal(expected_frame, market[ticker])
        pd.testing.assert_frame_equal(expected_flags, flags[ticker])
    manifest = json.loads((ROOT / 'artifacts/swing-matched-20261115-02/source-manifest.json').read_text(encoding='utf-8'))
    raw_by_ticker = {r['ticker']: r for r in manifest['assets']}
    points, events = 0, 0
    for ticker, frame in market.items():
        asset = raw_by_ticker[ticker]
        source = Path(asset['source'])
        if digest(source) != asset['sha256']:
            raise ValueError('原本変更 ' + ticker)
        raw = pd.read_csv(source, index_col=0, parse_dates=True, float_precision='round_trip')
        ratios = raw['Stock Splits'].where(raw['Stock Splits'].gt(0), 1.)
        # 入力準備のイベントごとの積ではなく、全行の逆順累積積で接続する。
        future = ratios.iloc[::-1].cumprod().iloc[::-1] / ratios
        aligned = raw.reindex(frame.index)
        expected = aligned[['Open', 'High', 'Low', 'Close']].mul(future.reindex(frame.index), axis=0)
        checked(expected.to_numpy(), frame[['Open', 'High', 'Low', 'Close']].to_numpy())
        checked(aligned.Volume / future.reindex(frame.index), frame.Volume)
        expected_actions = {}
        for i, date in enumerate(days):
            if date not in raw.index:
                continue
            ratio = float(ratios.at[date])
            dividend = float(raw.at[date, 'Dividends'] * future.at[date])
            if ratio != 1 or dividend != 0:
                expected_actions[i] = (ratio, dividend)
        if set(expected_actions) != set(actions[ticker]):
            raise ArithmeticError('企業行動日不一致 ' + ticker)
        for i, value in expected_actions.items():
            checked(value, actions[ticker][i])
        points += len(frame)
        events += len(expected_actions)
    checks = dict(status='passed', stocks=len(market), native_price_rows=points,
                  corporate_action_events=events, unchanged_original=True,
                  approved_eligibility_only=['8227.T'], new_price_changes=0)
    write_json(OUTPUT / 'independent-input-checks.json', checks)
    return market, actions, days, nav, flags, checks


def down_details(curve):
    periods = drawdown_periods(curve)
    if periods.empty:
        return dict(max_dd_recovery_sessions=0, max_dd_recovered=True, longest_underwater_sessions=0)
    worst = periods.loc[periods.max_drawdown.idxmin()]
    return dict(max_dd_peak=str(worst.peak_date.date()), max_dd_trough=str(worst.trough_date.date()),
                max_dd_recovery_sessions=int(worst.trading_sessions), max_dd_recovered=bool(worst.recovered),
                max_dd_recovery_date=str(worst.recovery_date.date()) if pd.notna(worst.recovery_date) else None,
                longest_underwater_sessions=int(periods.trading_sessions.max()))


def run():
    started = time.perf_counter()
    state = json.loads((OUTPUT / 'run.json').read_text(encoding='utf-8'))
    if state['status'] != 'calculated_and_accounting_checked':
        raise ValueError('試算未完了または最終照合済み')
    verify_files(ROOT, state['identity']['inputs'])
    verify_files(ROOT, state['identity']['code'])
    verify_files(OUTPUT / 'execution-code', state['identity']['code'])
    market, actions, days, nav, flags, input_checks = review_input()
    ctx = compile_context(market, flags, actions, days, ANTI_310)
    summary = pd.read_csv(OUTPUT / 'all_conditions.csv', float_precision='round_trip')
    ranking = pd.read_csv(OUTPUT / 'ranking_with_all_country.csv', float_precision='round_trip')
    monthly = pd.read_csv(OUTPUT / 'monthly_returns.csv', float_precision='round_trip')
    saved_down = read_table(OUTPUT / 'drawdown_periods.csv')
    if (len(summary), len(ranking), len(monthly)) != (2, 3, 27):
        raise ArithmeticError('集計件数不一致')
    detail, impacts, reviews = [], [], []
    expected_cfg = configuration(days)
    for sid, name, minimum in SETTINGS:
        row = summary[summary.setting_id.eq(sid)].iloc[0]
        path = ROOT / row.source
        verify_files(path, json.loads((path / 'completed.json').read_text(encoding='utf-8'))['hashes'])
        result = load_case(path)
        cfg = result['config']
        for key in ['start', 'end', 'initial_cash', 'purchase_budget', 'commission', 'slippage', 'initial_stop', 'tax_rate', 'calendar_policy']:
            if cfg[key] != getattr(expected_cfg, key):
                raise ArithmeticError('設定不一致 ' + key)
        if cfg.get('rotation_min_sessions') != minimum:
            raise ArithmeticError('入替え設定不一致')
        if len(result['events'].query("ticker=='8227.T'")):
            raise ArithmeticError('対象外銘柄の取引')
        curve, held, buys, check = replay(result, ctx)
        _, rotation_checks = audit_rotation(result, ctx, held)
        saved_curve = read_table(OUTPUT / 'daily_liquidation' / (row.case_id + '.csv'), index=True)
        pd.testing.assert_frame_equal(curve, saved_curve, check_exact=False, check_dtype=False, rtol=1e-10, atol=1e-5)
        risk = curve_metrics(curve.nav, 1e6)
        checked([curve.nav.iloc[-1], risk['cagr'], risk['max_drawdown'], curve.nav.iloc[-1] / 1e6 - 1],
                [row.liquidation_nav, row.liquidation_cagr, row.liquidation_max_drawdown, row.liquidation_return])
        checked(row.purchases, len(buys))
        check_monthly(monthly, sid, curve.nav)
        check_down(saved_down, row.case_id, curve.nav)
        detail.append(dict(setting_id=sid, **down_details(curve.nav)))
        if len(result['quality_impacts']):
            impacts.append(result['quality_impacts'].assign(setting_id=sid))
        reviews.append(dict(case_id=row.case_id, **check, **rotation_checks, aggregation_checked=True))
    fund = read_table(OUTPUT / 'benchmarks' / (PERIOD + '.csv'), index=True).nav
    checked(fund, nav.reindex(days) / nav.loc[days[0]] * 1e6)
    check_monthly(monthly, 'all_country', fund)
    check_down(saved_down, PERIOD + '--all_country', fund)
    fund_row = ranking[ranking.setting_id.eq('all_country')].iloc[0]
    risk = curve_metrics(fund, 1e6)
    checked([fund.iloc[-1], risk['cagr'], risk['max_drawdown']],
            [fund_row.liquidation_nav, fund_row.liquidation_cagr, fund_row.liquidation_max_drawdown])
    detail.append(dict(setting_id='all_country', **down_details(fund)))
    checked(ranking['rank'], ranking.liquidation_nav.rank(ascending=False, method='min'))
    for row in summary.itertuples():
        checked(row.excess_yen, row.liquidation_nav - fund.iloc[-1])
    pd.DataFrame(detail).to_csv(OUTPUT / 'recovery_summary.csv', index=False)
    pd.DataFrame(reviews).to_csv(OUTPUT / 'independent-case-checks.csv', index=False)
    pd.concat(impacts, ignore_index=True).to_csv(OUTPUT / 'quality_impacts.csv', index=False) if impacts else pd.DataFrame(columns=['setting_id', 'reason']).to_csv(OUTPUT / 'quality_impacts.csv', index=False)
    write_report(summary, ranking, monthly, detail, input_checks, state)
    state.update(status='completed_and_reviewed', review_seconds=time.perf_counter() - started,
                 completed_at=pd.Timestamp.now(tz='Asia/Tokyo').isoformat())
    write_json(OUTPUT / 'run.json', state)
    proof = dict(status='completed_and_reviewed', cases=2, sessions=175, monthly_rows=27,
                 input_checks=input_checks, review_seconds=state['review_seconds'],
                 hashes={str(p.relative_to(OUTPUT)): digest(p) for p in OUTPUT.rglob('*') if p.is_file() and p.name != 'completion.json'})
    write_json(OUTPUT / 'completion.json', proof)
    print('固定2方式・全日会計・価格企業行動・集計と保存証跡の最終照合完了', flush=True)


def check_monthly(saved, sid, curve):
    local = saved[saved.setting_id.eq(sid)].sort_values('month')
    ends = curve.resample('ME').last()
    returns = ends.pct_change()
    returns.iloc[0] = ends.iloc[0] / 1e6 - 1
    checked(local.nav, ends)
    checked(local.monthly_return, returns)
    checked(1e6 * np.prod(1 + local.monthly_return), curve.iloc[-1])


def check_down(saved, case_id, curve):
    local = saved[saved.case_id.eq(case_id)].drop(columns='case_id').reset_index(drop=True)
    for column in ['peak_date', 'trough_date', 'recovery_date', 'end_date']:
        local[column] = pd.to_datetime(local[column])
    pd.testing.assert_frame_equal(drawdown_periods(curve), local, check_exact=False, check_dtype=False, rtol=1e-10, atol=1e-8)


def write_report(summary, ranking, monthly, details, inputs, state):
    lines = ['# 未評価175営業日・固定2方式の予備検証', '',
             '2026年1月5日〜9月18日、各初期100万円。従来版と60営業日入替え版を、事前に固定したAnti 3/10・出口B・損切り8%・コード順で比較した。固定10万円・初回最大100株／S株、手数料0%・スリッページ0.05%、既存課税・配当近似。初日現金のみ、最初の購入可能日は1月6日。新規価格取得なし。', '',
             '株式は期末保有を売却した場合の費用・譲渡税込み清算評価。日次最大下落・月別損益も同じ清算評価。オルカンは同額非課税相当で、当時のNISA枠や購入時刻の完全一致は再現しない。保有中時価の純資産とは区別する。', '',
             '|条件|課税後清算額|増加額|期間損益率|最大下落率|購入／決済数|入替え約定|オルカン差|品質|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in ranking.itertuples():
        fund = row.setting_id == 'all_country'
        buys = '—' if fund else f'{int(row.purchases)}／{int(row.closed_trades)}'
        rotation = '—' if fund else str(int(row.rotation_executions))
        difference = '—' if fund else f'{row.excess_yen:+,.0f}円'
        lines.append(f'|{row.name}|{row.liquidation_nav:,.0f}円|{row.increase_yen:+,.0f}円|{row.liquidation_return:+.2%}|{row.liquidation_max_drawdown:.2%}|{buys}|{rotation}|{difference}|{row.quality_status}|')
    base = summary[summary.setting_id.eq('baseline')].iloc[0]
    rotation = summary[summary.setting_id.eq('rotation_60')].iloc[0]
    wins = int(summary.beats_all_country.sum())
    lines += ['', f'今回の試算額でオルカンを上回ったのは2方式中{wins}方式。60日版と従来版の課税後清算額差は{rotation.liquidation_nav-base.liquidation_nav:+,.0f}円、最大下落率差は{(rotation.liquidation_max_drawdown-base.liquidation_max_drawdown)*100:+.2f}ポイント。品質上の区分と短い期間を含めて解釈し、採用確定にはしない。', '',
              '## 下落・回復と資金利用', '',
              '|条件|最大下落の起点→底|回復・期末までの営業日数|回復済み|最長下落期間|',
              '|---|---|---:|---|---:|']
    names = dict(zip(ranking.setting_id, ranking.name))
    for row in details:
        interval = row.get('max_dd_peak', '—') + ' → ' + row.get('max_dd_trough', '—')
        lines.append(f"|{names[row['setting_id']]}|{interval}|{row['max_dd_recovery_sessions']}|{'はい' if row['max_dd_recovered'] else '未回復'}|{row['longest_underwater_sessions']}|")
    for row in summary.itertuples():
        lines.append(f'\n{row.name}：平均資金稼働率{row.average_invested_ratio:.2%}、最大1銘柄比率{row.max_position_weight:.2%}、単元購入{row.lot_purchases}件・S株購入{row.s_purchases}件、期末売却可能{row.terminal_available}。保有中価格等欠損{row.held_gap_events}件・分割端数換金近似{row.fraction_cash_events}件。')
    lines += ['', '## 月別の清算評価損益率', '',
              '|月|従来版|60日版|オルカン非課税相当|', '|---|---:|---:|---:|']
    pivot = monthly.pivot(index='month', columns='setting_id', values='monthly_return')
    for date, row in pivot.iterrows():
        label = date[:7] + ('（途中）' if date[:7] in ('2026-01', '2026-09') else '')
        lines.append(f"|{label}|{row['baseline']:+.2%}|{row['rotation_60']:+.2%}|{row['all_country']:+.2%}|")
    lines += ['', '月別は月末の清算評価の変化。1月は1月5日開始、9月は9月18日までで、各月を独立して100万円へ戻した成績ではない。2026年通年の実績ではない。', '',
              '## 年率換算は補足', '']
    for row in ranking.itertuples():
        lines.append(f'- {row.name}：短期区間の年率換算{row.liquidation_cagr:.2%}。')
    lines += ['', '約8.5か月を引き延ばした換算値であり、今後の期待年率を示さない。', '',
              '## 入力・確認できた範囲', '',
              '固定一覧3,641銘柄は保存した。承認call_54feadef25fe4ad880550d37432ffed3により8227.Tだけ全評価期間で購入対象外とし、入替えの新規候補にも数えない。原本・価格・分割記録を推測修正せず、別入力版approved-input/へ適用した。従来から名目価格の接続確認が足りない480A.Tも購入不可を継承する。3134.Tの評価前の分割欠落は、分割日以前を使わない計算との全175日判定一致を確認し、今回の補正・除外は追加していない。',
              f"原本から逆順累積積で名目OHLC・出来高を再構成し、{inputs['native_price_rows']:,}行・企業行動{inputs['corporate_action_events']:,}件を照合。価格の意味の全正確性を保証するものではない。全日現金・株数・原価・配当・税還付・清算額を別会計で再生し、全注文採否・通常売却と入替え対象・売却可能な最初の寄付を照合した。月次27行と下落回復・原票ハッシュも再確認した。",
              '利用者は本期間を別端末・別チャット等でも成績比較・条件選択に使っていないと確認した。保存済み期間の後ろ向き予備評価で、条件固定後に新しい相場を追う前向き評価とは区別する。2026年10月31日等の固定一覧による生存者・選択バイアス、取得欠損・出来高0・整数株と配当入金日・S株の売却待ち等の近似を継承する。価格品質の問題を伴う成績は参考値とし、金額が上回っても優劣・将来の再現性を確定しない。', '',
              '## 保存物', '',
              'all_conditions.csv（株式2方式）、ranking_with_all_country.csv（オルカン込み3系列）、monthly_returns.csv（月別27行）、drawdown_periods.csv、recovery_summary.csv。cases/に全原票、daily_liquidation/に日次清算評価、holdings/に日次保有、purchase_audits/・admission_checks/に全買付照合。rotation_outcomes.csvは入替えと同日購入の有無。trade_comparison.csvとwealth_difference_bridge.csvは共通・新規・見送りによる税配賦前経済損益差から税・清算費用を差し引き、最終資産差へ接続する。',
              'preparation.json・preparation-code/は初回準備、input-review-hold.json・INPUT_REVIEW.mdは追加判断前の履歴。現在の対象外承認はapproved-input/revision.json、最終状態はrun.json・completion.jsonを参照する。旧保留記録は上書きしていない。入力原本はsource_hashesのパスとハッシュへ接続し、別端末で再計算するにはその原本も必要。結果と根拠の参照用ファイルはこのフォルダーに保存している。自動実行・実注文・画面変更・コミット・pushは行っていない。', '',
              f"試算・会計・注文検算・保存は{state['seconds']:.1f}秒（準備・最終再確認・文書整理は別）。"]
    report = '\n'.join(lines) + '\n'
    (OUTPUT / 'REPORT.md').write_text(report, encoding='utf-8')
    findings = ['# 固定2方式の予備検証所見', '',
                '2026年1月5日〜9月18日、175営業日。条件は成績閲覧前に固定した。', '',
                f'従来版は{base.liquidation_nav:,.0f}円（{base.liquidation_return:+.2%}）、最大下落{base.liquidation_max_drawdown:.2%}。',
                f'60日版は{rotation.liquidation_nav:,.0f}円（{rotation.liquidation_return:+.2%}）、最大下落{rotation.liquidation_max_drawdown:.2%}。',
                f"オルカン非課税相当は{ranking[ranking.setting_id.eq('all_country')].iloc[0].liquidation_nav:,.0f}円。試算額での超過は2方式中{wins}方式。", '',
                f'60日版の従来版との差は{rotation.liquidation_nav-base.liquidation_nav:+,.0f}円。入替え約定{int(rotation.rotation_executions)}件。', '',
                '金額比較は短期の予備検証であり採用確定ではない。品質区分、固定一覧の生存者バイアスと入力・税・配当・S株の近似を引き継ぐ。年率を長期の期待値とせず、期間損益・取引数・下落と回復を重視する。詳細と月別はREPORT.md。']
    (OUTPUT / 'FINDINGS.md').write_text('\n'.join(findings) + '\n', encoding='utf-8')


if __name__ == '__main__':
    run()
