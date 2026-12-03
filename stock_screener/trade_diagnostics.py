"""保存済み売買の要因診断。資金配分を変更する新規バックテストは行わない。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .volatility import wilder_atr


FEATURE_NAMES = ('turnover20', 'above200', 'ma20_gap', 'atr_rate', 'rsi2',
                 'relative20', 'return20', 'return60', 'volume_ratio', 'market_up', 'market_return20')
HORIZONS = (1, 5, 20, 60)


@dataclass
class DiagnosticMarket:
    tickers: tuple
    days: pd.DatetimeIndex
    quotes: np.ndarray
    valid: np.ndarray
    scale: np.ndarray
    split_steps: np.ndarray
    dividends: np.ndarray
    features: np.ndarray
    fund: np.ndarray

    def __post_init__(self):
        self.ticker_index = {ticker: i for i, ticker in enumerate(self.tickers)}
        self.invalid_cumulative = np.cumsum(~self.valid, axis=1)


def checked(actual, expected):
    if not np.allclose(actual, expected, rtol=1e-10, atol=1e-5, equal_nan=True):
        raise ArithmeticError('診断原票の独立照合が一致しません')


def entry_features(frame, turnover, reference, rsi2):
    close = frame.Close
    ma20, ma200 = close.rolling(20).mean(), close.rolling(200).mean()
    market200 = reference.rolling(200).mean()
    return pd.DataFrame(dict(
        turnover20=turnover.reindex(frame.index).rolling(20).mean(),
        above200=np.where(ma200.notna() & close.notna(), close >= ma200, np.nan),
        ma20_gap=close / ma20 - 1, atr_rate=wilder_atr(frame) / close,
        rsi2=rsi2.reindex(frame.index),
        relative20=(close / close.shift(20)) / (reference / reference.shift(20)) - 1,
        return20=close / close.shift(20) - 1, return60=close / close.shift(60) - 1,
        volume_ratio=frame.Volume / frame.Volume.shift(1).rolling(20).mean(),
        market_up=np.where(market200.notna() & reference.notna(), reference >= market200, np.nan),
        market_return20=reference / reference.shift(20) - 1), index=frame.index)


def forward_returns(market, ticker_indices, sessions, horizon, entry_prices=None):
    """売買費用・配当源泉税後、譲渡税前の独立1単位の先行価格診断。"""
    t = np.asarray(ticker_indices, dtype=int)
    s = np.asarray(sessions, dtype=int)
    end = s + horizon
    inside = (s >= 0) & (end < len(market.days))
    safe_s = np.clip(s, 0, len(market.days) - 1)
    safe_e = np.clip(end, 0, len(market.days) - 1)
    invalid = market.invalid_cumulative[t, safe_e] - market.invalid_cumulative[t, safe_s]
    complete = inside & market.valid[t, safe_s] & (invalid == 0)
    denominator = market.quotes[t, safe_s, 0] * 1.0005 if entry_prices is None else np.asarray(entry_prices, float)
    numerator = (market.quotes[t, safe_e, 3] * .9995 * market.scale[t, safe_e]
                 + market.dividends[t, safe_e] - market.dividends[t, safe_s]) / market.scale[t, safe_s]
    returns = np.divide(numerator, denominator, out=np.full(len(t), np.nan),
                        where=complete & np.isfinite(denominator) & (denominator > 0)) - 1
    fund = market.fund[safe_e] / market.fund[safe_s] - 1
    return returns, np.where(inside, fund, np.nan), complete


def feature_rows(market, tickers, signal_dates):
    ticker_indices = np.array([market.ticker_index[t] for t in tickers], dtype=int)
    sessions = market.days.get_indexer(pd.DatetimeIndex(signal_dates))
    if (sessions < 0).any():
        raise ValueError('シグナル日が評価期間外です')
    return pd.DataFrame(market.features[ticker_indices, sessions], columns=FEATURE_NAMES)


def categories(frame):
    frame = frame.copy()
    frame['liquidity_band'] = pd.cut(frame.turnover20, [-np.inf, 1e8, 1e9, np.inf],
        labels=['1億円未満', '1〜10億円', '10億円以上'], right=False).astype(object).fillna('不明')
    for column, output in [('above200', 'stock_trend'), ('market_up', 'market_trend')]:
        frame[output] = np.select([frame[column].isna(), frame[column].eq(1)],
                                  ['不明', '200日線以上'], default='200日線未満')
    frame['gap_band'] = pd.cut(frame.entry_gap, [-np.inf, 0, .01, .03, np.inf],
        labels=['下窓', '0〜1%', '1〜3%', '3%以上'], right=False).astype(object).fillna('不明')
    frame['atr_band'] = pd.cut(frame.atr_rate, [-np.inf, .02, .04, np.inf],
        labels=['2%未満', '2〜4%', '4%以上'], right=False).astype(object).fillna('不明')
    frame['rsi_band'] = pd.cut(frame.rsi2, [-np.inf, 10, 50, 90, np.inf],
        labels=['10未満', '10〜50', '50〜90', '90以上'], right=False).astype(object).fillna('不明')
    frame['relative_band'] = np.select([frame.relative20.isna(), frame.relative20.ge(0)],
                                       ['不明', '市場以上'], default='市場未満')
    return frame


def candidate_diagnostics(market, events, rejected):
    buys = events[events.kind.eq('buy')][['ticker', 'date', 'signal_date', 'quantity', 'amount']].copy()
    buys['executed'] = True
    buys['reason'] = 'executed'
    skipped = rejected.reindex(columns=['ticker', 'date', 'signal_date', 'reason']).copy()
    skipped['executed'] = False
    frame = pd.concat([part for part in (buys, skipped) if not part.empty], ignore_index=True)
    if frame.duplicated(['ticker', 'date']).any():
        raise ValueError('同一日の候補が重複しています')
    signal_sessions = market.days.get_indexer(frame.signal_date)
    entry_sessions = market.days.get_indexer(frame.date)
    if (signal_sessions < 0).any() or not np.array_equal(entry_sessions, signal_sessions + 1):
        raise ValueError('候補のシグナル日と注文日が翌営業日になっていません')
    indices = np.array([market.ticker_index[t] for t in frame.ticker])
    feature = feature_rows(market, frame.ticker, frame.signal_date)
    frame = pd.concat([frame.reset_index(drop=True), feature], axis=1)
    next_split = market.split_steps[indices, entry_sessions]
    prior_close = market.quotes[indices, signal_sessions, 3] / next_split
    frame['entry_gap'] = market.quotes[indices, entry_sessions, 0] / prior_close - 1
    reference_price = prior_close * 1.0005
    valid_price = np.isfinite(reference_price) & (reference_price > 0)
    quantity = np.divide(100_000., reference_price, out=np.zeros(len(frame)), where=valid_price)
    frame['reference_quantity'] = np.clip(np.floor(quantity), 0, 100).astype(int)
    if frame.executed.any():
        checked(frame.loc[frame.executed, 'reference_quantity'], frame.loc[frame.executed, 'quantity'])
    frame['order_type'] = np.select([frame.reference_quantity.eq(100), frame.reference_quantity.gt(0)],
                                    ['lot', 'S'], default='budget_unavailable')
    for horizon in HORIZONS:
        returns, fund, valid = forward_returns(market, indices, entry_sessions, horizon)
        frame[f'forward_{horizon}'] = returns
        frame[f'excess_{horizon}'] = returns - fund
        frame[f'valid_{horizon}'] = valid
    frame = frame.sort_values(['date', 'ticker']).reset_index(drop=True)
    frame['queue_rank'] = frame.groupby('date').cumcount() + 1
    frame['queue_band'] = pd.cut(frame.queue_rank, [0, 10, 50, np.inf],
        labels=['1〜10番', '11〜50番', '51番以降']).astype(object)
    frame = categories(frame)
    # 購入件数と当日の保有状態を固定した、候補順位だけの参考診断。
    frame['daily_bought_count'] = frame.groupby('date').executed.transform('sum')
    t = np.array([market.ticker_index[ticker] for ticker in frame.ticker])
    s = market.days.get_indexer(frame.date)
    possible = (market.valid[t, s] & frame.reference_quantity.gt(0).to_numpy()
                & (frame.reference_quantity.to_numpy() * market.quotes[t, s, 0] * 1.0005 <= 100_000. + 1e-8)
                & ~frame.reason.eq('duplicate_position').to_numpy())
    frame['eligible_priority'] = possible
    for feature, name in [('turnover20', 'liquidity'), ('relative20', 'relative_strength')]:
        rank = frame[feature].where(possible).groupby(frame.date).rank(ascending=False, method='first')
        frame[name + '_rank'] = rank
        frame['selected_' + name] = rank.le(frame.daily_bought_count)
    return frame


def active_order(orders, market, ticker_index, trigger_session, exit_session):
    if orders.empty:
        return np.nan, np.nan
    trigger_date = market.days[trigger_session]
    available = orders[orders.effective_from.le(trigger_date) & orders.date.le(trigger_date)]
    if available.empty:
        return np.nan, np.nan
    row = available.iloc[-1]
    source_session = market.days.get_loc(row.date)
    ratio = market.scale[ticker_index, exit_session] / market.scale[ticker_index, source_session]
    return float(row.stop) / ratio, float(row.target) / ratio if pd.notna(row.target) else np.nan


def trade_diagnostics(market, events, trades, positions, terminal, orders):
    """整数株・分割端数・配当を原票から追跡し、全購入の価格経路を診断。"""
    event_groups = {key: group for key, group in events.groupby('trade_id', sort=False)}
    trade_records = trades.set_index('trade_id').to_dict('index') if len(trades) else {}
    position_records = positions.set_index('trade_id').to_dict('index') if len(positions) else {}
    terminal_records = terminal.set_index('trade_id').to_dict('index') if len(terminal) else {}
    order_groups = {key: group.sort_values(['effective_from', 'date'], kind='stable')
                    for key, group in orders.groupby('trade_id', sort=False)}
    rows = []
    for buy in events[events.kind.eq('buy')].itertuples():
        ticker = buy.ticker
        ti = market.ticker_index[ticker]
        entry_session = market.days.get_loc(buy.date)
        group = event_groups[buy.trade_id]
        sales = group[group.kind.eq('sell')]
        empty = group[group.kind.eq('empty_position')]
        closed = bool(len(sales) or len(empty))
        if len(sales):
            sale = sales.iloc[-1]
            end_date, proceeds, exit_price = sale.date, float(sale.amount), float(sale.price)
            meta = trade_records[buy.trade_id]
            reason = meta['exit_reason']
        elif len(empty):
            end_date, proceeds, exit_price = empty.iloc[-1].date, 0., np.nan
            meta = {}
            reason = 'fraction_cash_only'
        else:
            source = terminal_records[buy.trade_id]
            end_date, proceeds, exit_price = market.days[-1], source['proceeds'], source['price']
            meta = position_records[buy.trade_id]
            reason = 'terminal_mark'
        end_session = market.days.get_loc(end_date)
        cost = -float(buy.amount)
        dividends = float(group.loc[group.kind.eq('dividend'), 'amount'].sum())
        fractions = float(group.loc[group.kind.eq('fraction_cash'), 'amount'].sum())
        pnl = proceeds + dividends + fractions - cost
        if buy.trade_id in trade_records:
            checked(pnl, trade_records[buy.trade_id]['net_pnl'])
        stop_session = end_session if closed else end_session + 1
        sessions = np.arange(entry_session, stop_session)
        quantities = np.full(len(sessions), float(buy.quantity))
        for split in group[group.kind.eq('split')].itertuples():
            quantities[sessions >= market.days.get_loc(split.date)] = split.quantity_after
        income = np.zeros(len(sessions))
        for flow in group[group.kind.isin(['dividend', 'fraction_cash'])].itertuples():
            income[sessions >= market.days.get_loc(flow.date)] += flow.amount
        valid = market.valid[ti, sessions]
        close_pnl = quantities * market.quotes[ti, sessions, 3] * .9995 + income - cost
        high_pnl = quantities * market.quotes[ti, sessions, 1] * .9995 + income - cost
        low_pnl = quantities * market.quotes[ti, sessions, 2] * .9995 + income - cost
        comparable_values = close_pnl[valid]
        peak = float(max(np.max(comparable_values), pnl)) if len(comparable_values) else pnl
        trough = float(min(np.min(comparable_values), pnl)) if len(comparable_values) else pnl
        quality_interval = np.arange(entry_session, end_session + 1)
        full_path = bool(market.valid[ti, quality_interval].all())
        fraction_event = bool(group.kind.eq('fraction_cash').any())
        signal_session = market.days.get_loc(buy.signal_date)
        feature = dict(zip(FEATURE_NAMES, market.features[ti, signal_session]))
        split_ratio = market.split_steps[ti, entry_session]
        previous_close = market.quotes[ti, signal_session, 3] / split_ratio
        trigger_date = meta.get('trigger_date', pd.NaT)
        trigger_date = pd.Timestamp(trigger_date) if pd.notna(trigger_date) else pd.NaT
        trigger_session = market.days.get_loc(trigger_date) if pd.notna(trigger_date) else end_session
        levels = order_groups.get(buy.trade_id, pd.DataFrame())
        stop, target = active_order(levels, market, ti, trigger_session, end_session)
        closing_quantity = float(sales.iloc[-1].quantity) if len(sales) else float(meta.get('quantity', 0))
        ratio = market.scale[ti, end_session] / market.scale[ti, trigger_session]
        trigger_close = market.quotes[ti, trigger_session, 3] / ratio
        s_price_exit = closed and str(reason).startswith('S_next_open_')
        delay_delta = (exit_price - trigger_close * .9995) * closing_quantity if s_price_exit else np.nan
        stop_delta = (exit_price - stop * .9995) * closing_quantity if closed and 'stop' in reason else np.nan
        record = dict(trade_id=buy.trade_id, ticker=ticker, signal_date=buy.signal_date,
            entry_date=buy.date, end_date=end_date, closed=closed, exit_reason=reason,
            order_type=buy.order_type, entry_quantity=buy.quantity, entry_cost=cost,
            pnl=pnl, net_return=pnl / cost, dividends_net=dividends, fraction_cash=fractions,
            holding_sessions=end_session - entry_session,
            peak_close_pnl=peak, max_close_return=peak / cost, worst_close_return=trough / cost,
            giveback_reference=max(peak - pnl, 0.),
            positive_profit_given_back=max(peak - max(pnl, 0.), 0.),
            profitable_then_loss=peak > 0 and pnl < 0,
            profit_capture_ratio=pnl / peak if peak > 0 else np.nan,
            peak_high_reference=float(max(np.max(high_pnl[valid]), pnl)) if valid.any() else pnl,
            trough_low_reference=float(min(np.min(low_pnl[valid]), pnl)) if valid.any() else pnl,
            complete_path=full_path and not fraction_event,
            invalid_holding_sessions=int((~market.valid[ti, quality_interval]).sum()),
            fractional_action=fraction_event, entry_gap=market.quotes[ti, entry_session, 0] / previous_close - 1,
            s_price_exit=s_price_exit, trigger_date=trigger_date,
            trigger_to_exit_sessions=end_session - trigger_session if pd.notna(trigger_date) else np.nan,
            delay_close_reference_delta=delay_delta, stop_at_reference=stop,
            target_at_reference=target, stop_fill_reference_delta=stop_delta,
            year=buy.date.year, **feature)
        for horizon in HORIZONS:
            returns, fund, valid_forward = forward_returns(market, [ti], [entry_session], horizon)
            record[f'forward_{horizon}'] = returns[0]
            record[f'excess_{horizon}'] = returns[0] - fund[0]
        for horizon in (1, 5, 20):
            extension, _, _ = forward_returns(market, [ti], [end_session], horizon,
                                               entry_prices=[exit_price])
            record[f'post_exit_{horizon}'] = extension[0] if closed else np.nan
        rows.append(record)
    frame = categories(pd.DataFrame(rows))
    frame['holding_band'] = pd.cut(frame.holding_sessions, [-1, 5, 20, 60, np.inf],
        labels=['0〜5日', '6〜20日', '21〜60日', '61日以上']).astype(object)
    return frame


def trade_groups(frame):
    rows = []
    fields = ['year', 'liquidity_band', 'stock_trend', 'market_trend', 'gap_band', 'atr_band',
              'rsi_band', 'relative_band', 'order_type', 'exit_reason', 'holding_band', 'complete_path', 'closed']
    for field in fields:
        for value, group in frame.groupby(field, dropna=False, observed=True):
            rows.append(dict(dimension=field, value=str(value), count=len(group),
                pnl=float(group.pnl.sum()), mean_return=float(group.net_return.mean()),
                median_return=float(group.net_return.median()), win_rate=float(group.pnl.gt(0).mean()),
                giveback_reference=float(group.giveback_reference.sum()),
                mean_forward20=float(group.forward_20.mean()),
                mean_post_exit20=float(group.post_exit_20.mean()), complete_path_count=int(group.complete_path.sum())))
    return pd.DataFrame(rows)


def filter_diagnostics(frame):
    """その時点で判定できた特徴別に、見送る取引の利益と損失を両方保存する。"""
    rules = [('売買代金10億円以上', 'turnover20', lambda x: x >= 1e9),
             ('売買代金1億円以上', 'turnover20', lambda x: x >= 1e8),
             ('株価200日線以上', 'above200', lambda x: x == 1),
             ('市場200日線以上', 'market_up', lambda x: x == 1),
             ('20日相対強度0以上', 'relative20', lambda x: x >= 0),
             ('20日線からの上方乖離5%以下', 'ma20_gap', lambda x: x <= .05),
             ('ATR14比率4%以下', 'atr_rate', lambda x: x <= .04),
             ('初回100株購入のみ', 'entry_quantity', lambda x: x == 100)]
    rows = []
    for quality in ('all_reference', 'complete_path_only'):
        current = frame if quality == 'all_reference' else frame[frame.complete_path]
        for name, field, rule in rules:
            known = current[field].notna()
            passed = known & rule(current[field])
            removed = current[known & ~passed]
            losses = -float(removed.loc[removed.pnl < 0, 'pnl'].sum())
            wins = float(removed.loc[removed.pnl > 0, 'pnl'].sum())
            rows.append(dict(rule=name, quality=quality, total_count=len(current),
                passed_count=int(passed.sum()), removed_count=len(removed), unknown_count=int((~known).sum()),
                kept_pnl=float(current.loc[passed, 'pnl'].sum()), removed_winners_profit=wins,
                removed_losers_loss=losses, standalone_reference_effect=losses - wins,
                unknown_pnl=float(current.loc[~known, 'pnl'].sum())))
    return pd.DataFrame(rows)


def candidate_groups(frame):
    rows = []
    for field in ('reason', 'liquidity_band', 'stock_trend', 'market_trend', 'order_type', 'queue_band'):
        for value, group in frame.groupby(field, observed=True, dropna=False):
            for horizon in HORIZONS:
                valid = group[f'forward_{horizon}'].dropna()
                rows.append(dict(dimension=field, value=str(value), horizon=horizon,
                    candidates=len(group), evaluated=len(valid), executed=int(group.executed.sum()),
                    mean_return=float(valid.mean()), win_rate=float(valid.gt(0).mean()) if len(valid) else np.nan,
                    mean_excess=float(group[f'excess_{horizon}'].mean())))
    return pd.DataFrame(rows)


def priority_diagnostics(frame):
    rows = []
    for date, day in frame.groupby('date', sort=False):
        bought = day[day.executed]
        if bought.empty:
            continue
        for name in ('liquidity', 'relative_strength'):
            selected = day[day['selected_' + name]]
            rows.append(dict(date=date, rule=name, fixed_purchase_count=len(bought),
                selected_count=len(selected), actual_valid20=int(bought.forward_20.notna().sum()),
                selected_valid20=int(selected.forward_20.notna().sum()),
                actual_mean20=float(bought.forward_20.mean()), selected_mean20=float(selected.forward_20.mean()),
                selected_tickers=' '.join(selected.ticker)))
    return pd.DataFrame(rows)
