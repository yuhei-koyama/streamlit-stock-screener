"""R基準の段階更新と日足の価格出口を扱う。"""
from dataclasses import dataclass
import math


PROFIT_R = 3
EXIT_SETS = {'ab': ('A', 'B'), 'cd': ('C', 'D')}


def update_breakeven(position, close, trigger, commission, slippage):
    """終値到達後、残存取得原価を回収する翌営業日用ストップを設定する。"""
    if not math.isfinite(close) or close < position['entry_price'] * (1 + trigger):
        return False
    floor = position['entry_cost'] / position['quantity'] / ((1 - commission) * (1 - slippage))
    if floor <= position['stop']:
        return False
    position['stop'] = floor
    return True


def update_profit_trailing(position, close, distance, commission, slippage):
    """利益8%到達後、費用込み建値を下限に最高終値へ追随する。"""
    if not math.isfinite(close):
        return False
    peak = max(position.get('trailing_highest_close', position['entry_price']), close)
    position['trailing_highest_close'] = peak
    if close >= position['entry_price'] * 1.08:
        position['trailing_active'] = True
    if not position.get('trailing_active', False):
        return False
    floor = position['entry_cost'] / position['quantity'] / ((1-commission) * (1-slippage))
    stop = max(position['stop'], floor, peak * (1-distance))
    changed = stop > position['stop']
    position['stop'] = stop
    return changed


def update_early_protection(position, close, trigger, floor_mode, commission, slippage):
    """0%指定では購入価格を厳密に上回る終値で保護を有効化する。"""
    if not math.isfinite(close):
        return False
    reached = close > position['entry_price'] if trigger == 0 else close >= position['entry_price']*(1+trigger)
    if not reached and not position.get('protection_active', False):
        return False
    position['profit_triggered'] = True
    position['protection_active'] = True
    floor = position['entry_price']
    if floor_mode == 'cost':
        floor = position['entry_cost']/position['quantity']/((1-commission)*(1-slippage))
    stop = max(position['stop'], floor)
    changed = stop > position['stop']
    position['stop'] = stop
    return changed


def update_atr_protection(position, close, atr, trigger, multiple, commission, slippage):
    """利益到達後、ATRが準備できた引けから最高終値へ追随する。"""
    if not math.isfinite(close):
        return False
    peak = max(position.get('trailing_highest_close', position['entry_price']), close)
    position['trailing_highest_close'] = peak
    if close >= position['entry_price']*(1+trigger):
        position['profit_triggered'] = True
    if not position.get('profit_triggered', False) or not math.isfinite(atr) or atr <= 0:
        return False
    position['protection_active'] = True
    floor = position['entry_cost']/position['quantity']/((1-commission)*(1-slippage))
    stop = max(position['stop'], floor, peak-multiple*atr)
    changed = stop > position['stop']
    position['stop'] = stop
    return changed


@dataclass(frozen=True)
class PriceExit:
    base_price: float
    reason: str
    apply_slippage: bool = True
    ambiguous: bool = False


def initialize_ratchet(position, initial_stop, reference_stop=None, profit_multiple=PROFIT_R):
    if not math.isfinite(profit_multiple) or profit_multiple <= 0:
        raise ValueError('利確倍率は有限の正数が必要です')
    risk = position['entry_price'] * (initial_stop if reference_stop is None else reference_stop)
    base_stop = position['entry_price'] - position['entry_price'] * initial_stop
    position['initial_stop_price'] = base_stop
    position.update(initial_risk=risk, ratchet_step=0, profit_multiple=profit_multiple,
                    stop=base_stop,
                    target=position['entry_price'] + profit_multiple * risk)


def update_ratchet(position, close, policy):
    """終値の到達段階を求め、次の営業日用の注文水準へ更新する。"""
    price, risk = position['entry_price'], position['initial_risk']
    previous = position['ratchet_step']
    step = max(previous, math.floor((close - price) / risk))
    # 除算の丸めで段階を誤らないよう、価格の境界を直接比較する。
    if close < price + step * risk:
        step -= 1
    if close >= price + (step + 1) * risk:
        step += 1
    if step <= previous:
        return False
    position['ratchet_step'] = step
    position['stop'] = position.get('initial_stop_price', price - risk) + step * risk
    if policy in ('D', 'F'):
        position['target'] = price + (position.get('profit_multiple', PROFIT_R) + step) * risk
    return True


def price_exit(position, row, include_intraday=False):
    """寄付を先に判定し、日足内の両価格到達はストップ優先にする。"""
    stop, target = position['stop'], position.get('target')
    if row.Open <= stop:
        return PriceExit(float(row.Open), 'gap_stop')
    if target is not None and row.Open >= target:
        return PriceExit(float(target), 'take_profit', apply_slippage=False)
    if not include_intraday:
        return None
    stop_hit = row.Low <= stop
    target_hit = target is not None and row.High >= target
    if stop_hit:
        return PriceExit(float(stop), 'stop', ambiguous=bool(target_hit))
    if target_hit:
        return PriceExit(float(target), 'take_profit', apply_slippage=False)
    return None
