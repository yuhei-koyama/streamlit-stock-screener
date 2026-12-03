"""調整価格の探索用に、年内損益通算と税金の資金拘束を管理する。"""
from dataclasses import dataclass, field
import math

import pandas as pd

from .trading_calendar import HOLIDAY_DATES, POLICY_2026, calendar_metadata


TAX_MODEL = 'annual_settlement_year_reserve_v1'


def settlement_sessions(policy=None):
    """祝日・年末年始を除く決済営業日。売買だけの臨時停止日は含める。"""
    metadata = calendar_metadata(policy or POLICY_2026)
    days = pd.date_range(metadata['start'], metadata['end'])
    holidays = pd.DatetimeIndex(metadata.get('holiday_dates', HOLIDAY_DATES))
    holidays = holidays.difference(pd.DatetimeIndex(['2020-10-01']))
    mask = ((days.dayofweek < 5) & ~days.isin(holidays)
            & ~((days.month == 1) & (days.day <= 3))
            & ~((days.month == 12) & (days.day == 31)))
    return days[mask]


@dataclass
class CapitalTaxLedger:
    """増税分を約定時に拘束し、還付は受渡日の朝に利用可能とする近似。"""

    rate: float
    sessions: pd.DatetimeIndex
    realized_by_year: dict = field(default_factory=dict)
    tax_by_year: dict = field(default_factory=dict)
    pending_refunds: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def __post_init__(self):
        if not math.isfinite(self.rate) or not 0 <= self.rate < 1:
            raise ValueError('税率は0以上1未満が必要です')
        if (self.sessions.empty or not self.sessions.is_unique
                or not self.sessions.is_monotonic_increasing):
            raise ValueError('決済営業日は昇順・一意が必要です')

    @property
    def liability(self):
        return sum(self.tax_by_year.values())

    @property
    def receivable(self):
        return sum(amount for _, amount in self.pending_refunds)

    def settlement_date(self, date):
        date = pd.Timestamp(date)
        index = self.sessions.get_indexer([date])[0]
        lag = 3 if date < pd.Timestamp('2019-07-16') else 2
        if index < 0 or index + lag >= len(self.sessions):
            raise ValueError(f'受渡日の決済カレンダーが不足しています {date}')
        return self.sessions[index + lag]

    def sell(self, date, pnl, trade_id):
        if not math.isfinite(pnl):
            raise ValueError('実現損益が有限値ではありません')
        settlement = self.settlement_date(date)
        year = settlement.year
        realized = self.realized_by_year.get(year, 0.0) + pnl
        tax = max(realized, 0.0) * self.rate
        change = tax - self.tax_by_year.get(year, 0.0)
        self.realized_by_year[year] = realized
        self.tax_by_year[year] = tax
        reserve = max(change, 0.0)
        refund = max(-change, 0.0)
        if refund:
            self.pending_refunds.append((settlement, refund))
        self.events.append(dict(trade_id=trade_id, trade_date=pd.Timestamp(date),
            settlement_date=settlement, tax_year=year, realized_pnl=pnl,
            cumulative_year_pnl=realized, cumulative_year_tax=tax,
            tax_change=change, reserved=reserve, refund_receivable=refund))
        return reserve

    def release(self, date):
        refund = sum(amount for due, amount in self.pending_refunds if due <= date)
        self.pending_refunds = [(due, amount) for due, amount in self.pending_refunds
                                if due > date]
        return refund
