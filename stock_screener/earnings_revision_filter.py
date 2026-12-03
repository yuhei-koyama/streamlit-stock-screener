"""会社開示の連結通期営業利益予想を使う銘柄絞り込みの試作。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date


FiscalPeriod = tuple[date, date]


@dataclass(frozen=True)
class ForecastRevision:
    """同一銘柄の比較候補。金額は同一単位の整数、欠損は None。"""

    disclosed_on: date
    available_on: date
    fiscal_period: FiscalPeriod
    prior_period: FiscalPeriod | None
    prior_operating_profit: int | None
    operating_profit: int | None

    def __post_init__(self):
        if self.available_on < self.disclosed_on:
            raise ValueError('利用可能日が開示日より前です')


@dataclass(frozen=True)
class RevisionAssessment:
    passes: bool | None
    reason: str
    revision: ForecastRevision | None = None
    age_sessions: int | None = None
    revision_percent: float | None = None


def assess_revision(
    revisions: Sequence[ForecastRevision],
    signal_day: date,
    session_positions: Mapping[date, int],
    *,
    minimum_percent: int = 10,
    max_age: int = 20,
) -> RevisionAssessment:
    """利用可能な開示だけを古い公表順に適用し、最後の予想変更を判定する。"""

    today = session_positions[signal_day]
    known = sorted({row for row in revisions if row.available_on <= signal_day},
                   key=lambda row: row.disclosed_on)
    if not known:
        return RevisionAssessment(None, '開示が利用可能になる前' if revisions else '開示なし')

    previous_date = None
    effective = None
    for row in known:
        if row.disclosed_on == previous_date:
            return RevisionAssessment(None, '同日開示の順序が未確定')
        previous_date = row.disclosed_on
        if (effective is not None and row.fiscal_period == effective.fiscal_period == row.prior_period
                and row.operating_profit is not None
                and row.prior_operating_profit == row.operating_profit == effective.operating_profit):
            # 同額を再掲した開示で直近の修正日を更新しない。
            continue
        effective = row

    age = today - session_positions[effective.available_on]
    before, after = effective.prior_operating_profit, effective.operating_profit
    if before is None or after is None:
        return RevisionAssessment(None, '比較に必要な予想値なし', effective, age)
    if effective.prior_period != effective.fiscal_period:
        return RevisionAssessment(None, '前回と今回の決算期が異なる', effective, age)
    if before <= 0:
        reason = '黒字転換' if before < 0 < after else '前回予想が0以下'
        return RevisionAssessment(False, reason, effective, age)

    scaled_change = (after - before) * 100
    percent = scaled_change / before
    if age > max_age:
        return RevisionAssessment(False, '期限切れ', effective, age, percent)
    passes = scaled_change >= minimum_percent * before
    return RevisionAssessment(passes, '成立' if passes else '修正率が下限未満', effective, age, percent)
