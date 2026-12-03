from dataclasses import replace
from datetime import date, timedelta
import unittest

from stock_screener.earnings_revision_filter import ForecastRevision, assess_revision
from stock_screener.screening_workspace import combine_states


SESSIONS = [date(2025, 11, 4) + timedelta(days=offset) for offset in range(42)
            if (date(2025, 11, 4) + timedelta(days=offset)).weekday() < 5]
POSITIONS = {day: index for index, day in enumerate(SESSIONS)}
FISCAL_PERIOD = (date(2025, 4, 1), date(2026, 3, 31))
REVISION = ForecastRevision(SESSIONS[0], SESSIONS[1], FISCAL_PERIOD, FISCAL_PERIOD, 1000, 1100)


class EarningsRevisionFilterTests(unittest.TestCase):
    def test_availability_and_twenty_session_boundary(self):
        for offset, passes, age in [(0, None, None), (1, True, 0), (21, True, 20), (22, False, 21)]:
            with self.subTest(offset=offset):
                result = assess_revision([REVISION], SESSIONS[offset], POSITIONS)
                self.assertIs(result.passes, passes)
                self.assertEqual(result.age_sessions, age)

    def test_amounts_threshold_and_availability(self):
        cases = [
            (1000, 1099, False, '修正率が下限未満'),
            (1000, 1100, True, '成立'),
            (1000, 1000, False, '修正率が下限未満'),
            (1000, 700, False, '修正率が下限未満'),
            (-500, 500, False, '黒字転換'),
            (0, 500, False, '前回予想が0以下'),
            (None, 1100, None, '比較に必要な予想値なし'),
            (1000, None, None, '比較に必要な予想値なし'),
        ]
        for previous, current, passes, reason in cases:
            with self.subTest(previous=previous, current=current):
                revision = replace(REVISION, prior_operating_profit=previous, operating_profit=current)
                result = assess_revision([revision], SESSIONS[1], POSITIONS)
                self.assertIs(result.passes, passes)
                self.assertEqual(result.reason, reason)

    def test_incomparable_fiscal_period_blocks_the_comparison(self):
        prior_period = (date(2024, 4, 1), date(2025, 3, 31))
        result = assess_revision([replace(REVISION, prior_period=prior_period)], SESSIONS[1], POSITIONS)
        self.assertIsNone(result.passes)
        self.assertEqual(result.reason, '前回と今回の決算期が異なる')

    def test_unchanged_reissue_keeps_age(self):
        reissue = replace(REVISION, disclosed_on=SESSIONS[19], available_on=SESSIONS[20],
                          prior_operating_profit=1100)
        result = assess_revision([reissue, REVISION], SESSIONS[22], POSITIONS)
        self.assertIs(result.passes, False)
        self.assertEqual(result.reason, '期限切れ')
        self.assertEqual(result.revision, REVISION)
        self.assertEqual(result.age_sessions, 21)

    def test_downward_revision_or_withdrawal_supersedes_old_positive_signal(self):
        for latest_profit, expected in [(1050, False), (None, None)]:
            with self.subTest(latest_profit=latest_profit):
                newer = replace(REVISION, disclosed_on=SESSIONS[6], available_on=SESSIONS[7],
                                prior_operating_profit=1100, operating_profit=latest_profit)
                self.assertIs(assess_revision([REVISION, newer], SESSIONS[6], POSITIONS).passes, True)
                self.assertIs(assess_revision([REVISION, newer], SESSIONS[7], POSITIONS).passes, expected)

    def test_delayed_older_release_does_not_override_newer_one(self):
        late = replace(REVISION, available_on=SESSIONS[8])
        newer = replace(REVISION, disclosed_on=SESSIONS[6], available_on=SESSIONS[7],
                        prior_operating_profit=1100, operating_profit=1050)
        self.assertEqual(assess_revision([late, newer], SESSIONS[8], POSITIONS).revision, newer)

    def test_same_day_duplicate_and_conflict(self):
        self.assertIs(assess_revision([REVISION, REVISION], SESSIONS[1], POSITIONS).passes, True)
        conflicting = replace(REVISION, operating_profit=1200)
        self.assertIsNone(assess_revision([REVISION, conflicting], SESSIONS[1], POSITIONS).passes)

    def test_pre_disclosure_availability_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '利用可能日が開示日より前'):
            replace(REVISION, disclosed_on=SESSIONS[2])

    def test_same_three_valued_and_as_existing_screener(self):
        cases = [(True, True, True), (True, False, False), (True, None, None),
                 (None, True, None), (None, False, False), (False, True, False)]
        for forecast, anti, expected in cases:
            with self.subTest(forecast=forecast, anti=anti):
                self.assertIs(combine_states([forecast, anti], 'AND'), expected)
