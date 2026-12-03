import tempfile,unittest
from pathlib import Path
from stock_screener.unused_period_audit import csv_dates,interval_status,merged,ignored

class AuditTests(unittest.TestCase):
    def test_warmup_prices_are_not_evaluation(self):
        self.assertEqual(interval_status('2026-01-05','2026-09-23',[('2026-09-24','2026-11-11')],[('2024-01-04','2026-11-11')]),'no_saved_evaluation_external_use_unknown')
    def test_partial_overlap_is_used(self):
        self.assertEqual(interval_status('2026-09-23','2026-09-24',[('2026-09-24','2026-11-11')]),'used_or_overlapping')
    def test_unknown_is_never_confirmed_unused(self):
        self.assertEqual(interval_status('2027-01-01','2027-12-31',[]),'availability_or_use_unknown')
    def test_csv_date_edges_with_long_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'daily.csv';p.write_text('date,cash,nav\n2020-01-06,100,100\n'+'2020-01-07,100,100\n'*1000+'2020-01-08,100,100\n',encoding='utf-8')
            d=csv_dates(p);self.assertEqual(d['first'],'2020-01-06');self.assertEqual(d['last'],'2020-01-08')
    def test_code_copies_are_not_new_runs(self):
        self.assertTrue(ignored('artifacts/a/code/b/config.json'));self.assertFalse(ignored('artifacts/a/cases/b/config.json'))
    def test_merge_overlapping_ranges(self):
        self.assertEqual(merged([('2016-01-04','2020-12-30'),('2019-01-04','2025-12-30')]),[('2016-01-04','2025-12-30')])
    def test_2026_calendar_excludes_autumn_holidays(self):
        from scripts.audit_unused_periods import dates
        days=dates('2026-09-18','2026-09-24')
        self.assertEqual([str(d.date()) for d in days],['2026-09-18','2026-09-24'])

if __name__=='__main__':unittest.main()
