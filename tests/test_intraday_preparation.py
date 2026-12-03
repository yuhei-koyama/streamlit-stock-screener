import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/prepare_intraday_universe.py'
spec = importlib.util.spec_from_file_location('prepare_intraday_universe', SCRIPT)
preparation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)


class IntradayPreparationTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(start_inclusive='2026-09-15T00:00:00+09:00',
                         end_exclusive='2026-11-12T00:00:00+09:00')

    def response(self, status, payload, headers=None):
        result = Mock(status_code=status, headers=headers or {})
        result.content = json.dumps(payload).encode()
        result.json.return_value = payload
        return result

    def test_empty_history_keeps_original_response_and_failure(self):
        response = self.response(200, {'chart': {'result': [dict(meta={}, indicators={'quote': [{}]})], 'error': None}})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'raw').mkdir()
            (root / 'prices').mkdir()
            result = preparation.fetch_interval(Mock(get=Mock(return_value=response)), root, '1672.T', '1d', self.plan)
            self.assertEqual(result['status'], 'failed')
            self.assertEqual(len(result['hashes']), 1)
            preparation.verified_record(root, result)

    def test_rate_limit_retry_preserves_both_responses(self):
        timestamp = int(pd.Timestamp('2026-11-11T09:05:00+09:00').timestamp())
        payload = {'chart': {'error': None, 'result': [dict(timestamp=[timestamp],
            indicators={'quote': [dict(open=[100.], high=[101.], low=[99.], close=[100.5], volume=[100])],
                        'adjclose': [dict(adjclose=[100.5])]})]}}
        session = Mock()
        session.get.side_effect = [self.response(429, {}, {'Retry-After': '12'}), self.response(200, payload)]
        with tempfile.TemporaryDirectory() as directory, patch.object(preparation.time, 'sleep') as sleep:
            root = Path(directory)
            (root / 'raw').mkdir()
            (root / 'prices').mkdir()
            result = preparation.fetch_interval(session, root, '1306.T', '5m', self.plan)
            self.assertEqual(result['status'], 'saved')
            self.assertEqual(len(result['requests']), 2)
            self.assertEqual(len(result['hashes']), 4)
            sleep.assert_called_once_with(12.)
            preparation.verified_record(root, result)
            path = root / result['file']
            path.write_bytes(path.read_bytes() + b'changed')
            with self.assertRaises(ValueError):
                preparation.verified_record(root, result)

    def test_repeated_rate_limit_yields_a_resumable_state(self):
        session = Mock(get=Mock(return_value=self.response(429, {})))
        with tempfile.TemporaryDirectory() as directory, patch.object(preparation.time, 'sleep'):
            root = Path(directory)
            (root / 'raw').mkdir()
            result = preparation.fetch_interval(session, root, '1306.T', '5m', self.plan)
            self.assertEqual(result['status'], 'rate_limited')
            self.assertEqual(len(result['requests']), 3)
            self.assertGreater(result['retry_after_epoch'], preparation.time.time())
            preparation.verified_record(root, result)


if __name__ == '__main__':
    unittest.main()
