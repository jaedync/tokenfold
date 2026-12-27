"""Closed days keep the exact history and the same retention cutoff as live rows."""
from unittest.mock import patch

from app.db import write_txn
from app.limit_readings import RETENTION_DAYS, detect_resets, prune_limit_readings
from app.provider_history import history_rows, write_reading
from app.tests._support import TempDBTestCase

DAY = 86400
KEY = ('enterprise', 'codex', 'primary')


class PackedDaysTest(TempDBTestCase):
    def test_full_precision_across_midnight_and_partial_retention(self):
        start = 20000 * DAY + 123.876543
        now = start + 4 * DAY
        with write_txn(self.conn):
            for i in range(4 * 24 * 6):
                t = start + i * 600
                write_reading(self.conn, KEY, t, (i % 144) / 2, now + 0.98765, 'test')
                write_reading(self.conn, ('personal', *KEY[1:]), t, 95, None, 'other')
        before = self.read(0, now)
        self.assertEqual(prune_limit_readings(self.conn, now), 0)
        self.assertGreater(self.conn.execute('SELECT count(*) FROM provider_limit_days').fetchone()[0], 0)
        after = self.read(0, now)
        self.assertEqual(len(before), 576)
        self.assertEqual(after, before)
        self.assertEqual(detect_resets(after), detect_resets(before))
        self.assertEqual(self.read(start + 600, start + 3 * DAY), before[1:433])
        changes = self.conn.total_changes
        prune_limit_readings(self.conn, now)
        self.assertEqual(self.conn.total_changes, changes)
        cutoff = start + DAY + 1800
        self.assertEqual(prune_limit_readings(self.conn, cutoff + RETENTION_DAYS * DAY), 2 * 147)
        self.assertEqual(self.read(0, now), before[147:])
        prune_limit_readings(self.conn, now + RETENTION_DAYS * DAY)
        self.assertEqual(self.read(0, now), [])

    def read(self, start, end):
        return [dict(r) for r in history_rows(self.conn, KEY, start, end)]

    def test_enterprise_sweep_runs_retention_with_oauth_off(self):
        from app import aggregator, usage_fetcher
        with patch.object(self._config, 'LOCKED_SCOPE', 'enterprise'), \
             patch.object(aggregator, '_schedule_periodic_sweep'), \
             patch.object(aggregator, '_last_full_sweep', 0), \
             patch.object(aggregator, 'trigger_eager_rebuild'), \
             patch.object(usage_fetcher, '_last_prune_epoch', 0):
            with write_txn(self.conn):
                write_reading(self.conn, KEY, 123, 5, None, 'test')
            aggregator._run_periodic_sweep()
        self.assertEqual(self.read(0, 124), [])
