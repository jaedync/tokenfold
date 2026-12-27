"""Exercise the offline importer through its stdlib-only command line."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace('+00:00', 'Z')


class AgyImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name, 'history.jsonl')
        self.db = Path(tmp.name, 'quota.db')
        self.t = round(time.time() - 7200, 6)

    def row(self, t, remaining=0.75):
        return dict(ok=True, read_at=iso(t), windows=[
            dict(bucket_id=group + '-' + slot, precision='fraction',
                 remaining_fraction=remaining, reset_at=iso(self.t + 17000))
            for group in ['gemini', '3p', 'gemini-argon-wtu']
            for slot in ['5h', 'weekly']])

    def run_cli(self, *args, status=0):
        result = subprocess.run([
            sys.executable, '-BS', '-m', 'migrate.import_agy_quota_history',
            '--jsonl', str(self.log), '--db', str(self.db), '--scope', 'personal',
            '--machine', 'archive', *args], cwd=ROOT, text=True, capture_output=True,
            timeout=30)
        self.assertEqual(result.returncode, status, result.stderr)
        return json.loads(result.stdout) if not status else None

    def test_dry_run_compaction_sort_and_replay(self):
        docs = [self.row(self.t + i * 60) for i in range(21)]
        docs += [docs[-1], self.row(self.t + 1300, 1)]
        self.log.write_text(''.join(json.dumps(d) + '\n' for d in reversed(docs)))
        preview = self.run_cli('--dry-run')
        self.assertEqual(preview['compacted'], 16)
        self.assertFalse(self.db.exists())
        self.assertEqual(self.run_cli()['inserted'], 16)
        self.assertEqual(self.run_cli()['inserted'], 0)
        with closing(sqlite3.connect(self.db)) as conn:
            rows = conn.execute('SELECT scope, provider, bucket, fetched_epoch, utilization, '
                                'source_machine FROM provider_limit_readings').fetchall()
        self.assertEqual(sorted(rows), sorted([
            ('personal', 'antigravity-' + name, key, self.t + step, 0 if step == 1300 else 25, 'archive')
            for name in ['gemini', 'claude-gpt'] for key in ['five_hour', 'seven_day']
            for step in [0, 600, 1200, 1300]]))

    def test_packed_import_replay_and_overlapping_backfill(self):
        from app.provider_history import history_rows
        self.t -= 10 * 86400
        self.log.write_text(json.dumps(self.row(self.t + 600, 0.5)))
        self.assertEqual(self.run_cli()['inserted'], 4)
        self.log.write_text(''.join(json.dumps(self.row(self.t + i * 60)) + '\n'
                                    for i in range(21)))
        self.assertEqual(self.run_cli()['inserted'], 16)
        self.assertEqual(self.run_cli()['inserted'], 0)
        with closing(sqlite3.connect(self.db)) as conn:
            conn.row_factory = sqlite3.Row
            self.assertEqual(conn.execute('SELECT count(*) FROM provider_limit_readings').fetchone()[0], 0)
            rows = history_rows(conn, ('personal', 'antigravity-gemini', 'seven_day'),
                                self.t, self.t + 1200)
            self.assertEqual([r['utilization'] for r in rows], [25, 25, 50, 25, 25])

    def test_growing_prefixes_preserve_flat_compaction(self):
        from app.provider_history import history_rows
        from migrate.import_agy_quota_history import import_history
        for age in [0, 10 * 86400]:
            start = self.t - age
            end = start + 1200
            for i in range(21):
                with self.log.open('a') as out:
                    out.write(json.dumps(self.row(start + 60 * i)) + '\n')
                import_history(self.log, self.db, 'personal', 'archive')
            with closing(sqlite3.connect(self.db)) as conn:
                conn.row_factory = sqlite3.Row
                rows = history_rows(conn, ('personal', 'antigravity-gemini', 'seven_day'), start, end)
                self.assertEqual([r['fetched_epoch'] for r in rows], [start, start + 600, end])

    def test_filters_invalid_failed_disabled_and_out_of_range(self):
        broken = self.row(self.t)
        broken['windows'][0]['disabled'] = True
        broken['windows'][1]['reset_at'] = 'invalid'
        broken['windows'][2]['remaining_fraction'] = -1
        broken['windows'][3]['remaining_fraction'] = False
        docs = [broken, dict(self.row(self.t + 1), ok=False), {}, None,
                self.row(self.t + 86400), self.row(self.t - 401 * 86400)]
        self.log.write_text(''.join(json.dumps(d) + '\n' for d in docs) + '{')
        self.run_cli('--scope', 'enterprise', status=2)
        self.assertFalse(self.db.exists())
        self.assertEqual(self.run_cli()['inserted'], 0)

    def test_import_can_precede_live_data_and_conflicts_keep_existing_value(self):
        self.log.write_text(json.dumps(self.row(self.t + 240, 0.47)))
        self.run_cli()
        self.log.write_text(''.join(json.dumps(self.row(self.t + 60 * i)) + '\n'
                                    for i in range(5)))
        before = self.db.read_bytes()
        self.run_cli('--dry-run')
        self.assertEqual(self.db.read_bytes(), before)
        self.assertGreater(self.run_cli()['inserted'], 0)
        self.assertEqual(self.run_cli()['inserted'], 0)
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute('SELECT max(utilization) FROM provider_limit_readings')
                             .fetchone()[0], 53)
