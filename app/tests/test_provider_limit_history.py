"""Lossless provider history, from the snapshot transaction to the dashboard."""
import json
import random
import sqlite3
import time
from unittest.mock import patch

from app.tests._support import TempDBTestCase
from app.db import write_txn
from app.limit_readings import (RETENTION_DAYS, detect_resets, persistent_resets,
                                prune_limit_readings)
from app.limit_trends import _compute_burn_from_rows
from app.models import ProviderLimitSnapshot
from app.provider_usage import store_provider_usage
from app.spend_history import _pair_boundary

DAY = 86400
WEEK = 7 * DAY
KEY = ('personal', 'codex', 'seven_day')


def snapshot(t, pct, reset, provider='codex', key='seven_day'):
    return ProviderLimitSnapshot(provider=provider, observed_at_epoch=t, windows=[
        dict(key=key, pct=pct, label='Weekly', resets_at_epoch=reset,
             window_seconds=WEEK)])


class ProviderHistoryTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.now = int(time.time() // 60) * 60 - 0.25
        self.anchor = self.now + DAY + 7
        self.http = self.client()

    def poll(self, t, pct, account='personal', machine='first', **kw):
        s = snapshot(t, pct, kw.pop('reset', self.anchor), **kw)
        store_provider_usage(machine, account, [s], now=self.now)

    def rows(self):
        return self.conn.execute('SELECT * FROM provider_limit_readings '
                                 'ORDER BY fetched_epoch').fetchall()

    def get(self, status=200, **params):
        query = dict(zip(('scope', 'provider', 'bucket'), KEY))
        r = self.http.get('/api/provider-limit-history', params={**query, **params})
        self.assertEqual(r.status_code, status, r.text[:300])
        return r.json()

    def test_flat_run_moves_latest_tail_and_keeps_steps_and_gaps(self):
        start = self.now - 3600
        for i in range(25):
            self.poll(start + i * 60, 24, reset=self.anchor + i,
                      machine='last' if i == 24 else 'first')
        self.poll(start + 1500, 24.0001)
        self.poll(start + 1560, 24.0001)
        self.poll(start + 2700, 24.0001)
        rows = self.rows()
        self.assertEqual([r['fetched_epoch'] - start for r in rows],
                         [0, 600, 1200, 1440, 1500, 1560, 2700])
        self.assertEqual(rows[3]['source_machine'], 'last')
        self.assertEqual(rows[3]['resets_at_epoch'], self.anchor + 24)

    def test_replays_bad_clocks_and_duplicate_timestamps_do_not_mutate_history(self):
        self.poll(self.now - 2 * DAY, 70)
        self.poll(0, 20)
        self.poll(self.now - 300, 50)
        self.poll(self.now - 240, 50)
        self.poll(self.now - 240, 0)
        self.poll(self.now - 250, 0)
        self.poll(self.now + 1000, 0)
        self.poll(self.now - 120, 51)
        self.assertEqual([r['utilization'] for r in self.rows()], [50, 50, 51])
        saved = self.conn.execute("SELECT value FROM meta WHERE key='provider_usage'").fetchone()
        self.assertEqual(json.loads(saved[0])['scopes']['personal']['codex']['windows'][0]['pct'], 51)

    def test_imported_tail_rejects_older_or_conflicting_live_snapshots(self):
        from app.provider_history import write_reading
        with write_txn(self.conn):
            write_reading(self.conn, KEY, self.now - 120, 72, self.anchor, 'import')
        for t in [self.now - 180, self.now - 120]:
            s = snapshot(t, 0, self.anchor)
            s.windows.insert(0, snapshot(t, 20, self.anchor, key='other').windows[0])
            store_provider_usage('test', 'personal', [s], self.now)
            self.assertEqual(len(self.rows()), 1)
            self.assertIsNone(self.conn.execute("SELECT 1 FROM meta WHERE key='provider_usage'").fetchone())
        self.poll(self.now - 120, 72)
        self.assertEqual(len(self.rows()), 1)
        self.assertIsNotNone(self.conn.execute("SELECT 1 FROM meta WHERE key='provider_usage'").fetchone())

    def test_transaction_rolls_back_history_and_snapshot_on_failure(self):
        self.poll(self.now - 600, 10)
        before = self.conn.execute("SELECT value FROM meta WHERE key='provider_usage'").fetchone()
        self.conn.execute("CREATE TRIGGER fail BEFORE INSERT ON provider_limit_readings "
                          "WHEN NEW.provider='opencode-go' BEGIN SELECT RAISE(ABORT,'failed'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            store_provider_usage('test', 'personal', [
                snapshot(self.now, 20, self.anchor),
                snapshot(self.now, 30, self.anchor, 'opencode-go')], self.now)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.conn.execute("SELECT value FROM meta WHERE key='provider_usage'").fetchone(), before)

    def test_scope_key_isolation_and_minute_scrub_on_real_ingest(self):
        for ago, pct in [(1500, 48), (800, 0), (80, 3)]:
            s = snapshot(self.now - ago, pct, self.anchor)
            r = self.http.post('/api/provider-usage', headers={'X-API-Key': self.api_key},
                               json=dict(account_class='personal', machine='private-host',
                                         limits=[s.model_dump()]))
            self.assertEqual(r.status_code, 200, r.text)
        self.poll(self.now, 99, 'work')
        self.poll(self.now, 72, provider='opencode-go')
        self.poll(self.now, 20, key='monthly', reset=None)
        self.poll(self.now + 120, 80, key='primary')
        body = self.get(hours=10000)
        self.assertEqual(body['hours'], 9600)
        self.assertEqual((body['scope'], body['provider'], body['bucket']), KEY)
        self.assertEqual([r['utilization'] for r in body['series']], [48, 0, 3])
        self.assertEqual(body['summary'], dict(count=3, peak_pct=48, latest_pct=3, reset_count=1))
        [event] = body['resets']
        self.assertEqual(event['at_epoch'], (self.now - 800) // 60 * 60)
        for r in body['series'] + body['resets']:
            for k, v in r.items():
                if 'epoch' in k:
                    self.assertEqual(v % 60, 0, k)
        self.assertNotIn('private-host', json.dumps(body))
        self.assertEqual(self.get(scope='enterprise')['summary']['latest_pct'], 99)
        self.assertEqual(self.get(provider='opencode-go')['summary']['latest_pct'], 72)
        self.assertIsNone(self.get(bucket='monthly')['series'][0]['resets_at_epoch'])
        self.assertEqual(self.get(hours=0, bucket='primary')['series'], [])
        self.assertEqual(self.get(hours=0)['hours'], 1)

    def test_boolean_or_duplicate_meters_cannot_create_a_reset(self):
        self.poll(self.now - 60, 90)
        for change in (dict(pct=False), dict(resets_at_epoch=True),
                       dict(window_seconds=True), None):
            s = snapshot(self.now, 12, self.anchor).model_dump()
            if change is None:
                s['windows'].append(s['windows'][0])
            else:
                s['windows'][0].update(change)
            response = self.http.post('/api/provider-usage', headers={'X-API-Key': self.api_key},
                                      json=dict(account_class='personal', machine='test', limits=[s]))
            self.assertEqual(response.status_code, 422, change)
        self.assertEqual([r['utilization'] for r in self.rows()], [90])

    def test_first_in_range_reset_uses_previous_point_only_for_detection(self):
        for ago, pct in [(3660, 93), (3540, 0), (180, 12)]:
            self.poll(self.now - ago, pct)
        with patch('app.provider_limit_api.time.time', return_value=self.now):
            short = self.get(hours=1)
            long = self.get(hours=2)
        self.assertEqual(len(short['series']), 2)
        self.assertEqual(len(short['resets']), 1)
        self.assertEqual(short['resets'], long['resets'])

    def test_expired_bucket_cannot_bypass_import_order(self):
        from app.provider_history import write_reading
        with write_txn(self.conn):
            write_reading(self.conn, KEY, self.now - 60, 73, self.anchor, 'import')
        s = snapshot(self.now - 120, 0, self.now - 121)
        s.windows.append(snapshot(self.now - 120, 1, self.anchor, key='other').windows[0])
        store_provider_usage('test', 'personal', [s], self.now)
        self.assertEqual(len(self.rows()), 1)
        self.assertIsNone(self.conn.execute("SELECT 1 FROM meta WHERE key='provider_usage'").fetchone())

    def test_receipt_time_cannot_forge_a_reset(self):
        self.poll(self.now - 60, 82)
        legacy = snapshot(None, 1, self.anchor)
        store_provider_usage('test', 'personal', [legacy], self.now)
        self.assertEqual([r['utilization'] for r in self.rows()], [82])
        self.assertEqual(self.get()['resets'], [])
        self.poll(self.now - 5, 84)
        self.assertEqual([r['utilization'] for r in self.rows()], [82, 84])

    def test_history_auth_scope_and_validation(self):
        with patch.object(self._config, 'ALLOW_UNAUTHENTICATED_DASHBOARD', False):
            self.get(503)
        with patch.object(self._config, 'LOCKED_SCOPE', 'enterprise'):
            self.get(403)
            self.get(scope='enterprise')
        for bad in ['bad/key', 'a' * 65, 'codex\n', 'foo:bar', '', 'UPPER']:
            self.get(400, provider=bad)
            self.get(400, bucket=bad)
        self.get(400, scope='all')
        self.get(400, provider='unknown')
        self.get(404, provider='antigravity-gemini', scope='enterprise')

    def test_shared_prune_covers_both_scopes_and_keeps_cutoff(self):
        for account in ['personal', 'work']:
            for t in (self.now - 1, self.now):
                self.poll(t, 50, account)
        prune_limit_readings(self.conn, self.now + RETENTION_DAYS * DAY)
        from app.provider_history import history_rows
        for scope in ('personal', 'enterprise'):
            rows = history_rows(self.conn, (scope, *KEY[1:]), 0, self.now + DAY)
            self.assertEqual([r['fetched_epoch'] for r in rows], [self.now])


def boundaries(rows):
    return [boundary for i in range(1, len(rows)) if (boundary := _pair_boundary(
        rows[i - 1], rows[i], rows[i + 1] if i + 1 < len(rows) else None))]


class RandomTrajectoriesTest(TempDBTestCase):
    def test_compaction_preserves_resets_step_crossings_boundaries_and_burn(self):
        from app.provider_history import history_rows, write_reading
        rng = random.Random(812531)
        full = []
        t, pct = 1800000000.5, 5
        anchor = t + 18000
        with write_txn(self.conn):
            for i in range(3600):
                t += rng.randrange(10, 31)
                if t >= anchor:
                    anchor, pct = t + 18000, 0
                elif rng.randrange(155) == 0:
                    pct = 0
                    if rng.randrange(2):
                        anchor += 3600
                elif rng.randrange(22) == 0:
                    pct = min(100, pct + rng.randrange(1, 13))
                reset = anchor + rng.randint(-30, 30)
                full.append(dict(fetched_epoch=t, utilization=pct,
                                 resets_at_epoch=reset, bucket=KEY[-1]))
                write_reading(self.conn, KEY, t, pct, reset, 'test')
                if i % 137 == 0 or i == 3599:
                    compact = history_rows(self.conn, KEY, 0, t)
                    self.assertEqual(compact[-1]['fetched_epoch'], t)
                    self.assertEqual(boundaries(full), boundaries(compact))
                    for detect in (detect_resets, persistent_resets):
                        self.assertEqual(detect(full), detect(compact))
                    for span in (3600, 21600):
                        a, b = [_compute_burn_from_rows(rows, t, span)
                                for rows in (full, compact)]
                        self.assertEqual(a['resets_in_window'], b['resets_in_window'])
                        self.assertEqual(a['pct_per_hr'], b['pct_per_hr'])
        self.assertGreater(len(detect_resets(full)), 5)
        self.assertLess(len(compact), len(full) // 5)
        for rows in (full, compact):
            edges = [(a['fetched_epoch'], b['fetched_epoch']) for a, b in zip(rows, rows[1:])
                     if a['utilization'] != b['utilization']]
            if rows is full:
                expected = edges
            else:
                self.assertEqual(edges, expected)
