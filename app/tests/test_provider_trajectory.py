"""The dashboard reads the selected window, including grants and packed history."""
import time
from unittest.mock import patch

from app.db import write_txn
from app.limit_readings import prune_limit_readings
from app.models import ProviderUsageRequest
from app.provider_history import write_reading
from app.provider_usage import store_provider_usage
from app.tests._support import TempDBTestCase

DAY = 86400
WEEK = 7 * DAY


class ProviderTrajectoryTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.now = time.time() // 60 * 60 - 120 + 17.125
        self.end = self.now + 2 * DAY
        self.http = self.client()

    def poll(self, provider, bucket, t, pct, account='personal', reset=None):
        w = dict(key=bucket, pct=pct, resets_at_epoch=reset or self.end)
        if not provider.startswith('antigravity'):
            w.update(label='Weekly', window_seconds=WEEK)
        req = ProviderUsageRequest(machine='test', account_class=account, limits=[
            dict(provider=provider, observed_at_epoch=t, windows=[w])])
        store_provider_usage(req.machine, account, req.limits, now=t)

    def trajectory(self, provider, bucket, scope='personal'):
        r = self.http.get('/api/runway/trajectory', params={
            'scope': scope, 'window': f'{provider}:{bucket}'})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_provider_grants_and_packed_points_with_real_window_names(self):
        for provider, bucket in [('codex', 'secondary'), ('opencode-go', 'weekly'),
                                 ('antigravity-gemini', 'seven_day'),
                                 ('antigravity-claude-gpt', 'seven_day')]:
            with self.subTest(provider=provider):
                self.poll(provider, bucket, self.now - 6 * DAY, 99, reset=self.end - WEEK)
                self.poll(provider, bucket, self.now - 4 * DAY, 60)
                self.poll(provider, bucket, self.now - 3 * DAY, 92)
                self.poll(provider, bucket, self.now - DAY, 0)
                self.poll(provider, bucket, self.now, 6)
                prune_limit_readings(self.conn, self.now)
                body = self.trajectory(provider, bucket)
                self.assertEqual(body['window'], f'{provider}:{bucket}')
                self.assertEqual(body['end'], self.end // 60 * 60)
                self.assertEqual(body['start'], body['end'] - WEEK)
                self.assertEqual(body['resets'], [(self.now - DAY) // 60 * 60])
                self.assertEqual([p[1] for p in body['points']], [60, 92, 0, 6])
                self.assertTrue(all(p[0] % 60 == 0 for p in body['points']))

    def test_anchor_jump_and_same_minute_grant_survive_sampling(self):
        key = ('personal', 'codex', 'seven_day')
        with write_txn(self.conn):
            for i in range(1100):
                t = self.now - (1101 - i) * 60
                write_reading(self.conn, key, t, 10 + i / 100,
                              self.end - (3600 if i < 153 else 0), 'test')
        self.poll(*key[1:], self.now - 60, 93)
        self.poll(*key[1:], self.now - 3, 0)
        self.poll(*key[1:], self.now, 2)
        self.poll(*key[1:], self.now, 80, account='work')
        body = self.trajectory(*key[1:])
        minute = self.now // 60 * 60
        # A forward anchor move while usage rises is not a provider reset.
        self.assertEqual(body['resets'], [minute])
        points = body['points']
        self.assertLessEqual(len(points), 400)
        self.assertEqual(points[-2:], [[minute - 60, 93], [minute, 2]])
        self.assertTrue(all(a[0] < b[0] for a, b in zip(points, points[1:])))
        work = self.trajectory(*key[1:], scope='enterprise')
        self.assertEqual(work['points'], [[minute, 80]])
        self.assertFalse(work['resets'])

    def test_reads_stop_at_snapshot_and_now(self):
        key = ('personal', 'codex', 'seven_day')
        self.poll(*key[1:], self.now, 77)
        with write_txn(self.conn):
            write_reading(self.conn, key, self.now + 60, 0, self.end, 'test')
        self.assertEqual(self.trajectory(*key[1:])['points'], [[self.now // 60 * 60, 77]])
        self.poll(*key[1:], self.now + 240, 10)
        with patch('app.runway.time.time', return_value=self.now):
            self.assertFalse(self.trajectory(*key[1:])['resets'])

    def test_final_minute_observation_survives_display_rounding(self):
        self.poll('codex', 'weekly', self.now, 99, reset=self.now + 15)
        body = self.trajectory('codex', 'weekly')
        self.assertEqual(body['points'], [[body['end'], 99]])

    def test_grant_at_new_window_start_uses_the_previous_active_anchor(self):
        for provider, old_end, grant in [('codex', self.now + DAY, True),
                                         ('opencode-go', self.now - 10, False)]:
            self.poll(provider, 'weekly', self.now - 900, 93, reset=old_end)
            self.poll(provider, 'weekly', self.now, 0, reset=self.now + WEEK)
            body = self.trajectory(provider, 'weekly')
            self.assertEqual(body['points'], [[body['start'], 0]])
            self.assertEqual(body['resets'], [body['start']] if grant else [])

    def test_reset_and_old_expiry_in_first_minute_of_new_window(self):
        self.poll('codex', 'weekly', self.now - 12, 93, reset=self.now + 35)
        self.poll('codex', 'weekly', self.now, 0, reset=self.now + WEEK)
        body = self.trajectory('codex', 'weekly')
        self.assertEqual(body['resets'], [body['start']])
        self.assertEqual(body['points'], [[body['start'], 0]])

    def test_history_lists_archived_streams_without_a_live_snapshot(self):
        self.poll('antigravity-gemini', 'seven_day', self.now - 4 * DAY, 60)
        self.poll('opencode-go', 'weekly', self.now, 90, account='work')
        prune_limit_readings(self.conn, self.now)
        r = self.http.get('/api/window-history?scope=personal&bucket=seven_day')
        self.assertEqual(r.json()['provider_streams'], [dict(provider='antigravity-gemini', bucket='seven_day')])
