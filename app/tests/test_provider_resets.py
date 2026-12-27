"""Provider reset display policy, before rounding and sampling."""
import json
import random
import time
from unittest.mock import patch

from app.db import write_txn
from app.limit_readings import RESET_JUMP_S, detect_resets
from app.provider_history import write_reading
from app.tests._support import TempDBTestCase
from app.usage_pace import FIVE_HOUR_S, WEEK_S


class ProviderResetTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.now = int(time.time() // 60) * 60 - 120 + 17.5
        self.http = self.client()

    def post(self, t, pct, reset, bucket='secondary', duration=WEEK_S):
        limit = dict(provider='codex', observed_at_epoch=t, windows=[dict(
            label='Quota', key=bucket, pct=pct, resets_at_epoch=reset, window_seconds=duration)])
        response = self.http.post('/api/provider-usage', headers={'X-API-Key': self.api_key},
                                  json=dict(machine='test', account_class='personal', limits=[limit]))
        self.assertEqual(response.status_code, 200)

    def history(self, bucket='secondary', **params):
        r = self.http.get('/api/provider-limit-history', params={
            'scope': 'personal', 'provider': 'codex', 'bucket': bucket, **params})
        self.assertEqual(r.status_code, 200)
        return r.json()

    def trajectory(self, bucket='secondary'):
        r = self.http.get('/api/runway/trajectory', params={
            'scope': 'personal', 'window': 'codex:' + bucket})
        self.assertEqual(r.status_code, 200)
        return r.json()

    def test_idle_moving_anchor_is_not_a_reset_on_either_surface(self):
        for i in range(7):
            t = self.now - (6 - i) * 1800
            self.post(t, 0, t + WEEK_S)
        rows = self.conn.execute('SELECT * FROM provider_limit_readings ORDER BY fetched_epoch')
        self.assertEqual(len(detect_resets(rows)), 6)  # Claude retains the anchor rule.
        history = self.history()
        self.assertEqual(history['summary']['count'], 7)
        self.assertEqual(history['summary']['reset_count'], 0)
        self.assertEqual(history['resets'], [])
        self.assertEqual(self.trajectory()['resets'], [])

    def test_time_jump_before_fall_marks_the_fall_once(self):
        end = self.now + 86400
        for ago, pct, reset in [(1200, 27.6, end), (900, 27.6, end + 3600),
                                (600, 26.7, end + 3600), (0, 0, end + 3600)]:
            self.post(self.now - ago, pct, reset)
        [event] = self.history()['resets']
        self.assertEqual(event['at_epoch'], self.now // 60 * 60)
        self.assertEqual(event['utilization_before'], 26.7)
        self.assertEqual(self.trajectory()['resets'], [event['at_epoch']])

    def test_merge_at_exact_limit_before_time_rounding(self):
        end = self.now + 86400
        for ago, pct in [(3000, 90), (2 * RESET_JUMP_S + 1, 70),
                         (RESET_JUMP_S + 1, 20), (0, 0)]:
            self.post(self.now - ago, pct, end)
        events = self.history()['resets']
        self.assertEqual([(e['utilization_before'], e['utilization_after']) for e in events],
                         [(90, 20), (20, 0)])
        self.assertEqual(self.trajectory()['resets'], [e['at_epoch'] for e in events])

    def test_sub_tenth_fall_is_hidden_but_exact_tenth_counts(self):
        for ago, pct, offset in [(3000, 10.199, 0), (2700, 10.1, 1800), (0, 10, 3600)]:
            self.post(self.now - ago, pct, self.now + 86400 + offset)
        [event] = self.history()['resets']
        self.assertEqual(event['utilization_after'], 10)

    def test_five_hour_streams_only_count_early_resets_even_with_slot_names(self):
        for index, bucket in enumerate(['five_hour', 'primary', 'secondary']):
            base = self.now - (2 - index) * 5400
            duration = WEEK_S if bucket == 'secondary' else FIVE_HOUR_S
            # The falls precede expiry by 15, 60 and 61 seconds. The last two
            # look identical after rounding, but only the last is early.
            for ago, pct, end in [(4500, 95, -4185), (4200, 0, -2040),
                                  (2400, 80, -2040), (2100, 0, 61),
                                  (120, 70, 61), (0, 0, 7200)]:
                self.post(base - ago, pct, base + end, bucket, duration)
            history = self.history(bucket)
            early_only = duration == FIVE_HOUR_S
            self.assertEqual(history['early_only'], early_only)
            self.assertEqual([e['early'] for e in history['resets']],
                             [True] if early_only else [False, False, True])
            self.assertEqual(history['summary']['reset_count'], 1 if early_only else 3)
            self.assertEqual(self.trajectory(bucket)['resets'],
                             [e['at_epoch'] for e in history['resets']])

    def test_routine_expiries_keep_peaks_without_adding_five_hour_markers(self):
        key = ('personal', 'codex', 'five_hour')
        windows = 144
        start = self.now // 60 * 60 - windows * FIVE_HOUR_S
        with write_txn(self.conn):
            for i in range(windows):
                base = start + i * FIVE_HOUR_S
                for minute in range(0, 300, 5):
                    pct = 95 if minute >= 270 else minute / 15
                    write_reading(self.conn, key, base + minute * 60, pct,
                                  base + FIVE_HOUR_S, 'test')
        with patch('app.provider_limit_api.time.time', return_value=start + windows * FIVE_HOUR_S):
            history = self.history('five_hour', hours=720)
        self.assertEqual(history['resets'], [])
        self.assertEqual(history['summary']['reset_count'], 0)
        self.assertLessEqual(len(history['series']), 400)
        peaks = {(r['fetched_epoch'] - start) // FIVE_HOUR_S for r in history['series']
                 if r['utilization'] == 95}
        self.assertEqual(len(peaks), windows)

    def test_downsample_only_after_summary_and_detection_and_keep_gap_edges(self):
        key = ('personal', 'codex', 'secondary')
        first = self.now - 2000 * 60 - 7200
        with write_txn(self.conn):
            for i in range(2001):
                t = first + 60 * i + (7200 if i >= 800 else 0)
                pct = 99 if i == 137 else i / 100
                write_reading(self.conn, key, t, pct, self.now + 86400, 'test')
        result = self.history()
        self.assertEqual(result['summary'], dict(count=2001, reset_count=1, peak_pct=99, latest_pct=20))
        points = result['series']
        self.assertLessEqual(len(points), 400)
        self.assertEqual([points[0]['utilization'], points[-1]['utilization']], [0, 20])
        self.assertIn(99, [r['utilization'] for r in points])
        self.assertIn(1.38, [r['utilization'] for r in points])
        self.assertEqual([r['utilization'] for r in points if r.get('gap_before')], [8])
        self.assertTrue(all(p['fetched_epoch'] % 60 == 0 for p in points))

    def test_fast_clock_can_restore_a_missing_gauge_after_an_empty_report(self):
        with patch('app.provider_usage.time.time', return_value=self.now):
            empty = dict(provider='codex', observed_at_epoch=self.now - 15, windows=[])
            response = self.http.post('/api/provider-usage', headers={'X-API-Key': self.api_key},
                                      json=dict(machine='test', account_class='personal', limits=[empty]))
            self.assertEqual(response.status_code, 200)
            self.post(self.now + 301, 55, self.now + WEEK_S)
            data = self.http.get('/api/runway?scope=personal').json()
        self.assertEqual([w['pct'] for w in data['windows']], [55])
        self.assertEqual(self.history()['summary']['count'], 0)

    def test_fast_clock_is_live_only_and_does_not_block_dated_reports(self):
        with patch('app.provider_usage.time.time', return_value=self.now):
            self.post(self.now + 360, 77, self.now + 86400)
            runway = self.http.get('/api/runway?scope=personal').json()
        [gauge] = runway['windows']
        self.assertEqual((gauge['id'], gauge['pct']), ('codex:secondary', 77))
        saved = self.conn.execute("SELECT value FROM meta WHERE key='provider_usage'").fetchone()
        current = json.loads(saved[0])['scopes']['personal']['codex']
        self.assertTrue(current['receipt_only'])
        self.assertEqual(current['observed_at_epoch'], self.now)
        self.assertEqual(self.history()['series'], [])
        self.post(self.now - 60, 6, self.now + 86400)
        self.assertEqual(self.history()['summary']['latest_pct'], 6)

    def test_dense_random_streams_keep_minute_privacy_and_never_bridge_outages(self):
        from app.provider_series import history_series, provider_resets, trajectory_points
        rng = random.Random(713)
        for scale in (20, 1000, 10000):
            t, rows, outages = self.now - 50 * 86400, [], []
            for _ in range(2500):
                step = rng.randint(1, scale)
                t += step
                if step > 3600 and rows:
                    outages.append(t // 60 * 60)
                rows.append(dict(fetched_epoch=t, utilization=rng.randrange(101),
                                 resets_at_epoch=t + FIVE_HOUR_S, bucket='five_hour'))
            events = provider_resets(rows, early_only=True)
            for a, b in zip(events, events[1:]):
                self.assertGreater(b['at_epoch'] - a['at_epoch'], RESET_JUMP_S)
            series = history_series(rows, events)
            points = trajectory_points(rows, events)
            self.assertLessEqual(len(series), 400)
            self.assertLessEqual(len(points), 400)
            self.assertTrue(all(t % 60 == 0 for t, _ in points))
            self.assertTrue(all(x[0] < y[0] for x, y in zip(points, points[1:])))
            for a, b in zip(series, series[1:]):
                crossed = any(a['fetched_epoch'] < g <= b['fetched_epoch'] for g in outages)
                self.assertEqual(b.get('gap_before', False), crossed)
