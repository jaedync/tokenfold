"""Wave 6B regression and randomized property tests for TF-06, TF-09, TF-13.

Zero wall-clock sleeps: every time-dependent check passes explicit epochs or
patches clocks deterministically.
"""

import json
import random
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import app.config
from app.tests._support import TempDBTestCase


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


class TF06OAuthQuotaStateMachineTest(TempDBTestCase):
    """TF-06: OAuth quota ownership, scope-lock gating, and window validity."""

    def setUp(self):
        super().setUp()
        self.now = 1_800_000_000.0
        self.rebuild = patch("app.aggregator.trigger_eager_rebuild").start()
        self.addCleanup(patch.stopall)

    def _managed_payload(self, observed, pct=20, reset_offset=3600):
        return {
            "machine": "test-mac",
            "account_class": "personal",
            "source": "meridian-oauth",
            "source_profile": "default",
            "observed_at_epoch": observed,
            "buckets": [
                {"key": "five_hour", "label": "5-Hour", "pct": pct,
                 "resets_at_epoch": observed + reset_offset},
                {"key": "seven_day", "label": "7-Day", "pct": pct,
                 "resets_at_epoch": observed + 86400},
            ],
            "extra_usage": {"enabled": False},
        }

    def _stored(self):
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key='oauth_usage'"
        ).fetchone()
        return json.loads(row[0]) if row else None

    def test_forward_skewed_managed_sample_does_not_lock_out_healthy_polls(self):
        """Conflict 1: +30 s skewed collector must not drop healthy poll 5 s later."""
        client = self.client()
        skewed = self._managed_payload(self.now + 30, pct=15)
        with patch("app.claude_usage.time.time", return_value=self.now):
            r1 = client.post("/api/usage/claude", json=skewed,
                             headers={"X-API-Key": self.api_key})
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["status"], "ok")
        self.assertEqual(self._stored()["observed_at_epoch"], self.now)

        # Replay of the exact skewed sample at now + 5 must still be rejected.
        with patch("app.claude_usage.time.time", return_value=self.now + 5):
            replay = client.post("/api/usage/claude", json=skewed,
                                 headers={"X-API-Key": self.api_key})
        self.assertEqual(replay.json()["status"], "ignored_stale")

        # Healthy collector at now + 5 must be accepted, not locked out for 25 s.
        healthy = self._managed_payload(self.now + 5, pct=22)
        with patch("app.claude_usage.time.time", return_value=self.now + 5):
            r2 = client.post("/api/usage/claude", json=healthy,
                             headers={"X-API-Key": self.api_key})
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["status"], "ok")
        self.assertEqual(self._stored()["observed_at_epoch"], self.now + 5)
        self.assertEqual(self._stored()["data"]["seven_day"]["utilization"], 22)

    def test_legacy_to_legacy_updates_enforce_timestamp_monotonicity(self):
        """Conflict 2: delayed legacy push must not overwrite a newer legacy snapshot."""
        from app.claude_usage import store_snapshot
        t2 = self.now
        t1 = self.now - 120
        u2 = {"five_hour": {"utilization": 45, "resets_at": _iso(t2 + 3600)},
              "seven_day": {"utilization": 30, "resets_at": _iso(t2 + 86400)}}
        u1 = {"five_hour": {"utilization": 10, "resets_at": _iso(t1 + 3600)},
              "seven_day": {"utilization": 5, "resets_at": _iso(t1 + 86400)}}

        self.assertIsNotNone(store_snapshot(u2, t2, "client"))
        self.assertIsNone(store_snapshot(u1, t1, "client"))
        self.assertIsNone(store_snapshot(u1, t2, "server"))
        self.assertEqual(self._stored()["observed_at_epoch"], t2)
        self.assertEqual(self._stored()["data"]["seven_day"]["utilization"], 30)

        # Strictly newer legacy update succeeds.
        u3 = {"five_hour": {"utilization": 55, "resets_at": _iso(t2 + 3600)},
              "seven_day": {"utilization": 35, "resets_at": _iso(t2 + 86400)}}
        self.assertIsNotNone(store_snapshot(u3, t2 + 60, "server"))
        self.assertEqual(self._stored()["observed_at_epoch"], t2 + 60)
        self.assertEqual(self._stored()["data"]["seven_day"]["utilization"], 35)

    def test_enterprise_lock_blocks_meta_oauth_usage_writes_on_api_usage(self):
        """Conflict 3: /api/usage must not write meta.oauth_usage when LOCKED_SCOPE='enterprise'."""
        usage = {
            "five_hour": {"utilization": 50, "resets_at": _iso(self.now + 3600)},
            "seven_day": {"utilization": 40, "resets_at": _iso(self.now + 86400)},
        }
        with patch.object(app.config, "LOCKED_SCOPE", "enterprise"):
            r = self.client().post("/api/usage", json={"usage": usage},
                                   headers={"X-API-Key": self.api_key})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ignored_locked_scope")
        self.assertIsNone(self._stored())
        self.assertEqual(
            self.conn.execute("SELECT COUNT(*) FROM limit_readings").fetchone()[0], 0
        )

        # Direct gateway call must also fail closed under enterprise lock.
        from app.claude_usage import store_snapshot
        with patch.object(app.config, "LOCKED_SCOPE", "enterprise"):
            self.assertIsNone(store_snapshot(usage, self.now, "server"))
        self.assertIsNone(self._stored())

    def test_expired_windows_do_not_serve_stale_percentages(self):
        """Conflict 4: expired windows must not emit expired weekly_pct/five_hour_pct."""
        observed = self.now - 600
        # five_hour expired, seven_day still valid.
        stored = {
            "source": "meridian-oauth",
            "observed_at_epoch": observed,
            "updated_at": _iso(observed),
            "data": {
                "five_hour": {"utilization": 88, "resets_at": _iso(self.now - 60)},
                "seven_day": {"utilization": 33, "resets_at": _iso(self.now + 86400)},
            },
        }
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('oauth_usage', ?)",
            (json.dumps(stored),),
        )
        self.conn.commit()

        with patch("app.api.time.time", return_value=self.now):
            rl = self.client().get("/api/rate-limits?scope=personal").json()["weekly_budget"]["oauth"]
            sn = self.client().get("/api/rate-limit-snapshots?scope=personal").json()["weekly_budget"]["oauth"]

        for body in (rl, sn):
            self.assertIsNone(body["five_hour_pct"])
            self.assertFalse(body["five_hour_window_valid"])
            self.assertEqual(body["five_hour_window_state"], "expired")
            self.assertEqual(body["weekly_pct"], 33)
            self.assertTrue(body["weekly_window_valid"])
            self.assertEqual(body["weekly_window_state"], "valid")
            by_key = {b["key"]: b for b in body["buckets"]}
            self.assertIsNone(by_key["five_hour"]["pct"])
            self.assertFalse(by_key["five_hour"]["window_valid"])
            self.assertEqual(by_key["five_hour"]["window_state"], "expired")
            self.assertIsNone(by_key["five_hour"]["pace"])
            self.assertEqual(by_key["seven_day"]["pct"], 33)
            self.assertTrue(by_key["seven_day"]["window_valid"])
        self.assertNotIn("five_hour_window", rl)
        self.assertIn("limit_window", rl)

        # An old reading of a window that is still open is stale, not expired: it
        # keeps its last percent (shown grey with its age) and gets no forecast.
        old_obs = self.now - 25 * 3600
        stored["observed_at_epoch"] = old_obs
        stored["updated_at"] = _iso(old_obs)
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('oauth_usage', ?)",
            (json.dumps(stored),),
        )
        self.conn.commit()
        with patch("app.api.time.time", return_value=self.now):
            rl_old = self.client().get("/api/rate-limits?scope=personal").json()["weekly_budget"]["oauth"]
            sn_old = self.client().get("/api/rate-limit-snapshots?scope=personal").json()["weekly_budget"]["oauth"]
        for body in (rl_old, sn_old):
            self.assertEqual(body["weekly_pct"], 33)
            self.assertFalse(body["weekly_window_valid"])
            self.assertEqual(body["weekly_window_state"], "stale")
            self.assertIsNone(body["weekly_pace"])
            self.assertIsNone(body["five_hour_pct"])
        self.assertNotIn("limit_window", rl_old)

    def test_a_day_old_reading_alone_keeps_the_hero(self):
        """During a collector outage the last reading stays the main window."""
        from app.api import _oauth_snapshot
        from app.runway_rules import binding
        from app.runway_windows import claude_windows

        observed = self.now - 30 * 3600
        oauth, _ = _oauth_snapshot(
            {"seven_day": {"utilization": 87.0, "resets_at": _iso(self.now + 86400)}},
            _iso(observed), "meridian-oauth", observed, now=self.now, conn=self.conn)
        windows = claude_windows(oauth, self.now)
        self.assertTrue(windows[0]["stale"])
        self.assertEqual(windows[0]["pct"], 87.0)
        self.assertEqual(binding(windows, self.now), "claude:seven_day")

    def test_idle_five_hour_window_without_a_reset_keeps_its_percent(self):
        """Legacy sources report an idle 5-hour window as 0% with no reset."""
        from app.api import _oauth_snapshot

        usage = {"five_hour": {"utilization": 0.0, "resets_at": None},
                 "seven_day": {"utilization": 20.0, "resets_at": _iso(self.now + 86400)}}
        for age, pct in ((60, 0.0), (2 * 3600, None)):
            with self.subTest(age=age):
                observed = self.now - age
                oauth, _ = _oauth_snapshot(usage, _iso(observed), "client", observed,
                                           now=self.now, conn=self.conn)
                self.assertEqual(oauth["five_hour_pct"], pct)
                self.assertFalse(oauth["five_hour_window_valid"])
                self.assertIsNone(oauth["five_hour_pace"])

    def test_minute_scrub_and_invalid_window_align_between_snapshot_and_runway(self):
        """Review Medium #4: minute-scrubbed reset and invalid observations align across surfaces."""
        from app.api import _oauth_snapshot
        from app.runway_windows import claude_windows

        # (a) Raw resets_at is 08:00:45Z (scrubs to 08:00:00Z); now is 08:00:30Z.
        now = datetime(2026, 7, 2, 8, 0, 30, tzinfo=timezone.utc).timestamp()
        obs = now - 60
        usage = {
            "five_hour": {"utilization": 42.0, "resets_at": "2026-07-02T08:00:45+00:00"},
            "seven_day": {"utilization": 20.0, "resets_at": "2026-07-08T08:00:00+00:00"},
        }
        oauth, _ = _oauth_snapshot(usage, _iso(obs), "meridian-oauth", obs, now=now, conn=self.conn)
        by_key = {b["key"]: b for b in oauth["buckets"]}
        self.assertFalse(by_key["five_hour"]["window_valid"])
        self.assertEqual(by_key["five_hour"]["window_state"], "expired")
        self.assertIsNone(by_key["five_hour"]["pct"])
        self.assertIsNone(by_key["five_hour"]["pace"])
        rw = {w["id"]: w for w in claude_windows(oauth, now)}
        self.assertTrue(rw["claude:five_hour"]["stale"])
        self.assertIsNone(rw["claude:five_hour"]["pct"])

        # (b) Future observation (observed > now): invalid on snapshot AND stale=True on runway.
        future_obs = now + 60
        usage_valid_reset = {
            "seven_day": {"utilization": 25.0, "resets_at": "2026-07-08T08:00:00+00:00"},
        }
        oauth_f, _ = _oauth_snapshot(usage_valid_reset, _iso(future_obs), "meridian-oauth",
                                     future_obs, now=now, conn=self.conn)
        self.assertFalse(oauth_f["weekly_window_valid"])
        self.assertEqual(oauth_f["weekly_window_state"], "invalid")
        self.assertIsNone(oauth_f["weekly_pct"])
        rw_f = {w["id"]: w for w in claude_windows(oauth_f, now)}
        self.assertTrue(rw_f["claude:seven_day"]["stale"])


class TF09EnterpriseMeterStateMachineTest(TempDBTestCase):
    """TF-09: Enterprise monthly billing meter authority, freshness, and pacing."""

    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    @staticmethod
    def _epoch(iso: str) -> float:
        return datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp()

    def _ins_enterprise_event(self, uuid: str, ts_epoch: float, inp: int = 1_000_000):
        day = datetime.fromtimestamp(ts_epoch, tz=timezone.utc).strftime("%Y-%m-%d")
        self.conn.execute(
            "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
            "source_machine,project_dir,model,is_sidechain,agent_id,input_tokens,"
            "output_tokens,cache_creation_tokens,cache_read_tokens,account_email,plan,"
            "org_name,is_human_prompt) "
            "VALUES(?,'assistant',?,?,?,'s1',?,'m1','proj','claude-opus-4-8',0,NULL,"
            "?,0,0,0,'jaedyn@acme.io','enterprise','Acme',0)",
            (uuid, day + "T12:00:00Z", ts_epoch, day, "r-" + uuid, inp),
        )
        self.conn.commit()

    def test_unchanged_heartbeats_prevent_48h_staleness_inflation(self):
        """Conflict 1a: identical pushes across 49 h must advance heartbeat, not inflate via anchor."""
        from app.extra_usage import build_meter_payload, record_meter_reading
        from app.monthly_budget import monthly_budget_block

        t0 = self._epoch("2026-07-05T12:00:00")
        extra = {"is_enabled": True, "used_credits": 1000.0, "monthly_limit": 50000.0}
        self.assertTrue(record_meter_reading(self.conn, "vm-a", extra, t0))
        # Included Anthropic spend happens while extra-usage meter stays flat at $10.
        self._ins_enterprise_event("e1", t0 + 10 * 3600)  # $5
        for h in range(1, 50):
            record_meter_reading(self.conn, "vm-a", extra, t0 + h * 3600)

        now = t0 + 49 * 3600 + 60
        payload = build_meter_payload(self.conn, "enterprise", now=now)
        self.assertTrue(payload["fresh"])
        self.assertIsNone(payload["anchored"])
        self.assertEqual(payload["used_usd"], 10.0)

        block = monthly_budget_block(self.conn, now)
        self.assertEqual(block["source"], "meter")
        self.assertEqual(block["mtd_cost"], 10.0)

    def test_unchanged_zero_meter_advances_across_utc_month_boundary(self):
        """Conflict 1b: identical (0, 50000) across UTC month boundary must record new-month row."""
        from app.extra_usage import latest_meter, meter_is_fresh, record_meter_reading

        extra = {"is_enabled": True, "used_credits": 0.0, "monthly_limit": 50000.0}
        t_june = self._epoch("2026-06-30T23:55:00")
        t_july = self._epoch("2026-07-01T00:05:00")
        self.assertTrue(record_meter_reading(self.conn, "vm-a", extra, t_june))
        self.assertTrue(record_meter_reading(self.conn, "vm-a", extra, t_july))

        latest = latest_meter(self.conn)
        self.assertEqual(latest["fetched_epoch"], t_july)
        self.assertTrue(meter_is_fresh(latest, self._epoch("2026-07-01T00:10:00")))

    def test_month_hero_retains_remembered_limit_in_estimate_mode(self):
        """Conflict 2: month_hero_block and monthly_budget_block agree on remembered limit after rollover."""
        from app.extra_usage import build_meter_payload, record_meter_reading
        from app.month_hero import month_hero_block
        from app.monthly_budget import monthly_budget_block

        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 80000.0, "monthly_limit": 100000.0},
            self._epoch("2026-06-30T23:00:00"),
        )
        now = self._epoch("2026-07-01T12:00:00")
        self._ins_enterprise_event("e1", self._epoch("2026-07-01T06:00:00"))  # $5

        meter = build_meter_payload(self.conn, "enterprise", now=now)
        hero = month_hero_block(5.0, meter)
        budget = monthly_budget_block(self.conn, now)

        self.assertEqual(hero["source"], "estimate")
        self.assertEqual(budget["source"], "estimate")
        self.assertEqual(hero["limit_usd"], 1000.0)
        self.assertEqual(budget["budget_usd"], 1000.0)
        self.assertEqual(hero["remaining_usd"], 995.0)
        self.assertAlmostEqual(hero["utilization"], 0.5, places=2)

    def test_month_window_preserves_anchored_epoch_and_honest_staleness(self):
        """Conflict 3: month_window keeps meter_updated_epoch for meter_anchored and respects staleness."""
        from app.extra_usage import METER_STALE_S, record_meter_reading
        from app.monthly_budget import monthly_budget_block
        from app.runway_windows import month_window

        now = self._epoch("2026-07-09T12:00:00")
        # Case A: 10-hour-old meter. The meter has its own 48 h rule, so it is
        # current here; the 1 h quota rule must not call it stale.
        t_10h = now - 10 * 3600
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 25000.0, "monthly_limit": 100000.0},
            t_10h,
        )
        block_10h = monthly_budget_block(self.conn, now)
        self.assertEqual(block_10h["source"], "meter")
        w_10h = month_window(block_10h, now)
        self.assertEqual(w_10h["observed_at"], t_10h)
        self.assertEqual(w_10h["age_s"], 10 * 3600)
        self.assertFalse(w_10h["stale"])

        # Case B: 50-hour-old same-month meter (meter_anchored).
        self.conn.execute("DELETE FROM extra_usage_readings")
        self.conn.commit()
        t_50h = now - (METER_STALE_S + 2 * 3600)
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 25000.0, "monthly_limit": 100000.0},
            t_50h,
        )
        block_50h = monthly_budget_block(self.conn, now)
        self.assertEqual(block_50h["source"], "meter_anchored")
        w_50h = month_window(block_50h, now)
        self.assertEqual(w_50h["observed_at"], t_50h)
        self.assertEqual(w_50h["age_s"], METER_STALE_S + 2 * 3600)
        self.assertTrue(w_50h["stale"])

    def test_old_meter_keeps_the_work_hero_beside_a_fresh_provider_window(self):
        """The month figure adds live spend to the meter, so the meter's age
        never hands the work hero to another provider's window."""
        from app.extra_usage import record_meter_reading
        from app.monthly_budget import monthly_budget_block
        from app.runway_rules import binding
        from app.runway_windows import month_window

        now = self._epoch("2026-07-09T12:00:00")
        codex = {"id": "openai-codex:primary", "provider": "openai-codex",
                 "kind": "long", "pct": 12.0, "resets_at": now + 4 * 86400,
                 "pace": {"pace_state": "below", "projected_pct": 28.0},
                 "tight_epoch": None, "stale": False}
        for age_h, source in ((2, "meter"), (47, "meter"), (60, "meter_anchored")):
            with self.subTest(age_h=age_h):
                self.conn.execute("DELETE FROM extra_usage_readings")
                self.conn.commit()
                record_meter_reading(
                    self.conn, "vm-a",
                    {"used_credits": 25000.0, "monthly_limit": 100000.0},
                    now - age_h * 3600)
                block = monthly_budget_block(self.conn, now)
                self.assertEqual(block["source"], source)
                self.assertEqual(binding([month_window(block, now), codex], now),
                                 "claude:month")

    def test_delayed_rollover_after_utc_midnight_is_consistent_across_surfaces(self):
        """Conflict 4: pre-reset reading at 00:05 UTC must not pollute July MTD or trajectory."""
        from app.extra_usage import build_meter_payload, record_meter_reading
        from app.month_hero import month_hero_block
        from app.month_trajectory import month_points
        from app.monthly_budget import _month_bounds_utc, monthly_budget_block

        # Prior month closes at $950.
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 95000.0, "monthly_limit": 100000.0},
            self._epoch("2026-06-30T23:55:00"),
        )
        # 00:05 UTC on July 1: Anthropic has not reset used_credits yet (still $950,
        # then a late $1 charge at 00:08 before rollover).
        t_carry = self._epoch("2026-07-01T00:05:00")
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 95000.0, "monthly_limit": 100000.0},
            t_carry,
        )
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 95100.0, "monthly_limit": 100000.0},
            self._epoch("2026-07-01T00:08:00"),
        )
        now_before_reset = self._epoch("2026-07-01T00:10:00")
        month_start, _, month_label, _ = _month_bounds_utc(now_before_reset)

        meter_before = build_meter_payload(self.conn, "enterprise", now=now_before_reset)
        hero_before = month_hero_block(0.0, meter_before)
        budget_before = monthly_budget_block(self.conn, now_before_reset)
        pts_before = month_points(self.conn, month_start, month_label, 1000.0, now_before_reset)

        self.assertEqual(budget_before["source"], "estimate")
        self.assertEqual(budget_before["mtd_cost"], 0.0)
        self.assertEqual(hero_before["source"], "estimate")
        self.assertEqual(hero_before["value"], 0.0)
        self.assertEqual(pts_before, [])

        # 00:30 UTC: Anthropic resets the cycle and reports $5.00.
        t_reset = self._epoch("2026-07-01T00:30:00")
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 500.0, "monthly_limit": 100000.0},
            t_reset,
        )
        now_after_reset = self._epoch("2026-07-01T00:35:00")
        meter_after = build_meter_payload(self.conn, "enterprise", now=now_after_reset)
        hero_after = month_hero_block(0.0, meter_after)
        budget_after = monthly_budget_block(self.conn, now_after_reset)
        pts_after = month_points(self.conn, month_start, month_label, 1000.0, now_after_reset)

        self.assertEqual(budget_after["source"], "meter")
        self.assertEqual(budget_after["mtd_cost"], 5.0)
        self.assertEqual(hero_after["source"], "meter")
        self.assertEqual(hero_after["value"], 5.0)
        self.assertEqual(len(pts_after), 1)
        self.assertEqual(pts_after[0][1], 0.5)

    def test_skewed_carryover_and_historical_now_scoping(self):
        """Review High #3: clock-skewed carry-over is suppressed and future months never leak."""
        from app.extra_usage import record_meter_reading, resolve_enterprise_month_state
        from app.month_trajectory import month_points
        from app.monthly_budget import _month_bounds_utc

        # (a) Prior month ends at $950; +90 s clock-skewed carry-over lands at 00:02:00Z
        # while now = 00:00:30Z.
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 95000.0, "monthly_limit": 100000.0},
            self._epoch("2026-06-30T23:55:00"),
        )
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 95100.0, "monthly_limit": 100000.0},
            self._epoch("2026-07-01T00:02:00"),
        )
        now = self._epoch("2026-07-01T00:00:30")
        state = resolve_enterprise_month_state(self.conn, now)
        m_start, _, m_label, _ = _month_bounds_utc(now)
        pts = month_points(self.conn, m_start, m_label, 1000.0, now)
        self.assertEqual(state.source, "estimate")
        self.assertFalse(state.fresh)
        self.assertEqual(pts, [])

        # (b) Historical read at 2026-06-15 must ignore a July reading.
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 12300.0, "monthly_limit": 100000.0},
            self._epoch("2026-07-15T12:00:00"),
        )
        record_meter_reading(
            self.conn, "vm-a",
            {"used_credits": 4500.0, "monthly_limit": 100000.0},
            self._epoch("2026-06-15T10:00:00"),
        )
        hist = resolve_enterprise_month_state(self.conn, self._epoch("2026-06-15T12:00:00"))
        self.assertEqual(hist.source, "meter")
        self.assertEqual(hist.meter["used_usd"], 45.0)

    def test_out_of_order_readings_before_the_reset_are_not_a_rollover(self):
        """Two machines report $900.50 and $900.40 out of order just after UTC
        midnight, before the reset. That is not a new cycle that bills $900."""
        from app.extra_usage import build_meter_payload, record_meter_reading
        from app.meter_gap import _billed
        from app.month_trajectory import month_points

        start = self._epoch("2026-12-01T00:00:00")
        readings = [(-300, 900.0), (300, 900.5), (900, 900.4), (3600, 2.0)]
        self.assertAlmostEqual(_billed([(start + t, usd) for t, usd in readings]), 2.4)
        # The same two readings on both sides of midnight.
        self.assertAlmostEqual(
            _billed([(start - 60, 900.5), (start + 60, 900.4), (start + 3600, 2.0)]), 1.9)

        for offset, usd, source in ((-300, 900.45, None), (300, 900.5, None),
                                    (900, 900.4, None), (3600, 2.0, "meter")):
            record_meter_reading(
                self.conn, "vm-a",
                {"used_credits": usd * 100, "monthly_limit": 300000.0}, start + offset)
            if offset < 0:
                continue
            now = start + offset + 30
            payload = build_meter_payload(self.conn, "enterprise", now=now)
            points = month_points(self.conn, start, "2026-12", 3000.0, now)
            with self.subTest(offset=offset):
                self.assertEqual(payload["fresh"], source == "meter")
                self.assertEqual(len(points), 1 if source else 0)
        self.assertEqual(payload["used_usd"], 2.0)

    def test_low_spend_rollover_with_midnight_heartbeat_stays_positive(self):
        """Review Medium #6: low-spend rollover after a midnight heartbeat never bills negative."""
        from app.extra_usage import record_meter_reading
        from app.meter_gap import _billed

        t_june = self._epoch("2026-06-30T23:55:00")
        t_july_carry = self._epoch("2026-07-01T00:05:00")
        t_july_drop = self._epoch("2026-07-01T00:30:00")

        # Positive unchanged balance 10 min after midnight is NOT eagerly duplicated.
        self.assertTrue(record_meter_reading(
            self.conn, "vm-a", {"used_credits": 1000.0, "monthly_limit": 50000.0}, t_june))
        self.assertFalse(record_meter_reading(
            self.conn, "vm-a", {"used_credits": 1000.0, "monthly_limit": 50000.0}, t_july_carry))

        # Even if a heartbeat landed inside the grace window before dropping $10 -> $8,
        # _billed treats the first drop inside rollover grace as a rollover (+$8, not -$2).
        self.assertEqual(
            _billed([(t_june, 10.0), (t_july_carry, 10.0), (t_july_drop, 8.0)]),
            8.0,
        )


class TF13RollupQueueStateMachineTest(TempDBTestCase):
    """TF-13: Coalesced daily rollup queue, DB-gen reset, and durable recovery."""

    def setUp(self):
        super().setUp()
        self.freeze_pricing()
        import app.rollup_queue as rq
        with rq._lock:
            rq._pending.clear()
            rq._durable.clear()
            rq._failures.clear()
            rq._last_started = None

    def test_durable_write_failure_does_not_queue_volatile_pending_or_start_worker(self):
        """Conflict 1: failing queue_rollup_days must not leave volatile _pending or start worker."""
        import app.db as db
        import app.rollup_queue as rq

        started = []
        with patch.object(rq, "ROLLUP_MIN_INTERVAL_S", 1.0), \
                patch.object(db, "queue_rollup_days", side_effect=RuntimeError("disk full")), \
                patch.object(rq, "_ensure_worker", side_effect=lambda: started.append(1)):
            with self.assertRaises(RuntimeError):
                rq.request({"2026-11-12"})

        self.assertEqual(started, [])
        with rq._lock:
            self.assertEqual(rq._pending, set())
            self.assertEqual(rq._durable, set())
            self.assertIsNone(rq._thread)

    def test_claude_and_pi_ingest_persist_durable_days_when_post_ingest_fails(self):
        """Conflict 2: pre-request query or rollup_queue errors still leave days durable."""
        import app.db as db
        import app.ingest as ingest
        import app.rollup_queue as rq

        client = self.client()
        claude_body = {
            "machine": "m1", "project_dir": "p", "session_file": "s.jsonl",
            "cursor": {"last_line_num": 0},
            "events": [{
                "uuid": "u-tf13-1", "type": "assistant",
                "timestamp": "2026-06-09T18:00:00Z",
                "sessionId": "s1", "requestId": "r-tf13-1",
                "message": {"model": "claude-opus-4-8", "id": "msg_tf13_1",
                            "usage": {"input_tokens": 10, "output_tokens": 10}},
            }],
        }
        with patch.object(ingest, "matching_pi_days", side_effect=RuntimeError("query boom")), \
                self.assertLogs("app.ingest", "ERROR"):
            r1 = client.post("/api/ingest", json=claude_body,
                             headers={"X-API-Key": self.api_key})
        self.assertEqual(r1.status_code, 200, r1.text)
        self.assertEqual(r1.json()["accepted"], 1)
        self.assertIn("2026-06-09", db.queued_rollup_days(self.conn))

        pi_body = {
            "machine": "m1", "account_class": "personal", "project_dir": "/p",
            "session_file": "pi.jsonl", "cursor": {"last_line_num": 0},
            "events": [{
                "event_id": "e-tf13-pi-1", "timestamp": "2026-06-10T18:00:00Z",
                "session_id": "sp1", "kind": "assistant", "provider": "openai",
                "api": "responses", "model": "gpt-4o", "request_id": "req-pi-1",
                "usage": {"input": 10, "output": 20, "cost_total": 0.5},
            }],
        }
        with patch.object(rq, "request", side_effect=RuntimeError("queue boom")), \
                self.assertLogs("app.ingest", "ERROR"):
            r2 = client.post("/api/ingest/pi", json=pi_body,
                             headers={"X-API-Key": self.api_key})
        self.assertEqual(r2.status_code, 200, r2.text)
        self.assertEqual(r2.json()["accepted"], 1)
        self.assertIn("2026-06-10", db.queued_rollup_days(self.conn))

    def test_days_kept_by_the_ingest_fallback_roll_without_a_restart(self):
        """One failed durable write (a locked database) must not leave an old
        day wrong until the next restart."""
        import app.db as db
        import app.rollup_queue as rq
        from app.ingest import _persist_rollup_days_best_effort

        rolled = []
        with patch.object(rq, "ROLLUP_MIN_INTERVAL_S", 0.01), \
                patch.object(rq, "_roll_day", side_effect=rolled.append), \
                patch("app.aggregator.trigger_eager_rebuild"):
            _persist_rollup_days_best_effort({"2026-03-01"})
            rq.join(10)
        self.assertEqual(rolled, ["2026-03-01"])
        self.assertEqual(db.queued_rollup_days(self.conn), set())

    def test_db_generation_swap_resets_failures_pending_and_throttle(self):
        """Conflict 3: DB swap must clear stale _pending, _failures, and _last_started."""
        import app.db as db
        import app.rollup_queue as rq

        with rq._lock:
            rq._pending.add("2026-11-11")
            rq._failures["2026-11-12"] = rq.MAX_ATTEMPTS - 1
            rq._last_started = time.monotonic()

        # Swap DB generation.
        db.close_conn()
        db.open_conn()
        self.conn = db.get_conn()

        with patch.object(rq, "ROLLUP_MIN_INTERVAL_S", 30.0), \
                patch.object(rq, "_ensure_worker"):
            rq.request({"2026-11-12"})

        with rq._lock:
            self.assertEqual(rq._failures, {})
            self.assertEqual(rq._pending, {"2026-11-12"})
            self.assertIsNone(rq._last_started)

    def test_backfill_partial_failure_narrows_retry_to_failed_days_only(self):
        """Conflict 4: one bad day must not repeat all-history backfills on next restart."""
        import app.db as db
        import app.main as main
        import app.summarizer as summarizer

        for i, day in enumerate(("2026-06-01", "2026-06-02", "2026-06-03"), 1):
            self.conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,"
                "request_id,source_machine,project_dir,model,is_sidechain,"
                "input_tokens,output_tokens,cache_creation_tokens,cache_read_tokens,"
                "account_email,plan,source_client) "
                "VALUES(?,'assistant',?,?,?,'s1',?,'m1','proj','claude-opus-4-8',0,"
                "1000,100,0,0,'me@personal.io','max','claude-code')",
                (f"u{i}", f"{day}T12:00:00Z", 1780315200.0 + i * 86400, day, f"r{i}"),
            )
        self.conn.execute("DELETE FROM daily_summary")
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key,value) "
            "VALUES('daily_summary_rebuild_pending','1')"
        )
        self.conn.commit()

        real_summarize = summarizer.summarize_days
        first_pass_calls = []

        def fail_day_2(days):
            first_pass_calls.append(list(days))
            if days == ["2026-06-02"]:
                raise RuntimeError("transient bad day")
            real_summarize(days)

        with patch("app.summarizer.summarize_days", side_effect=fail_day_2), \
                self.assertLogs("tokenfold.main", "ERROR"):
            main._backfill_if_needed()

        self.assertEqual(first_pass_calls, [["2026-06-01"], ["2026-06-02"], ["2026-06-03"]])
        self.assertIsNone(
            self.conn.execute(
                "SELECT value FROM meta WHERE key='daily_summary_rebuild_pending'"
            ).fetchone()
        )
        self.assertEqual(db.queued_rollup_days(self.conn), {"2026-06-02"})

        second_pass_calls = []

        def track_second(days):
            second_pass_calls.append(list(days))
            real_summarize(days)

        with patch("app.summarizer.summarize_days", side_effect=track_second):
            main._backfill_if_needed()

        self.assertEqual(second_pass_calls, [["2026-06-02"]])
        self.assertEqual(db.queued_rollup_days(self.conn), set())
        self.assertEqual(
            {r[0] for r in self.conn.execute("SELECT DISTINCT day FROM daily_summary")},
            {"2026-06-01", "2026-06-02", "2026-06-03"},
        )


class TF06RandomizedPropertyTest(TempDBTestCase):
    """Deterministic randomized event-order property tests for TF-06 (zero sleeps)."""

    def setUp(self):
        super().setUp()
        self.rebuild = patch("app.aggregator.trigger_eager_rebuild").start()
        self.addCleanup(patch.stopall)

    def _stored(self):
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key='oauth_usage'"
        ).fetchone()
        return json.loads(row[0]) if row else None

    def test_randomized_oauth_ownership_skew_lock_and_validity(self):
        from app.api import _oauth_snapshot
        from app.claude_usage import MANAGED_SOURCE, store_claude_usage, store_snapshot
        from app.models import ClaudeUsageRequest

        for seed in range(15):
            with self.subTest(seed=seed):
                self.conn.execute("DELETE FROM meta")
                self.conn.execute("DELETE FROM limit_readings")
                self.conn.commit()

                rng = random.Random(10_000 + seed)
                now = 1_800_000_000.0
                locked = False
                seen_managed = False
                last_managed_obs = None
                last_legacy_obs = None
                recent_skewed = []

                for step in range(40):
                    action = rng.choices(
                        [
                            "managed_healthy",
                            "managed_skewed",
                            "managed_replay",
                            "legacy_client",
                            "legacy_server",
                            "toggle_lock",
                            "advance_clock",
                        ],
                        weights=[24, 14, 12, 14, 10, 10, 16],
                    )[0]

                    if action == "advance_clock":
                        now += rng.choice([1.0, 5.0, 60.0, 1800.0, 4000.0, 90000.0])
                        continue
                    if action == "toggle_lock":
                        locked = not locked
                        continue

                    before_snap = self._stored()
                    before_hist = self.conn.execute(
                        "SELECT COUNT(*) FROM limit_readings"
                    ).fetchone()[0]

                    with patch.object(app.config, "LOCKED_SCOPE",
                                      "enterprise" if locked else None), \
                            patch("app.claude_usage.time.time", return_value=now):
                        if action in ("managed_healthy", "managed_skewed", "managed_replay"):
                            if action == "managed_replay" and recent_skewed:
                                req_obs, pct, reset_5h, reset_7d = rng.choice(recent_skewed)
                                is_exact_prior = (
                                    before_snap is not None
                                    and before_snap.get("source") == MANAGED_SOURCE
                                    and before_snap.get("original_observed_at_epoch") == req_obs
                                )
                            else:
                                is_exact_prior = False
                                pct = rng.randint(0, 100)
                                if action == "managed_skewed":
                                    req_obs = now + rng.choice([5.0, 30.0, 120.0])
                                else:
                                    req_obs = now - rng.choice([0.0, 2.0, 15.0, 300.0])
                                reset_5h = req_obs + rng.choice([-60.0, 1800.0, 10800.0])
                                reset_7d = req_obs + rng.choice([-60.0, 3600.0, 200000.0])
                                if action == "managed_skewed":
                                    recent_skewed.append((req_obs, pct, reset_5h, reset_7d))

                            if req_obs < now - 86400 or req_obs > now + 300:
                                continue
                            req = ClaudeUsageRequest(
                                machine="m1",
                                account_class="personal",
                                source=MANAGED_SOURCE,
                                source_profile="default",
                                observed_at_epoch=req_obs,
                                buckets=[
                                    {"key": "five_hour", "label": "5-Hour",
                                     "pct": pct, "resets_at_epoch": reset_5h},
                                    {"key": "seven_day", "label": "7-Day",
                                     "pct": pct, "resets_at_epoch": reset_7d},
                                ],
                                extra_usage={"enabled": False},
                            )
                            if locked:
                                from fastapi import HTTPException
                                with self.assertRaises(HTTPException) as ctx:
                                    store_claude_usage(req)
                                self.assertEqual(ctx.exception.status_code, 403)
                            else:
                                res = store_claude_usage(req)
                                clamped = min(req_obs, now)
                                if is_exact_prior:
                                    self.assertEqual(res["status"], "ignored_stale")
                                elif action == "managed_healthy" and (
                                    not seen_managed or clamped > last_managed_obs
                                ):
                                    # Healthy poll strictly newer than prior observed is never locked out.
                                    self.assertEqual(res["status"], "ok")
                                if res["status"] == "ok":
                                    seen_managed = True
                                    last_managed_obs = clamped
                        else:
                            source = "client" if action == "legacy_client" else "server"
                            obs = now - rng.choice([0.0, 30.0, 120.0, 600.0])
                            usage = {
                                "five_hour": {"utilization": rng.randint(0, 100),
                                              "resets_at": _iso(now + rng.choice([-60.0, 3600.0]))},
                                "seven_day": {"utilization": rng.randint(0, 100),
                                              "resets_at": _iso(now + rng.choice([-60.0, 86400.0]))},
                            }
                            updated = store_snapshot(usage, obs, source)
                            if locked or seen_managed:
                                self.assertIsNone(updated)
                            elif last_legacy_obs is not None and obs <= last_legacy_obs:
                                self.assertIsNone(updated)
                            else:
                                self.assertIsNotNone(updated)
                                last_legacy_obs = obs

                    after_snap = self._stored()
                    after_hist = self.conn.execute(
                        "SELECT COUNT(*) FROM limit_readings"
                    ).fetchone()[0]
                    if locked:
                        self.assertEqual(after_snap, before_snap)
                        self.assertEqual(after_hist, before_hist)
                    if seen_managed and after_snap is not None:
                        self.assertEqual(after_snap["source"], MANAGED_SOURCE)
                        self.assertEqual(after_snap["observed_at_epoch"], last_managed_obs)

                    # Read-surface validity invariant on every non-empty snapshot.
                    if after_snap is not None:
                        oauth, _ = _oauth_snapshot(
                            after_snap.get("data", {}),
                            after_snap.get("updated_at", ""),
                            after_snap.get("source"),
                            after_snap.get("observed_at_epoch"),
                            now=now,
                            conn=self.conn,
                        )
                        for b in oauth["buckets"]:
                            if b["window_state"] in ("expired", "invalid"):
                                self.assertIsNone(b["pct"])
                                self.assertFalse(b["window_valid"])
                                self.assertIsNone(b["pace"])
                            elif b["window_state"] == "stale":
                                self.assertFalse(b["window_valid"])
                                self.assertIsNone(b["pace"])
                            else:
                                self.assertTrue(b["window_valid"])
                                self.assertIsNotNone(b["pct"])


class TF09RandomizedPropertyTest(TempDBTestCase):
    """Deterministic randomized event-order property tests for TF-09 (zero sleeps)."""

    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    def test_randomized_month_boundary_meter_surfaces_always_agree(self):
        from app.extra_usage import build_meter_payload, record_meter_reading
        from app.month_hero import month_hero_block
        from app.month_trajectory import month_points
        from app.monthly_budget import _month_bounds_utc, monthly_budget_block, set_budget
        from app.runway_windows import month_window

        for seed in range(15):
            with self.subTest(seed=seed):
                self.conn.execute("DELETE FROM extra_usage_readings")
                self.conn.execute("DELETE FROM events")
                self.conn.execute("DELETE FROM meta")
                self.conn.commit()
                set_budget(self.conn, 500.0)

                rng = random.Random(20_000 + seed)
                now = datetime(2026, 6, 29, 12, 0, tzinfo=timezone.utc).timestamp()
                used_cents = float(rng.choice([0, 5000, 40000, 90000]))
                limit_cents = 100000.0
                event_n = 0

                for step in range(30):
                    action = rng.choices(
                        ["heartbeat", "spend_rise", "rollover_drop", "event", "jump_time"],
                        weights=[25, 20, 12, 15, 28],
                    )[0]
                    if action == "jump_time":
                        now += rng.choice([300.0, 1800.0, 7200.0, 21600.0, 50 * 3600.0])
                    elif action == "heartbeat":
                        now += rng.choice([300.0, 1800.0, 3600.0])
                        record_meter_reading(
                            self.conn, "vm-a",
                            {"used_credits": used_cents, "monthly_limit": limit_cents},
                            now,
                        )
                    elif action == "spend_rise":
                        now += rng.choice([300.0, 3600.0])
                        used_cents += rng.choice([500.0, 2500.0, 10000.0])
                        lim = None if rng.random() < 0.2 else limit_cents
                        record_meter_reading(
                            self.conn, "vm-a",
                            {"used_credits": used_cents, "monthly_limit": lim},
                            now,
                        )
                    elif action == "rollover_drop":
                        now += rng.choice([600.0, 3600.0])
                        used_cents = float(rng.choice([0.0, 200.0, 1000.0]))
                        record_meter_reading(
                            self.conn, "vm-a",
                            {"used_credits": used_cents, "monthly_limit": limit_cents},
                            now,
                        )
                    elif action == "event":
                        event_n += 1
                        day = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%d")
                        self.conn.execute(
                            "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,"
                            "request_id,source_machine,project_dir,model,is_sidechain,"
                            "input_tokens,output_tokens,cache_creation_tokens,cache_read_tokens,"
                            "account_email,plan,org_name,is_human_prompt) "
                            "VALUES(?,'assistant',?,?,?,'s1',?,'m1','proj','claude-opus-4-8',0,"
                            "1000000,0,0,0,'jaedyn@acme.io','enterprise','Acme',0)",
                            (f"ev-{seed}-{event_n}", day + "T12:00:00Z", now, day,
                             f"req-{seed}-{event_n}"),
                        )
                        self.conn.commit()

                    month_start, _, month_label, _ = _month_bounds_utc(now)
                    budget = monthly_budget_block(self.conn, now)
                    self.assertIsNotNone(budget)
                    measured_mtd = budget.get("measured_mtd_usd", budget["mtd_cost"])
                    meter = build_meter_payload(self.conn, "enterprise", now=now)
                    hero = month_hero_block(measured_mtd, meter)
                    win = month_window(budget, now)
                    pts = month_points(self.conn, month_start, month_label,
                                       budget["budget_usd"], now)

                    # Cross-surface invariants:
                    self.assertEqual(hero["source"], budget["source"])
                    if budget["budget_from_meter"]:
                        self.assertEqual(hero["limit_usd"], budget["budget_usd"])
                    if budget["source"] in ("meter", "meter_anchored"):
                        self.assertAlmostEqual(hero["value"], budget["mtd_cost"], places=2)
                        self.assertEqual(win["observed_at"], budget["meter_updated_epoch"])
                        self.assertEqual(win["stale"], budget["source"] == "meter_anchored")
                    else:
                        self.assertEqual(win["observed_at"], now)
                        self.assertFalse(win["stale"])
                        self.assertEqual(pts, [])


class TF13RandomizedPropertyTest(TempDBTestCase):
    """Deterministic randomized event-order property tests for TF-13 (zero sleeps)."""

    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    def test_randomized_rollup_failures_db_swaps_and_backfill_recovery(self):
        import app.db as db
        import app.main as main
        import app.rollup_queue as rq
        import app.summarizer as summarizer

        day_pool = [f"2026-06-{d:02d}" for d in range(1, 7)]

        for seed in range(15):
            with self.subTest(seed=seed):
                db.close_conn()
                db.open_conn()
                self.conn = db.get_conn()
                with rq._lock:
                    rq._sync_generation_locked(db.generation())

                rng = random.Random(30_000 + seed)
                # Seed one event per day so real summarize_days materializes rows.
                with db.write_txn() as conn:
                    for idx, day in enumerate(day_pool, 1):
                        conn.execute(
                            "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,"
                            "request_id,source_machine,project_dir,model,is_sidechain,"
                            "input_tokens,output_tokens,cache_creation_tokens,cache_read_tokens,"
                            "account_email,plan,source_client) "
                            "VALUES(?,'assistant',?,?,?,'s1',?,'m1','proj','claude-opus-4-8',0,"
                            "1000,100,0,0,'me@personal.io','max','claude-code')",
                            (f"u-{seed}-{idx}", f"{day}T12:00:00Z",
                             1780315200.0 + idx * 86400, day, f"r-{seed}-{idx}"),
                        )
                    conn.execute("DELETE FROM daily_summary")
                    conn.execute("DELETE FROM meta")

                # Track days requested in the current DB generation that still need rolling.
                must_be_durable_or_rolled: set[str] = set()
                stale_runs: list[tuple[int, list[str]]] = []

                with patch.object(rq, "ROLLUP_MIN_INTERVAL_S", 10.0), \
                        patch.object(rq, "_ensure_worker"), \
                        patch("app.aggregator.trigger_eager_rebuild"):
                    for step in range(25):
                        action = rng.choices(
                            [
                                "request_ok",
                                "request_durable_fail",
                                "worker_step",
                                "db_swap",
                                "stale_worker_finish",
                                "backfill_partial",
                            ],
                            weights=[25, 12, 25, 10, 10, 18],
                        )[0]

                        if action == "request_ok":
                            batch = set(rng.sample(day_pool, rng.randint(1, 3)))
                            rq.request(batch)
                            must_be_durable_or_rolled |= batch
                            self.assertTrue(batch <= db.queued_rollup_days(db.get_conn()))

                        elif action == "request_durable_fail":
                            batch = set(rng.sample(day_pool, rng.randint(1, 2)))
                            with rq._lock:
                                before_pending = set(rq._pending)
                                before_durable = set(rq._durable)
                            if not (batch <= before_durable):
                                with patch.object(
                                    db, "queue_rollup_days",
                                    side_effect=RuntimeError("io error"),
                                ):
                                    with self.assertRaises(RuntimeError):
                                        rq.request(batch)
                                with rq._lock:
                                    self.assertEqual(rq._pending, before_pending)
                                    self.assertEqual(rq._durable, before_durable)

                        elif action == "worker_step":
                            with rq._lock:
                                run_gen = db.generation()
                                rq._sync_generation_locked(run_gen)
                                days = sorted(rq._pending)
                                rq._pending.clear()
                                if days:
                                    rq._last_started = time.monotonic()
                            if not days:
                                continue
                            bad = {d for d in days if rng.random() < 0.35}
                            done = set(days) - bad
                            for d in done:
                                summarizer.summarize_days([d], background=True)
                            rq._retry_or_give_up(bad, done, run_gen)
                            if done:
                                rq._unqueue(sorted(done), run_gen)
                                must_be_durable_or_rolled -= done
                            # Every unrolled day must remain durably queued in meta.
                            self.assertTrue(
                                must_be_durable_or_rolled <= db.queued_rollup_days(db.get_conn())
                            )

                        elif action == "db_swap":
                            old_gen = db.generation()
                            with rq._lock:
                                old_days = sorted(rq._pending) or [day_pool[0]]
                            stale_runs.append((old_gen, old_days))
                            db.close_conn()
                            db.open_conn()
                            self.conn = db.get_conn()
                            # Trigger generation sync via a request on one day.
                            fresh_day = rng.choice(day_pool)
                            rq.request({fresh_day})
                            must_be_durable_or_rolled = db.queued_rollup_days(db.get_conn())
                            with rq._lock:
                                self.assertEqual(rq._failures, {})
                                self.assertIsNone(rq._last_started)
                                self.assertEqual(rq._pending, {fresh_day})

                        elif action == "stale_worker_finish" and stale_runs:
                            old_gen, old_days = stale_runs.pop()
                            before_meta = db.queued_rollup_days(db.get_conn())
                            with rq._lock:
                                before_failures = dict(rq._failures)
                            rq._retry_or_give_up(set(old_days), set(), old_gen)
                            rq._unqueue(old_days, old_gen)
                            self.assertEqual(db.queued_rollup_days(db.get_conn()), before_meta)
                            with rq._lock:
                                self.assertEqual(rq._failures, before_failures)

                        elif action == "backfill_partial":
                            # Force a full rebuild with a random failing subset.
                            with db.write_txn() as conn:
                                conn.execute(
                                    "INSERT OR REPLACE INTO meta(key,value) "
                                    "VALUES('daily_summary_rebuild_pending','1')"
                                )
                            fail_set = set(rng.sample(day_pool, rng.randint(1, 2)))
                            real_sum = summarizer.summarize_days

                            def flaky_sum(days):
                                if days[0] in fail_set:
                                    raise RuntimeError("synthetic day error")
                                real_sum(days)

                            with patch("app.summarizer.summarize_days", side_effect=flaky_sum), \
                                    self.assertLogs("tokenfold.main", "ERROR"):
                                main._backfill_if_needed()

                            # Narrowed to failed days only: pending marker cleared.
                            self.assertIsNone(
                                db.get_conn().execute(
                                    "SELECT value FROM meta WHERE key='daily_summary_rebuild_pending'"
                                ).fetchone()
                            )
                            self.assertEqual(db.queued_rollup_days(db.get_conn()), fail_set)

                            # Next healthy restart rolls ONLY the failed days.
                            retried = []

                            def track_retry(days):
                                retried.extend(days)
                                real_sum(days)

                            with patch("app.summarizer.summarize_days", side_effect=track_retry):
                                main._backfill_if_needed()
                            self.assertEqual(set(retried), fail_set)
                            self.assertEqual(db.queued_rollup_days(db.get_conn()), set())
                            must_be_durable_or_rolled.clear()


if __name__ == "__main__":
    unittest.main()
