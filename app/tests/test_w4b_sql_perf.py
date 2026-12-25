"""TDD regression and parity tests for Wave 4B Medium-risk 10WH SQL speedups."""
import json
import time
import unittest
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import app.aggregator as agg
import app.api as api
import app.binding_rate as br
import app.config as cfg
import app.cost_windows as cw
import app.db as db
import app.limit_trends as lt
import app.now as now_mod
import app.summarizer as summarizer
from app.tests._support import TempDBTestCase

TZ = ZoneInfo(cfg.TZ_NAME)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


class RateLimitsPerfTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()
        self.now = 1_798_228_800.0

    def test_active_seconds_uses_main_activity_ts_index_without_temp_btree(self):
        names = {
            r[0] for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            )
        }
        self.assertIn("idx_events_main_activity_ts", names)

        # Interleaved sessions so Python per-session grouping is exercised.
        with db.write_txn() as conn:
            pts = [
                ("e1", "s1", self.now - 500, "user"),
                ("e2", "s2", self.now - 490, "user"),
                ("e3", "s1", self.now - 450, "assistant"),   # +50s for s1
                ("e4", "s2", self.now - 400, "assistant"),   # +90s for s2
                ("e5", "s1", self.now - 100, "user"),        # +350s >= IDLE_THRESHOLD_S (ignored)
                ("e6", "s1", self.now - 80, "assistant"),    # +20s for s1
            ]
            for uid, sid, ts, etype in pts:
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,account_email,plan,source_client) "
                    "VALUES(?,?,?,?,'2026-12-25',?,?, 'm1','proj',?,0,'me@gmail.com','max','claude-code')",
                    (uid, etype, _iso(ts), ts, sid,
                     f"r-{uid}" if etype == "assistant" else None,
                     "claude-opus-4-8" if etype == "assistant" else None),
                )

        traced = []
        with db.read_conn() as rconn:
            rconn.set_trace_callback(traced.append)
            total = api._active_seconds(rconn, cfg.PERSONAL_PRED, self.now - 3600, self.now)
            rconn.set_trace_callback(None)
            self.assertAlmostEqual(total, 160.0, places=6)
            events_sqls = [q for q in traced if "FROM events" in q]
            self.assertEqual(len(events_sqls), 1)
            plan = " ".join(r[3] for r in rconn.execute("EXPLAIN QUERY PLAN " + events_sqls[0]))
            self.assertIn("idx_events_main_activity_ts", plan)
            self.assertNotIn("ANY(session_id)", plan)
            self.assertNotIn("TEMP B-TREE", plan)

        # M3 regression: dropping the index must fall back cleanly instead of OperationalError.
        with db.write_txn() as conn:
            conn.execute("DROP INDEX idx_events_main_activity_ts")
        with db.read_conn() as rconn:
            fallback_total = api._active_seconds(rconn, cfg.PERSONAL_PRED, self.now - 3600, self.now)
            self.assertAlmostEqual(fallback_total, 160.0, places=6)

    def test_start_cache_deduplicates_sub_minute_resets_at(self):
        """M1 regression: _oauth_snapshot scrubs resets_at to whole minutes while
        _attach_quota_blocks reads raw resets_at with seconds; start_cache must
        floor resets_epoch so _bucket_window_start runs once per bucket."""
        from unittest.mock import patch
        reset_7d = self.now + 3 * 86400 + 37.412
        reset_5h = self.now + 2 * 3600 + 19.25
        oauth = {
            "source": "managed",
            "observed_at_epoch": self.now,
            "updated_at": _iso(self.now),
            "data": {
                "seven_day": {"utilization": 40.0, "resets_at": _iso(reset_7d)},
                "five_hour": {"utilization": 20.0, "resets_at": _iso(reset_5h)},
                "seven_day_opus": {"utilization": 30.0, "resets_at": _iso(reset_7d)},
            },
        }
        with db.write_txn() as conn:
            conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('oauth_usage', ?)",
                         (json.dumps(oauth),))
        calls = []
        orig = api._bucket_window_start
        def spy(*a, **k):
            calls.append(a[1])
            return orig(*a, **k)
        with db.read_conn() as rconn, patch.object(api, "_bucket_window_start", spy):
            wb = {}
            api._attach_quota_blocks(wb, "personal", cfg.PERSONAL_PRED, rconn, self.now, lean=True)
        self.assertEqual(len(calls), 3, calls)
        self.assertEqual(set(calls), {"seven_day", "five_hour", "scoped:opus"})

    def test_rolling_week_runs_single_cost_query(self):
        with db.write_txn() as conn:
            for i, model in enumerate(("claude-opus-4-8", "claude-sonnet-4-6")):
                ts = self.now - (i + 1) * 3600 - 120
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                    "account_email,plan,source_client) "
                    "VALUES(?,'assistant',?,?,'2026-12-25','s1',?,'m1','proj',?,0,100000,50000,"
                    "'me@gmail.com','max','claude-code')",
                    (f"e-{i}", _iso(ts), ts, f"r-{i}", model),
                )
        traced = []
        with db.read_conn() as rconn:
            rconn.set_trace_callback(traced.append)
            out = api._rolling_week(
                rconn, "personal", cfg.PERSONAL_PRED, self.now - 7 * 86400, self.now
            )
            rconn.set_trace_callback(None)
        cost_queries = [q for q in traced if "GROUP BY model" in q]
        self.assertEqual(len(cost_queries), 1, cost_queries)
        self.assertAlmostEqual(
            out["week_cost"],
            round(cw.compute_window_cost(self.conn, self.now - 7 * 86400, self.now, "personal", anthropic_only=True), 2),
            places=2,
        )
        self.assertAlmostEqual(sum(h["c"] for h in out["hourly_costs"]), out["week_cost"], places=2)

    def test_attach_quota_blocks_memoizes_shared_window_cost(self):
        reset_7d = self.now + 3 * 86400
        oauth = {
            "source": "managed",
            "observed_at_epoch": self.now,
            "updated_at": _iso(self.now),
            "data": {
                "seven_day": {"utilization": 40.0, "resets_at": _iso(reset_7d)},
                "seven_day_opus": {"utilization": 30.0, "resets_at": _iso(reset_7d)},
                "seven_day_sonnet": {"utilization": 20.0, "resets_at": _iso(reset_7d)},
            },
        }
        with db.write_txn() as conn:
            conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('oauth_usage', ?)",
                         (json.dumps(oauth),))
            for i, model in enumerate(("claude-opus-4-8", "claude-sonnet-4-6")):
                ts = self.now - 600 - i * 60
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                    "account_email,plan,source_client) "
                    "VALUES(?,'assistant',?,?,'2026-12-25','s1',?,'m1','proj',?,0,500000,100000,"
                    "'me@gmail.com','max','claude-code')",
                    (f"q-{i}", _iso(ts), ts, f"qr-{i}", model),
                )
        traced = []
        with db.read_conn() as rconn:
            rconn.set_trace_callback(traced.append)
            wb = {}
            api._attach_quota_blocks(wb, "personal", cfg.PERSONAL_PRED, rconn, self.now, lean=True)
            rconn.set_trace_callback(None)
        cost_queries = [q for q in traced if "GROUP BY model" in q]
        # seven_day, scoped:opus, and scoped:sonnet share the same (start, observed) window -> 1 scan.
        self.assertEqual(len(cost_queries), 1, cost_queries)
        self.assertGreater(wb["oauth"]["limit_window"]["cost"], 0)
        opus_b = next(b for b in wb["oauth"]["buckets"] if b["key"] == "scoped:opus")
        sonnet_b = next(b for b in wb["oauth"]["buckets"] if b["key"] == "scoped:sonnet")
        self.assertAlmostEqual(
            opus_b["window_cost"] + sonnet_b["window_cost"],
            wb["oauth"]["limit_window"]["cost"],
            places=2,
        )

    def test_bucket_trend_runs_at_most_two_queries_and_matches_compute_burn(self):
        with db.write_txn() as conn:
            # Straddler before 168h, points across 6h and 1h, plus a duplicate timestamp
            pts = [
                (self.now - 170 * 3600, 5.0),
                (self.now - 10 * 3600, 10.0),
                (self.now - 4 * 3600, 20.0),
                (self.now - 2 * 3600, 25.0),
                (self.now - 1800, 30.0),
                (self.now - 1800, 31.0),
                (self.now - 300, 35.0),
            ]
            for t, u in pts:
                conn.execute(
                    "INSERT INTO limit_readings(fetched_epoch,source,bucket,utilization,"
                    "resets_at,resets_at_epoch) VALUES(?,?,?,?,?,?)",
                    (t, "managed", "seven_day", u, _iso(self.now + 86400), self.now + 86400),
                )
        traced = []
        with db.read_conn() as rconn:
            b1_ref = lt.compute_burn(rconn, "seven_day", self.now, 3600, source="managed")
            b6_ref = lt.compute_burn(rconn, "seven_day", self.now, 21600, source="managed")
            rconn.set_trace_callback(traced.append)
            tr = lt.bucket_trend(rconn, "seven_day", self.now, source="managed")
            rconn.set_trace_callback(None)
        self.assertLessEqual(len(traced), 2, traced)
        self.assertEqual(tr["burn_1h_pct_per_hr"], round(b1_ref["pct_per_hr"], 2))
        self.assertEqual(tr["burn_6h_pct_per_hr"], round(b6_ref["pct_per_hr"], 2))
        self.assertIsNotNone(tr["eta_100_epoch"])

    def test_binding_rate_reuses_runway_claude_cost_without_second_scan(self):
        reset_7d = self.now + 3 * 86400
        oauth = {
            "source": "managed",
            "observed_at_epoch": self.now - 30,
            "updated_at": _iso(self.now - 30),
            "data": {
                "seven_day": {"utilization": 25.0, "resets_at": _iso(reset_7d)},
            },
        }
        with db.write_txn() as conn:
            conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('oauth_usage', ?)",
                         (json.dumps(oauth),))
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "account_email,plan,source_client) "
                "VALUES('br1','assistant',?,?,'2026-12-25','s1','br-r1','m1','proj',"
                "'claude-opus-4-8',0,1000000,0,'me@gmail.com','max','claude-code')",
                (_iso(self.now - 600), self.now - 600),
            )
        calls = []
        orig = br.compute_window_cost_by_model
        def spy(*a, **k):
            calls.append(a)
            return orig(*a, **k)
        br.compute_window_cost_by_model = spy
        try:
            res = br.build_binding_rate("personal", self.now)
        finally:
            br.compute_window_cost_by_model = orig
        self.assertIsNotNone(res)
        self.assertEqual(res["bucket"], "seven_day")
        self.assertAlmostEqual(res["usd_per_point"], 5.0 / 25.0, places=6)
        self.assertEqual(calls, [], "build_binding_rate should reuse runway cost without re-scanning")


class SummarizerPerfTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    def test_multi_account_day_uses_consolidated_sql_queries(self):
        base = datetime(2026, 12, 24, 10, 0, 0, tzinfo=TZ).timestamp()
        accounts = [
            ("a1@gmail.com", "max", "claude-code", "anthropic"),
            ("a2@acme.io", "enterprise", "claude-code", "anthropic"),
            ("pi-p@local", "max", "pi-agent", "anthropic"),
            ("pi-w@local", "enterprise", "pi-agent", "openai"),
        ]
        with db.write_txn() as conn:
            for i, (acct, plan, client, prov) in enumerate(accounts):
                sid = f"s-{i}"
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,"
                    "source_machine,project_dir,is_human_prompt,is_sidechain,account_email,"
                    "plan,source_client,provider) VALUES(?,'user',?,?,'2026-12-24',?,'m1',"
                    "'proj',1,0,?,?,?,?)",
                    (f"u-{i}", _iso(base + i * 60), base + i * 60, sid, acct, plan, client, prov),
                )
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                    "has_tool_use,account_email,plan,source_client,provider) "
                    "VALUES(?,'assistant',?,?,'2026-12-24',?,?,'m1','proj','claude-opus-4-8',"
                    "0,500,100,1,?,?,?,?)",
                    (f"a-{i}", _iso(base + i * 60 + 5), base + i * 60 + 5, sid, f"r-{i}",
                     acct, plan, client, prov),
                )
                conn.execute(
                    "INSERT INTO tool_uses(tool_use_id,event_uuid,session_id,source_machine,"
                    "name,timestamp,ts_epoch,day,source_client,provider) "
                    "VALUES(?,?,?,'m1','Read',?,?,'2026-12-24',?,?)",
                    (f"t-{i}", f"a-{i}", sid, _iso(base + i * 60 + 5), base + i * 60 + 5, client, prov),
                )

        traced = []
        self.conn.set_trace_callback(traced.append)
        summarizer.summarize_days(["2026-12-24"])
        self.conn.set_trace_callback(None)

        select_queries = [q for q in traced if q.lstrip().upper().startswith("SELECT")]
        # Previously ~62 SELECTs for 4 accounts; consolidated should be <= 12.
        self.assertLessEqual(len(select_queries), 12, f"{len(select_queries)} SELECTs: {select_queries}")

        rows = self.conn.execute(
            "SELECT account_email, sessions, human_prompts, tool_calls, input_tokens, output_tokens "
            "FROM daily_summary WHERE day='2026-12-24' ORDER BY account_email"
        ).fetchall()
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(r["sessions"], 1)
            self.assertEqual(r["human_prompts"], 1)
            self.assertEqual(r["tool_calls"], 1)
            self.assertEqual(r["input_tokens"], 500)
            self.assertEqual(r["output_tokens"], 100)

    def test_duplicate_days_across_chunk_boundary_do_not_double_count(self):
        """M2 regression: duplicate day entries straddling _SCAN_CHUNK_DAYS (14)
        must not scan the duplicated day twice."""
        base = datetime(2026, 12, 14, 10, 0, 0, tzinfo=TZ).timestamp()
        with db.write_txn() as conn:
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,"
                "source_machine,project_dir,is_human_prompt,is_sidechain,account_email,"
                "plan,source_client) VALUES('du1','user',?,?,'2026-12-14','ds1','m1',"
                "'proj',1,0,'a1@gmail.com','max','claude-code')",
                (_iso(base), base),
            )
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "account_email,plan,source_client) VALUES('da1','assistant',?,?,'2026-12-14',"
                "'ds1','dr1','m1','proj','claude-opus-4-8',0,100,100,'a1@gmail.com','max','claude-code')",
                (_iso(base + 10), base + 10),
            )
        days = [f"2026-12-{d:02d}" for d in range(1, 14)] + ["2026-12-14", "2026-12-14", "2026-12-15"]
        summarizer.summarize_days(days)
        row = self.conn.execute(
            "SELECT human_prompts, active_s FROM daily_summary WHERE day='2026-12-14'"
        ).fetchone()
        self.assertEqual(row["human_prompts"], 1)
        self.assertAlmostEqual(row["active_s"], 10.0, places=6)


class NowAndMtdPerfTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()
        self.now = 1_798_228_800.0

    def test_fleet_burn_counts_a_request_that_is_still_streaming_in_each_window(self):
        with db.write_txn() as conn:
            # $5 before the last 30 min, $5 in it, and one $5 request whose
            # chunks lie on both sides of now-1800: it is part of the 30 min
            # burn too (production: 37 of 66 snapshots have such a request).
            for uid, req, dt_s in (("old", "r-old", 2400), ("recent", "r-recent", 600),
                                   ("long-1", "r-long", 1830), ("long-2", "r-long", 1770)):
                ts = self.now - dt_s
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                    "account_email,plan,source_client) "
                    "VALUES(?,'assistant',?,?,'2026-12-25','s1',?,'m1','proj',"
                    "'claude-opus-4-8',0,1000000,0,'me@gmail.com','max','claude-code')",
                    (uid, _iso(ts), ts, req),
                )
        with db.read_conn() as rconn:
            burn = now_mod._fleet_burn(rconn, "personal", self.now)
        self.assertAlmostEqual(burn["m30"], 20.0, places=4)
        self.assertAlmostEqual(burn["h1"], 15.0, places=4)

    def test_compute_window_cost_pair_single_scan_matches_separate_calls(self):
        with db.write_txn() as conn:
            # Enterprise Claude Code ($5), Pi Anthropic ($2), Pi OpenAI ($3)
            rows = [
                ("e1", "r1", "claude-code", "anthropic", "claude-opus-4-8", 1_000_000, None),
                ("e2", "r2", "pi-agent", "anthropic", "claude-opus-4-8", 0, 2.0),
                ("e3", "r3", "pi-agent", "openai", "gpt-5", 0, 3.0),
            ]
            for uid, req, client, prov, model, inp, rep in rows:
                ts = self.now - 600
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                    "reported_cost_total,account_email,plan,source_client,provider) "
                    "VALUES(?,'assistant',?,?,'2026-12-25','s1',?,'m1','proj',?,0,?,0,?,"
                    "'me@acme.io','enterprise',?,?)",
                    (uid, _iso(ts), ts, req, model, inp, rep, client, prov),
                )
        traced = []
        with db.read_conn() as rconn:
            want_total = cw.compute_window_cost(rconn, self.now - 3600, self.now, "enterprise")
            want_anth = cw.compute_window_cost(rconn, self.now - 3600, self.now, "enterprise", anthropic_only=True)
            rconn.set_trace_callback(traced.append)
            got_total, got_anth = cw.compute_window_cost_pair(rconn, self.now - 3600, self.now, "enterprise")
            rconn.set_trace_callback(None)
        self.assertEqual(len(traced), 1, traced)
        self.assertAlmostEqual(got_total, want_total, places=6)
        self.assertAlmostEqual(got_anth, want_anth, places=6)
        self.assertAlmostEqual(got_total, 10.0, places=6)
        self.assertAlmostEqual(got_anth, 7.0, places=6)


if __name__ == "__main__":
    unittest.main()
