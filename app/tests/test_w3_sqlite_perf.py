"""TDD regression tests for Wave 3 SQLite speedups and event-loop unblocking (B12-B15)."""
import asyncio
import inspect
import json
import random
import threading
import time
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta
from unittest.mock import patch
from zoneinfo import ZoneInfo

import app.aggregator as agg
import app.config as cfg
import app.db as db
import app.desktop_sessions as desktop_sessions
import app.ingest as ingest
import app.limit_readings as lr
import app.monthly_budget as monthly_budget
import app.rollup_queue as rq
import app.served_models as sm
import app.summarizer as summarizer
from app.event_dedupe import counts_as_activity
from app.tests._support import TempDBTestCase

TZ = ZoneInfo(cfg.TZ_NAME)


def _reference_persistent_resets(rows):
    events = lr.detect_resets(rows)
    kept = []
    for e in events:
        nxt = next((r for r in rows if r["fetched_epoch"] > e["at_epoch"]), None)
        if (nxt is not None and nxt["utilization"] is not None
                and nxt["utilization"] >= e["utilization_before"] * lr.RESET_RECOVERY_FRACTION):
            continue
        kept.append(e)
    return kept


class B12IndexAndHourlyTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    def test_indexes_exist(self):
        names = {
            r[0] for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            )
        }
        self.assertIn("idx_tool_uses_ts", names)
        self.assertIn("idx_events_human_ts", names)
        self.assertNotIn("idx_events_human", names)

    def test_hourly_tool_uses_uses_index_and_matches_scope(self):
        now = datetime.now(TZ)
        now_ts = now.timestamp() - 600
        day = now.strftime("%Y-%m-%d")
        with db.write_txn() as conn:
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,is_human_prompt,account_email,plan,"
                "source_client) VALUES('ep1','assistant',?,?,?,'sp1','rp1','m-home','proj',"
                "'claude-opus-4-8',0,10,10,0,0,0,'me@gmail.com','max','claude-code')",
                (now.isoformat(), now_ts, day),
            )
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,is_human_prompt,account_email,plan,"
                "source_client) VALUES('ee1','assistant',?,?,?,'se1','re1','m-work','proj',"
                "'claude-opus-4-8',0,10,10,0,0,0,'me@acme.io','enterprise','claude-code')",
                (now.isoformat(), now_ts, day),
            )
            conn.execute(
                "INSERT INTO tool_uses(tool_use_id,event_uuid,session_id,source_machine,"
                "name,timestamp,ts_epoch,day,source_client) VALUES('tp1','ep1','sp1','m-home',"
                "'Read',?,?,?,'claude-code')",
                (now.isoformat(), now_ts, day),
            )
            conn.execute(
                "INSERT INTO tool_uses(tool_use_id,event_uuid,session_id,source_machine,"
                "name,timestamp,ts_epoch,day,source_client) VALUES('te1','ee1','se1','m-work',"
                "'Read',?,?,?,'claude-code')",
                (now.isoformat(), now_ts, day),
            )

        traced = []
        with db.read_conn() as rconn:
            rconn.set_trace_callback(traced.append)
            personal_hourly = agg._build_hourly(rconn, cfg.PERSONAL_PRED, enterprise=False)
            rconn.set_trace_callback(None)
            enterprise_hourly = agg._build_hourly(rconn, cfg.ENTERPRISE_PRED, enterprise=True)

            self.assertEqual(sum(h["tool_calls"] for h in personal_hourly), 1)
            self.assertEqual(sum(h["tool_calls"] for h in enterprise_hourly), 1)

            tool_sqls = [q for q in traced if "FROM tool_uses" in q]
            self.assertEqual(len(tool_sqls), 1)
            plan = " ".join(r[3] for r in rconn.execute("EXPLAIN QUERY PLAN " + tool_sqls[0]))
            self.assertIn("idx_tool_uses_ts", plan)
            self.assertNotIn("SCAN events", plan)

            hp_sqls = [q for q in traced if "is_human_prompt=1" in q]
            self.assertEqual(len(hp_sqls), 1)
            hp_plan = " ".join(r[3] for r in rconn.execute("EXPLAIN QUERY PLAN " + hp_sqls[0]))
            self.assertIn("idx_events_human_ts", hp_plan)

    def test_recent_sessions_filters_titles_to_selected_ids(self):
        now = datetime.now(TZ)
        day = now.strftime("%Y-%m-%d")
        with db.write_txn() as conn:
            for i in range(10):
                ts = now.timestamp() - (10 - i) * 60
                sid = f"s-{i}"
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                    "cache_creation_tokens,cache_read_tokens,is_human_prompt,account_email,plan,"
                    "source_client) VALUES(?,'assistant',?,?,?,?,?,'m-home','proj',"
                    "'claude-opus-4-8',0,100,100,0,0,0,'me@gmail.com','max','claude-code')",
                    (f"e-{i}", now.isoformat(), ts, day, sid, f"r-{i}"),
                )
                conn.execute(
                    "INSERT INTO session_titles(session_id, title, updated_at) VALUES(?,?,?)",
                    (sid, f"AI Title {i}", now.isoformat()),
                )
            conn.execute(
                "INSERT INTO desktop_sessions(cli_session_id, source_machine, title, updated_at_ms) "
                "VALUES('s-9', 'm-home', 'Desktop Override 9', 1000)"
            )

        traced = []
        with db.read_conn() as rconn:
            rconn.set_trace_callback(traced.append)
            recent = agg._build_recent_sessions(rconn, cfg.PERSONAL_PRED, limit=3)
            rconn.set_trace_callback(None)

        self.assertEqual([s["session_id"] for s in recent], ["s-9", "s-8", "s-7"])
        self.assertEqual(recent[0]["title"], "Desktop Override 9")
        self.assertEqual(recent[1]["title"], "AI Title 8")

        title_queries = [q for q in traced if "session_titles" in q]
        self.assertEqual(len(title_queries), 1)
        self.assertIn("WHERE session_id IN", title_queries[0])
        desktop_queries = [q for q in traced if "desktop_sessions" in q]
        self.assertEqual(len(desktop_queries), 1)
        self.assertIn("cli_session_id IN", desktop_queries[0])

    def test_recent_session_labels_do_not_depend_on_the_limit(self):
        """A name that collides with a session outside the shown list keeps its
        project parent and provider, as in the other panels."""
        now = datetime.now(TZ)
        rows = (("s-old", "-Users-me-work-app", "openai", 600),
                ("s-new", "-Users-me-dev-app", "openai-codex", 60))
        with db.write_txn() as conn:
            for sid, project, provider, age in rows:
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                    "cache_creation_tokens,cache_read_tokens,account_email,plan,"
                    "source_client,provider) VALUES(?,'assistant',?,?,?,?,?,'m-home',?,"
                    "'gpt-6.3-astra',0,100,100,0,0,'me@gmail.com','max','pi-agent',?)",
                    (sid, now.isoformat(), now.timestamp() - age, now.strftime("%Y-%m-%d"),
                     sid, sid, project, provider))
        with db.read_conn() as rconn:
            full = agg._build_recent_sessions(rconn, cfg.PERSONAL_PRED)
            short = agg._build_recent_sessions(rconn, cfg.PERSONAL_PRED, limit=1)
        self.assertEqual(len(full), 2)
        self.assertNotEqual(full[0]["project"], full[1]["project"])
        self.assertEqual(short, full[:1])


class B13ResetsAndEventLoopTest(TempDBTestCase):
    def test_persistent_resets_matches_reference_under_fuzz(self):
        rng = random.Random(20261224)
        for seed in range(20):
            rows = []
            t = 1_780_000_000.0
            for i in range(120):
                # Include occasional duplicate timestamps and drops/flukes/grants
                t += rng.choice([0.0, 60.0, 600.0, 600.0])
                util = rng.choice([0.0, 1.0, 5.0, 20.0, 50.0, 80.0, 95.0])
                resets_at = t + rng.choice([-300.0, 1800.0, 7200.0, 86400.0])
                rows.append({
                    "bucket": "seven_day",
                    "fetched_epoch": t,
                    "utilization": util,
                    "resets_at_epoch": resets_at,
                })
            self.assertEqual(lr.persistent_resets(rows), _reference_persistent_resets(rows), seed)

    def test_corroborated_resets_reuses_passed_own_rows(self):
        now = 1_780_000_000.0
        with db.write_txn() as conn:
            # Sibling seven_day_opus drops 50 -> 0 (persistent grant)
            # Own seven_day drops 9 -> 3 (below 10pt drop, needs corroboration)
            for b, pts in (
                ("seven_day_opus", [(now - 1200, 50.0), (now - 600, 0.0), (now, 1.0)]),
                ("seven_day", [(now - 1200, 9.0), (now - 600, 3.0), (now, 4.0)]),
            ):
                for t, u in pts:
                    conn.execute(
                        "INSERT INTO limit_readings(fetched_epoch, source, bucket, utilization, "
                        "resets_at, resets_at_epoch) VALUES(?,?,?,?,?,?)",
                        (t, "managed", b, u, "2026-12-25T00:00:00Z", now + 86400),
                    )
        with db.read_conn() as rconn:
            own_rows = rconn.execute(
                "SELECT bucket, fetched_epoch, utilization, resets_at_epoch "
                "FROM limit_readings WHERE bucket='seven_day' ORDER BY fetched_epoch ASC"
            ).fetchall()
            traced = []
            rconn.set_trace_callback(traced.append)
            events = lr.corroborated_resets(
                rconn, "seven_day", now - 3600, until_epoch=now, source="managed", own_rows=own_rows
            )
            rconn.set_trace_callback(None)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["corroborated_by"], "seven_day_opus")
        # Must NOT re-query bucket='seven_day' when own_rows is provided
        self.assertFalse(any("bucket='seven_day'" in q for q in traced), traced)

    def test_blocking_db_routes_are_not_async_coroutines(self):
        self.assertFalse(inspect.iscoroutinefunction(lr.limit_history))
        self.assertFalse(inspect.iscoroutinefunction(desktop_sessions.ingest_desktop_metadata))
        self.assertFalse(inspect.iscoroutinefunction(sm.served_models))
        self.assertFalse(inspect.iscoroutinefunction(monthly_budget.get_enterprise_budget))
        self.assertFalse(inspect.iscoroutinefunction(monthly_budget.post_enterprise_budget))

    def test_store_usage_does_not_freeze_event_loop_under_write_lock(self):
        class FakeRequest:
            async def json(self):
                return {
                    "machine": "work-mbp",
                    "usage": {
                        "extra_usage": {
                            "is_enabled": True,
                            "monthly_limit": 10000,
                            "used_credits": 2500,
                            "utilization": 25.0,
                        }
                    },
                }

        async def run_check():
            ticks = []
            stop = asyncio.Event()

            async def ticker():
                while not stop.is_set():
                    ticks.append(time.monotonic())
                    await asyncio.sleep(0.01)

            lock_acquired = threading.Event()
            release_lock = threading.Event()

            def hold_write_lock():
                with db.WRITE_LOCK:
                    lock_acquired.set()
                    release_lock.wait(2.0)

            holder = threading.Thread(target=hold_write_lock)
            holder.start()
            self.assertTrue(lock_acquired.wait(2.0))
            ticker_task = asyncio.create_task(ticker())
            try:
                usage_task = asyncio.create_task(ingest.store_usage(FakeRequest()))
                await asyncio.sleep(0.12)
                release_lock.set()
                res = await usage_task
            finally:
                stop.set()
                await ticker_task
                holder.join(2.0)

            self.assertEqual(res["status"], "ignored_no_limits")
            self.assertTrue(res["captured_extra_usage"])
            max_gap = max((b - a for a, b in zip(ticks, ticks[1:])), default=0.0)
            self.assertLess(max_gap, 0.08, f"event loop stalled for {max_gap:.3f}s")

        asyncio.run(run_check())


class B14RollupAndSweepTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    def test_rollup_queue_short_circuits_redundant_write_txns(self):
        writes = []
        orig_write_txn = db.write_txn

        @contextmanager
        def counting_txn(conn=None):
            writes.append(1)
            with orig_write_txn(conn) as c:
                yield c

        with patch.object(rq, "ROLLUP_MIN_INTERVAL_S", 60.0), \
             patch.object(db, "write_txn", counting_txn):
            with rq._lock:
                rq._last_started = time.monotonic()
            try:
                for _ in range(10):
                    rq.request({"2026-12-24"})
                self.assertEqual(len(writes), 1)
                self.assertEqual(db.queued_rollup_days(self.conn), {"2026-12-24"})

                # A brand-new day still writes durably once
                rq.request({"2026-12-24", "2026-12-25"})
                self.assertEqual(len(writes), 2)
                self.assertEqual(db.queued_rollup_days(self.conn), {"2026-12-24", "2026-12-25"})
            finally:
                db.begin_shutdown()
                rq.join(2.0)
                db._shutdown.clear()
                with rq._lock:
                    rq._pending.clear()
                    rq._last_started = None

    def test_rollup_queue_durable_serialized_against_unqueue(self):
        """H1 regression: _unqueue cannot run between write_txn commit and
        _durable.update(), so a subsequent request never skips persistence."""
        unqueue_ran = threading.Event()
        orig_queue = db.queue_rollup_days

        def queue_and_race(conn, days):
            orig_queue(conn, days)
            if self._race_thread is not None:
                return  # the race is only against the first request
            # Attempt _unqueue concurrently from another thread while request()
            # still holds WRITE_LOCK: it must block until _durable.update() finishes.
            def try_unqueue():
                with rq._lock:
                    rq._pending.clear()
                rq._unqueue(sorted(days))
                unqueue_ran.set()
            t = threading.Thread(target=try_unqueue)
            t.start()
            self._race_thread = t

        self._race_thread = None
        with patch.object(rq, "ROLLUP_MIN_INTERVAL_S", 60.0), \
             patch.object(db, "queue_rollup_days", queue_and_race):
            with rq._lock:
                rq._last_started = time.monotonic()
            try:
                rq.request({"2026-12-24"})
                self._race_thread.join(2.0)
                self.assertTrue(unqueue_ran.is_set())
                # After _unqueue removed 2026-12-24 from meta, a second request
                # MUST persist it back to SQLite (not see a stale _durable hit).
                rq.request({"2026-12-24"})
                self.assertEqual(db.queued_rollup_days(self.conn), {"2026-12-24"})
            finally:
                db.begin_shutdown()
                rq.join(2.0)
                db._shutdown.clear()
                with rq._lock:
                    rq._pending.clear()
                    rq._durable.clear()
                    rq._last_started = None

    ROLLUP_COLS = ("day, account_email, cost, sessions, tool_calls, input_tokens, "
                   "output_tokens, subagent_s, agent_runs, model_json, tool_json")

    def _rollup(self):
        return [tuple(r) for r in self.conn.execute(
            f"SELECT {self.ROLLUP_COLS} FROM daily_summary ORDER BY day, account_email")]

    def _insert_midnight_crossers(self):
        """One request, one subagent gap and one tool row that cross midnight."""
        midnight = datetime(2026, 12, 21, tzinfo=TZ).timestamp()
        rows = (("u1", "2026-12-20", midnight - 30, "r1", None),
                ("u2", "2026-12-21", midnight + 30, "r1", None),
                ("u3", "2026-12-20", midnight - 40, "r3", "agent-1"),
                ("u4", "2026-12-21", midnight + 40, "r4", "agent-1"))
        with db.write_txn() as conn:
            for uid, day, ts, req, agent in rows:
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,agent_id,input_tokens,"
                    "output_tokens,cache_creation_tokens,cache_read_tokens,account_email,plan,"
                    "source_client) VALUES(?,'assistant',?,?,?,'s1',?,'m1','proj',"
                    "'claude-opus-4-8',?,?,1000,1000,0,0,'me@gmail.com','max','claude-code')",
                    (uid, f"{day}T00:00:00Z", ts, day, req, int(agent is not None), agent))
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,source_machine,"
                "project_dir,is_human_prompt,is_sidechain,account_email,plan,source_client) "
                "VALUES('u5','user','2026-12-22T12:00:00Z',?,'2026-12-22','s2','m1','proj',1,0,"
                "'me@gmail.com','max','claude-code')", (midnight + 130000,))
            conn.execute(
                "INSERT INTO tool_uses(tool_use_id,event_uuid,session_id,source_machine,name,"
                "timestamp,ts_epoch,day,source_client) VALUES('t1','u2','s1','m1','Read',"
                "'2026-12-22T00:00:00Z',?,'2026-12-22','claude-code')", (midnight + 86400,))

    def test_background_sweeps_match_the_foreground_sweep_across_midnight(self):
        """A sweep must see its days together: day by day, a request that
        crosses midnight bills on both days (review 2026-12-25: $77.61 and
        2,914 tool calls on the production copy)."""
        self._insert_midnight_crossers()
        for days in (None, ["2026-12-20", "2026-12-21", "2026-12-22"]):
            with self.subTest(days=days):
                summarizer.summarize_days(days)
                want = self._rollup()
                self.assertEqual(sum(r[5] for r in want), 3000)  # r1 once, r3, r4
                self.assertEqual(sum(r[4] for r in want), 1)
                summarizer.summarize_days(days, background=True)
                self.assertEqual(self._rollup(), want)

    def test_background_sweep_writes_nothing_after_the_shutdown_started(self):
        self._insert_midnight_crossers()
        summarizer.summarize_days(None)
        with db.write_txn() as conn:
            conn.execute("UPDATE daily_summary SET cost=-1")
        want = self._rollup()
        accumulate = summarizer._accumulate

        def stop_during_the_reads(*args):
            db.begin_shutdown()
            return accumulate(*args)

        try:
            with patch.object(summarizer, "_accumulate", stop_during_the_reads):
                with self.assertRaises(summarizer.DatabaseClosed):
                    summarizer.summarize_days(None, background=True)
        finally:
            db._shutdown.clear()
        self.assertEqual(self._rollup(), want)

    def test_sweep_timers_pruned(self):
        agg.stop_sweeps(1.0)
        self.addCleanup(agg.stop_sweeps, 1.0)
        dead = threading.Timer(0.0, lambda: None)
        agg._sweep_timers.append(dead)
        agg._sweeps_stopped.clear()
        with patch.object(agg, "PERIODIC_SWEEP_INTERVAL", 3600):
            agg._schedule_periodic_sweep()
        self.assertNotIn(dead, agg._sweep_timers)
        self.assertEqual(len(agg._sweep_timers), 1)


class B15ScopeMachinesAndChipsTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    def test_machine_last_active_scoped_skips_out_of_scope_machines(self):
        now = datetime.now(TZ)
        ts = now.timestamp() - 300
        day = now.strftime("%Y-%m-%d")
        with db.write_txn() as conn:
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,account_email,plan,source_client) "
                "VALUES('p1','assistant',?,?,?,'sp1','rp1','m-personal','proj','claude-opus-4-8',"
                "0,10,10,0,0,'me@gmail.com','max','claude-code')",
                (now.isoformat(), ts, day),
            )
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,account_email,plan,source_client) "
                "VALUES('e1','assistant',?,?,?,'se1','re1','m-work','proj','claude-opus-4-8',"
                "0,10,10,0,0,'me@acme.io','enterprise','claude-code')",
                (now.isoformat(), ts, day),
            )

        traced = []
        with db.read_conn() as rconn:
            rconn.set_trace_callback(traced.append)
            res = agg._machine_last_active(rconn, cfg.ENTERPRISE_PRED, scope_machines={"m-work"})
            rconn.set_trace_callback(None)
        self.assertEqual(res, [("m-work", ts)])
        # Must not run _DISTINCT_MACHINES_SQL or query m-personal
        self.assertFalse(any("WITH RECURSIVE" in q for q in traced), traced)
        self.assertEqual(len(traced), 1)

    def test_dashboard_includes_unrolled_24h_tail_machine(self):
        now = datetime.now(TZ)
        day_old = (now - timedelta(days=2)).strftime("%Y-%m-%d")
        day_now = now.strftime("%Y-%m-%d")
        ts_old = (now - timedelta(days=2)).timestamp()
        ts_new = now.timestamp() - 60
        with db.write_txn() as conn:
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,account_email,plan,source_client) "
                "VALUES('e1','assistant',?,?,?,'s1','r1','m-old','proj','claude-opus-4-8',"
                "0,100,100,0,0,'me@gmail.com','max','claude-code')",
                (now.isoformat(), ts_old, day_old),
            )
            summarizer.summarize_days([day_old])
            # Insert a brand-new machine in the last 24h WITHOUT rolling up today
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,account_email,plan,source_client) "
                "VALUES('e2','assistant',?,?,?,'s2','r2','m-fresh','proj','claude-opus-4-8',"
                "0,100,100,0,0,'me@gmail.com','max','claude-code')",
                (now.isoformat(), ts_new, day_now),
            )

        data = agg.build_dashboard_data("personal")
        self.assertIn("m-old", data["machine_last_active"])
        self.assertIn("m-fresh", data["machine_last_active"])

    def test_served_model_chips_covering_index_and_closed_day_cache(self):
        now = datetime.now(TZ)
        today = now.strftime("%Y-%m-%d")
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        cutoff = (now - timedelta(days=13)).strftime("%Y-%m-%d")

        with db.write_txn() as conn:
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,account_email,plan,"
                "served_model,sig_version,sig_header,sig_cipher_len,sig_fields) "
                "VALUES('c1','assistant',?,?,?,'s1','r1','m1','proj','claude-fable-5',0,"
                "10,10,0,0,'me@gmail.com','max','claude-kettle-v1-prod',2,'AAAA',100,'f1,f6')",
                (yesterday + "T12:00:00Z", (now - timedelta(days=1)).timestamp(), yesterday),
            )

        with db.read_conn() as rconn:
            # Verify covering index exists and query plan uses it with no TEMP B-TREE
            names = {r[0] for r in rconn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            self.assertIn("idx_events_served_chips", names)

            # First cached call populates closed-day cache
            traced1 = []
            rconn.set_trace_callback(traced1.append)
            c1 = sm.served_model_chips(rconn, cfg.PERSONAL_PRED, cutoff, today, use_cache=True)
            rconn.set_trace_callback(None)
            self.assertIn("Fable 5", c1["all"])

            # Second cached call must NOT re-query day < today
            traced2 = []
            rconn.set_trace_callback(traced2.append)
            c2 = sm.served_model_chips(rconn, cfg.PERSONAL_PRED, cutoff, today, use_cache=True)
            rconn.set_trace_callback(None)
            self.assertEqual(c1, c2)
            self.assertEqual(len(traced2), 1)
            self.assertIn(f"day >= '{today}'", traced2[0])

            plan = " ".join(r[3] for r in rconn.execute("EXPLAIN QUERY PLAN " + traced2[0]))
            self.assertIn("idx_events_served_chips", plan)
            self.assertNotIn("TEMP B-TREE", plan)


if __name__ == "__main__":
    unittest.main()
