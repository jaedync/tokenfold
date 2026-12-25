"""TDD regression tests for midnight-crossing rollup accuracy.

A request whose streaming chunks cross local midnight (D-1 -> D), a subagent
gap across midnight, or a tool_uses row whose session had events on an earlier
day must produce identical daily_summary rows whether summarized one day at a
time (rollup_queue._roll_day, main._backfill_if_needed) or in one full sweep.
"""
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import app.config as cfg
import app.db as db
import app.main as main
import app.rollup_queue as rq
import app.summarizer as summarizer
from app.tests._support import TempDBTestCase

TZ = ZoneInfo(cfg.TZ_NAME)


class MidnightRollupTest(TempDBTestCase):
    ROLLUP_COLS = (
        "day, account_email, cost, sessions, tool_calls, input_tokens, "
        "output_tokens, subagent_s, agent_runs, model_json, tool_json"
    )

    def setUp(self):
        super().setUp()
        self.freeze_pricing()

    def _rollup(self):
        return [
            tuple(r)
            for r in self.conn.execute(
                f"SELECT {self.ROLLUP_COLS} FROM daily_summary ORDER BY day, account_email"
            )
        ]

    def _insert_midnight_crossers(self):
        """Insert a midnight-crossing request (with growing output_tokens),
        a midnight-crossing subagent gap, and a cross-day tool_uses row."""
        midnight = datetime(2026, 12, 21, tzinfo=TZ).timestamp()
        rows = (
            ("u1", "2026-12-20", midnight - 30, "r1", None, 1000, 50),
            ("u2", "2026-12-21", midnight + 30, "r1", None, 1000, 500),
            ("u3", "2026-12-20", midnight - 40, "r3", "agent-1", 1000, 200),
            ("u4", "2026-12-21", midnight + 40, "r4", "agent-1", 1000, 300),
        )
        with db.write_txn() as conn:
            for uid, day, ts, req, agent, inp, out in rows:
                conn.execute(
                    "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                    "source_machine,project_dir,model,is_sidechain,agent_id,input_tokens,"
                    "output_tokens,cache_creation_tokens,cache_read_tokens,account_email,plan,"
                    "source_client) VALUES(?,'assistant',?,?,?,'s1',?,'m1','proj',"
                    "'claude-opus-4-8',?,?,?,?,0,0,'me@gmail.com','max','claude-code')",
                    (uid, f"{day}T00:00:00Z", ts, day, req, int(agent is not None), agent, inp, out),
                )
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,source_machine,"
                "project_dir,is_human_prompt,is_sidechain,account_email,plan,source_client) "
                "VALUES('u5','user','2026-12-22T12:00:00Z',?,'2026-12-22','s2','m1','proj',1,0,"
                "'me@gmail.com','max','claude-code')",
                (midnight + 130000,),
            )
            conn.execute(
                "INSERT INTO tool_uses(tool_use_id,event_uuid,session_id,source_machine,name,"
                "timestamp,ts_epoch,day,source_client) VALUES('t1','u2','s1','m1','Read',"
                "'2026-12-22T00:00:00Z',?,'2026-12-22','claude-code')",
                (midnight + 86400,),
            )

    def test_single_day_rollups_match_full_sweep_across_midnight(self):
        self._insert_midnight_crossers()
        summarizer.summarize_days(None)
        expected = self._rollup()
        # r1 counted once (1000 in, 500 out), r3 (1000 in, 200 out), r4 (1000 in, 300 out)
        self.assertEqual(sum(r[5] for r in expected), 3000)
        self.assertEqual(sum(r[6] for r in expected), 1000)
        self.assertEqual(sum(r[4] for r in expected), 1)

        with db.write_txn() as conn:
            conn.execute("DELETE FROM daily_summary")

        # Re-roll one day at a time, as rollup_queue._roll_day does.
        for day in ("2026-12-20", "2026-12-21", "2026-12-22"):
            summarizer.summarize_days([day], background=True)
        self.assertEqual(self._rollup(), expected)

    def test_rollup_queue_single_day_does_not_double_count_post_midnight_chunk(self):
        """Simulates live ingest across midnight: D-1 rolls at 23:59:50, then
        the post-midnight chunk of the same request arrives on D and D rolls."""
        midnight = datetime(2026, 12, 21, tzinfo=TZ).timestamp()
        with db.write_txn() as conn:
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,account_email,plan,source_client) "
                "VALUES('u1','assistant','2026-12-20T23:59:30',?,'2026-12-20','s1','r1','m1',"
                "'proj','claude-opus-4-8',0,1000,50,0,0,'me@gmail.com','max','claude-code')",
                (midnight - 30,),
            )
        summarizer.summarize_days(["2026-12-20"], background=True)

        # Now post-midnight chunk arrives on 2026-12-21 and rollup_queue rolls 2026-12-21.
        with db.write_txn() as conn:
            conn.execute(
                "INSERT INTO events(uuid,type,timestamp,ts_epoch,day,session_id,request_id,"
                "source_machine,project_dir,model,is_sidechain,input_tokens,output_tokens,"
                "cache_creation_tokens,cache_read_tokens,account_email,plan,source_client) "
                "VALUES('u2','assistant','2026-12-21T00:00:30',?,'2026-12-21','s1','r1','m1',"
                "'proj','claude-opus-4-8',0,1000,500,0,0,'me@gmail.com','max','claude-code')",
                (midnight + 30,),
            )
        with patch("app.aggregator.trigger_eager_rebuild"):
            rq._roll(["2026-12-21"])

        rows = self.conn.execute(
            "SELECT day, input_tokens, output_tokens FROM daily_summary ORDER BY day"
        ).fetchall()
        # Total input_tokens across all days must be 1000 (never 2000 double-counted).
        self.assertEqual(sum(r["input_tokens"] for r in rows), 1000)

    def test_ingest_re_rolls_the_first_day_when_a_later_chunk_lands_after_midnight(self):
        """The last chunk has the final output tokens. The request belongs to
        the day of its first chunk, so that day must roll again too."""
        def push(client, uid, ts, out):
            res = client.post("/api/ingest", headers={"X-API-Key": self.api_key}, json={
                "machine": "m1", "project_dir": "proj", "session_file": "s1.jsonl",
                "cursor": {"last_line_num": 0}, "account_email": "me@gmail.com", "plan": "max",
                "events": [{"type": "assistant", "uuid": uid, "timestamp": ts,
                            "sessionId": "s1", "requestId": "r1",
                            "message": {"id": "msg_1", "model": "claude-opus-4-8", "content": [],
                                        "usage": {"input_tokens": 1000, "output_tokens": out}}}]})
            self.assertEqual((res.status_code, res.json()["accepted"]), (200, 1), res.text)

        with self.client() as client:
            push(client, "u1", "2026-12-21T05:59:50Z", 5)     # 23:59:50 on Dec 20
            push(client, "u2", "2026-12-21T06:00:20Z", 9000)  # 00:00:20 on Dec 21
            rows = [tuple(r) for r in db.get_conn().execute(
                "SELECT day, input_tokens, output_tokens FROM daily_summary "
                "WHERE input_tokens > 0 ORDER BY day")]
        self.assertEqual(rows, [("2026-12-20", 1000, 9000)])

    def test_startup_backfill_matches_full_sweep_across_midnight(self):
        self._insert_midnight_crossers()
        summarizer.summarize_days(None)
        expected = self._rollup()

        with db.write_txn() as conn:
            conn.execute("DELETE FROM daily_summary")
            conn.execute(
                "INSERT OR REPLACE INTO meta(key,value) "
                "VALUES('daily_summary_rebuild_pending','1')"
            )
        main._backfill_if_needed()
        self.assertEqual(self._rollup(), expected)


if __name__ == "__main__":
    unittest.main()
