"""TDD tests for Wave 3 client byte-offset tailing, partial-line safety,
watch-loop gap fixes, hot-set scoping, and compact cursor serialization (B25 + C17).
"""
import importlib.util
import json
import os
import pathlib
import random
import tempfile
import time
import unittest
from unittest import mock


def _load():
    src = pathlib.Path(__file__).resolve().parent / "claude-stats-push.py"
    spec = importlib.util.spec_from_file_location("csp_tail_test", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load()


def _event_line(uid: str) -> str:
    return json.dumps({
        "uuid": uid,
        "type": "assistant",
        "timestamp": "2026-12-24T12:00:00Z",
        "message": {"model": "claude-opus-4-8", "usage": {"input_tokens": 1}},
    }) + "\n"


class ByteOffsetTailingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = pathlib.Path(self.tmp.name)
        self.claude_dir = root / "projects"
        (self.claude_dir / "projA").mkdir(parents=True)
        self.cursor_file = root / "cursor.json"
        self.lock_file = root / "push.lock"
        self.sent_events = []
        self.sent_batches = []

        def fake_push(project_dir, session_file, cursor_line, events, account):
            self.sent_batches.append((session_file, cursor_line, len(events)))
            self.sent_events.extend(e["uuid"] for e in events)
            return {"accepted": len(events), "duplicates": 0}

        self._patches = [
            mock.patch.object(MOD, "CLAUDE_DIR", self.claude_dir),
            mock.patch.object(MOD, "CURSOR_FILE", self.cursor_file),
            mock.patch.object(MOD, "LOCK_FILE", self.lock_file),
            mock.patch.object(MOD, "push_batch", side_effect=fake_push),
            mock.patch.object(MOD, "read_account", return_value={}),
            mock.patch.object(MOD, "desktop_dir", return_value=None),
            mock.patch.object(MOD, "_fetch_and_push_usage"),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def test_partial_line_concurrent_append_never_loses_event(self):
        """A partial JSONL line without trailing newline must NOT advance cursor
        past the partial bytes; once completed on the next run, the event must be delivered."""
        p = self.claude_dir / "projA" / "s1.jsonl"
        line1 = _event_line("e1")
        line2 = _event_line("e2")
        half = len(line2) // 2

        p.write_text(line1 + line2[:half])
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(self.sent_events, ["e1"])
        self.assertEqual(cursors[str(p)], 1)

        # Complete line2 and add line3
        with open(p, "a") as f:
            f.write(line2[half:] + _event_line("e3"))
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(self.sent_events, ["e1", "e2", "e3"])
        self.assertEqual(cursors[str(p)], 3)

    def test_byte_offset_seeks_past_already_consumed_bytes(self):
        """Appending to an already-tracked file seeks to byte_offset instead of reading from 0."""
        p = self.claude_dir / "projA" / "big.jsonl"
        initial = "".join(_event_line(f"init-{i}") for i in range(50))
        p.write_text(initial)
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(len(self.sent_events), 50)
        stat_entry = cursors[MOD.STAT_CACHE_KEY][str(p)]
        self.assertGreaterEqual(len(stat_entry), 4)
        saved_offset = stat_entry[2]
        self.assertEqual(saved_offset, len(initial.encode("utf-8")))

        # Append one line and spy on read bytes via a wrapper around open
        appended = _event_line("tail-1")
        with open(p, "a") as f:
            f.write(appended)

        bytes_read = []
        real_open = open

        class SpyFile:
            def __init__(self, fh):
                self._fh = fh

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return self._fh.__exit__(*a)

            def seek(self, *a, **k):
                return self._fh.seek(*a, **k)

            def read(self, *a, **k):
                data = self._fh.read(*a, **k)
                bytes_read.append(len(data))
                return data

            def __getattr__(self, name):
                return getattr(self._fh, name)

        def spy_open(file, *a, **k):
            fh = real_open(file, *a, **k)
            if str(file) == str(p):
                return SpyFile(fh)
            return fh

        with mock.patch.object(MOD, "open", spy_open, create=True):
            cursors = MOD.run_push_cycle(MOD.load_cursors())
        self.assertEqual(self.sent_events[-1], "tail-1")
        # One more byte: the check that the saved offset is still a line start.
        self.assertEqual(sum(bytes_read), 1 + len(appended.encode("utf-8")))

    def test_truncation_and_inode_rotation_reset_offset(self):
        p = self.claude_dir / "projA" / "rot.jsonl"
        p.write_text(_event_line("a1") + _event_line("a2") + _event_line("a3"))
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.sent_events.clear()

        # Truncate to a smaller file (st_size < byte_offset)
        p.write_text(_event_line("t1"))
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(self.sent_events, ["t1"])
        self.assertEqual(cursors[str(p)], 1)
        self.sent_events.clear()

        # Replace with a new inode that is LARGER than previous byte_offset
        tmp_new = self.claude_dir / "projA" / "rot.jsonl.new"
        tmp_new.write_text(_event_line("r1") + _event_line("r2"))
        os.replace(tmp_new, p)
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(self.sent_events, ["r1", "r2"])
        self.assertEqual(cursors[str(p)], 2)

    def test_cursor_json_is_compact_and_roundtrips(self):
        p = self.claude_dir / "projA" / "compact.jsonl"
        p.write_text(_event_line("c1"))
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        raw = self.cursor_file.read_text()
        self.assertNotIn("\n  ", raw, "cursor JSON should be compact without indent=2")
        self.assertEqual(json.loads(raw)[str(p)], 1)

    def test_watch_loop_pushes_preexisting_events_at_startup_and_upload_gap(self):
        """Pre-existing unpushed events at watch_loop startup must be pushed immediately,
        and lines appended DURING an HTTP upload must be caught on the next tick."""
        p = self.claude_dir / "projA" / "live.jsonl"
        p.write_text(_event_line("pre-1"))

        injected = {"done": False}

        def push_with_concurrent_append(project_dir, session_file, cursor_line, events, account):
            self.sent_events.extend(e["uuid"] for e in events)
            if not injected["done"]:
                injected["done"] = True
                # Append a new event WHILE the HTTP upload is in flight
                with open(p, "a") as f:
                    f.write(_event_line("gap-2"))
            return {"accepted": len(events), "duplicates": 0}

        with mock.patch.object(MOD, "push_batch", side_effect=push_with_concurrent_append), \
             mock.patch.object(MOD, "HOT_POLL_S", 0.0), \
             mock.patch.object(MOD, "RESCAN_S", 3600.0), \
             mock.patch.object(MOD, "_watch_sleep"):
            MOD.watch_loop(max_iterations=3)

        self.assertEqual(self.sent_events, ["pre-1", "gap-2"])

    def test_watch_loop_hot_tick_skips_full_rglob(self):
        """Between rescans, a hot-file change must NOT invoke find_session_files()."""
        p = self.claude_dir / "projA" / "hot.jsonl"
        p.write_text(_event_line("h1"))
        # Consume initial file so startup tick is quiet
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.sent_events.clear()

        tick_count = [0]

        def on_sleep(_s):
            tick_count[0] += 1
            if tick_count[0] == 1:
                with open(p, "a") as f:
                    f.write(_event_line("h2"))

        real_find = MOD.find_session_files
        find_calls = [0]

        def counting_find():
            find_calls[0] += 1
            return real_find()

        with mock.patch.object(MOD, "find_session_files", side_effect=counting_find), \
             mock.patch.object(MOD, "HOT_POLL_S", 0.0), \
             mock.patch.object(MOD, "RESCAN_S", 3600.0), \
             mock.patch.object(MOD, "_watch_sleep", side_effect=on_sleep):
            MOD.watch_loop(max_iterations=3)

        self.assertEqual(self.sent_events, ["h2"])
        # Only the initial startup discovery calls find_session_files(), not the hot tick!
        self.assertEqual(find_calls[0], 1, f"expected 1 find_session_files call, got {find_calls[0]}")

    def test_partial_trailing_line_does_not_spin_watch_loop(self):
        """H3 regression: a file ending with a paused partial line must NOT rewrite
        the cursor file every tick while unchanged, and must still deliver when completed."""
        p = self.claude_dir / "projA" / "paused.jsonl"
        line1 = _event_line("p1")
        line2 = _event_line("p2")
        half = len(line2) // 2
        p.write_text(line1 + line2[:half])

        saves = [0]
        real_save = MOD.save_cursors

        def counting_save(c):
            saves[0] += 1
            return real_save(c)

        ticks = [0]

        def on_sleep(_s):
            ticks[0] += 1
            if ticks[0] == 5:
                with open(p, "a") as f:
                    f.write(line2[half:])

        with mock.patch.object(MOD, "save_cursors", side_effect=counting_save), \
             mock.patch.object(MOD, "HOT_POLL_S", 0.0), \
             mock.patch.object(MOD, "RESCAN_S", 3600.0), \
             mock.patch.object(MOD, "_watch_sleep", side_effect=on_sleep):
            MOD.watch_loop(max_iterations=8)

        self.assertEqual(self.sent_events, ["p1", "p2"])
        # Exactly 2 saves: initial push of p1, and push of p2 after tick 5 (NOT 8!)
        self.assertEqual(saves[0], 2, f"expected 2 cursor saves, got {saves[0]}")

    def test_truncate_to_partial_line_resets_line_cursor(self):
        """M1 regression: truncating a 10-line file to a single partial line resets
        cursors[p] to 0 so completing it sets cursor to 1 (not 11)."""
        p = self.claude_dir / "projA" / "trunc_partial.jsonl"
        p.write_text("".join(_event_line(f"old-{i}") for i in range(10)))
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(cursors[str(p)], 10)
        self.sent_events.clear()
        self.sent_batches.clear()

        new_line = _event_line("fresh-1")
        half = len(new_line) // 2
        p.write_text(new_line[:half])
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(cursors[str(p)], 0)

        with open(p, "a") as f:
            f.write(new_line[half:])
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        MOD.save_cursors(cursors)
        self.assertEqual(self.sent_events, ["fresh-1"])
        self.assertEqual(cursors[str(p)], 1)
        self.assertEqual(self.sent_batches[-1][1], 0)

    def test_rescan_pushes_cold_unpushed_files(self):
        """M2 regression: unpushed transcripts older than HOT_WINDOW_S must be
        picked up on rescan ticks even when no hot file changes."""
        p = self.claude_dir / "projA" / "cold.jsonl"
        p.write_text(_event_line("cold-1"))
        old_ts = time.time() - (MOD.HOT_WINDOW_S + 3600)
        os.utime(p, (old_ts, old_ts))

        with mock.patch.object(MOD, "HOT_POLL_S", 0.0), \
             mock.patch.object(MOD, "RESCAN_S", 0.0), \
             mock.patch.object(MOD, "_watch_sleep"):
            MOD.watch_loop(max_iterations=2)

        self.assertEqual(self.sent_events, ["cold-1"])

    def _run_watch_with_failing_server(self, ticks, on_sleep=None, clock_step=1.0):
        """Run watch_loop for ticks seconds of fake time; every push fails."""
        clock = [time.time()]
        posts = []

        def failing_push(project_dir, session_file, cursor_line, events, account):
            posts.append((clock[0], [e["uuid"] for e in events]))
            return None

        def sleep(_s):
            clock[0] += clock_step
            if on_sleep:
                on_sleep(len(posts))

        with mock.patch.object(MOD, "push_batch", side_effect=failing_push), \
             mock.patch.object(MOD.time, "time", side_effect=lambda: clock[0]), \
             mock.patch.object(MOD, "_watch_sleep", side_effect=sleep):
            MOD.watch_loop(max_iterations=ticks)
        return posts

    def test_failed_push_is_retried_per_rescan_not_every_tick(self):
        """An unchanged file whose batch the server refuses (down, 401, 413)
        must not be posted again at 1 Hz; the 60 s rescan retries it."""
        p = self.claude_dir / "projA" / "refused.jsonl"
        p.write_text(_event_line("r1"))
        posts = self._run_watch_with_failing_server(ticks=185)
        # The first tick, then the rescans at 60, 120 and 180 s.
        self.assertEqual(len(posts), 4, f"{len(posts)} posts in 185 s")

    def test_failed_push_is_retried_at_once_when_the_file_grows(self):
        p = self.claude_dir / "projA" / "grows.jsonl"
        p.write_text(_event_line("g1"))
        ticks = [0]

        def on_sleep(_posts):
            ticks[0] += 1
            if ticks[0] == 5:
                with open(p, "a") as f:
                    f.write(_event_line("g2"))

        posts = self._run_watch_with_failing_server(ticks=10, on_sleep=on_sleep)
        self.assertEqual([uids for _, uids in posts], [["g1"], ["g1", "g2"]])

    def test_refused_file_is_not_retried_because_another_file_grows(self):
        refused = self.claude_dir / "projA" / "a-refused.jsonl"
        busy = self.claude_dir / "projA" / "b-busy.jsonl"
        refused.write_text(_event_line("r1"))
        busy.write_text(_event_line("b0"))

        def on_sleep(_posts):
            with open(busy, "a") as f:
                f.write(_event_line("b"))

        posts = self._run_watch_with_failing_server(ticks=30, on_sleep=on_sleep)
        self.assertEqual(sum("r1" in uids for _, uids in posts), 1)
        self.assertEqual(sum("b0" in uids for _, uids in posts), 30)

    def test_in_place_rewrite_past_the_offset_restarts_at_byte_zero(self):
        """Same inode, larger size, but the saved offset is no longer a line
        start (Claude Code removes a line in place, then appends): the tail
        read would start inside an event and drop it."""
        p = self.claude_dir / "projA" / "rewrite.jsonl"
        p.write_text(_event_line("a1") + _event_line("a2"))
        MOD.save_cursors(MOD.run_push_cycle(MOD.load_cursors()))
        self.sent_events.clear()
        ino = p.stat().st_ino

        with open(p, "r+") as f:
            f.seek(len(_event_line("a1")))
            f.truncate()
            f.write(_event_line("a-much-longer-id") + _event_line("a4"))
        self.assertEqual(p.stat().st_ino, ino)
        cursors = MOD.run_push_cycle(MOD.load_cursors())
        self.assertEqual(self.sent_events, ["a1", "a-much-longer-id", "a4"])
        self.assertEqual(cursors[str(p)], 3)

    def test_random_event_orders_never_lose_an_event(self):
        """Any order of whole and torn appends, refused pushes, replacements,
        shorter rewrites and cursors of the old client delivers every complete
        line; only a refusal, a new file or a rewrite may send one twice."""
        for seed in range(8):
            rng = random.Random(seed)
            p = self.claude_dir / "projA" / f"fuzz-{seed}.jsonl"
            p.write_bytes(b"")
            self.sent_events.clear()
            torn, n, may_repeat, refuse = b"", 0, False, [False]

            def push(project_dir, session_file, cursor_line, events, account):
                if refuse[0]:
                    return None
                self.sent_events.extend(e["uuid"] for e in events)
                return {"accepted": len(events), "duplicates": 0}

            cursors = {}
            with mock.patch.object(MOD, "push_batch", side_effect=push), \
                 mock.patch.object(MOD, "BATCH_SIZE", 3):
                for step in range(40):
                    op = rng.choice(("line", "line", "torn", "cycle", "cycle",
                                     "refused", "replace", "shrink", "legacy"))
                    if op in ("line", "torn"):
                        data = torn
                        if not torn:
                            data = _event_line(f"{seed}-{n} é").encode()
                            n += 1
                        cut = rng.randrange(1, len(data)) if op == "torn" and len(data) > 1 else len(data)
                        with open(p, "ab") as f:
                            f.write(data[:cut])
                        torn = data[cut:]
                    elif op in ("cycle", "refused"):
                        refuse[0] = op == "refused"
                        may_repeat |= refuse[0]
                        cursors = json.loads(json.dumps(MOD.run_push_cycle(cursors)))
                        refuse[0] = False
                    elif op == "replace":
                        tmp = p.with_suffix(".new")
                        tmp.write_bytes(p.read_bytes())
                        os.replace(tmp, p)
                        may_repeat = True
                    elif op == "shrink" and not torn:
                        cursors = MOD.run_push_cycle(cursors)
                        lines = p.read_bytes().splitlines(keepends=True)
                        with open(p, "r+b") as f:
                            f.truncate(sum(map(len, lines[:len(lines) // 2])))
                        cursors = MOD.run_push_cycle(cursors)
                        may_repeat = True
                    elif op == "legacy" and not torn:
                        cursors.pop(MOD.STAT_CACHE_KEY, None)
                if torn:
                    with open(p, "ab") as f:
                        f.write(torn)
                MOD.run_push_cycle(cursors)
            want = [f"{seed}-{i} é" for i in range(n)]
            self.assertEqual(sorted(set(self.sent_events)), sorted(want), f"seed {seed}")
            if not may_repeat:
                self.assertEqual(self.sent_events, want, f"seed {seed}")
            p.unlink()


if __name__ == "__main__":
    unittest.main()
