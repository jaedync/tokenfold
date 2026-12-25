"""Coalesced daily_summary re-roll after ingest.

Each ingest batch (about one each 4 s on ms01) re-rolled today in the request
thread, and one re-roll of a busy day takes about 1.4 s, so the re-roll alone
used about a third of a core (2026-11-13). request() now records the days and
a worker re-rolls their union at most once per ROLLUP_MIN_INTERVAL_S; the first
request after a quiet interval runs at once.

The days are durable before the request returns: they go to the startup
re-roll list (db.ROLLUP_DAYS_KEY) and leave it only after a re-roll that began
after their last request. A stop before the worker runs leaves them for the
next startup (main._backfill_if_needed); the hourly sweep also re-rolls the
last 7 days.

The worker re-rolls each day alone (a failing day cannot block today; it gets
MAX_ATTEMPTS tries), reads on its own connection and writes through
db.background_write, like the other background work.

Lock order: db.WRITE_LOCK, then _lock. request() never holds _lock while it
writes, so the two orders cannot meet.
"""
import json
import logging
import os
import threading
import time

from . import db

logger = logging.getLogger(__name__)

_ROLLUP_MIN_INTERVAL_DEFAULT_S = 30.0


def _interval_from_env() -> float:
    raw = os.environ.get("TOKENFOLD_ROLLUP_MIN_INTERVAL_S")
    if raw is None or raw.strip() == "":
        return _ROLLUP_MIN_INTERVAL_DEFAULT_S
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not value >= 0 or value == float("inf"):
        logger.warning("TOKENFOLD_ROLLUP_MIN_INTERVAL_S=%r is not a number >= 0; "
                       "using %s s", raw, _ROLLUP_MIN_INTERVAL_DEFAULT_S)
        return _ROLLUP_MIN_INTERVAL_DEFAULT_S
    return value


# 0 re-rolls in the calling thread, as before (the test support sets 0).
ROLLUP_MIN_INTERVAL_S = _interval_from_env()

# A day that fails this many re-rolls in a row leaves the worker; it stays in
# the durable list for the startup re-roll (and the hourly sweep re-rolls the
# last 7 days), so one bad day cannot block the others.
MAX_ATTEMPTS = 3

_lock = threading.Lock()
_pending: set[str] = set()
_durable: set[str] = set()
_state_gen: int = -1
_failures: dict[str, int] = {}
_thread: threading.Thread | None = None
_last_started: float | None = None
_wake = threading.Event()


def _sync_generation_locked(gen: int) -> bool:
    """Reset all per-DB in-memory state when the DB handle swaps.

    Caller must hold _lock. Mutates collections in place so test hooks on
    _pending preserve object identity within a single DB generation.
    """
    global _state_gen, _last_started
    if _state_gen == gen:
        return False
    _state_gen = gen
    _pending.clear()
    _durable.clear()
    _failures.clear()
    _last_started = None
    return True


def clear_durable_cache(days: set[str] | None = None) -> None:
    """Drop cached durable-day entries when external code (e.g. startup backfill)
    deletes or narrows meta[ROLLUP_DAYS_KEY]."""
    with _lock:
        if days is None:
            _durable.clear()
        else:
            _durable.difference_update(days)


def _clear_durable_days(days: set[str]) -> None:
    """Remove already-rolled days from meta[ROLLUP_DAYS_KEY] when present."""
    with db.WRITE_LOCK:
        with db.write_txn() as conn:
            queued = db.queued_rollup_days(conn)
            left = queued - days
            if left != queued:
                if left:
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                                 (db.ROLLUP_DAYS_KEY, json.dumps(sorted(left))))
                else:
                    conn.execute("DELETE FROM meta WHERE key=?", (db.ROLLUP_DAYS_KEY,))
        with _lock:
            _durable.difference_update(days)


def _roll_day(day: str) -> None:
    from .summarizer import summarize_days
    summarize_days([day], background=True)


def _roll(days: list[str]) -> set[str]:
    """Re-roll each day alone, so one failing day cannot hold back the others.
    Returns the days that were re-rolled. Stops between days at shutdown."""
    done: set[str] = set()
    for day in days:
        if db.shutting_down():
            break
        try:
            _roll_day(day)
        except Exception:
            logger.exception("coalesced rollup failed for %s", day)
            continue
        done.add(day)
    if done:
        from .aggregator import trigger_eager_rebuild
        trigger_eager_rebuild()
    return done


def request(days) -> None:
    """Re-roll these days soon. Raises only when the durable record fails
    (interval > 0) or, with interval 0, when the re-roll fails."""
    days = {d for d in days if d}
    if not days:
        return
    if ROLLUP_MIN_INTERVAL_S <= 0:
        from .aggregator import trigger_eager_rebuild
        from .summarizer import summarize_days
        summarize_days(sorted(days))
        _clear_durable_days(days)
        trigger_eager_rebuild()
        return
    # Check cached durability under _lock first; if already durable, enqueue
    # into _pending inside the same critical section so _unqueue cannot drop
    # these days from meta. Otherwise persist durably BEFORE mutating _pending
    # or starting the worker, so a failed durable write never runs a volatile
    # un-persisted rollup.
    with _lock:
        _sync_generation_locked(db.generation())
        already_durable = days <= _durable
        if already_durable:
            _pending.update(days)
    if not already_durable:
        # Hold WRITE_LOCK across commit and _durable/_pending update (matching
        # _unqueue's WRITE_LOCK -> _lock order) so _unqueue cannot remove
        # days from meta between commit and _pending.update(days).
        with db.WRITE_LOCK:
            with db.write_txn() as conn:
                db.queue_rollup_days(conn, days)
            with _lock:
                _sync_generation_locked(db.generation())
                _durable.update(days)
                _pending.update(days)
    _ensure_worker()


def adopt(days: set[str]) -> None:
    """Hand days that the caller just listed in meta to the worker. The caller
    holds db.WRITE_LOCK from that write to here, as request() does. Without a
    worker (interval 0) they wait for the startup re-roll."""
    if ROLLUP_MIN_INTERVAL_S <= 0:
        return
    with _lock:
        _sync_generation_locked(db.generation())
        _durable.update(days)
        _pending.update(days)
    _ensure_worker()


def _ensure_worker() -> None:
    global _thread
    with _lock:
        if _thread is not None or not _pending:
            return
        thread = threading.Thread(target=_run, daemon=True, name="rollup")
        thread.start()  # under _lock: the worker cannot exit before it is recorded
        _thread = thread


def _wait_interval() -> None:
    with _lock:
        _sync_generation_locked(db.generation())
        last = _last_started
    if last is not None:
        delay = last + ROLLUP_MIN_INTERVAL_S - time.monotonic()
        if delay > 0:
            _wake.wait(delay)
    _wake.clear()


def _run() -> None:
    global _thread, _last_started
    me = threading.current_thread()
    try:
        while True:
            _wait_interval()
            with _lock:
                run_gen = db.generation()
                _sync_generation_locked(run_gen)
                if db.shutting_down() or not _pending:
                    if _thread is me:
                        _thread = None
                    return
                days = sorted(_pending)
                _pending.clear()
                _last_started = time.monotonic()
            try:
                done = _roll(days)
            except Exception:
                logger.exception("coalesced rollup failed (days=%s)", days)
                done = set()
            if db.shutting_down():
                return  # the days not done stay listed for the startup re-roll
            _retry_or_give_up(set(days) - done, done, run_gen)
            if done:
                _unqueue(sorted(done), run_gen)
    finally:
        with _lock:
            if _thread is me:
                _thread = None


def _retry_or_give_up(failed: set[str], done: set[str], run_gen: int | None = None) -> None:
    with _lock:
        cur_gen = db.generation()
        if run_gen is not None and cur_gen != run_gen:
            _sync_generation_locked(cur_gen)
            return
        for day in done:
            _failures.pop(day, None)
        for day in failed:
            n = _failures.get(day, 0) + 1
            if n >= MAX_ATTEMPTS:
                _failures.pop(day, None)
                logger.error("rollup of %s failed %d times; left for the startup re-roll",
                             day, n)
                continue
            _failures[day] = n
            _pending.add(day)


def _unqueue(days: list[str], run_gen: int | None = None) -> None:
    """Drop rolled days from the durable list, except days requested again."""
    try:
        with db.background_write() as conn:
            if conn is None:
                return  # shutdown: the startup re-roll covers them
            if run_gen is not None and db.generation() != run_gen:
                return
            with _lock:
                if run_gen is not None and db.generation() != run_gen:
                    _sync_generation_locked(db.generation())
                    return
                done = set(days) - _pending
                _durable.difference_update(done)
            queued = db.queued_rollup_days(conn)
            left = queued - done
            if left == queued:
                return
            if left:
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                             (db.ROLLUP_DAYS_KEY, json.dumps(sorted(left))))
            else:
                conn.execute("DELETE FROM meta WHERE key=?", (db.ROLLUP_DAYS_KEY,))
    except Exception:
        # Harmless: the next startup re-rolls the days that stay listed.
        logger.exception("rollup queue cleanup failed (days=%s)", days)


def join(timeout: float) -> None:
    """End a wait and wait up to timeout for the worker (shutdown, tests)."""
    with _lock:
        thread = _thread
    _wake.set()
    if thread is not None:
        thread.join(timeout)
