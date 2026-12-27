"""Provider limit history. The reporter and the offline importer use the same writer."""

import json
import zlib
from itertools import groupby

from .limit_compaction import HISTORY_HEARTBEAT_S, can_move_tail
from .quota_freshness import MAX_OBSERVATION_AGE_S

DAY = 86400


def _day(t):
    return int(t // DAY) * DAY


def _live_start(now):
    # No accepted poll can move a tail on or before the last sealed day.
    return _day(now - MAX_OBSERVATION_AGE_S - HISTORY_HEARTBEAT_S)


def reading_tail(conn, key):
    return conn.execute(
        "SELECT fetched_epoch, utilization, resets_at_epoch FROM provider_limit_readings "
        "WHERE scope=? AND provider=? AND bucket=? ORDER BY fetched_epoch DESC LIMIT 2",
        key).fetchall()


def write_reading(conn, key, fetched, util, reset, machine, *, tail=None):
    """Append or move the tail in the caller's transaction. Never rewind it."""
    if tail is None:
        tail = reading_tail(conn, key)
    if tail and fetched <= tail[0][0]:
        return
    if can_move_tail(tail, fetched, util, reset):
        conn.execute(
            "UPDATE provider_limit_readings SET fetched_epoch=?, resets_at_epoch=?, source_machine=? "
            "WHERE scope=? AND provider=? AND bucket=? AND fetched_epoch=?",
            (fetched, reset, machine, *key, tail[0][0]))
        return
    conn.execute(
        "INSERT INTO provider_limit_readings(scope, provider, bucket, fetched_epoch, "
        "utilization, resets_at_epoch, source_machine) VALUES(?,?,?,?,?,?,?)",
        (*key, fetched, util, reset, machine))


def history_rows(conn, key, since, until):
    """Join live and packed samples before detecting resets across day boundaries."""
    rows = []
    days = conn.execute(
        "SELECT payload FROM provider_limit_days WHERE scope=? AND provider=? AND bucket=? "
        "AND day_epoch BETWEEN ? AND ? ORDER BY day_epoch", (*key, _day(since), _day(until)))
    for (payload,) in days:
        for t, pct, reset, _ in json.loads(zlib.decompress(payload)):
            if since <= t <= until:
                rows.append(dict(bucket=key[2], fetched_epoch=t, utilization=pct, resets_at_epoch=reset))
    live = conn.execute(
        "SELECT bucket, fetched_epoch, utilization, resets_at_epoch FROM provider_limit_readings "
        "WHERE scope=? AND provider=? AND bucket=? AND fetched_epoch BETWEEN ? AND ? "
        "ORDER BY fetched_epoch", (*key, since, until)).fetchall()
    # A backfill can add samples on a day that the next sweep will seal.
    if rows and live and rows[-1]["fetched_epoch"] > live[0]["fetched_epoch"]:
        return sorted(rows + live, key=lambda r: r["fetched_epoch"])
    return rows + live


def previous_reading(conn, key, before):
    """One straddler for a reset that moves the nominal start to the first poll."""
    previous = conn.execute(
        "SELECT bucket, fetched_epoch, utilization, resets_at_epoch FROM provider_limit_readings "
        "WHERE scope=? AND provider=? AND bucket=? AND fetched_epoch < ? "
        "ORDER BY fetched_epoch DESC LIMIT 1", (*key, before)).fetchone()
    # At most two days: the cut can precede every sample on its own day.
    days = conn.execute(
        "SELECT day_epoch, payload FROM provider_limit_days WHERE scope=? AND provider=? "
        "AND bucket=? AND day_epoch<=? ORDER BY day_epoch DESC LIMIT 2", (*key, _day(before)))
    for day, payload in days:
        if previous and previous["fetched_epoch"] >= day + DAY:
            break
        for t, pct, reset, _ in reversed(json.loads(zlib.decompress(payload))):
            if t < before:
                if not previous or t > previous["fetched_epoch"]:
                    return dict(bucket=key[2], fetched_epoch=t, utilization=pct, resets_at_epoch=reset)
                return previous
    return previous


def _save_day(conn, key, day, samples):
    if not samples:
        conn.execute("DELETE FROM provider_limit_days WHERE scope=? AND provider=? "
                     "AND bucket=? AND day_epoch=?", (*key, day))
        return
    payload = zlib.compress(json.dumps(samples, separators=(",", ":"), allow_nan=False).encode())
    conn.execute(
        "INSERT OR REPLACE INTO provider_limit_days(scope, provider, bucket, day_epoch, "
        "readings, payload) VALUES(?,?,?,?,?,?)", (*key, day, len(samples), payload))


def _merge_day(conn, key, day, samples):
    previous = conn.execute(
        "SELECT payload FROM provider_limit_days WHERE scope=? AND provider=? AND bucket=? "
        "AND day_epoch=?", (*key, day)).fetchone()
    if previous:
        by_time = {s[0]: s for s in json.loads(zlib.decompress(previous[0]))}
        by_time.update((s[0], s) for s in samples)
        samples = [by_time[t] for t in sorted(by_time)]
    _save_day(conn, key, day, samples)


def move_import_tails(conn, key, timestamps, machine):
    """Retire only redundant tails from the same source in a growing log.

    The caller verifies the old values against the input and inserts the new
    endpoints in the same transaction. A tail can move across UTC midnight.
    """
    for day, group in groupby(timestamps, key=_day):
        times = set(group)
        conn.executemany(
            "DELETE FROM provider_limit_readings WHERE scope=? AND provider=? AND bucket=? "
            "AND fetched_epoch=? AND source_machine=?", ((*key, t, machine) for t in times))
        previous = conn.execute(
            "SELECT payload FROM provider_limit_days WHERE scope=? AND provider=? AND bucket=? "
            "AND day_epoch=?", (*key, day)).fetchone()
        if not previous:
            continue
        rows = json.loads(zlib.decompress(previous[0]))
        keep = [r for r in rows if r[0] not in times or r[3] != machine]
        if len(keep) != len(rows):
            _save_day(conn, key, day, keep)


def insert_backfill(conn, key, samples, now):
    """Write sorted, compacted missing samples without expanding old days on disk."""
    for day, group in groupby(samples, key=lambda r: _day(r[0])):
        if day < _live_start(now):
            _merge_day(conn, key, day, list(group))
        else:
            conn.executemany(
                "INSERT INTO provider_limit_readings(scope, provider, bucket, fetched_epoch, "
                "utilization, resets_at_epoch, source_machine) VALUES(?,?,?,?,?,?,?)",
                ((*key, *row) for row in group))


def _prune_days(conn, cutoff):
    boundary = _day(cutoff)
    removed = conn.execute(
        "SELECT coalesce(sum(readings), 0) FROM provider_limit_days WHERE day_epoch < ?",
        (boundary,)).fetchone()[0]
    conn.execute("DELETE FROM provider_limit_days WHERE day_epoch < ?", (boundary,))
    # The first retained day can straddle the exact 400-day cutoff.
    partial = conn.execute(
        "SELECT scope, provider, bucket, payload FROM provider_limit_days WHERE day_epoch=?",
        (boundary,)).fetchall()
    for scope, provider, bucket, payload in partial:
        samples = json.loads(zlib.decompress(payload))
        keep = [s for s in samples if s[0] >= cutoff]
        if len(keep) == len(samples):
            continue
        removed += len(samples) - len(keep)
        key = (scope, provider, bucket)
        _save_day(conn, key, boundary, keep)
    return removed


def maintain_history(conn, now, cutoff):
    """Pack once per closed day inside the retention transaction, never per poll."""
    removed = _prune_days(conn, cutoff)
    removed += conn.execute("DELETE FROM provider_limit_readings WHERE fetched_epoch < ?",
                            (cutoff,)).rowcount
    start = _live_start(now)
    old = conn.execute(
        "SELECT scope, provider, bucket, fetched_epoch, utilization, resets_at_epoch, source_machine "
        "FROM provider_limit_readings WHERE fetched_epoch < ? "
        "ORDER BY scope, provider, bucket, fetched_epoch", (start,))
    for key, stream in groupby(old, key=lambda r: r[:3]):
        for day, group in groupby(stream, key=lambda r: _day(r[3])):
            _merge_day(conn, key, day, [r[3:] for r in group])
    conn.execute("DELETE FROM provider_limit_readings WHERE fetched_epoch < ?", (start,))
    return removed
