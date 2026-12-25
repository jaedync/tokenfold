"""OAuth usage-limit history: writer, reset detection, retention, and
GET /api/limit-history.

Every oauth_usage writer records one reading per normalized bucket per poll
into limit_readings, so mid-window limit resets survive the next INSERT OR
REPLACE of the meta snapshot. Flat runs are compacted (see
record_limit_readings) without changing any derived value. Reset events are
DERIVED ON READ, never persisted: the heuristic stays tunable without a
re-migration, and the source rows remain the truth.
"""

from bisect import bisect_left, bisect_right, insort
from contextlib import contextmanager
import re
import threading
import time
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

# No import cycle: limit_windows imports nothing from app at module level
# (its _bucket_window_start imports this module lazily), so both shared
# helpers (fail-closed minute-scrub, ISO-to-epoch parse) are imported rather
# than duplicated (Fix 9: this used to have its own _epoch_or_none,
# byte-identical to _iso_to_epoch — consolidated onto the one copy).
from .limit_windows import _iso_to_epoch, _scrub_to_minute_or_none
from .auth import require_dashboard_auth
from .db import get_conn, read_conn, write_txn
from .usage_buckets import normalize_usage_buckets
from .quota_history import active_history_source, history_source_filter
from .claude_usage import MANAGED_SOURCE

router = APIRouter()

# Tunable heuristics for detect_resets — chosen against the 600s poll cadence.
RESET_DROP_PTS = 10.0  # utilization drop that can't be jitter (1-2pt dips seen)
RESET_JUMP_S = 1200    # resets_at forward jump > 2x the 600s poll interval
                       # (tolerates poll jitter without flagging every refresh)
# persistent_resets replay fingerprint: the reading AFTER a candidate reset
# recovering to >= this fraction of the pre-reset level means the "reset" was
# a stale out-of-order snapshot (a real grant restarts the meter near zero).
# Proportional, not a fixed point offset: "within RESET_DROP_PTS of before"
# was vacuously true for any utilization_before < 10, so low-utilization
# grants could never survive the filter (2026-07-09 incident).
RESET_RECOVERY_FRACTION = 0.8

# Run compaction (managed source only). A fixed-cadence collector repeats the
# same reading all day, so a flat run keeps its first row, one row per
# heartbeat, and a tail row that moves forward to the latest poll. Legacy
# sources are read merged with each other, so they are never compacted. The heartbeat equals the 600s poll cadence
# the heuristics above were tuned on, so flat periods are never sparser than
# that design. OAuth resets_at varies by sub-second amounts between fetches;
# the jitter tolerance is far below RESET_JUMP_S, so no jump can hide in a run.
HISTORY_HEARTBEAT_S = 600
ANCHOR_JITTER_S = 60.0

# F7: 400 days (was 90) — the spend-history window chart derives peak-%
# per limit window from these rows, so retention IS the chart's horizon.
# Volume stays trivial: ~450 rows/day => ~180k rows/400d.
RETENTION_DAYS = 400

HOURS_DEFAULT = 168   # one weekly window
HOURS_MAX = 9600      # 400 days — matches retention, larger asks are noise
# The checklist said [a-z0-9_]; ':' is deliberately added because scoped
# bucket keys look like 'scoped:fable' (see usage_buckets normalizer).
_BUCKET_RE = re.compile(r"^[a-z0-9_:]{1,64}$")


def log(msg, *args):
    """Print with prefix (uvicorn swallows custom loggers by default)."""
    formatted = msg % args if args else msg
    print(f"[limit_readings] {formatted}", flush=True)


def _floor_to_minute_or_none(epoch: Optional[float]) -> Optional[float]:
    """Floor an epoch-seconds value to whole-minute precision; None passes
    through unchanged. Mirrors _scrub_to_minute_or_none (app/limit_windows.py): a raw
    resets_at_epoch is account-derived, and its sub-minute offset can
    fingerprint the account across responses, so it must never leave the
    server at full precision.
    """
    return None if epoch is None else (epoch // 60) * 60.0


def floor_reset_events(events):
    """Return a NEW list of reset-event dicts (never mutates ``events`` or
    its dicts) with ``at_epoch`` floored to the minute, matching every other
    epoch-valued field emitted on this surface (series, eta_100_epoch,
    resets_at_epoch_before/after — the latter already floored inside
    detect_resets). detect_resets itself stays full-precision so callers that
    only COUNT/FILTER by at_epoch (e.g. compute_burn's resets_in_window and
    segment cutoff) are unaffected; only response-shaping call sites
    (bucket_trend, GET /api/limit-history) floor their own served copy.
    """
    return [dict(e, at_epoch=_floor_to_minute_or_none(e["at_epoch"]))
            for e in events]


def record_limit_readings(conn, usage_dict, fetched_epoch, source, *, strict=False):
    """Record normalized history; legacy callers are best-effort by default.

    Managed metadata ingestion uses strict=True so any partial history failure
    reaches its outer transaction and rolls back snapshot/source ownership too.

    A "still N% at time T" row is what bounds each integer step-crossing to
    one poll interval for the burn-rate interpolation (Workstream D), so the
    last poll before every change is always kept. Within a flat run the
    intermediate polls carry no information: interpolation through equal
    values is flat, and reset rules need a change between neighbors. The
    tail row therefore moves forward instead of growing the table (see
    _write_reading). Evaluated at the latest observation (the bucket_trend
    contract), burn, resets, and window boundaries equal every-poll storage;
    raw series and /api/limit-history return fewer rows for flat runs.

    Bucket-level validation is delegated to normalize_usage_buckets: invalid
    or garbage buckets are skipped there; only valid ones are recorded.
    """
    try:
        buckets = normalize_usage_buckets(usage_dict)
        if not buckets:
            return
        with write_txn(conn) as conn:
            for b in buckets:
                _write_reading(conn, fetched_epoch, source, b,
                               compact=source == MANAGED_SOURCE)
    except Exception as e:
        if strict:
            raise
        log("record_limit_readings failed (source=%s): %s", source, e)


def _same_reading(util, reset, row):
    if util != row[2]:
        return False
    if reset is None or row[3] is None:
        return reset is None and row[3] is None
    return abs(reset - row[3]) <= ANCHOR_JITTER_S


def _write_reading(conn, fetched_epoch, source, bucket, *, compact):
    """Insert one reading, or move a flat run's tail forward to it.

    The tail moves only when the two newest rows of this (bucket, source)
    and the new reading are the same reading, the new one is newer, and the
    run's previous kept row is within one heartbeat. An older (replayed)
    reading always inserts, as before.
    """
    util, raw = bucket["utilization"], bucket["resets_at"]
    reset = _iso_to_epoch(raw)
    tail = conn.execute(
        "SELECT id, fetched_epoch, utilization, resets_at_epoch FROM limit_readings "
        "WHERE bucket=? AND source=? ORDER BY fetched_epoch DESC, id DESC LIMIT 2",
        (bucket["key"], source)).fetchall() if compact else []
    if (len(tail) == 2 and fetched_epoch > tail[0][1]
            and fetched_epoch - tail[1][1] <= HISTORY_HEARTBEAT_S
            and all(_same_reading(util, reset, row) for row in tail)):
        conn.execute(
            "UPDATE limit_readings SET fetched_epoch=?, resets_at=?, resets_at_epoch=? "
            "WHERE id=?", (fetched_epoch, raw, reset, tail[0][0]))
        return
    conn.execute(
        "INSERT INTO limit_readings(fetched_epoch, source, bucket, "
        "utilization, resets_at, resets_at_epoch) VALUES(?,?,?,?,?,?)",
        (fetched_epoch, source, bucket["key"], util, raw, reset))


def detect_resets(rows):
    """Detect account-level limit resets in a SINGLE bucket's readings.

    Contract: ``rows`` are dicts or sqlite3.Rows for ONE bucket, ordered by
    fetched_epoch ascending, each carrying bucket / fetched_epoch /
    utilization / resets_at_epoch. The CALLER filters by bucket.

    A consecutive pair (prev, cur) is a reset iff prev's window was still
    active (prev.resets_at_epoch > prev.fetched_epoch — rules out natural
    expiry, where utilization returns to ~0 after resets_at passes) AND one
    of:
    - utilization dropped >= RESET_DROP_PTS,
    - resets_at jumped forward by more than RESET_JUMP_S, or
    - utilization wiped to exactly 0 from a nonzero level while the window
      is still active at CUR's poll time (prev.resets_at_epoch >
      cur.fetched_epoch — the stricter guard, so a stale anchor whose expiry
      fell between the two polls stays a natural rollover). Utilization is a
      monotonic meter within a window, so a wipe is a grant at ANY
      magnitude — the 2026-07-09 account-wide grant zeroed a bucket at 9%,
      invisible to the magnitude rule.

    Returns event dicts with epoch fields only (no raw resets_at strings).

    Double-fire is possible for one real-world reset: a straddling
    transition can trip the resets_at-jump rule on one consecutive pair and
    then the >=10pt-drop rule on the very next pair, and a stale client push
    can replay a pre-reset snapshot out of order. This is a known heuristic
    limitation, not a bug — consumers should treat two events for the same
    bucket within RESET_JUMP_S of each other as one reset.
    """
    events = []
    prev = None
    for cur in rows:
        if prev is not None:
            prev_re = prev["resets_at_epoch"]
            if prev_re is not None and prev_re > prev["fetched_epoch"]:
                cur_re = cur["resets_at_epoch"]
                dropped = (cur["utilization"]
                           <= prev["utilization"] - RESET_DROP_PTS)
                jumped = cur_re is not None and cur_re > prev_re + RESET_JUMP_S
                zeroed = (cur["utilization"] == 0
                          and prev["utilization"] is not None
                          and prev["utilization"] > 0
                          and prev_re > cur["fetched_epoch"])
                if dropped or jumped or zeroed:
                    events.append({
                        "bucket": cur["bucket"],
                        "at_epoch": cur["fetched_epoch"],
                        "utilization_before": prev["utilization"],
                        "utilization_after": cur["utilization"],
                        # Floored to whole minutes (fingerprinting risk);
                        # see _floor_to_minute_or_none docstring above.
                        "resets_at_epoch_before":
                            _floor_to_minute_or_none(prev_re),
                        "resets_at_epoch_after":
                            _floor_to_minute_or_none(cur_re),
                    })
        prev = cur
    return events


def _near_sorted(sorted_epochs: list[float], target: float, tol: float) -> bool:
    """True when any epoch in sorted_epochs lies within tol of target."""
    idx = bisect_left(sorted_epochs, target)
    if idx < len(sorted_epochs) and sorted_epochs[idx] - target <= tol:
        return True
    if idx > 0 and target - sorted_epochs[idx - 1] <= tol:
        return True
    return False


def persistent_resets(rows):
    """detect_resets minus one-poll flukes, for COST-BEARING consumers.

    A stale/out-of-order client push (a lagging machine POSTs a snapshot
    captured minutes earlier) can replay a lower utilization for one row,
    which detect_resets reads as a >=10pt drop — a fake granted reset. The
    tell: on the very next reading the meter is back near its pre-"reset"
    level, which a REAL grant makes impossible (usage restarts near zero).
    So: drop any event whose next reading recovered to at least
    RESET_RECOVERY_FRACTION of utilization_before. Proportional on purpose:
    the old fixed offset ("within RESET_DROP_PTS of before") was vacuously
    true whenever utilization_before < RESET_DROP_PTS, so a low-utilization
    grant could NEVER survive this filter. Events with no subsequent
    reading yet are kept provisionally (self-corrects next poll).

    Burn/trend consumers keep using raw detect_resets — a spurious segment
    cut there only shortens the interpolation span, while here a spurious
    event moves limit_window.start_epoch and undercounts the headline
    spend (M1).
    """
    events = detect_resets(rows)
    if not events:
        return []
    epochs = [r["fetched_epoch"] for r in rows]
    kept = []
    for e in events:
        idx = bisect_right(epochs, e["at_epoch"])
        nxt = rows[idx] if idx < len(rows) else None
        if (nxt is not None and nxt["utilization"] is not None
                and nxt["utilization"]
                >= e["utilization_before"] * RESET_RECOVERY_FRACTION):
            continue
        kept.append(e)
    return kept


_cache_tls = threading.local()


@contextmanager
def snapshot_cache(conn):
    """Per-request cache for immutable snapshot reads of limit_readings.

    Scoped strictly to ``conn`` so a single /api/rate-limits or /api/runway
    snapshot loads each bucket's readings once instead of repeating identical
    range scans across _bucket_window_start, corroborated_resets, and
    bucket_trend.
    """
    prev = getattr(_cache_tls, "state", None)
    _cache_tls.state = {
        "conn": conn,
        "rows": {},       # (bucket, until_epoch, source) -> (since_epoch, rows, epochs)
        "buckets": {},    # (since_epoch, until_epoch, source) -> list[str]
        "persistent": {}, # (bucket, since_epoch, until_epoch, source) -> list[dict]
    }
    try:
        yield
    finally:
        _cache_tls.state = prev


def cached_bucket_rows(conn, bucket, since_epoch, until_epoch, source):
    """Load ascending limit_readings for one bucket in [since_epoch, until_epoch],
    reusing a wider cached slice when called inside snapshot_cache(conn)."""
    state = getattr(_cache_tls, "state", None)
    if state is not None and state["conn"] is conn:
        ck = (bucket, until_epoch, source)
        entry = state["rows"].get(ck)
        if entry is not None:
            cached_since, cached_rows, cached_epochs = entry
            if cached_since <= since_epoch:
                if cached_since == since_epoch:
                    return cached_rows
                idx = bisect_left(cached_epochs, since_epoch)
                return cached_rows[idx:]
    cutoff = " AND fetched_epoch<=?" if until_epoch is not None else ""
    cutoff_args = (until_epoch,) if until_epoch is not None else ()
    predicate, source_args = history_source_filter(source)
    rows = conn.execute(
        "SELECT bucket, fetched_epoch, utilization, resets_at_epoch "
        "FROM limit_readings WHERE bucket=? AND fetched_epoch>=?"
        + cutoff + f" AND {predicate} ORDER BY fetched_epoch ASC",
        (bucket, since_epoch) + cutoff_args + source_args).fetchall()
    if state is not None and state["conn"] is conn:
        ck = (bucket, until_epoch, source)
        entry = state["rows"].get(ck)
        if entry is None or since_epoch < entry[0]:
            state["rows"][ck] = (since_epoch, rows, [r["fetched_epoch"] for r in rows])
    return rows


def corroborated_resets(conn, bucket, since_epoch, *, until_epoch=None,
                        source=None, own_rows=None):
    """persistent_resets for one bucket, PLUS account-level resets
    corroborated by sibling buckets.

    An account-wide grant zeroes every bucket in the same poll, but a bucket
    whose meter merely DECREASED (e.g. 9 -> 1 because usage resumed inside
    the poll gap) clears none of the per-bucket rules. When a sibling bucket
    has a persistent granted reset at time T, and this bucket's own pair
    straddling T shows any utilization decrease while its window was still
    active, that decrease inherits the sibling's event (utilization is
    monotonic within a window — a decrease coinciding with a sibling grant
    is the same account-level reset).

    Two guards keep siblings honest:
    - only sibling events whose OWN window was still active at event time
      (resets_at_epoch_before > at_epoch) corroborate — five_hour natural
      expiries routinely masquerade as persistent "resets" and must never
      cut a weekly window;
    - sibling times within RESET_JUMP_S of an own event are skipped (same
      real-world reset, already counted).

    Returns detect_resets-shaped dicts sorted by at_epoch; borrowed events
    additionally carry corroborated_by=<sibling bucket>. Full-precision
    at_epoch like detect_resets — response-shaping callers floor their own
    served copy (floor_reset_events).
    """
    # Bound raw own AND sibling history before reset/recovery inference.
    # Filtering inferred (or minute-floored) events afterwards is too late.
    cutoff = " AND fetched_epoch<=?" if until_epoch is not None else ""
    cutoff_args = (until_epoch,) if until_epoch is not None else ()
    predicate, source_args = history_source_filter(source)
    state = getattr(_cache_tls, "state", None)
    use_cache = state is not None and state["conn"] is conn

    def _rows(b):
        return cached_bucket_rows(conn, b, since_epoch, until_epoch, source)

    def _persistent(b, b_rows=None):
        if use_cache and b_rows is None:
            pk = (b, since_epoch, until_epoch, source)
            cached = state["persistent"].get(pk)
            if cached is not None:
                return cached
            res = persistent_resets(_rows(b))
            state["persistent"][pk] = res
            return res
        return persistent_resets(_rows(b) if b_rows is None else b_rows)

    if own_rows is None:
        own_rows = _rows(bucket)
        events = list(_persistent(bucket))
    else:
        events = persistent_resets(own_rows)

    if use_cache:
        bk = (since_epoch, until_epoch, source)
        all_bkts = state["buckets"].get(bk)
        if all_bkts is None:
            all_bkts = [r[0] for r in conn.execute(
                "SELECT DISTINCT bucket FROM limit_readings "
                "WHERE fetched_epoch>=?" + cutoff + f" AND {predicate}",
                (since_epoch,) + cutoff_args + source_args)]
            state["buckets"][bk] = all_bkts
        siblings = [b for b in all_bkts if b != bucket]
    else:
        siblings = [r[0] for r in conn.execute(
            "SELECT DISTINCT bucket FROM limit_readings "
            "WHERE fetched_epoch>=? AND bucket<>?" + cutoff + f" AND {predicate}",
            (since_epoch, bucket) + cutoff_args + source_args)]
    candidates = []
    for sib in siblings:
        for e in _persistent(sib):
            before = e["resets_at_epoch_before"]
            if before is not None and before > e["at_epoch"]:
                candidates.append((e["at_epoch"], sib))
    if not candidates or len(own_rows) < 2:
        events.sort(key=lambda e: e["at_epoch"])
        return events

    own_epochs = [r["fetched_epoch"] for r in own_rows]
    event_epochs = sorted(e["at_epoch"] for e in events)
    for at, sib in sorted(candidates):
        if _near_sorted(event_epochs, at, RESET_JUMP_S):
            continue
        idx = bisect_left(own_epochs, at)
        if 0 < idx < len(own_rows):
            prev = own_rows[idx - 1]
            cur = own_rows[idx]
            prev_re = prev["resets_at_epoch"]
            if (prev_re is not None and prev_re > cur["fetched_epoch"]
                    and cur["utilization"] is not None
                    and prev["utilization"] is not None
                    and cur["utilization"] < prev["utilization"]):
                events.append({
                    "bucket": bucket,
                    "at_epoch": cur["fetched_epoch"],
                    "utilization_before": prev["utilization"],
                    "utilization_after": cur["utilization"],
                    "resets_at_epoch_before":
                        _floor_to_minute_or_none(prev_re),
                    "resets_at_epoch_after": _floor_to_minute_or_none(
                        cur["resets_at_epoch"]),
                    "corroborated_by": sib,
                })
                insort(event_epochs, cur["fetched_epoch"])
    events.sort(key=lambda e: e["at_epoch"])
    return events


def prune_limit_readings(conn, now_epoch=None):
    """Delete readings older than RETENTION_DAYS. Returns rows deleted."""
    now = time.time() if now_epoch is None else now_epoch
    with write_txn(conn) as conn:
        cur = conn.execute(
            "DELETE FROM limit_readings WHERE fetched_epoch < ?",
            (now - RETENTION_DAYS * 86400,))
    if cur.rowcount:
        log("pruned %d readings older than %dd", cur.rowcount, RETENTION_DAYS)
    return cur.rowcount


@router.get("/api/limit-history",
            dependencies=[Depends(require_dashboard_auth)])
def limit_history(bucket: str = Query(...),
                  hours: int = Query(default=HOURS_DEFAULT),
                  scope: Optional[str] = Query(default=None)):
    """Utilization history + derived reset events for one bucket.

    Personal-Max data only: enterprise scope or an enterprise-locked
    instance gets a neutral 404 — mirroring how /api/rate-limits simply
    omits the oauth block, a 404 avoids advertising the feature at all.
    """
    import sys
    cfg = sys.modules["app.config"]  # fresh read — importlib.reload safety
    if cfg.LOCKED_SCOPE == "enterprise":
        raise HTTPException(status_code=404, detail="not found")
    try:
        effective = cfg.resolve_scope(scope)
    except cfg.InvalidScope:
        raise HTTPException(status_code=400, detail="invalid scope")
    except cfg.ScopeLocked:
        raise HTTPException(status_code=404, detail="not found")
    if effective == "enterprise":
        raise HTTPException(status_code=404, detail="not found")

    # fullmatch (not match): '$' matches before a trailing newline, so
    # .match with a '$'-anchored pattern would let 'seven_day\n' through.
    if not _BUCKET_RE.fullmatch(bucket or ""):
        raise HTTPException(status_code=400, detail="invalid bucket")
    hours = max(1, min(HOURS_MAX, hours))  # clamp, never error

    now = time.time()
    since = now - hours * 3600
    with read_conn(snapshot=True) as conn:
        source = active_history_source(conn)
        predicate, params = history_source_filter(source)
        rows = conn.execute(
            "SELECT bucket, fetched_epoch, utilization, resets_at, "
            "resets_at_epoch FROM limit_readings "
            "WHERE bucket=? AND fetched_epoch>=? AND fetched_epoch<=? "
            f"AND {predicate} ORDER BY fetched_epoch ASC",
            (bucket, since, now) + params).fetchall()
        resets = floor_reset_events(_resets_with_corroboration(
            conn, bucket, since, rows, until_epoch=now, source=source))
    return {
        "bucket": bucket,
        "readings": [
            {
                "t": r["fetched_epoch"],
                "pct": r["utilization"],
                # raw in storage, minute-scrubbed (fail-closed) at this boundary
                "resets_at": _scrub_to_minute_or_none(r["resets_at"]),
            }
            for r in rows
        ],
        # Minute-floored like every other epoch field this endpoint emits
        # (resets_at above, resets_at_epoch_before/after inside each event) —
        # detect_resets itself stays full-precision (Fix 2). Corroborated
        # sibling events are merged in (skipping any within RESET_JUMP_S of
        # a raw event — same real-world reset) so the chart's markers agree
        # with the dollar-window anchors in /api/rate-limits.
        "resets": resets,
    }


def _resets_with_corroboration(conn, bucket, since, rows, *, until_epoch=None, source=None):
    """Raw detect_resets events for the served window, plus
    corroborated-only events (borrowed from sibling buckets) that no raw
    event already covers. Sorted by at_epoch, full precision."""
    raw = detect_resets(rows)
    raw_epochs = sorted(r["at_epoch"] for r in raw)
    extras = [
        e for e in corroborated_resets(conn, bucket, since,
                                       until_epoch=until_epoch, source=source,
                                       own_rows=rows)
        if e.get("corroborated_by")
        and not _near_sorted(raw_epochs, e["at_epoch"], RESET_JUMP_S)
    ]
    return sorted(raw + extras, key=lambda e: e["at_epoch"])
