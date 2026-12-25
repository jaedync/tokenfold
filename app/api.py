"""GET /api/stats — returns dashboard JSON blob.
GET /api/rate-limits — returns scope-filtered weekly spend (rolling 7-day window).
Personal scope additionally returns oauth gauge fields when available.
"""

import json
import math
import time
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from .aggregator import build_dashboard_data, get_cache_version
from .auth import require_dashboard_auth
from .config import IDLE_THRESHOLD_S
from .cost_windows import (compute_window_cost, compute_window_cost_by_model,
                           compute_window_cost_by_model_buckets)
from .db import read_conn
from .event_dedupe import counts_as_activity
from .usage_buckets import normalize_usage_buckets
from .quota_freshness import (fresh_observation, quota_window_state,
                              quota_window_valid)
# Imported by name (not module-qualified) so tests can patch
# app.api._bucket_window_start for this route alone.
from .usage_pace import FIVE_HOUR_S, WEEK_S, tight_epoch, usage_pace
from .limit_windows import (_bucket_window_start, _iso_to_epoch,
                            _scrub_to_minute_or_none)


def _has_main_activity_index(conn) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='index' "
        "AND name='idx_events_main_activity_ts'"
    ).fetchone() is not None


def _active_seconds(conn, pred, start, end):
    """Sum intra-session gaps below IDLE_THRESHOLD_S over [start, end) for the
    given scope predicate. Shared by the rolling-7d week_active_s and the
    limit-window active_s so both windows accumulate active time identically.

    Pinned to idx_events_main_activity_ts(ts_epoch, session_id) when present
    with ORDER BY ts_epoch so SQLite range-scans only [start, end) without
    skip-scanning all historical sessions or allocating a TEMP B-TREE.
    """
    hint = "INDEXED BY idx_events_main_activity_ts " if _has_main_activity_index(conn) else ""
    total = 0.0
    last_ts: dict[str, float] = {}
    for e in conn.execute(
        "SELECT session_id, ts_epoch "
        f"FROM events {hint}"
        "WHERE ts_epoch>=? AND ts_epoch<? "
        "AND type IN ('user','assistant') "
        "AND is_sidechain=0 AND agent_id IS NULL "
        f"AND {pred} "
        f"AND {counts_as_activity()} "
        "ORDER BY ts_epoch",
        (start, end),
    ):
        sid = e["session_id"]
        ts = e["ts_epoch"]
        prev = last_ts.get(sid)
        if prev is not None:
            gap = ts - prev
            if 0 < gap < IDLE_THRESHOLD_S:
                total += gap
        last_ts[sid] = ts
    return total


def _resolve_scope(requested):
    """Resolve scope, reading exception classes fresh from app.config each call.

    This guards against importlib.reload(app.config) invalidating the class
    references captured at module import time — reload creates new class objects
    so 'except InvalidScope' would fail to catch the freshly-raised exception.
    By importing from sys.modules['app.config'] at call time we always compare
    the same class objects that resolve_scope raises.
    """
    import sys
    cfg = sys.modules["app.config"]
    try:
        return cfg.resolve_scope(requested)
    except cfg.InvalidScope:
        raise HTTPException(status_code=400, detail=f"invalid scope: {requested!r}")
    except cfg.ScopeLocked:
        raise HTTPException(status_code=403, detail=f"instance is locked to scope {cfg.LOCKED_SCOPE!r}")


router = APIRouter()


@router.get("/api/stats/version", dependencies=[Depends(require_dashboard_auth)])
async def stats_version():
    return {"version": get_cache_version()}


@router.get("/api/stats", dependencies=[Depends(require_dashboard_auth)])
def stats(scope: Optional[str] = Query(default=None)):
    effective = _resolve_scope(scope)
    data = build_dashboard_data(effective)
    return JSONResponse(content=data)


def _bucket_pace(key, pct, resets_at, now, conn=None, observed=None, source=None,
                 start_cache=None):
    """The shared pace block for one Claude bucket (None when not applicable).

    With a connection, pace runs from the latest granted reset (the same start
    the spend windows use), so a grant does not dilute the average over usage
    it voided. A failed lookup falls back to the nominal window: it must never
    cost the gauge its pace.
    """
    window_s = FIVE_HOUR_S if key == "five_hour" else WEEK_S
    resets_epoch = _iso_to_epoch(resets_at)
    start = None
    if conn is not None and resets_epoch is not None:
        floored_reset = (resets_epoch // 60) * 60.0
        cache_key = (key, floored_reset, window_s, observed, source)
        if start_cache is not None and cache_key in start_cache:
            start = start_cache[cache_key]
        else:
            try:
                start = _bucket_window_start(conn, key, resets_epoch, window_s,
                                             observed, source=source)
                if start_cache is not None:
                    start_cache[cache_key] = start
            except Exception as e:
                print(f"[rate-limits] pace window start for {key} failed: {e}",
                      flush=True)
    return usage_pace(pct, resets_epoch, window_s, now, window_start_epoch=start)


def _resolve_observed_epoch(observed_at_epoch, updated_at):
    if _valid_epoch(observed_at_epoch):
        return observed_at_epoch
    if updated_at:
        try:
            parsed = datetime.fromisoformat(
                updated_at.replace("Z", "+00:00")
            ).timestamp()
            if _valid_epoch(parsed):
                return parsed
        except (ValueError, TypeError):
            pass
    return None


def _oauth_snapshot(usage, updated_at, source=None, observed_at_epoch=None,
                    now=None, conn=None, start_cache=None):
    """Shared quota-only shape for first paint and enriched responses.

    conn (optional) lets pace measure from a granted reset; see _bucket_pace.
    Every bucket carries one canonical window_valid / window_state derived from
    quota_window_state so expired percentages are never paired with omitted
    window blocks.
    """
    now = time.time() if now is None else now
    observed = _resolve_observed_epoch(observed_at_epoch, updated_at)
    extra = usage.get("extra_usage") or {}

    # Normalize ONCE (limits[] primary, legacy dicts fallback):
    # the main weekly/5h gauges AND the buckets list all read the
    # merged view, so a limits[]-only payload (legacy dicts
    # nulled, as prod already does per-model) still populates
    # every gauge. resets_at leaves the normalizer RAW — scrub
    # (fail-closed) at this boundary.
    normalized = normalize_usage_buckets(usage)
    by_key = {b["key"]: b for b in normalized}
    seven_day = by_key.get("seven_day") or {}
    five_hour = by_key.get("five_hour") or {}

    buckets = []
    bucket_by_key = {}
    for b in normalized:
        resets_at = _scrub_to_minute_or_none(b["resets_at"])
        # Evaluate window validity on the same minute-scrubbed resets_at that
        # _bucket_pace and /api/runway observe so read surfaces never disagree.
        resets_epoch = _iso_to_epoch(resets_at)
        duration = FIVE_HOUR_S if b["key"] == "five_hour" else WEEK_S
        state = quota_window_state(observed, now, resets_epoch, duration)
        valid = state == "valid"
        # An idle 5-hour window has no reset: its fresh percent is still true.
        idle = resets_epoch is None and fresh_observation(observed, now)
        pct = b["utilization"] if state in ("valid", "stale") or idle else None
        pace = (_bucket_pace(b["key"], pct, resets_at, now,
                             conn, observed, source, start_cache=start_cache)
                if valid else None)
        entry = {
            "key": b["key"],
            "label": b["label"],
            "pct": pct,
            "resets_at": resets_at,
            "window_valid": valid,
            "window_state": state,
            # One pace rule (app/usage_pace.py) for every valid gauge.
            "pace": pace,
        }
        buckets.append(entry)
        bucket_by_key[b["key"]] = entry

    sd_entry = bucket_by_key.get("seven_day")
    fh_entry = bucket_by_key.get("five_hour")
    oauth = {
        "weekly_pct": sd_entry["pct"] if sd_entry is not None else 0,
        "weekly_resets_at":
            _scrub_to_minute_or_none(seven_day.get("resets_at")) or "",
        "weekly_window_valid": sd_entry["window_valid"] if sd_entry is not None else False,
        "weekly_window_state": sd_entry["window_state"] if sd_entry is not None else "invalid",
        "five_hour_pct": fh_entry["pct"] if fh_entry is not None else 0,
        "five_hour_resets_at":
            _scrub_to_minute_or_none(five_hour.get("resets_at")) or "",
        "five_hour_window_valid": fh_entry["window_valid"] if fh_entry is not None else False,
        "five_hour_window_state": fh_entry["window_state"] if fh_entry is not None else "invalid",
        "buckets": buckets,
        "weekly_pace": sd_entry["pace"] if sd_entry is not None else None,
        "five_hour_pace": fh_entry["pace"] if fh_entry is not None else None,
        "extra_usage": {
            "enabled": extra.get("is_enabled", False),
            "monthly_limit_cents": extra.get("monthly_limit"),
            "used_cents": extra.get("used_credits"),
            "pct": extra.get("utilization"),
        } if extra else None,
        "updated_at": updated_at,
    }
    if source:
        oauth["source"] = source
    if observed is not None:
        oauth["updated_at_epoch"] = observed
    return oauth, by_key


def _valid_epoch(value):
    return (isinstance(value, (float, int)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


@router.get("/api/rate-limit-snapshots", dependencies=[Depends(require_dashboard_auth)])
def rate_limit_snapshots(scope: Optional[str] = Query(default=None)):
    """Quota-only first paint: meta reads, never transcript scans or network I/O."""
    effective = _resolve_scope(scope)
    from .provider_usage import provider_usage_block
    import sys
    with read_conn() as conn:
        budget = {"providers": provider_usage_block(
            effective, conn=conn, include_costs=False)}
        if effective == "personal" and sys.modules["app.config"].LOCKED_SCOPE != "enterprise":
            row = conn.execute("SELECT value FROM meta WHERE key='oauth_usage'").fetchone()
            if row:
                try:
                    stored = json.loads(row["value"])
                    budget["oauth"], _ = _oauth_snapshot(
                        stored.get("data", {}), stored.get("updated_at", ""), stored.get("source"),
                        stored.get("observed_at_epoch"), now=time.time(), conn=conn)
                except (ValueError, KeyError, TypeError):
                    pass
        return JSONResponse(content={"weekly_budget": budget})


@router.get("/api/rate-limits", dependencies=[Depends(require_dashboard_auth)])
async def rate_limits(scope: Optional[str] = Query(default=None)):
    """Scope-filtered quota gauges enriched with window spend and pacing."""
    effective = _resolve_scope(scope)
    return await run_in_threadpool(_rate_limits_response, effective)


def _rate_limits_response(scope):
    # One snapshot: trends read history up to the meta observation time.
    with read_conn(snapshot=True) as conn:
        return _build_rate_limits(scope, conn)


def _build_rate_limits(scope, conn):
    """The /api/rate-limits response; see _rate_limits_payload."""
    return JSONResponse(content=_rate_limits_payload(scope, conn))


def _rate_limits_payload(scope, conn, *, lean=False, now=None, _raw_claude_costs=None):
    """Return scope-filtered weekly spend over a rolling 7-day window.

    lean=True (the /api/runway input) skips the rolling-7d chart inputs
    (week_cost, week_active_s, hourly_costs), limit_window.active_s and the
    providers' month_cost. Each is a scan of a week or a month of events
    that the runway does not show; everything else is the same build.

    Defaults to enterprise scope. Pass ?scope=personal for personal view.

    OAuth gauge contract (scope-gated):
    - personal scope on a non-enterprise-locked instance, with an oauth_usage
      meta row present -> weekly_budget.oauth carries the Max-subscription
      gauge fields (weekly_pct, five_hour_pct, extra_usage, ...) plus
      'buckets': the normalized bucket list from usage_buckets (limits[]
      primary, legacy dicts fallback) as [{key, label, pct, resets_at}] —
      per-model limits appear as 'scoped:<model>' keys. The main
      weekly/five_hour gauge fields derive from the SAME merged buckets, so
      a limits[]-only payload (legacy dicts nulled) still populates them.
    - enterprise scope, enterprise-locked instance, or no meta row -> the
      'oauth' key is NEVER present (compliance-facing invariant).
    - personal scope may include 'providers' with fresh Codex/OpenCode Go
      windows and actual observed OpenCode Zen API-equivalent spend. Missing
      or stale feeds are omitted.

    Monthly budget contract (scope-gated, opposite direction):
    - enterprise scope, with a budget set via /api/enterprise-budget ->
      weekly_budget.monthly_budget carries the pacing block (see
      app/monthly_budget.py). No budget set -> key omitted entirely.
    - personal scope -> the 'monthly_budget' key is NEVER present, even if
      a budget is set (compliance-facing invariant).
    """
    effective = _resolve_scope(scope)
    import sys
    pred = sys.modules["app.config"].scope_predicate(effective)
    now = time.time() if now is None else now
    week_start_epoch = now - 7 * 24 * 3600
    window_end = now
    weekly_budget = {"updated_at_epoch": now} if lean else {
        "source": "events",
        "window": "rolling_7d",
        **_rolling_week(conn, effective, pred, week_start_epoch, window_end),
        "updated_at_epoch": now,
    }
    _attach_quota_blocks(weekly_budget, effective, pred, conn, now, lean,
                         _raw_claude_costs=_raw_claude_costs)
    return {"weekly_budget": weekly_budget}


def _rolling_week(conn, effective, pred, week_start_epoch, window_end):
    """week_cost, week_active_s and hourly_costs over the rolling 7 days.

    One bucketed cost query returns both the hourly breakdown and the weekly
    total (Anthropic-only: Codex/OpenCode gauges live in providers).
    """
    buckets = compute_window_cost_by_model_buckets(
        conn, week_start_epoch, window_end, 3600,
        scope=effective, anthropic_only=True,
    )
    week_cost = 0.0
    hourly_costs = []
    for h_idx in sorted(buckets):
        h_total = sum(buckets[h_idx].values())
        week_cost += h_total
        if h_total > 0:
            hourly_costs.append({"h": h_idx, "c": round(h_total, 4)})

    # Active time: sum gaps within rolling window (shared with limit_window).
    week_active_s = _active_seconds(conn, pred, week_start_epoch, window_end)

    return {
        "week_cost": round(week_cost, 2),
        "week_active_s": round(week_active_s),
        "hourly_costs": hourly_costs,
    }


def _attach_quota_blocks(weekly_budget, effective, pred, conn, now, lean,
                         *, _raw_claude_costs=None):
    """Add monthly_budget, oauth and providers to weekly_budget in place
    (the dict is built and owned by _rate_limits_payload alone)."""

    # ── Enterprise-scope monthly $ budget pacing block ─────────────────────
    # Only attached when this is an enterprise request AND a budget is set
    # (monthly_budget_block returns None otherwise). Never attached for
    # personal scope — mirrors the oauth gating below in the opposite
    # direction (compliance-facing invariant on both sides).
    if effective == "enterprise":
        from .monthly_budget import monthly_budget_block
        block = monthly_budget_block(conn, now)
        if block is not None:
            weekly_budget["monthly_budget"] = block

    # ── Personal-scope OAuth gauge fields ──────────────────────────────────
    # Only attach when this is a personal request on an instance that is NOT
    # enterprise-locked.  Enterprise scope (or locked instance): NO oauth key.
    import sys
    _cfg = sys.modules["app.config"]
    if effective == "personal" and _cfg.LOCKED_SCOPE != "enterprise":
        oauth_row = conn.execute(
            "SELECT value FROM meta WHERE key='oauth_usage'"
        ).fetchone()
        if oauth_row:
            try:
                from .limit_readings import snapshot_cache
                stored = json.loads(oauth_row["value"])
                usage = stored.get("data", {})
                updated_at = stored.get("updated_at", "")

                with snapshot_cache(conn):
                    start_cache: dict = {}
                    oauth_block, by_key = _oauth_snapshot(
                        usage, updated_at, stored.get("source"),
                        stored.get("observed_at_epoch"),
                        now=now, conn=conn, start_cache=start_cache,
                    )
                    observed = oauth_block.get("updated_at_epoch")
                    history_source = stored.get("source")
                    seven_day = by_key.get("seven_day") or {}
                    five_hour = by_key.get("five_hour") or {}
                    buckets = oauth_block["buckets"]
                    valid_by_key = {b["key"]: b["window_valid"] for b in buckets}

                    def _window_start(bkey, resets_epoch, window_s):
                        floored_reset = (resets_epoch // 60) * 60.0
                        ck = (bkey, floored_reset, window_s, observed, history_source)
                        if ck not in start_cache:
                            start_cache[ck] = _bucket_window_start(
                                conn, bkey, resets_epoch, window_s, observed,
                                source=history_source,
                            )
                        return start_cache[ck]

                    # Memoize per-model window cost by (start, end): seven_day,
                    # five_hour (after a reset), and scoped:* buckets often share
                    # the same window and otherwise repeat identical 7-day scans.
                    window_cost_cache: dict[tuple[float, float], dict] = {}

                    def _window_cost_by_model(start, end):
                        ck = (start, end)
                        if ck not in window_cost_cache:
                            window_cost_cache[ck] = compute_window_cost_by_model(
                                conn, start, end, scope=effective,
                                anthropic_only=True,
                            )
                        return window_cost_cache[ck]

                    # Sub-window burn / ETA / pace / series per bucket (D2).
                    try:
                        from .limit_trends import bucket_trend, distinct_buckets
                        present = (distinct_buckets(conn, observed, source=history_source)
                                   if observed is not None else [])
                        if present:
                            trends = {}
                            for key in present:
                                reset = _iso_to_epoch((by_key.get(key) or {}).get("resets_at"))
                                duration = 5 * 3600 if key == "five_hour" else 7 * 86400
                                is_valid = valid_by_key.get(
                                    key,
                                    quota_window_valid(observed, now, reset, (reset or 0) - duration),
                                )
                                if is_valid:
                                    trends[key] = bucket_trend(conn, key, observed,
                                                               source=history_source)
                                    pace = next((b["pace"] for b in buckets
                                                 if b["key"] == key), None)
                                    trends[key]["tight_epoch"] = tight_epoch(
                                        pace and pace["pace_state"],
                                        trends[key]["eta_100_epoch"], reset)
                            if trends:
                                oauth_block["trend"] = trends
                    except Exception as e:
                        print(f"[rate-limits] trend computation failed: {e}",
                              flush=True)

                    # Consistent "budget left" inputs (D5).
                    try:
                        weekly_resets_epoch = _iso_to_epoch(
                            seven_day.get("resets_at"))
                        if valid_by_key.get("seven_day"):
                            lw_start = _window_start("seven_day", weekly_resets_epoch, 7 * 86400)
                            lw_raw_cost = sum(_window_cost_by_model(lw_start, observed).values())
                            if _raw_claude_costs is not None:
                                _raw_claude_costs["seven_day"] = (lw_raw_cost, observed)
                            oauth_block["limit_window"] = {
                                "start_epoch": lw_start,
                                "observed_at_epoch": observed,
                                "end_epoch": observed,
                                "cost": round(lw_raw_cost, 2),
                                **({} if lean else {"active_s": round(
                                    _active_seconds(conn, pred, lw_start, observed))}),
                            }
                    except Exception as e:
                        print(f"[rate-limits] limit_window computation failed: "
                              f"{e}", flush=True)

                    # Same window-anchored spend for the 5-hour gauge.
                    try:
                        fh_resets_epoch = _iso_to_epoch(
                            five_hour.get("resets_at"))
                        if valid_by_key.get("five_hour"):
                            fh_start = _window_start("five_hour", fh_resets_epoch, 5 * 3600)
                            fh_raw_cost = sum(_window_cost_by_model(fh_start, observed).values())
                            oauth_block["five_hour_window"] = {
                                "start_epoch": fh_start,
                                "observed_at_epoch": observed,
                                "end_epoch": observed,
                                "cost": round(fh_raw_cost, 2),
                            }
                    except Exception as e:
                        print(f"[rate-limits] five_hour_window computation "
                              f"failed: {e}", flush=True)

                    # Per-model dollar windows for scoped:* buckets.
                    for bkt in buckets:
                        bkt_key = bkt.get("key") or ""
                        if not bkt_key.startswith("scoped:"):
                            continue
                        try:
                            if not bkt.get("window_valid"):
                                continue
                            sb_resets_epoch = _iso_to_epoch(by_key[bkt_key].get("resets_at"))
                            sb_start = _window_start(bkt_key, sb_resets_epoch, 7 * 86400)
                            family = bkt_key.split(":", 1)[1].split("_")[0].lower()
                            if not family:
                                continue
                            sb_by_model = _window_cost_by_model(sb_start, observed)
                            sb_raw_cost = sum(
                                v for k, v in sb_by_model.items()
                                if family in k.lower())
                            if _raw_claude_costs is not None:
                                _raw_claude_costs[bkt_key] = (sb_raw_cost, observed)
                            bkt["window_cost"] = round(sb_raw_cost, 2)
                            bkt["window_start_epoch"] = sb_start
                            bkt["window_end_epoch"] = observed
                        except Exception as e:
                            print(f"[rate-limits] scoped window cost failed "
                                  f"for {bkt_key}: {e}", flush=True)

                    weekly_budget["oauth"] = oauth_block
            except (ValueError, KeyError, TypeError):
                pass  # malformed row — no oauth key

    # Pi's dotfleet extension reports Codex/OpenCode subscription windows
    # independently of transcript ingest, keyed by the reporting machine's
    # account class. Each scope sees only its own snapshots, so this block is
    # attached for both scopes and is empty (omitted) when nothing of that
    # class has reported.
    try:
        from .provider_usage import provider_usage_block
        providers = provider_usage_block(effective, now, conn=conn,
                                         include_month_cost=not lean)
        if providers:
            weekly_budget["providers"] = providers
    except Exception as e:
        print(f"[rate-limits] provider usage failed: {e}", flush=True)
