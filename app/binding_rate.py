"""Dollars per limit point of the binding long window (any subscription plan). No routes.

/api/now turns a session's burn ($/h) into the share of the binding window
it eats per hour (points/h = $/h / $/point). $/point here is the simple
ratio "API-equivalent spend in the current window / percent used", the same
inputs /api/rate-limits and /api/provider-usage show as window cost and pct.
It needs a scan of up to 7 days of events (about 0.5 s on the production
copy), so it is served from a background cache: /api/now never waits for it,
and reports null until the first build lands.

Binding window: the hero window of /api/runway (runway_rules.binding), so
the share and the hero's burn rate are points of one window. When that
window is a Claude 7-day window, the rate comes from Claude OAuth plus
anthropic_only event cost. When a non-Claude subscription window (Codex,
OpenCode Go, Google AI Ultra, etc.) binds and carries a finite positive
usd_per_point, that rate is returned with its provider id. Only personal
scope has subscription quota windows.
"""
import json
import math
import sys
import time

from .bg_cache import BackgroundCache
from .cost_windows import compute_window_cost_by_model
from .db import read_conn
from .limit_windows import _bucket_window_start, _iso_to_epoch
from .quota_freshness import MAX_OBSERVATION_AGE_S
from .usage_buckets import normalize_usage_buckets
from .usage_pace import MIN_USED_PCT, WEEK_S

# A rate is stable for minutes; the window cost moves a few dollars per
# minute against thousands, so two minutes of age is invisible.
# wait_s=0: the build takes ~0.5 s on production, so waiting a little
# never helps and only slows the 5 s poll; the next poll has the value.
_CACHE = BackgroundCache(ttl=120, wait_s=0.0)


def binding_rate(scope: str, now: float | None = None,
                 wait_s: float | None = None) -> dict | None:
    """{"bucket", "provider", "usd_per_point"} or None (not ready, not applicable)."""
    return _CACHE.get(scope, lambda: build_binding_rate(scope, now), wait_s)


def build_binding_rate(scope: str, now: float | None = None) -> dict | None:
    now = time.time() if now is None else now
    if scope != "personal" or sys.modules["app.config"].LOCKED_SCOPE == "enterprise":
        return None
    with read_conn(snapshot=True) as conn:
        raw_costs: dict = {}
        runway = _runway_snapshot(scope, conn, raw_costs, now)
        hero = runway.get("binding") or ""
        provider, _, key = hero.partition(":")
        if provider == "claude" and (key == "seven_day" or key.startswith("scoped:")):
            return _claude_binding_rate(conn, scope, key, now, raw_costs=raw_costs)
        return _provider_binding_rate(runway, hero, now)


def _runway_snapshot(scope: str, conn, raw_costs: dict | None = None,
                     now: float | None = None) -> dict:
    from .runway import build_runway  # runway imports the api module
    return build_runway(scope, conn, now=now, _raw_claude_costs=raw_costs)


def _claude_binding_rate(conn, scope: str, hero_key: str, now: float,
                         *, raw_costs: dict | None = None) -> dict | None:
    stored = _oauth_row(conn)
    if stored is None:
        return None
    observed = stored.get("observed_at_epoch")
    if not isinstance(observed, (int, float)) or now - observed > MAX_OBSERVATION_AGE_S:
        return None
    source = stored.get("source")
    cached = (raw_costs or {}).get(hero_key)
    if cached is not None and cached[1] == observed:
        cost = cached[0]
        pct = _binding_bucket_pct(stored.get("data") or {}, observed, now, hero_key)
        if pct is None or cost <= 0:
            return None
        return {"bucket": hero_key, "provider": "claude", "usd_per_point": cost / pct}
    best = _binding_bucket(conn, stored.get("data") or {}, observed,
                           source, now, hero_key)
    if best is None:
        return None
    key, pct, start = best
    by_model = compute_window_cost_by_model(conn, start, observed, scope=scope,
                                            anthropic_only=True)
    cost = sum(v for name, v in by_model.items() if _counts_for(key, name))
    if cost <= 0:
        return None                     # no evidence: a 0 rate would divide
    return {"bucket": key, "provider": "claude", "usd_per_point": cost / pct}


def _binding_bucket_pct(usage, observed, now, hero_key):
    """Return utilization pct for hero_key when valid and non-expired, else None."""
    if hero_key is None:
        return None
    for b in normalize_usage_buckets(usage):
        if b["key"] != hero_key:
            continue
        pct = b["utilization"]
        reset = _iso_to_epoch(b["resets_at"])
        if reset is None or reset <= max(observed, now) or pct < MIN_USED_PCT:
            return None
        return pct
    return None


def _provider_binding_rate(runway: dict, hero: str, now: float) -> dict | None:
    """$/point for a non-Claude subscription window when it is the hero."""
    if not hero:
        return None
    win = next((w for w in runway.get("windows") or () if w.get("id") == hero), None)
    if not win or win.get("stale") or win.get("kind") != "long":
        return None
    provider = win.get("provider")
    if not provider or provider == "claude":
        return None
    resets_at = win.get("resets_at")
    if isinstance(resets_at, (int, float)) and resets_at <= now:
        return None
    rate = win.get("usd_per_point")
    if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        return None
    return {"bucket": hero, "provider": provider, "usd_per_point": float(rate)}


def _oauth_row(conn) -> dict | None:
    row = conn.execute("SELECT value FROM meta WHERE key='oauth_usage'").fetchone()
    if not row:
        return None
    try:
        stored = json.loads(row["value"])
    except (TypeError, ValueError):
        return None
    return stored if isinstance(stored, dict) else None


def _binding_bucket(conn, usage, observed, source, now, hero_key):
    """(key, pct, window_start) of the hero window, or None.

    A window that has reset since the observation no longer binds."""
    if hero_key is None:
        return None
    for b in normalize_usage_buckets(usage):
        if b["key"] != hero_key:
            continue
        pct = b["utilization"]
        reset = _iso_to_epoch(b["resets_at"])
        if reset is None or reset <= max(observed, now) or pct < MIN_USED_PCT:
            return None
        start = _bucket_window_start(conn, hero_key, reset, WEEK_S, observed, source=source)
        return hero_key, pct, start
    return None


def _counts_for(key: str, display_model: str) -> bool:
    """A scoped window governs one model family; same stem rule as
    /api/rate-limits (scoped:opus_4_8 matches every 'Opus' display name)."""
    if key == "seven_day":
        return True
    family = key.split(":", 1)[1].split("_")[0].lower()
    return bool(family) and family in display_model.lower()
