"""Scoped provider history. Detect resets before removing sub-minute offsets."""

import re
import time

from fastapi import APIRouter, Depends, HTTPException, Query

from .api import _resolve_scope
from .auth import require_dashboard_auth
from .db import read_conn
from .limit_readings import HOURS_DEFAULT, HOURS_MAX, floor_reset_events
from .provider_history import history_rows, previous_reading
from .provider_series import history_series, provider_resets
from .provider_usage import is_five_hour_stream
from .providers import ANTIGRAVITY_PROVIDERS, REPORTABLE_SNAPSHOT_PROVIDERS

router = APIRouter()
_PROVIDERS = set(REPORTABLE_SNAPSHOT_PROVIDERS) | set(ANTIGRAVITY_PROVIDERS)
_PROVIDER = re.compile(r"[a-z0-9-]{1,64}")
_BUCKET = re.compile(r"[a-z0-9_-]{1,64}")


@router.get("/api/provider-limit-history", dependencies=[Depends(require_dashboard_auth)])
def provider_limit_history(provider: str, bucket: str, scope: str | None = None,
                           hours: int = Query(default=HOURS_DEFAULT)):
    effective = _resolve_scope(scope)
    if not _PROVIDER.fullmatch(provider) or provider not in _PROVIDERS:
        raise HTTPException(status_code=400, detail="invalid provider")
    if not _BUCKET.fullmatch(bucket):
        raise HTTPException(status_code=400, detail="invalid bucket")
    if provider in ANTIGRAVITY_PROVIDERS and effective != "personal":
        raise HTTPException(status_code=404, detail="not found")
    hours = max(1, min(HOURS_MAX, hours))
    now = time.time()
    key = effective, provider, bucket
    since = now - hours * 3600
    with read_conn(snapshot=True) as conn:
        early_only = is_five_hour_stream(conn, *key)
        rows = history_rows(conn, key, since, now)
        previous = previous_reading(conn, key, since) if rows and hours < HOURS_MAX else None
    # Use one earlier poll to detect the first in-range reset, not as a
    # chart point. Respect retention even before the next daily sweep.
    use_previous = previous and previous["fetched_epoch"] >= now - HOURS_MAX * 3600
    # The sampler needs both sides of routine expiries to retain window peaks,
    # even when the chart only marks early resets.
    all_resets = provider_resets([previous, *rows] if use_previous else rows, early_only=False)
    resets = [e for e in all_resets if e["early"]] if early_only else all_resets
    return {
        "scope": effective, "provider": provider, "bucket": bucket, "hours": hours,
        "early_only": early_only,
        "series": history_series(rows, all_resets),
        "resets": floor_reset_events(resets),
        "summary": {
            "count": len(rows), "reset_count": len(resets),
            "latest_pct": rows[-1]["utilization"] if rows else None,
            "peak_pct": max((r["utilization"] for r in rows), default=None),
        },
    }
