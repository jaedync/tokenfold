"""Shared cost accounting for bounded event windows.

Deduplicates streaming-API token repeats by taking MAX() per request_id,
then sums costs across models using pricing.compute_cost().
"""

import sqlite3

from .config import DEFAULT_SCOPE, scope_predicate
from .event_dedupe import canonical_assistant_predicate
from .pricing import (REPORTED_COST_SUM_SQL, compute_cost,
                      display_model_for_row, effective_geo, era_boundaries,
                      reported_cost)

# Claude-subscription spend only. Legacy Claude rows can have no provider.
# Pi rows must come from Anthropic. Antigravity has its own limits.
ANTHROPIC_ONLY_SQL = (
    " (source_client != 'antigravity' AND "
    "(source_client != 'pi-agent' OR LOWER(provider) = 'anthropic')) "
)


def compute_window_cost(
    conn: sqlite3.Connection,
    start_epoch: float,
    end_epoch: float,
    scope: str = DEFAULT_SCOPE,
    anthropic_only: bool = False,
) -> float:
    """Sum assistant-event cost over [start_epoch, end_epoch) for the given scope.

    Thin wrapper over compute_window_cost_by_model — one query, identical
    dedupe/era/geo semantics; this just collapses the per-model split.

    Pass anthropic_only=True for Claude subscription gauges so Codex,
    OpenCode, OpenRouter, and other Pi provider rows never inflate the
    Claude limit-window spend. Matches ONLY Claude Code CLI rows
    (source_client='claude-code') and Pi rows that genuinely used Anthropic
    (provider='anthropic').

    Returns 0.0 if the window is empty. Does not round — callers round
    to their preferred precision.
    """
    return sum(compute_window_cost_by_model(
        conn, start_epoch, end_epoch, scope, anthropic_only=anthropic_only).values())


def compute_window_cost_pair(
    conn: sqlite3.Connection,
    start_epoch: float,
    end_epoch: float,
    scope: str = DEFAULT_SCOPE,
) -> tuple[float, float]:
    """Return (all_providers_cost, anthropic_only_cost) over [start_epoch, end_epoch)
    in a single SQL scan. Matches calling compute_window_cost(..., anthropic_only=False)
    and compute_window_cost(..., anthropic_only=True) separately."""
    total = 0.0
    anth = 0.0
    for _, _, cost, is_anth in _priced_groups_detailed(
        conn, start_epoch, end_epoch, scope, False, None
    ):
        total += cost
        if is_anth:
            anth += cost
    return total, anth


def compute_window_cost_by_model(
    conn: sqlite3.Connection,
    start_epoch: float,
    end_epoch: float,
    scope: str = DEFAULT_SCOPE,
    anthropic_only: bool = False,
) -> dict:
    """Per-display-model cost over [start_epoch, end_epoch) for the given scope.

    Streaming API chunks repeat token counts on every message; we dedupe
    with MAX(tokens) per (model, request_id), then sum costs per model.
    Synthetic events and rows missing model/request_id are excluded.

    Defaults to enterprise scope (fail-closed for /api/ha and HA integrations).
    Pass scope='personal' for the personal usage view. Pass
    anthropic_only=True to count only Claude Code CLI rows and Pi rows that
    used Anthropic (provider='anthropic') — used by the Claude subscription
    gauges so other Pi providers never inflate them.

    Returns {} if the window is empty; values are unrounded floats keyed by
    display_model() names (e.g. 'Sonnet 5'), so raw model-id aliases that
    share a display name are already merged.
    """
    by_model: dict = {}
    for _, dm, cost in _priced_groups(conn, start_epoch, end_epoch, scope,
                                      anthropic_only, None):
        by_model[dm] = by_model.get(dm, 0.0) + cost
    return by_model


def compute_window_cost_by_model_buckets(
    conn: sqlite3.Connection,
    start_epoch: float,
    end_epoch: float,
    bucket_s: float,
    scope: str = DEFAULT_SCOPE,
    anthropic_only: bool = False,
) -> dict:
    """{bucket: {display model: usd}} over [start_epoch, end_epoch).

    Bucket i holds the requests whose first chunk is in
    [start_epoch + i * bucket_s, start_epoch + (i + 1) * bucket_s). Same
    dedupe, era and geo rules as compute_window_cost_by_model, in one query:
    a cumulative split over a month must not cost one query per point.
    """
    out: dict = {}
    for bucket, dm, cost in _priced_groups(conn, start_epoch, end_epoch, scope,
                                           anthropic_only, bucket_s):
        models = out.setdefault(bucket, {})
        models[dm] = models.get(dm, 0.0) + cost
    return out


def _is_anthropic_row(source_client: str | None, provider: str | None) -> bool:
    """Matches ANTHROPIC_ONLY_SQL exactly in Python for single-pass splits."""
    if source_client == "antigravity":
        return False
    if source_client != "pi-agent":
        return True
    return (provider or "").lower() == "anthropic"


def _priced_groups(conn, start_epoch, end_epoch, scope, anthropic_only, bucket_s):
    """(bucket or None, display model, usd) per priced SQL group."""
    for bucket, dm, req_cost, _ in _priced_groups_detailed(
        conn, start_epoch, end_epoch, scope, anthropic_only, bucket_s
    ):
        yield bucket, dm, req_cost


def _priced_groups_detailed(conn, start_epoch, end_epoch, scope, anthropic_only, bucket_s):
    """(bucket or None, display model, usd, is_anthropic) per priced SQL group."""
    pred = scope_predicate(scope)
    if anthropic_only:
        pred += " AND" + ANTHROPIC_ONLY_SQL
    # Era-split: the outer GROUP BY discards timestamps, so a window straddling
    # a pricing-era boundary would price both sides at one era. A SQL-side
    # bucket column ((first_ts >= b1) + (first_ts >= b2) + ...) splits groups
    # at each boundary — every row in a group then shares every boundary side,
    # so the group's MIN(first_ts) is a valid pricing representative. Kept in
    # SQL (no per-request Python loop): this is a hot path.
    bounds = era_boundaries()
    if bounds:
        era_sel = ("(" + " + ".join("(first_ts >= ?)" for _ in bounds)
                   + ") as era, MIN(first_ts) as first_ts, ")
        inner_ts = "MIN(ts_epoch) as first_ts, "
        era_grp = ", era"
        params: tuple = (*bounds, start_epoch, end_epoch)
    else:
        # No era-listed models: query is structurally identical to the
        # pre-era version.
        era_sel = inner_ts = era_grp = ""
        params = (start_epoch, end_epoch)
    # A request goes to the bucket of its first chunk, so a request is never
    # split across two buckets.
    if bucket_s:
        bucket_sel, bucket_grp = "bucket, ", ", bucket"
        bucket_inner = "CAST((MIN(ts_epoch) - ?) / ? AS INTEGER) as bucket, "
        params = (*params[:-2], start_epoch, bucket_s, *params[-2:])
    else:
        bucket_sel = bucket_inner = bucket_grp = ""
    for r in conn.execute(
        "SELECT model, provider, source_client, speed, inference_geo, "
        f"{era_sel}{bucket_sel}"
        "SUM(inp) as inp, SUM(outp) as outp, "
        "SUM(cc) as cc, SUM(cr) as cr, SUM(c5m) as c5m, SUM(c1h) as c1h, "
        "SUM(ws) as ws, "
        "SUM(reported_input) as reported_input, SUM(reported_output) as reported_output, "
        "SUM(reported_cache_read) as reported_cache_read, SUM(reported_cache_write) as reported_cache_write, "
        f"{REPORTED_COST_SUM_SQL} as reported_total "
        "FROM ("
        f"  SELECT model, provider, source_client, request_id, {inner_ts}{bucket_inner}"
        "  MAX(speed) as speed, MAX(inference_geo) as inference_geo, "
        "  MAX(input_tokens) as inp, MAX(output_tokens) as outp, "
        "  MAX(cache_creation_tokens) as cc, MAX(cache_read_tokens) as cr, "
        "  MAX(cache_ephemeral_5m) as c5m, MAX(cache_ephemeral_1h) as c1h, "
        "  MAX(web_search_requests) as ws, "
        "  MAX(reported_cost_input) as reported_input, MAX(reported_cost_output) as reported_output, "
        "  MAX(reported_cost_cache_read) as reported_cache_read, MAX(reported_cost_cache_write) as reported_cache_write, "
        "  MAX(reported_cost_total) as reported_total "
        "  FROM events WHERE type='assistant' AND model IS NOT NULL "
        "  AND model != '<synthetic>' AND request_id IS NOT NULL "
        f"  AND {canonical_assistant_predicate()} "
        f"  AND {pred} "
        "  AND ts_epoch >= ? AND ts_epoch < ? "
        "  GROUP BY model, provider, source_client, request_id"
        f") GROUP BY model, provider, source_client, speed, inference_geo{era_grp}{bucket_grp}",
        params,
    ):
        dm = display_model_for_row(r["model"], r["provider"], r["source_client"])
        req_cost = reported_cost(r)
        if req_cost is None:
            req_cost = compute_cost(
                dm,
                r["inp"] or 0,
                r["outp"] or 0,
                r["cc"] or 0,
                r["cr"] or 0,
                r["speed"],
                effective_geo(r["inference_geo"], enterprise=(scope == "enterprise")),
                cw_5m=r["c5m"] or 0,
                cw_1h=r["c1h"] or 0,
                web_search=r["ws"] or 0,
                ts_epoch=r["first_ts"] if bounds else None,
            )
        yield (
            r["bucket"] if bucket_s else None,
            dm,
            req_cost,
            _is_anthropic_row(r["source_client"], r["provider"]),
        )
