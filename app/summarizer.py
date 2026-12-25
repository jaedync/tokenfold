"""Compute daily_summary rows from raw events for specific days."""

import json
import threading
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .config import ENTERPRISE_PRED, IDLE_THRESHOLD_S, TZ_NAME
from .db import (DatabaseClosed, background_write, get_conn, read_conn,
                 shutting_down, write_txn)
from .event_dedupe import (canonical_assistant_predicate, counts_as_activity,
                           sessions_without_reply)
from .pricing import (compute_cost, display_model_for_row, effective_geo,
                      load_pricing)

TZ = ZoneInfo(TZ_NAME)
_SCAN_CHUNK_DAYS = 14
_batch_tls = threading.local()


def _new_day_bucket() -> dict:
    return {
        "sessions": 0, "human_prompts": 0, "tool_calls": 0,
        "input_tokens": 0, "output_tokens": 0,
        "cache_creation_tokens": 0, "cache_read_tokens": 0,
        "active_s": 0.0, "thinking_s": 0.0, "tool_exec_s": 0.0,
        "subagent_s": 0.0, "agent_runs": 0, "cost": 0.0,
        "model": defaultdict(lambda: {
            "input": 0, "output": 0, "cache_write": 0, "cache_read": 0,
            "cache_5m": 0, "cache_1h": 0,
            "web_search": 0, "web_fetch": 0,
            "api_calls": 0, "main_api_calls": 0, "main_cost": 0.0,
            "cost": 0.0, "has_reported_cost": False,
            "reported_cost_input": 0.0, "reported_cost_output": 0.0,
            "reported_cost_cache_read": 0.0,
            "reported_cost_cache_write": 0.0, "reported_cost_other": 0.0,
            "main_prompts": 0, "agent_invocations": 0,
            "active_s": 0.0, "gen_s": 0.0, "gen_out": 0,
        }),
        "project": defaultdict(lambda: {"seconds": 0.0, "cost": 0.0}),
        "machine": defaultdict(lambda: {
            "input": 0, "output": 0, "cache_write": 0, "cache_read": 0,
            "calls": 0, "prompts": 0, "tool_calls": 0, "cost": 0.0,
        }),
        "tool": {},
        "prompt_model": defaultdict(int),
        "gen": defaultdict(lambda: {"gen_s": 0.0, "gen_out": 0}),
    }


def _update_max_meta(meta: dict[tuple, list], key: tuple,
                     plan, org, org_type, org_uuid) -> None:
    cur = meta.get(key)
    if cur is None:
        meta[key] = [plan, org, org_type, org_uuid]
        return
    if plan is not None and (cur[0] is None or plan > cur[0]):
        cur[0] = plan
    if org is not None and (cur[1] is None or org > cur[1]):
        cur[1] = org
    if org_type is not None and (cur[2] is None or org_type > cur[2]):
        cur[2] = org_type
    if org_uuid is not None and (cur[3] is None or org_uuid > cur[3]):
        cur[3] = org_uuid


def _accumulate_batch(conn, days: list[str], placeholders: str, *,
                      account_filter: str | None = None,
                      all_days: bool = False) -> tuple[dict[str, dict[str, dict]], dict[tuple, tuple]]:
    """Build per-day accumulators across all accounts (or one account) in a
    consolidated set of SQL scans.

    Returns (all_day_data, day_acct_meta) where all_day_data[acct][day] has
    the exact per-day accumulator structure expected by _summarize().
    """
    # Use a tuple cursor (row_factory=None) for bulk scans to avoid allocating
    # tens of thousands of sqlite3.Row wrappers when unpacking positionally.
    tcur = conn.cursor()
    tcur.row_factory = None
    try:
        return _accumulate_batch_inner(
            conn, tcur, days, placeholders,
            account_filter=account_filter, all_days=all_days,
        )
    finally:
        tcur.close()


def _accumulate_batch_inner(conn, tcur, days: list[str], placeholders: str, *,
                            account_filter: str | None = None,
                            all_days: bool = False) -> tuple[dict[str, dict[str, dict]], dict[tuple, tuple]]:
    acct_clause = "AND COALESCE(account_email,'unknown') = ?" if account_filter is not None else ""
    acct_params = [account_filter] if account_filter is not None else []
    days_set = set(days)
    prev_day_map = {
        d: (datetime.strptime(d, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        for d in days
    }
    prev_days = [] if all_days else sorted(set(prev_day_map.values()) - days_set)

    dm_cache: dict[tuple, str] = {}

    def _dm(model, provider, client):
        key = (model, provider, client)
        res = dm_cache.get(key)
        if res is None:
            res = display_model_for_row(model, provider, client)
            dm_cache[key] = res
        return res

    # ── Excluded Claude Code sessions (Meridian twins or no assistant reply) ──
    # Resolved once per batch instead of running correlated EXISTS subqueries
    # per row across Q2-Q8.
    mirror_sids = {
        r[0] for r in tcur.execute("SELECT session_id FROM pi_mirror_sessions")
    }
    scan_days = days if not prev_days else days + prev_days
    scan_ph = ",".join("?" for _ in scan_days)
    claude_sids = {
        r[0] for r in tcur.execute(
            f"SELECT DISTINCT session_id FROM events "
            f"WHERE source_client='claude-code' AND session_id IS NOT NULL "
            f"AND day IN ({scan_ph}) {acct_clause}",
            scan_days + acct_params,
        )
    }
    no_reply_sids = sessions_without_reply(conn, claude_sids) if claude_sids else set()
    excluded_sids = mirror_sids | no_reply_sids

    all_day_data: dict[str, dict[str, dict]] = {}
    day_acct_meta_mut: dict[tuple, list] = {}
    tool_day_acct_meta_mut: dict[tuple, list] = {}

    def _acct_days(acct: str) -> dict[str, dict]:
        ad = all_day_data.get(acct)
        if ad is None:
            ad = {d: _new_day_bucket() for d in days}
            all_day_data[acct] = ad
        return ad

    if account_filter is not None:
        _acct_days(account_filter)

    # ── Tool counts and machine tool calls across all accounts (1 query) ──
    # Scoped via events.uuid so tool rows whose session had events on an
    # earlier day still count on single-day rollups.
    tool_acct_clause = (
        "AND COALESCE(e.account_email,'unknown') = ?"
        if account_filter is not None else ""
    )
    for r in tcur.execute(
        f"SELECT COALESCE(e.account_email,'unknown') AS acct, "
        f"t.day, t.name, t.source_machine, COUNT(*) as cnt, "
        f"MAX(e.plan) AS plan, MAX(e.org_name) AS org, "
        f"MAX(e.org_type) AS org_type, MAX(e.org_uuid) AS org_uuid "
        f"FROM tool_uses AS t "
        f"JOIN events AS e ON e.uuid = t.event_uuid "
        f"WHERE t.day IN ({placeholders}) {tool_acct_clause} "
        f"AND {counts_as_activity('t')} "
        f"GROUP BY acct, t.day, t.name, t.source_machine",
        days + acct_params,
    ):
        acct, d, name, machine, cnt, plan, org, org_type, org_uuid = r
        if d not in days_set:
            continue
        _update_max_meta(tool_day_acct_meta_mut, (d, acct), plan, org, org_type, org_uuid)
        dd = _acct_days(acct)[d]
        dd["tool"][name] = dd["tool"].get(name, 0) + cnt
        dd["tool_calls"] += cnt
        dd["machine"][machine]["tool_calls"] += cnt

    # ── Q1: Token dedup per request_id across all accounts (1 query) ──
    # Assign each request deterministically to MIN(day) (the day of its first
    # chunk). For partial-day rollups, aggregate across all chunks of every
    # request touching `days` so a midnight-crossing request is never counted
    # on both D-1 and D.
    q1_base_where = (
        f"type='assistant' AND model IS NOT NULL AND model != '<synthetic>' "
        f"AND request_id IS NOT NULL AND {canonical_assistant_predicate()} "
    )
    if all_days:
        q1_where = f"{q1_base_where} AND day IN ({placeholders}) {acct_clause}"
        q1_params = days + acct_params
    else:
        # Keep the inner subquery lightweight (no duplicate canonical EXISTS)
        # while pulling every chunk of any request_id touching `days`.
        q1_where = (
            f"{q1_base_where} {acct_clause} AND request_id IN ("
            f"SELECT DISTINCT request_id FROM events "
            f"WHERE type='assistant' AND model IS NOT NULL AND model != '<synthetic>' "
            f"AND request_id IS NOT NULL AND day IN ({placeholders}) {acct_clause}"
            f")"
        )
        q1_params = acct_params + days + acct_params

    # Read row by row: a full sweep has over a million requests, and holding
    # them all took the process from 0.9 GB to 2 GB on the production copy.
    requests = tcur.execute(
        f"SELECT COALESCE(account_email,'unknown') AS acct, "
        f"request_id, COALESCE(project_dir,'unknown') as project_dir, "
        f"source_machine, session_id, MIN(day) as day, model, provider, source_client, is_sidechain, agent_id, "
        f"speed, inference_geo, ({ENTERPRISE_PRED}) as is_ent, "
        f"MAX(input_tokens) as inp, MAX(output_tokens) as out, "
        f"MAX(cache_creation_tokens) as cc, MAX(cache_read_tokens) as cr, "
        f"MAX(cache_ephemeral_5m) as c5m, MAX(cache_ephemeral_1h) as c1h, "
        f"MAX(web_search_requests) as ws, MAX(web_fetch_requests) as wf, "
        f"MAX(reported_cost_input) as reported_input, MAX(reported_cost_output) as reported_output, "
        f"MAX(reported_cost_cache_read) as reported_cache_read, MAX(reported_cost_cache_write) as reported_cache_write, "
        f"MAX(reported_cost_total) as reported_total, "
        f"MIN(ts_epoch) as first_ts, MAX(ts_epoch) as last_ts "
        f"FROM events "
        f"WHERE {q1_where} "
        f"GROUP BY acct, request_id, provider, source_client",
        q1_params,
    )

    q8_requests: list[tuple] = []
    for r in requests:
        (acct, _req_id, proj_dir, machine, sid, d, model, provider, client,
         is_side, aid, speed, geo, is_ent, inp, out, cc, cr, c5m, c1h,
         ws, wf, rep_in, rep_out, rep_cr, rep_cw, rep_tot,
         first_ts, last_ts) = r
        if d not in days_set:
            continue
        dd = _acct_days(acct)[d]
        inp = inp or 0
        out = out or 0
        cc = cc or 0
        cr = cr or 0
        c5m = c5m or 0
        c1h = c1h or 0
        ws = ws or 0
        wf = wf or 0
        dm = _dm(model, provider, client)
        if out >= 50 and model:
            q8_requests.append((acct, d, aid, sid, first_ts, last_ts, dm, out))

        dd["input_tokens"] += inp
        dd["output_tokens"] += out
        dd["cache_creation_tokens"] += cc
        dd["cache_read_tokens"] += cr

        # Era selection keys on the request's first_ts, so re-summarizing an
        # old day after a pricing-era flip keeps its original rates.
        # Matches pricing.reported_cost: only pi-agent rows use reported costs.
        if client == "pi-agent" and rep_tot is not None:
            req_cost = float(rep_tot)
        elif client == "pi-agent" and (
            rep_in is not None or rep_out is not None or rep_cr is not None or rep_cw is not None
        ):
            req_cost = float(rep_in or 0) + float(rep_out or 0) + float(rep_cr or 0) + float(rep_cw or 0)
        else:
            req_cost = compute_cost(
                dm, inp, out, cc, cr, speed,
                effective_geo(geo, enterprise=bool(is_ent)),
                cw_5m=c5m, cw_1h=c1h,
                web_search=ws, ts_epoch=first_ts,
            )
        dd["cost"] += req_cost
        dd["project"][proj_dir]["cost"] += req_cost

        ms = dd["model"][dm]
        ms["input"] += inp
        ms["output"] += out
        ms["cache_write"] += cc
        ms["cache_5m"] += c5m
        ms["cache_1h"] += c1h
        ms["web_search"] += ws
        ms["web_fetch"] += wf
        ms["cache_read"] += cr
        ms["api_calls"] += 1
        ms["cost"] += req_cost
        if client == "pi-agent" and (
            rep_in is not None or rep_out is not None or rep_cr is not None
            or rep_cw is not None or rep_tot is not None
        ):
            ms["has_reported_cost"] = True
            p_in = float(rep_in or 0)
            p_out = float(rep_out or 0)
            p_cr = float(rep_cr or 0)
            p_cw = float(rep_cw or 0)
            ms["reported_cost_input"] += p_in
            ms["reported_cost_output"] += p_out
            ms["reported_cost_cache_read"] += p_cr
            ms["reported_cost_cache_write"] += p_cw
            ms["reported_cost_other"] += max(0.0, float(req_cost) - (p_in + p_out + p_cr + p_cw))
        if not is_side:
            ms["main_api_calls"] += 1
            ms["main_cost"] += req_cost

        mt = dd["machine"][machine]
        mt["input"] += inp
        mt["output"] += out
        mt["cache_write"] += cc
        mt["cache_read"] += cr
        mt["calls"] += 1
        mt["cost"] += req_cost

    # ── Q5 & Q6 prev-day boundary context across all accounts (0 or 1 query) ──
    session_context: dict[tuple[str, str, str], tuple] = {}
    agent_context: dict[tuple[str, str, str], tuple] = {}
    if prev_days:
        prev_ph = ",".join("?" for _ in prev_days)
        for r in tcur.execute(
            f"SELECT COALESCE(account_email,'unknown') AS acct, "
            f"session_id, agent_id, is_sidechain, day, ts_epoch, "
            f"type, model, provider, source_client, has_tool_use, "
            f"COALESCE(pi_copy, 0) AS pi_copy "
            f"FROM events "
            f"WHERE day IN ({prev_ph}) AND type IN ('user','assistant') {acct_clause} "
            f"ORDER BY ts_epoch, rowid",
            prev_days + acct_params,
        ):
            acct, sid, aid, is_side, pday, ts, etype, model, provider, client, has_tu, pi_copy = r
            if pi_copy or (client == "claude-code" and sid is not None and sid in excluded_sids):
                continue
            if is_side == 0 and aid is None and client != "antigravity":
                session_context[(acct, sid, pday)] = (pday, ts, etype, model, provider, client, has_tu)
            elif aid is not None:
                agent_context[(acct, aid, pday)] = (pday, ts, etype, model, provider, client)

    # ── Single-pass events scan for Q2, Q3, machine prompts, Q4, Q5, Q6, Q7, Q8 ──
    # Chunked chronologically for all-days sweeps so temp-sort RAM stays bounded.
    sessions_seen: dict[tuple[str, str], set] = defaultdict(set)
    q4_pending: dict[tuple[str, str], int] = {}
    prev_main: dict[tuple[str, str], tuple] = {}
    prev_sub: dict[tuple[str, str], tuple] = {}
    agent_ids_seen: dict[tuple[str, str], set] = defaultdict(set)
    agent_inv_seen: set[tuple] = set()
    main_user_ts: dict[tuple[str, str], list[float]] = defaultdict(list)
    agent_user_ts: dict[tuple[str, str], list[float]] = defaultdict(list)

    sorted_days = sorted(days_set)
    chunk_size = _SCAN_CHUNK_DAYS if len(sorted_days) > _SCAN_CHUNK_DAYS else len(sorted_days)
    for offset in range(0, len(sorted_days), chunk_size):
        chunk = sorted_days[offset:offset + chunk_size]
        chunk_ph = ",".join("?" for _ in chunk)
        for r in tcur.execute(
            f"SELECT COALESCE(account_email,'unknown') AS acct, "
            f"day, plan, org_name, org_type, org_uuid, "
            f"session_id, agent_id, ts_epoch, type, "
            f"is_human_prompt, is_sidechain, source_machine, project_dir, "
            f"model, provider, source_client, has_tool_use, has_tool_result, "
            f"COALESCE(pi_copy, 0) AS pi_copy "
            f"FROM events "
            f"WHERE day IN ({chunk_ph}) {acct_clause} "
            f"ORDER BY ts_epoch, rowid",
            chunk + acct_params,
        ):
            (acct, d, plan, org, org_type, org_uuid,
             sid, aid, ts, etype,
             is_hp, is_side, machine, proj_dir,
             model, provider, client, has_tu, has_tr, pi_copy) = r

            _update_max_meta(day_acct_meta_mut, (d, acct), plan, org, org_type, org_uuid)
            ad = _acct_days(acct)

            if pi_copy or (client == "claude-code" and sid is not None and sid in excluded_sids):
                continue

            dd = ad[d]

            # Q2: main sessions per day
            if aid is None and sid is not None:
                sessions_seen[(acct, d)].add(sid)

            # Q3 + machine prompts
            if is_hp == 1:
                if is_side == 0:
                    dd["human_prompts"] += 1
                dd["machine"][machine]["prompts"] += 1

            # Q4: prompt -> model attribution
            if is_side == 0 and aid is None:
                if etype == "user" and is_hp == 1:
                    q4_key = (acct, sid)
                    q4_pending[q4_key] = q4_pending.get(q4_key, 0) + 1
                elif etype == "assistant" and model is not None and model != "<synthetic>":
                    q4_key = (acct, sid)
                    pend = q4_pending.get(q4_key, 0)
                    dm = _dm(model, provider, client)
                    dd["prompt_model"][dm] += pend
                    dd["model"][dm]["main_prompts"] += pend
                    q4_pending[q4_key] = 0

            # Q5: main session active time gaps (Antigravity does not measure timing)
            if is_side == 0 and aid is None and (etype == "user" or etype == "assistant") and client != "antigravity":
                pm_key = (acct, sid)
                prev = prev_main.get(pm_key)
                if session_context:
                    ctx = session_context.get((acct, sid, prev_day_map[d]))
                    if ctx is not None and (prev is None or (prev[0] != d and ctx[1] > prev[1])):
                        prev = ctx
                if prev is not None:
                    gap = ts - prev[1]
                    if 0 < gap < IDLE_THRESHOLD_S:
                        dd["active_s"] += gap
                        dd["project"][proj_dir or "unknown"]["seconds"] += gap
                        gap_model = None
                        if prev[2] == "assistant":
                            pm_m = prev[3] or ""
                            if pm_m and pm_m != "<synthetic>":
                                gap_model = _dm(pm_m, prev[4], prev[5])
                        if not gap_model and etype == "assistant":
                            cm = model or ""
                            if cm and cm != "<synthetic>":
                                gap_model = _dm(cm, provider, client)
                        if gap_model:
                            dd["model"][gap_model]["active_s"] += gap
                        if prev[2] == "assistant" and prev[6] and etype == "user" and has_tr:
                            dd["tool_exec_s"] += gap
                        else:
                            dd["thinking_s"] += gap
                prev_main[pm_key] = (d, ts, etype, model, provider, client, has_tu)

            # Q6: subagent active time gaps
            if aid is not None and (etype == "user" or etype == "assistant"):
                ps_key = (acct, aid)
                prev = prev_sub.get(ps_key)
                if agent_context:
                    ctx = agent_context.get((acct, aid, prev_day_map[d]))
                    if ctx is not None and (prev is None or (prev[0] != d and ctx[1] > prev[1])):
                        prev = ctx
                if prev is not None:
                    gap = ts - prev[1]
                    if 0 < gap < IDLE_THRESHOLD_S:
                        dd["subagent_s"] += gap
                        agent_ids_seen[(acct, d)].add(aid)
                        gap_model = None
                        if prev[2] == "assistant":
                            pm_m = prev[3] or ""
                            if pm_m and pm_m != "<synthetic>":
                                gap_model = _dm(pm_m, prev[4], prev[5])
                        if not gap_model and etype == "assistant":
                            cm = model or ""
                            if cm and cm != "<synthetic>":
                                gap_model = _dm(cm, provider, client)
                        if gap_model:
                            dd["model"][gap_model]["active_s"] += gap
                prev_sub[ps_key] = (d, ts, etype, model, provider, client)

            # Q7: distinct agent invocations per model per day
            if aid is not None and etype == "assistant" and model is not None and model != "<synthetic>":
                agent_inv_seen.add((acct, d, aid, model, provider, client))

            # Q8: sorted user timestamps (plain list[float], no O(N*M) rebuild)
            if etype == "user":
                if aid is not None:
                    agent_user_ts[(acct, aid)].append(ts)
                elif is_side == 0:
                    main_user_ts[(acct, sid)].append(ts)

    for (acct, d), sids in sessions_seen.items():
        all_day_data[acct][d]["sessions"] = len(sids)

    for (acct, d), aids in agent_ids_seen.items():
        all_day_data[acct][d]["agent_runs"] = len(aids)

    for acct, d, _aid, model, provider, client in agent_inv_seen:
        all_day_data[acct][d]["model"][_dm(model, provider, client)]["agent_invocations"] += 1

    # Q8: generation time per request (O(log M) bisect_right directly on list[float])
    for acct, d, aid, sid, first_ts, last_ts, dm, out_tok in q8_requests:
        ts_list = agent_user_ts.get((acct, aid)) if aid else main_user_ts.get((acct, sid))
        if not ts_list:
            continue
        idx = bisect_right(ts_list, first_ts)
        if idx == 0:
            continue
        gen_time = last_ts - ts_list[idx - 1]
        if gen_time < 0.5 or gen_time > 120:
            continue
        gen = all_day_data[acct][d]["gen"][dm]
        gen["gen_s"] += gen_time
        gen["gen_out"] += out_tok

    for key, meta_vals in tool_day_acct_meta_mut.items():
        if key not in day_acct_meta_mut:
            day_acct_meta_mut[key] = meta_vals
    day_acct_meta = {k: tuple(v) for k, v in day_acct_meta_mut.items()}
    return all_day_data, day_acct_meta


def _accumulate(conn, days: list[str], placeholders: str, account: str) -> dict:
    """Build per-day accumulators for a single account.

    When called from _summarize(), returns the pre-computed slice from the
    batch scan across all accounts; direct callers run a scoped batch scan.
    Signature stays 4 positional arguments for callers and test hooks.
    """
    cache = getattr(_batch_tls, "cache", None)
    if cache is not None and cache[0] is conn and cache[1] == tuple(days):
        return cache[2].get(account, {d: _new_day_bucket() for d in days})
    all_day_data, _ = _accumulate_batch(
        conn, days, placeholders, account_filter=account, all_days=False,
    )
    return all_day_data.get(account, {d: _new_day_bucket() for d in days})


def summarize_days(days: list[str] | None = None, *, background: bool = False):
    """Recompute daily_summary rows for the given days (or all days if None).

    Each (day, account_email) pair gets a self-contained summary row derived
    from the events and tool_uses tables.  The result is written to the
    daily_summary table via DELETE + INSERT.
    """
    load_pricing()
    if not background:
        _summarize(get_conn(), days, write_txn)
        return
    # Background threads read on their own connection and write through
    # background_write: close_conn() under a running statement on the shared
    # connection crashes the process (review 2026-11-13, exit 139).
    if shutting_down():
        return
    with read_conn() as conn:
        _summarize(conn, days, _background_txn)


@contextmanager
def _background_txn():
    with background_write() as conn:
        if conn is None:
            raise DatabaseClosed("shutdown started; the day stays listed for the startup re-roll")
        yield conn


def _summarize(conn, days, txn):
    all_days = days is None
    if all_days:
        days = [r["day"] for r in conn.execute(
            "SELECT DISTINCT day FROM events ORDER BY day"
        )]

    if not days:
        return

    days = list(dict.fromkeys(days))
    placeholders = ",".join("?" for _ in days)

    # Phase 1 — READ ONLY: accumulate every account's rows in one consolidated
    # pass before touching daily_summary (prevents concurrent UNIQUE races).
    all_day_data, day_acct_meta = _accumulate_batch(
        conn, days, placeholders, account_filter=None, all_days=all_days,
    )
    accounts = list(all_day_data.keys())
    if not accounts:
        return

    now = datetime.now(TZ).isoformat()
    rows = []

    prev_cache = getattr(_batch_tls, "cache", None)
    _batch_tls.cache = (conn, tuple(days), all_day_data)
    try:
        for account in accounts:
            day_data = _accumulate(conn, days, placeholders, account)
            for d in days:
                dd = day_data.get(d)
                if dd is None:
                    continue
                # Skip days with zero activity for this account
                if (dd["cost"] == 0 and dd["sessions"] == 0 and dd["human_prompts"] == 0
                        and dd["tool_calls"] == 0 and dd["active_s"] == 0):
                    continue
                # Use per-day plan/org/org_type/org_uuid (not cross-day MAX)
                plan, org, org_type, org_uuid = day_acct_meta.get(
                    (d, account), (None, None, None, None))
                rows.append((
                    d, account, plan, org, org_type, org_uuid,
                    dd["sessions"], dd["human_prompts"],
                    dd["tool_calls"], dd["input_tokens"], dd["output_tokens"],
                    dd["cache_creation_tokens"], dd["cache_read_tokens"],
                    dd["active_s"], dd["thinking_s"], dd["tool_exec_s"],
                    dd["subagent_s"], dd["agent_runs"], dd["cost"],
                    json.dumps({k: dict(v) for k, v in dd["model"].items()}),
                    json.dumps({k: dict(v) for k, v in dd["project"].items()}),
                    json.dumps({k: dict(v) for k, v in dd["machine"].items()}),
                    json.dumps(dict(dd["tool"])),
                    json.dumps(dict(dd["prompt_model"])),
                    json.dumps({k: dict(v) for k, v in dd["gen"].items()}),
                    now,
                ))
    finally:
        _batch_tls.cache = prev_cache

    # Phase 2 — atomic destructive write, serialized by the write lock:
    # DELETE and re-INSERT commit together, so a concurrent summarize can
    # neither abort this rebuild nor observe (and persist) a half-rebuilt
    # table. OR REPLACE is belt-and-braces for any writer not yet routed
    # through write_txn.
    with txn() as wconn:
        wconn.execute(
            f"DELETE FROM daily_summary WHERE day IN ({placeholders})", days)
        wconn.executemany(
            "INSERT OR REPLACE INTO daily_summary "
            "(day, account_email, plan, org_name, org_type, org_uuid, sessions, "
            "human_prompts, tool_calls, input_tokens, output_tokens, "
            "cache_creation_tokens, cache_read_tokens, "
            "active_s, thinking_s, tool_exec_s, subagent_s, agent_runs, cost, "
            "model_json, project_json, machine_json, tool_json, prompt_model_json, "
            "gen_json, updated_at) VALUES (" + ",".join("?" * 26) + ")",
            rows,
        )
