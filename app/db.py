import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from .config import DB_PATH

_conn: sqlite3.Connection | None = None
_init_lock = threading.Lock()
# Bumped each time the shared connection opens or closes, so a background
# thread can tell that the connection it started with is gone.
_generation = 0
# Set when the app shutdown starts (begin_shutdown), cleared by open_conn.
# A late background thread must never reopen the database: get_conn() would
# run _migrate again while the process stops.
_shutdown = threading.Event()

# Sorters and temp B-trees of GROUP BY, ORDER BY and IN (SELECT ...) stay in
# RAM. With the default (FILE) they spill out of the 2 MB page cache into
# unlinked /var/tmp/etilqs_* files: each dashboard build wrote about 90 MB
# there, about 14 MB/s on ms01 (2026-11-13), on the container overlay, so on
# the SSD. One build holds about 35 MB of temp data in RAM instead.
TEMP_STORE_PRAGMA = "PRAGMA temp_store=MEMORY"


class DatabaseClosed(RuntimeError):
    """The shared connection is closed because the app shutdown started."""

# Serializes every write transaction on the shared connection. The connection
# is shared across the event loop, uvicorn threadpool, timer sweeps, and the
# drain-loop worker; sqlite transactions are per-CONNECTION, so without this
# lock any thread's commit() would persist (and any rollback() destroy) every
# other thread's half-done write — the 2026-07-12 daily_summary wipe. RLock +
# the depth counter below let a writer call helpers that open their own
# write_txn: the whole nested stack commits or rolls back as ONE transaction
# at the outermost exit (an inner commit would otherwise make the outer
# block's rollback a no-op for everything before it).
WRITE_LOCK = threading.RLock()
_txn_depth = threading.local()

_DAILY_SUMMARY_DDL = """
CREATE TABLE IF NOT EXISTS daily_summary (
    day               TEXT NOT NULL,
    account_email     TEXT NOT NULL,
    plan              TEXT,
    org_name          TEXT,
    org_type          TEXT,
    org_uuid          TEXT,
    sessions          INTEGER DEFAULT 0,
    human_prompts     INTEGER DEFAULT 0,
    tool_calls        INTEGER DEFAULT 0,
    input_tokens      INTEGER DEFAULT 0,
    output_tokens     INTEGER DEFAULT 0,
    cache_creation_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    active_s          REAL DEFAULT 0,
    thinking_s        REAL DEFAULT 0,
    tool_exec_s       REAL DEFAULT 0,
    subagent_s        REAL DEFAULT 0,
    agent_runs        INTEGER DEFAULT 0,
    cost              REAL DEFAULT 0,
    model_json        TEXT DEFAULT '{}',
    project_json      TEXT DEFAULT '{}',
    machine_json      TEXT DEFAULT '{}',
    tool_json         TEXT DEFAULT '{}',
    prompt_model_json TEXT DEFAULT '{}',
    gen_json          TEXT DEFAULT '{}',
    updated_at        TEXT NOT NULL,
    PRIMARY KEY (day, account_email)
);
"""

# A single B-tree orders each stream and enforces one row per observation.
# A rowid plus a unique index would store the long stream key twice.
PROVIDER_HISTORY_DDL = """
CREATE TABLE IF NOT EXISTS provider_limit_readings (
    scope           TEXT NOT NULL CHECK(scope IN ('personal', 'enterprise')),
    provider        TEXT NOT NULL,
    bucket          TEXT NOT NULL,
    fetched_epoch   REAL NOT NULL CHECK(fetched_epoch > 0),
    utilization     REAL NOT NULL CHECK(utilization BETWEEN 0 AND 100),
    resets_at_epoch REAL,
    source_machine  TEXT,
    PRIMARY KEY (scope, provider, bucket, fetched_epoch)
) WITHOUT ROWID;

-- A rowid table lets a packed day use most of a 4 KiB leaf. WITHOUT ROWID
-- spills payloads over about 1 KiB into a separate overflow page per day.
CREATE TABLE IF NOT EXISTS provider_limit_days (
    scope           TEXT NOT NULL CHECK(scope IN ('personal', 'enterprise')),
    provider        TEXT NOT NULL,
    bucket          TEXT NOT NULL,
    day_epoch       INTEGER NOT NULL,
    readings        INTEGER NOT NULL,
    payload         BLOB NOT NULL,
    PRIMARY KEY (scope, provider, bucket, day_epoch)
);
"""

SCHEMA = PROVIDER_HISTORY_DDL + """
CREATE TABLE IF NOT EXISTS events (
    uuid              TEXT PRIMARY KEY,
    type              TEXT NOT NULL,
    subtype           TEXT,
    timestamp         TEXT NOT NULL,
    ts_epoch          REAL NOT NULL,
    day               TEXT NOT NULL,

    session_id        TEXT,
    parent_uuid       TEXT,
    is_sidechain      INTEGER DEFAULT 0,
    user_type         TEXT,
    cwd               TEXT,
    git_branch        TEXT,
    version           TEXT,
    slug              TEXT,
    agent_id          TEXT,
    permission_mode   TEXT,

    source_machine    TEXT NOT NULL,
    project_dir       TEXT,

    model             TEXT,
    message_id        TEXT,
    request_id        TEXT,
    stop_reason       TEXT,
    api_error         TEXT,
    is_api_error      INTEGER DEFAULT 0,

    input_tokens          INTEGER DEFAULT 0,
    output_tokens         INTEGER DEFAULT 0,
    cache_creation_tokens INTEGER DEFAULT 0,
    cache_read_tokens     INTEGER DEFAULT 0,
    cache_ephemeral_5m    INTEGER DEFAULT 0,
    cache_ephemeral_1h    INTEGER DEFAULT 0,
    web_search_requests   INTEGER DEFAULT 0,
    web_fetch_requests    INTEGER DEFAULT 0,
    service_tier          TEXT,
    speed             TEXT,
    inference_geo     TEXT,

    -- Thinking-block signature header (see app/sigheader.py). served_model is
    -- the model that ACTUALLY produced the block, which is not always `model`.
    served_model      TEXT,
    sig_version       INTEGER,
    sig_header        TEXT,
    sig_cipher_len    INTEGER,
    sig_fields        TEXT,

    account_email     TEXT,
    org_name          TEXT,
    plan              TEXT,
    rate_limit_tier   TEXT,
    org_type          TEXT,
    org_uuid          TEXT,

    has_text          INTEGER DEFAULT 0,
    has_thinking      INTEGER DEFAULT 0,
    has_tool_use      INTEGER DEFAULT 0,
    has_tool_result   INTEGER DEFAULT 0,
    has_image         INTEGER DEFAULT 0,
    is_human_prompt   INTEGER DEFAULT 0,
    text_length       INTEGER DEFAULT 0,
    thinking_length   INTEGER DEFAULT 0,

    level             TEXT,
    duration_ms       INTEGER,
    error_status      INTEGER,
    retry_attempt     INTEGER,
    max_retries       INTEGER,

    progress_type     TEXT,
    hook_event        TEXT,
    hook_name         TEXT,
    tool_use_id_ref   TEXT,

    file_op_type      TEXT,
    file_path         TEXT,

    queue_operation   TEXT,

    source_client     TEXT NOT NULL DEFAULT 'claude-code',
    provider          TEXT,
    api               TEXT,
    usage_kind        TEXT,
    reasoning_tokens INTEGER DEFAULT 0,
    reported_cost_input       REAL,
    reported_cost_output      REAL,
    reported_cost_cache_read  REAL,
    reported_cost_cache_write REAL,
    reported_cost_total       REAL
);

CREATE INDEX IF NOT EXISTS idx_events_session_type_ts ON events(session_id, type, ts_epoch);
CREATE INDEX IF NOT EXISTS idx_events_day ON events(day);
CREATE INDEX IF NOT EXISTS idx_events_request ON events(request_id) WHERE request_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_events_model ON events(model) WHERE model IS NOT NULL;
-- (source_machine, ts_epoch): the newest active row per machine is an index
-- walk, not a scan (aggregator._machine_last_active). It replaced
-- idx_events_source(source_machine), a prefix of it (_migrate drops that).
CREATE INDEX IF NOT EXISTS idx_events_source_ts ON events(source_machine, ts_epoch);
CREATE INDEX IF NOT EXISTS idx_events_project ON events(project_dir);
CREATE INDEX IF NOT EXISTS idx_events_human_ts ON events(ts_epoch, session_id)
    WHERE is_human_prompt = 1;
CREATE INDEX IF NOT EXISTS idx_events_session_ts ON events(session_id, ts_epoch);
CREATE INDEX IF NOT EXISTS idx_events_billable_ts ON events(ts_epoch)
    WHERE type='assistant' AND request_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS tool_uses (
    tool_use_id       TEXT PRIMARY KEY,
    event_uuid        TEXT NOT NULL,
    session_id        TEXT,
    source_machine    TEXT NOT NULL,
    name              TEXT NOT NULL,
    timestamp         TEXT NOT NULL,
    ts_epoch          REAL NOT NULL,
    day               TEXT NOT NULL,
    result_event_uuid TEXT,
    is_error          INTEGER DEFAULT 0,
    duration_ms       REAL,
    source_client     TEXT NOT NULL DEFAULT 'claude-code',
    provider          TEXT,
    api               TEXT
);

CREATE INDEX IF NOT EXISTS idx_tool_uses_name ON tool_uses(name);
CREATE INDEX IF NOT EXISTS idx_tool_uses_day ON tool_uses(day);
CREATE INDEX IF NOT EXISTS idx_tool_uses_session ON tool_uses(session_id);
CREATE INDEX IF NOT EXISTS idx_tool_uses_ts ON tool_uses(ts_epoch, session_id);

CREATE TABLE IF NOT EXISTS sync_cursors (
    machine         TEXT NOT NULL,
    project_dir     TEXT NOT NULL,
    session_file    TEXT NOT NULL,
    last_line_num   INTEGER DEFAULT 0,
    last_timestamp  TEXT,
    updated_at      TEXT NOT NULL,
    PRIMARY KEY (machine, project_dir, session_file)
);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS session_titles (
    session_id  TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    updated_at  TEXT
);

-- Claude Code sessions that are Meridian's SDK copy of a Pi session (see
-- event_dedupe.mark_mirror_sessions). Excluded from activity metrics.
CREATE TABLE IF NOT EXISTS pi_mirror_sessions (
    session_id  TEXT PRIMARY KEY
) WITHOUT ROWID;

-- Manually recorded Claude org-page billing figures. FIRST-CLASS data:
-- not derived from events, never rebuilt, included in DB backups.
CREATE TABLE IF NOT EXISTS billing_readings (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    scope          TEXT NOT NULL DEFAULT 'enterprise',
    amount_usd     REAL NOT NULL,
    measured_usd   REAL,
    month          TEXT NOT NULL,
    recorded_at    TEXT NOT NULL,
    recorded_epoch REAL NOT NULL,
    note           TEXT
);

CREATE INDEX IF NOT EXISTS idx_billing_readings_seq
    ON billing_readings(scope, month, recorded_epoch);

-- Anthropic's server-side billing meter (the oauth/usage extra_usage block,
-- US cents) captured from enterprise-account usage pushes. FIRST-CLASS data
-- like billing_readings: not derived from events, never rebuilt. Consecutive
-- identical (used,limit) readings are deduped at record time.
CREATE TABLE IF NOT EXISTS extra_usage_readings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    fetched_epoch REAL NOT NULL,
    machine       TEXT,
    used_cents    REAL NOT NULL,
    limit_cents   REAL,
    utilization   REAL
);

CREATE INDEX IF NOT EXISTS idx_extra_usage_readings_seq
    ON extra_usage_readings(fetched_epoch);

-- Append-only per-bucket OAuth usage-limit history (one row per bucket per
-- poll). No raw-JSON column: the per-bucket fields suffice, and the latest
-- full raw blob already lives in meta.oauth_usage. resets_at stores the RAW
-- pre-scrub string (minute-scrubbing happens at API boundaries only);
-- resets_at_epoch exists for query arithmetic.
CREATE TABLE IF NOT EXISTS limit_readings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    fetched_epoch   REAL NOT NULL,
    source          TEXT NOT NULL,
    bucket          TEXT NOT NULL,
    utilization     REAL NOT NULL,
    resets_at       TEXT,
    resets_at_epoch REAL
);

CREATE INDEX IF NOT EXISTS idx_limit_readings_seq
    ON limit_readings(bucket, fetched_epoch);

""" + _DAILY_SUMMARY_DDL + """
CREATE TABLE IF NOT EXISTS desktop_sessions (
    cli_session_id         TEXT PRIMARY KEY,
    desktop_session_id     TEXT,
    source_machine         TEXT NOT NULL,
    title                  TEXT,
    model                  TEXT,
    effort                 TEXT,
    permission_mode        TEXT,
    completed_turns        INTEGER,
    is_archived            INTEGER DEFAULT 0,
    cwd                    TEXT,
    origin_cwd             TEXT,
    created_at_ms          INTEGER,
    last_activity_at_ms    INTEGER,
    enabled_mcp_tools      TEXT,
    remote_mcp_servers     TEXT,
    chrome_permission_mode TEXT,
    chrome_allowed_domains TEXT,
    updated_at_ms          INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_desktop_last_activity
    ON desktop_sessions(last_activity_at_ms);
CREATE INDEX IF NOT EXISTS idx_desktop_source
    ON desktop_sessions(source_machine);
"""

# Columns added after initial deploy, per table. CREATE TABLE IF NOT EXISTS won't add
# columns to a pre-existing table, so ALTER them in on connect. Each guarded by a check.
_ADDED_COLUMNS = {
    "events": {
        "message_id": "TEXT",
        "speed": "TEXT", "inference_geo": "TEXT",
        "account_email": "TEXT", "org_name": "TEXT",
        "plan": "TEXT", "rate_limit_tier": "TEXT",
        "org_type": "TEXT", "org_uuid": "TEXT",
        "web_search_requests": "INTEGER DEFAULT 0",
        "web_fetch_requests": "INTEGER DEFAULT 0",
        "served_model": "TEXT",
        "sig_version": "INTEGER",
        "sig_header": "TEXT",
        "sig_cipher_len": "INTEGER",
        "sig_fields": "TEXT",
        "source_client": "TEXT NOT NULL DEFAULT 'claude-code'",
        "provider": "TEXT", "api": "TEXT", "usage_kind": "TEXT",
        "reasoning_tokens": "INTEGER DEFAULT 0",
        "reported_cost_input": "REAL", "reported_cost_output": "REAL",
        "reported_cost_cache_read": "REAL", "reported_cost_cache_write": "REAL",
        "reported_cost_total": "REAL",
        # Pi copies (event_dedupe.pi_copy_key): key set at ingest, flag set
        # on the later-ingested rows of a key. NULL flag = not a copy.
        "pi_copy_key": "TEXT", "pi_copy": "INTEGER",
        # Pi's own cost components (JSON) when app/pi_price_check.py
        # corrected them; NULL for rows kept as reported.
        "reported_cost_pi_raw": "TEXT",
    },
    "tool_uses": {
        "source_client": "TEXT NOT NULL DEFAULT 'claude-code'",
        "provider": "TEXT", "api": "TEXT",
        "pi_copy": "INTEGER",
    },
}

# Indexes over ALTER-added columns. These CANNOT live in SCHEMA: executescript
# runs before _migrate, so on a pre-existing events table the CREATE INDEX
# would reference a column that does not exist yet and abort the whole script.
_POST_MIGRATION_INDEXES = (
    # Partial: only signature-bearing rows (a minority of events) are ever
    # grouped by served model, so the index stays small.
    "CREATE INDEX IF NOT EXISTS idx_events_served "
    "ON events(day, model, served_model) WHERE sig_header IS NOT NULL",
    # Covering index for served_model_chips: avoids table lookups and temp
    # B-tree GROUP BY across signature-bearing rows.
    "CREATE INDEX IF NOT EXISTS idx_events_served_chips "
    "ON events(day, model, served_model, sig_version, ts_epoch, "
    "plan, account_email, org_type, org_uuid) "
    "WHERE sig_header IS NOT NULL AND model IS NOT NULL",
    # Exact Anthropic message IDs make Meridian/Pi cross-source deduplication
    # deterministic and keep the correlated canonical-row lookup indexed.
    "CREATE INDEX IF NOT EXISTS idx_events_pi_anthropic_message "
    "ON events(message_id) WHERE source_client='pi-agent' "
    "AND LOWER(provider)='anthropic' AND type='assistant'",
    "CREATE INDEX IF NOT EXISTS idx_events_claude_message "
    "ON events(message_id) WHERE source_client='claude-code' "
    "AND type='assistant'",
    # Provider quota dollars (app/provider_usage.py) need the Codex/OpenCode
    # Pi rows of up to a month. Through idx_events_billable_ts that was a
    # scan of every assistant row in the month on each /api/rate-limits.
    "CREATE INDEX IF NOT EXISTS idx_events_pi_provider_ts "
    "ON events(provider, ts_epoch) WHERE source_client='pi-agent' "
    "AND type='assistant'",
    # Only Pi rows carry a key, so the index holds Pi rows alone.
    "CREATE INDEX IF NOT EXISTS idx_events_pi_copy_key "
    "ON events(pi_copy_key) WHERE pi_copy_key IS NOT NULL",
)

# Covering index for the ledger's per-session activity scan (active time,
# prompts): it answers from the index alone instead of one table read per
# event. 172 MB and 2.4 s to build on the 2026-10-15 production copy. Its
# columns are SCHEMA columns, but very old databases lack some of them and
# are not repaired by _ADDED_COLUMNS, so it is built only when they exist
# (app/ledger_query.py falls back to the table without it).
_ACTIVITY_INDEX_COLUMNS = {"session_id", "agent_id", "ts_epoch", "is_human_prompt", "type", "pi_copy"}
_ACTIVITY_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_events_session_activity "
    "ON events(session_id, agent_id, ts_epoch, is_human_prompt, pi_copy) "
    "WHERE type IN ('user','assistant')")

# Time-leading partial index for _active_seconds range scans (avoids
# skip-scanning every historical session via idx_events_session_activity).
# Gated on column presence like _ACTIVITY_INDEX_DDL for pre-migration DBs.
_MAIN_ACTIVITY_INDEX_COLUMNS = {"ts_epoch", "session_id", "type", "is_sidechain", "agent_id"}
_MAIN_ACTIVITY_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_events_main_activity_ts "
    "ON events(ts_epoch, session_id) "
    "WHERE type IN ('user','assistant') AND is_sidechain=0 AND agent_id IS NULL")


# Created after the first key pass, so it is built empty instead of holding
# every Pi row until that pass removes them again.
_PI_UNKEYED_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_events_pi_unkeyed ON events(source_client) "
    "WHERE source_client='pi-agent' AND pi_copy_key IS NULL")

# JSON list of days whose rollups are stale. main._backfill_if_needed
# re-rolls them; daily_summary_rebuild_pending re-rolls every day instead.
ROLLUP_DAYS_KEY = 'daily_summary_rebuild_days'


def queued_rollup_days(conn) -> set[str]:
    row = conn.execute('SELECT value FROM meta WHERE key=?', (ROLLUP_DAYS_KEY,)).fetchone()
    return set(json.loads(row[0])) if row else set()


def queue_rollup_days(conn, days) -> None:
    """Add days to the durable re-roll list (caller owns the transaction)."""
    if not days:
        return
    existing = queued_rollup_days(conn)
    updated = existing | set(days)
    if updated == existing:
        return
    conn.execute('INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)',
                 (ROLLUP_DAYS_KEY, json.dumps(sorted(updated))))


def _migrate(conn) -> None:
    for table, cols in _ADDED_COLUMNS.items():
        existing = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        for col, decl in cols.items():
            if col not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")

    for ddl in _POST_MIGRATION_INDEXES:
        conn.execute(ddl)
    # A prefix of idx_events_source_ts (SCHEMA): it only cost writes.
    conn.execute("DROP INDEX IF EXISTS idx_events_source")
    # Superseded by idx_events_human_ts(ts_epoch, session_id) WHERE is_human_prompt=1.
    conn.execute("DROP INDEX IF EXISTS idx_events_human")
    event_cols = {r[1] for r in conn.execute("PRAGMA table_info(events)")}
    if _ACTIVITY_INDEX_COLUMNS <= event_cols:
        conn.execute(_ACTIVITY_INDEX_DDL)
    if _MAIN_ACTIVITY_INDEX_COLUMNS <= event_cols:
        conn.execute(_MAIN_ACTIVITY_INDEX_DDL)

    # Pi request IDs are ``pi:<40 hex>:<provider response ID>``. Older rows
    # predate message_id preservation, so recover Anthropic msg_* IDs in place.
    # The fixed offset follows _pi_namespace's stable 40-hex contract.
    backfilled = conn.execute(
        "UPDATE events SET message_id=substr(request_id, 45) "
        "WHERE source_client='pi-agent' AND LOWER(provider)='anthropic' "
        "AND type='assistant' AND message_id IS NULL "
        "AND length(request_id)>48 AND substr(request_id, 1, 3)='pi:' "
        "AND substr(request_id, 44, 5)=':msg_' "
        "AND substr(request_id, 4, 40) NOT GLOB '*[^0-9a-f]*'"
    ).rowcount

    # daily_summary is a derived rollup — if it exists in a stale shape (missing
    # account_email or missing org_type), drop and recreate from _DAILY_SUMMARY_DDL.
    # Both columns are load-bearing: account_email is the PK component; org_type is
    # required for the config-driven enterprise predicate. The table is fully derived
    # from events, so a drop+recreate is safe — startup backfill rebuilds it.
    ds_cols = {r[1] for r in conn.execute("PRAGMA table_info(daily_summary)")}
    if ds_cols and ("account_email" not in ds_cols or "org_type" not in ds_cols):
        conn.execute("DROP TABLE daily_summary")   # derived rollup — rebuilt from events
        conn.execute(_DAILY_SUMMARY_DDL)

    # A data UPDATE rowcount is not a migration version: even databases with
    # message_id already populated can have pre-canonical rollups. Commit the
    # version, invalidation and durable rebuild obligation together. The pending
    # marker survives a partially completed startup backfill (nonempty table).
    version = conn.execute(
        "SELECT value FROM meta WHERE key='meridian_pi_dedupe_version'"
    ).fetchone()
    # Version 2 adds twin-session exclusion for activity metrics.
    if version is None or version[0] != '2' or backfilled > 0:
        from .event_dedupe import mark_mirror_sessions
        mark_mirror_sessions(conn)
        conn.execute("DELETE FROM daily_summary")
        conn.execute(
            "INSERT OR REPLACE INTO meta(key,value) "
            "VALUES('meridian_pi_dedupe_version','2')")
        conn.execute(
            "INSERT OR REPLACE INTO meta(key,value) "
            "VALUES('daily_summary_rebuild_pending','1')")

    # Pi copies: ingest keys and flags its own rows. Each start keys and flags
    # the Pi rows that code without the key wrote, in the same commit as the
    # durable rebuild obligation for the days that changed.
    # The first start after the upgrade keys all Pi history this way; only
    # the days of flagged rows (and each next day) change: 13 of 266 days on
    # production.
    from .event_dedupe import mark_pi_copies
    queue_rollup_days(conn, mark_pi_copies(conn))
    conn.execute(_PI_UNKEYED_INDEX)

    # Pi Anthropic costs priced from a wrong Pi registry entry: corrected
    # once per check version (app/pi_price_check.py), in the same commit as
    # the rebuild obligation for the changed days.
    from .pi_price_check import recheck_all
    queue_rollup_days(conn, recheck_all(conn))

    # The usage fallback no longer refreshes or caches the OAuth login
    # (app/usage_fetcher.py). Drop the token pair older code kept here: it is
    # a live credential, and it rode along in every database backup.
    _secure_delete_oauth_credentials(conn)

    # Startup-only exception to the write_txn rule: this runs inside
    # _init_lock before the connection is published to any other thread, so
    # nothing can race it in-process. (Two OS processes migrating at once are
    # serialized by SQLite's own file locks + busy_timeout.)
    conn.commit()
    # A migration can leave a WAL of hundreds of MB (the first Pi copy pass:
    # about 500 MB on production). Return that disk now; journal_size_limit
    # alone keeps 64 MiB until the next checkpoint.
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _secure_delete_oauth_credentials(conn) -> None:
    """Delete the cached OAuth token pair and overwrite its bytes.

    A plain DELETE leaves the row on a free page of the file. secure_delete
    zeroes the freed content for this statement only (it costs extra writes,
    so the previous value comes back). The page goes to the WAL first; the
    TRUNCATE checkpoint at the end of _migrate writes it to the main file.
    """
    if conn.execute("SELECT 1 FROM meta WHERE key='oauth_credentials'").fetchone() is None:
        return
    before = int(conn.execute("PRAGMA secure_delete").fetchone()[0])
    conn.execute("PRAGMA secure_delete=ON")
    try:
        conn.execute("DELETE FROM meta WHERE key='oauth_credentials'")
    finally:
        conn.execute(f"PRAGMA secure_delete={before}")


def get_conn() -> sqlite3.Connection:
    global _conn, _generation
    if _conn is None:
        with _init_lock:
            if _conn is None:
                if _shutdown.is_set():
                    raise DatabaseClosed("the app is shutting down; the database stays closed")
                Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
                # cached_statements=0 is LOAD-BEARING: the per-connection
                # statement cache hands two threads executing the same SQL
                # string the same C statement object; concurrent bind/step
                # then raises SQLITE_MISUSE ("bad parameter or other API
                # misuse") or silently returns rows bound with the OTHER
                # thread's parameters (how prod attributed one account's days
                # to another on 2026-07-12). threadsafety==3 protects the
                # connection, not shared statement objects.
                conn = sqlite3.connect(DB_PATH, check_same_thread=False,
                                       cached_statements=0)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA busy_timeout=60000")
                # Bound the WAL: without a limit the file never shrinks after a
                # checkpoint (the 2026-06-23 9GB-WAL incident). 64 MiB.
                conn.execute("PRAGMA journal_size_limit=67108864")
                conn.execute(TEMP_STORE_PRAGMA)
                conn.row_factory = sqlite3.Row
                conn.executescript(SCHEMA)
                _migrate(conn)
                _conn = conn
                _generation += 1
    return _conn


def open_conn() -> sqlite3.Connection:
    """App startup: clear a previous shutdown and open the shared connection."""
    _shutdown.clear()
    return get_conn()


def begin_shutdown() -> None:
    """App shutdown starts: background writes skip, get_conn() never reopens."""
    _shutdown.set()


def shutting_down() -> bool:
    return _shutdown.is_set()


def generation() -> int:
    """Identity of the current shared connection (see background_write)."""
    return _generation


@contextmanager
def background_write(expected_generation: int | None = None):
    """Write transaction for background threads, or None to skip the write.

    Background work (fits, caches, prewarm) must never open or reopen the
    shared connection, and must never write after the shutdown started:
    close_conn() would close the connection under it, which crashes sqlite.
    This yields None (the caller skips its write) when the shutdown started,
    when the shared connection is closed, or when it is not the connection of
    expected_generation (a test swapped the database). The check and the
    write hold WRITE_LOCK, which close_conn() also takes, so the connection
    cannot close during the write.
    """
    with WRITE_LOCK:
        conn = _conn
        if (conn is None or _shutdown.is_set()
                or (expected_generation is not None and expected_generation != _generation)):
            yield None
            return
        with write_txn(conn) as c:
            yield c


@contextmanager
def read_conn(*, snapshot=False):
    """Independent read-only connection for concurrent quota HTTP requests.

    SQLite serializes statements on a connection; sharing the ingest connection
    would leave even a tiny meta lookup waiting behind a long event aggregation.
    Startup owns schema initialization, not these latency-sensitive readers.

    snapshot=True opens one read transaction, so every SELECT in the block
    sees the same WAL snapshot: a commit between a meta read and a history
    read (for example a compacted tail moving forward) cannot mix two states.
    Keep such blocks short: the hourly TRUNCATE checkpoint waits for them.
    """
    conn = sqlite3.connect(Path(DB_PATH).resolve().as_uri() + "?mode=ro",
                           uri=True, timeout=5, cached_statements=0,
                           isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute(TEMP_STORE_PRAGMA)
    try:
        if snapshot:
            conn.execute("BEGIN")
        yield conn
    finally:
        conn.close()


@contextmanager
def write_txn(conn: sqlite3.Connection | None = None):
    """One write transaction at a time on the shared connection.

    Owns commit/rollback under WRITE_LOCK, so a concurrent thread can never
    commit half of this transaction or roll it back. Every code path that
    writes to the DB must go through this — a raw conn.commit() outside the
    lock re-opens the cross-thread bleed this exists to prevent.

    `conn` lets helpers that take a connection parameter keep their contract;
    it defaults to the shared singleton (in production they are the same).
    """
    conn = conn if conn is not None else get_conn()
    with WRITE_LOCK:
        depth = getattr(_txn_depth, "value", 0)
        _txn_depth.value = depth + 1
        try:
            yield conn
            if depth == 0:
                conn.commit()
        except BaseException:
            # BaseException, not Exception: a KeyboardInterrupt/SystemExit
            # mid-write must not leave an open transaction for the next
            # writer to commit.
            if depth == 0:
                conn.rollback()
            raise
        finally:
            _txn_depth.value = depth


def checkpoint_wal() -> None:
    """Best-effort truncating WAL checkpoint (called from the hourly sweep).

    TRUNCATE blocks briefly for readers/writers via busy_timeout; combined
    with journal_size_limit this keeps the WAL from growing unbounded when
    the passive autocheckpoint can't keep up or a reader pins the read mark.
    """
    with WRITE_LOCK:
        if _conn is None or _shutdown.is_set():
            return
        _conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def close_conn():
    global _conn, _generation
    # WRITE_LOCK: never close under a running write transaction (a
    # background_write in flight finishes first).
    with WRITE_LOCK:
        if _conn is not None:
            _conn.close()
            _conn = None
            _generation += 1
