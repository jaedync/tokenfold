"""Import agy-quota observations into provider history, not the live snapshots.

Run: python -m migrate.import_agy_quota_history --jsonl history.jsonl --db quota.db --dry-run
"""

import argparse
import json
import runpy
import sqlite3
import sys
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from app.db import PROVIDER_HISTORY_DDL, TEMP_STORE_PRAGMA, write_txn
from app.limit_compaction import RETENTION_DAYS, can_move_tail
from app.provider_history import history_rows, insert_backfill, move_import_tails

# The standalone reporter owns bucket aliases, fractional precision and ISO parsing.
parse_snapshot = runpy.run_path(str(ROOT / "client/antigravity-push.py"))["parse_quota_snapshot"]


def _observations(doc, now):
    if not isinstance(doc, dict) or doc.get("ok") is not True:
        return
    windows = doc.get("windows")
    if not isinstance(windows, list):
        return
    active = [w for w in windows if isinstance(w, dict) and w.get("disabled", False) is False]
    for snap in parse_snapshot({"schema": 1, "read_at": doc.get("read_at"), "windows": active}):
        t = snap["observed_at_epoch"]
        if not now - RETENTION_DAYS * 86400 <= t <= now:
            continue
        for w in snap["windows"]:
            if w["resets_at_epoch"] > t:
                yield (snap["provider"], w["key"]), t, (w["pct"], w["resets_at_epoch"])


def _read(path, now):
    streams = defaultdict(dict)
    lines = valid = 0
    with path.open("rb") as src:
        for raw in src:
            lines += 1
            try:
                doc = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError):
                continue
            for stream, t, values in _observations(doc, now):
                valid += 1
                streams[stream].setdefault(t, values)
    return streams, {"lines": lines, "observations": valid}


def _missing(conn, key, samples):
    # Sort before compaction. A newer live sample must not suppress an older
    # backfill. At equal times the stored value takes precedence.
    stored = history_rows(conn, key, min(samples), max(samples))
    existing = {r["fetched_epoch"]: (r["utilization"], r["resets_at_epoch"]) for r in stored}
    kept, moved = [], []
    for t, (pct, reset) in sorted((samples | existing).items()):
        if can_move_tail(kept[-2:][::-1], t, pct, reset):
            old = kept.pop()
            if old[0] in existing and samples.get(old[0]) == old[1:]:
                moved.append(old[0])
        kept.append((t, pct, reset))
    return len(kept), [row for row in kept if row[0] not in existing], moved


def _open(path, dry_run):
    if dry_run and path.exists():
        conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='provider_limit_readings'").fetchone():
            return conn
        conn.close()
    conn = sqlite3.connect(":memory:" if dry_run else path, timeout=60)
    if not dry_run:
        conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(PROVIDER_HISTORY_DDL)
    return conn


def import_history(path, db, scope, machine, dry_run=False):
    if scope != "personal" or not 1 <= len(machine) <= 128:
        raise ValueError("Use personal scope and a machine name of 1 to 128 characters.")
    if db.exists() and path.samefile(db):
        raise ValueError("Use a separate file for the database.")
    now = time.time()
    streams, stats = _read(path, now)
    compacted = missing = 0
    with closing(_open(db, dry_run)) as conn, write_txn(conn):
        conn.row_factory = sqlite3.Row
        conn.execute(TEMP_STORE_PRAGMA)
        conn.execute("BEGIN" if dry_run else "BEGIN IMMEDIATE")
        for stream, samples in streams.items():
            key = (scope, *stream)
            count, rows, moved = _missing(conn, key, samples)
            compacted += count
            missing += len(rows)
            if not dry_run:
                move_import_tails(conn, key, moved, machine)
                insert_backfill(conn, key, ((*row, machine) for row in rows), now)
    return {**stats, "compacted": compacted, "missing": missing,
            "inserted": 0 if dry_run else missing, "dry_run": dry_run}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--scope", choices=["personal"], default="personal")
    parser.add_argument("--machine", default="agy-quota")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        stats = import_history(args.jsonl, args.db, args.scope, args.machine, args.dry_run)
    except (OSError, sqlite3.Error, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
