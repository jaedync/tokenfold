#!/bin/sh
# tokenfold-update.sh — self-update the installed hook client from GitHub.
#
# Spawned DETACHED by tokenfold-usage-push.sh after each debounced push, so it
# can never slow down or fail a hook. Cheap check first: the latest commit sha
# touching client/ on main (one small GitHub API call) vs the local stamp.
# On change, download the tarball PINNED to that sha and re-run the DOWNLOADED
# install-tokenfold-hook.sh — never the installed copy, which would overwrite
# a script while it executes. The installer is idempotent: it copies the hook
# scripts (including this one), reconciles hook registration in settings.json,
# resolves URL/token from ~/.config, and verifies against the server. The
# stamp only advances when the installer exits 0, so failures retry on the
# next push while the existing scripts keep working.
#
# Kill switch: TOKENFOLD_NO_UPDATE=1
# Test seams:  TOKENFOLD_UPDATE_API / TOKENFOLD_UPDATE_TARBALL_BASE (file:// ok)

[ -n "$TOKENFOLD_NO_UPDATE" ] && exit 0

HOOKS_DIR="$HOME/.claude/usage-telemetry"
STAMP="$HOOKS_DIR/.client-sha"
LOCK="$HOOKS_DIR/.update-lock"
FLOCK_FILE="$HOOKS_DIR/.update-lock.flock"
LOG="$HOOKS_DIR/update.log"
API="${TOKENFOLD_UPDATE_API:-https://api.github.com/repos/jaedync/tokenfold/commits?path=client&per_page=1}"
TARBALL_BASE="${TOKENFOLD_UPDATE_TARBALL_BASE:-https://codeload.github.com/jaedync/tokenfold/tar.gz}"

mkdir -p "$HOOKS_DIR" 2>/dev/null

# Serialize single-flight execution with an OS-managed non-blocking flock
# (released automatically by the kernel on exit, crash, signal, or reboot —
# eliminating stale-lock TOCTOU races and PID-reuse wedges).
if [ "${_TOKENFOLD_UPDATE_LOCKED:-}" != "1" ]; then
  exec python3 -c '
import fcntl, os, sys, uuid
lock_file, script = sys.argv[1], sys.argv[2]
fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    os._exit(0)
os.set_inheritable(fd, True)
env = dict(os.environ, _TOKENFOLD_UPDATE_LOCKED="1",
           _TOKENFOLD_LOCK_TOKEN=f"{os.getpid()}-{uuid.uuid4().hex}")
os.execve("/bin/sh", ["/bin/sh", script] + sys.argv[3:], env)
' "$FLOCK_FILE" "$0" "$@"
fi

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG"; }

# Keep the log bounded (~100KB cap, halved when hit).
if [ -f "$LOG" ] && [ "$(wc -c < "$LOG" 2>/dev/null || echo 0)" -gt 100000 ]; then
  tail -c 50000 "$LOG" > "$LOG.tmp" 2>/dev/null && mv "$LOG.tmp" "$LOG"
fi

# Back-compat guard for a legacy pre-flock .update-lock directory (held by an
# older client version or external holder). Because this process already holds
# FLOCK_FILE exclusively, no second new-style updater can race here.
LOCK_TOKEN="${_TOKENFOLD_LOCK_TOKEN:-$$-$(date +%s)}"
acquire_lock_dir() {
  if mkdir "$LOCK" 2>/dev/null; then
    return 0
  fi
  lock_pid=$(cat "$LOCK/pid" 2>/dev/null || true)
  # Only a flock holder writes a token. This process holds the flock, so the
  # writer is gone, even when a new process has its PID (after a reboot).
  [ -f "$LOCK/token" ] && lock_pid=0
  case "$lock_pid" in
    "")
      # Fresh empty lock dir (<=1 min) may belong to an older client in flight.
      [ -n "$(find "$LOCK" -maxdepth 0 -mmin +1 2>/dev/null)" ] || return 1
      ;;
    0|*[!0-9]*)
      # PID 0 or non-numeric content is never a valid user process; reclaim.
      ;;
    *)
      # Live PID still owns the legacy lock dir — never steal it.
      if kill -0 "$lock_pid" 2>/dev/null; then
        return 1
      fi
      ;;
  esac
  rm -rf "$LOCK"
  mkdir "$LOCK" 2>/dev/null
}

acquire_lock_dir || exit 0
printf '%s\n' "$$" > "$LOCK/pid"
printf '%s\n' "$LOCK_TOKEN" > "$LOCK/token"

TMPD=""
cleanup() {
  [ -n "$TMPD" ] && rm -rf "$TMPD"
  if [ -n "$LOCK_TOKEN" ] && [ "$(cat "$LOCK/token" 2>/dev/null || true)" = "$LOCK_TOKEN" ]; then
    rm -rf "$LOCK"
  fi
}
on_signal() {
  trap - EXIT
  cleanup
  exit "$1"
}
trap cleanup EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP

# Latest client/ commit sha. Any network/HTTP/parse failure = silent skip.
# Enforce HTTPS TLS 1.2+ for remote calls; allow file:// only via explicit test seams.
case "$API" in
  https://*)
    sha=$(curl -fsS --proto '=https' --tlsv1.2 --proto-redir '=https' -m 10 -H "User-Agent: tokenfold-update" "$API" 2>/dev/null \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["sha"])' 2>/dev/null)
    ;;
  file://*)
    [ -n "${TOKENFOLD_UPDATE_API:-}" ] || exit 0
    sha=$(curl -fsS --proto '=file' -m 10 "$API" 2>/dev/null \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["sha"])' 2>/dev/null)
    ;;
  *)
    log "refusing non-HTTPS update API URL"
    exit 0
    ;;
esac
# Strict 40-char lowercase-hex guard: the sha is interpolated into a URL, so
# anything else (short/long hex, API error body, tampered response) is rejected.
case "$sha" in
  ""|*[!0123456789abcdef]*) exit 0 ;;
esac
[ "${#sha}" -eq 40 ] || exit 0
[ "$sha" = "$(cat "$STAMP" 2>/dev/null)" ] && exit 0

log "new client sha $sha (local: $(cat "$STAMP" 2>/dev/null || echo none))"

TMPD=$(mktemp -d) || exit 0
case "$TARBALL_BASE" in
  https://*)
    if ! curl -fsSL --proto '=https' --tlsv1.2 --proto-redir '=https' -m 120 \
        -H "User-Agent: tokenfold-update" "$TARBALL_BASE/$sha" 2>/dev/null \
        | tar -xzf - -C "$TMPD" 2>/dev/null; then
      log "download/extract failed — will retry next push"
      exit 0
    fi
    ;;
  file://*)
    [ -n "${TOKENFOLD_UPDATE_TARBALL_BASE:-}" ] || exit 0
    if ! curl -fsSL --proto '=file' -m 120 "$TARBALL_BASE/$sha" 2>/dev/null \
        | tar -xzf - -C "$TMPD" 2>/dev/null; then
      log "download/extract failed — will retry next push"
      exit 0
    fi
    ;;
  *)
    log "refusing non-HTTPS update tarball URL"
    exit 0
    ;;
esac

installer=$(find "$TMPD" -name install-tokenfold-hook.sh -path '*/client/*' 2>/dev/null | head -1)
if [ -z "$installer" ]; then
  log "installer missing from tarball — will retry next push"
  exit 0
fi

# TOKENFOLD_NO_UPDATE guards against any recursive update spawn; --no-push
# avoids colliding with the concurrent detached push or watch daemon on
# ~/.tokenfold-push.lock while still running the /api/ingest auth probe.
if TOKENFOLD_NO_UPDATE=1 bash "$installer" --no-push >> "$LOG" 2>&1; then
  printf '%s' "$sha" > "$STAMP"
  log "client updated to $sha"
else
  log "installer failed — stamp not advanced, will retry next push"
fi
exit 0
