#!/bin/bash
# Shared HTTP POST helper for Claude Code hooks.
# Retries up to 3 times with 1s backoff. Logs failures to stderr.
#
# Usage: relay-post.sh <endpoint-path> <json-payload>
#   e.g.: relay-post.sh /api/light '{"state":"working"}'
#
# Config:
#   Env vars: NOTIFY_RELAY_URL, NOTIFY_RELAY_TOKEN
#   Or files: ~/.config/notify-relay-url, ~/.config/notify-relay-token

RELAY_URL="${NOTIFY_RELAY_URL:-$(cat ~/.config/notify-relay-url 2>/dev/null)}"
RELAY_TOKEN="${NOTIFY_RELAY_TOKEN:-$(cat ~/.config/notify-relay-token 2>/dev/null)}"
[ -z "$RELAY_URL" ] || [ -z "$RELAY_TOKEN" ] && exit 0

RELAY_URL="${RELAY_URL%/}"

# Require HTTPS, or plaintext HTTP strictly on loopback, with no userinfo,
# query string, fragment, or whitespace so bearer tokens never leave over
# cleartext non-loopback links.
case "$RELAY_URL" in
  *[[:space:]]*|*"?"*|*"#"*)
    echo "[relay-post] Refusing invalid relay URL" >&2
    exit 1
    ;;
esac

case "$RELAY_URL" in
  https://*)
    _rest="${RELAY_URL#https://}"
    CURL_PROTO_ARGS=(--proto '=https' --tlsv1.2)
    ;;
  http://localhost|http://localhost:*|http://localhost/*|\
  http://127.0.0.1|http://127.0.0.1:*|http://127.0.0.1/*|\
  http://\[::1\]|http://\[::1\]:*|http://\[::1\]/*)
    _rest="${RELAY_URL#http://}"
    CURL_PROTO_ARGS=(--proto '=http')
    ;;
  *)
    echo "[relay-post] Refusing non-HTTPS non-loopback relay URL" >&2
    exit 1
    ;;
esac

_authority="${_rest%%/*}"
case "$_authority" in
  ""|*@*)
    echo "[relay-post] Refusing relay URL with empty host or embedded credentials" >&2
    exit 1
    ;;
esac

ENDPOINT="$1"
PAYLOAD="$2"

case "$ENDPOINT" in
  ""|*[[:space:]]*|*"?"*|*"#"*|*../*|*/..)
    echo "[relay-post] Refusing invalid endpoint path" >&2
    exit 1
    ;;
  /*) ;;
  *)
    echo "[relay-post] Refusing endpoint path without leading slash" >&2
    exit 1
    ;;
esac

for attempt in 1 2 3; do
  if curl -s -f "${CURL_PROTO_ARGS[@]}" --connect-timeout 3 --max-time 8 \
    -X POST "$RELAY_URL$ENDPOINT" \
    -H "Authorization: Bearer $RELAY_TOKEN" \
    -H "Content-Type: application/json" \
    -d "$PAYLOAD" >/dev/null 2>&1; then
    exit 0
  fi
  [ "$attempt" -lt 3 ] && sleep 1
done

echo "[relay-post] Failed after 3 attempts: $ENDPOINT" >&2
exit 1
