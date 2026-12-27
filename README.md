# Tokenfold

Analytics dashboard for [Claude Code](https://docs.anthropic.com/en/docs/claude-code) that aggregates usage across multiple machines into a single view. Track sessions, token costs, model usage, active coding time, and more.

A lightweight client runs on each machine (via cron or launchd), pushing session events to a central server. The server deduplicates, stores everything in SQLite, and serves a Bauhaus-styled dashboard.

![Tokenfold Dashboard](static/screenshot.png)

## Features

- Aggregate token data from every device into one dashboard
- Captures Claude Desktop session titles, MCP toggle state, and lifecycle metadata (macOS only)
- Per-model, per-day, per-project cost breakdown with live LiteLLM pricing
- Active time tracking: thinking time, tool execution, main sessions, subagents
- Per-machine stats for prompts, tokens, and costs
- Weekly budget utilization gauge via Anthropic's OAuth API
- Personal provider limit groups for Claude, Codex, OpenCode Go, and observed OpenCode Zen spend
- 24-hour hourly activity heatmap
- Stdlib-only Python client, no pip install needed
- Message content is stripped before sending; only metadata and token counts are transmitted

## Quick Start

### 1. Deploy the server

```bash
git clone https://github.com/jaedync/tokenfold.git
cd tokenfold
cp .env.example .env
# Edit .env - set STATS_API_KEY and DASHBOARD_PASSWORD to random secrets
docker compose up -d
```

The dashboard is now at `http://localhost:5000`.

### 2. Set up the client

Copy `client/claude-stats-push.py` to each machine you use Claude Code on.

**Linux (cron):**

```bash
# Copy the script
cp client/claude-stats-push.py ~/tokenfold-push.py

# Add to crontab (runs every 5 minutes)
(crontab -l 2>/dev/null; echo "*/5 * * * * TOKENFOLD_URL=https://your-server.example.com TOKENFOLD_API_KEY=your-secret python3 ~/tokenfold-push.py") | crontab -
```

**macOS (launchd — recommended):**

> macOS note: always use launchd, not cron. macOS `cron` runs with a minimal PATH that resolves `python3` to Apple’s stock `/usr/bin/python3`, which is Python 3.9 on current macOS versions. The script is written for Python 3.9+ via `from __future__ import annotations`, so stock Python works fine — but launchd is the conventional macOS user-agent runner and survives reboots cleanly.

```bash
# Copy the script
cp client/claude-stats-push.py /usr/local/bin/tokenfold-push.py

# Copy and edit the plist
cp client/com.tokenfold.push.plist ~/Library/LaunchAgents/
# Edit ~/Library/LaunchAgents/com.tokenfold.push.plist: set TOKENFOLD_URL and TOKENFOLD_API_KEY

# Load (starts immediately since RunAtLoad=true)
launchctl load ~/Library/LaunchAgents/com.tokenfold.push.plist

# Tail the log to verify
tail -f /tmp/tokenfold-push.log
```

### Antigravity reporter (optional)

Install this reporter only on a personal machine that runs Antigravity. It uses Python 3.9 or later and no extra packages.

The reporter sends model IDs, conversation IDs, step numbers, times, and token counts. It does not send prompts, replies, tool arguments, or paths.

The reporter reads `agy-quota/latest.json` from `$XDG_STATE_HOME` or `~/.local/state`. If set, `AGY_QUOTA_STATE_DIR` selects the folder that contains `latest.json`. Keep `agy-quota.timer` active to update this file. The reporter does not run `agy`.

Configure `TOKENFOLD_URL` and `TOKENFOLD_API_KEY` or use the existing files below. The URL must use HTTPS unless it points to loopback.

| Setting | File fallback |
|---------|---------------|
| `TOKENFOLD_URL` | `~/.config/notify-relay-url` |
| `TOKENFOLD_API_KEY` | `~/.config/tokenfold-api-key`, then `~/.config/notify-relay-token` |

On Linux with systemd, install the reporter and its user timer after the server supports Antigravity ingest:

```sh
install -d ~/.local/bin ~/.config/systemd/user
install -m 755 client/antigravity-push.py ~/.local/bin/tokenfold-antigravity-push.py
install -m 644 client/systemd/tokenfold-antigravity.service client/systemd/tokenfold-antigravity.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now tokenfold-antigravity.timer
```

Use `journalctl --user -u tokenfold-antigravity.service` to check the reporter. Do not add a second cron job.

In the personal scope, see **All windows** on **Runway** for the Antigravity limits. Gemini shows an estimated API-equivalent capacity when the poller has a calibration. Claude/GPT shows percentages only. See **Ledger** for recorded spend at list price.

### Provider limit history

On **Runway**, select a long window in **All windows** to see the readings and reset markers.
In the personal scope, open **History**. Select a provider in **Limit windows** to see the last 30 days.
The 5-hour charts show only early resets. A gap of more than one hour breaks the History line.

Tokenfold keeps 400 days of history for each scope, provider, and window key.
It keeps both ends of a flat period and one reading per 10 minutes during regular polls.
Only reports with valid observation times supply the history.
For a missing time or a clock more than 300 seconds ahead, the live gauge can use the receipt time.
A fresh dated report takes priority.
The daily task packs closed UTC days without rounding the readings.
A provider reset requires a fall of at least 0.1 percentage point. The server combines events within 20 minutes.
It checks for early resets before it rounds times down to whole minutes.
The API uses all readings for the summary and returns up to 400 chart points.

To import personal Antigravity history, use a copy of the log and an explicit SQLite file.
Run this command from the repository root:

```sh
python -m migrate.import_agy_quota_history --jsonl history.jsonl --db quota.db --scope personal --machine quota --dry-run
```

Check the counts. Remove `--dry-run` to insert the missing readings.
The importer preserves existing values at matching times and leaves the live snapshots unchanged.

### Client Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `TOKENFOLD_URL` | *(required)* | Server URL (e.g. `https://your-server.example.com`) |
| `TOKENFOLD_API_KEY` | *(required)* | API key matching the server's `STATS_API_KEY` |
| `TOKENFOLD_MACHINE` | hostname | Display name for this machine |
| `TOKENFOLD_VERBOSE` | `0` | Set to `1` for debug logging to stderr |
| `TOKENFOLD_CURSOR` | `~/.tokenfold-cursor.json` | Cursor file path (tracks sync progress) |

Legacy `CLAUDE_STATS_*` env vars are still supported as fallbacks.

### Server Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `STATS_API_KEY` | *(required)* | API key for authenticating client pushes |
| `TOKENFOLD_READ_API_KEY` | *(empty)* | Optional read-only key for `GET /api/ha` only (display hosts). Every write route refuses it. Empty disables it |
| `DASHBOARD_USER` | `admin` | User name for the dashboard login (HTTP Basic auth) |
| `DASHBOARD_PASSWORD` | *(required)* | Password for the dashboard login. When it is empty, the dashboard answers 503 |
| `TOKENFOLD_ALLOW_UNAUTHENTICATED_DASHBOARD` | `0` | Local development only: `1` opens the dashboard when `DASHBOARD_PASSWORD` is empty |
| `TZ` | `America/Chicago` | Timezone for daily bucketing |
| `DB_PATH` | `/app/data/tokenfold.db` | SQLite database path |
| `STATS_OWNER` | *(empty)* | Display name shown on the dashboard |
| `NOTIFY_TOKEN` | *(empty)* | Auth token for `/api/notify` (falls back to `STATS_API_KEY`) |
| `AGENT_STATE_READ_TOKEN` | *(empty)* | Read-only bearer token for `/api/agent-state`, `/api/agent-events` and `GET /api/light`. When it is set, `NOTIFY_TOKEN` can only write |
| `HA_URL` | *(empty)* | Home Assistant URL (e.g. `http://homeassistant.local:8123`) |
| `HA_TOKEN` | *(empty)* | Home Assistant long-lived access token |
| `HA_DEVICES` | *(empty)* | Comma-separated HA notify targets (e.g. `mobile_app_phone`) |

### Claude quota collector (optional)

If a [Meridian](https://github.com/rynfar/meridian) proxy with a Claude Pro or Max login runs on the server host, the `quota-collector` service keeps Claude quota current at all times. Without it, quota arrives only while a Pi session reports it.

```bash
# .env
COMPOSE_PROFILES=meridian

docker compose up -d --build
docker logs tokenfold-quota-collector   # logs only health changes
```

The service polls `MERIDIAN_URL` (loopback only, default `http://127.0.0.1:3456`) every 120 seconds and posts to `POST /api/usage/claude` with `STATS_API_KEY`. Anthropic rate-limits the OAuth usage endpoint for each token. A 60-second poll got HTTP 429 on every second request, so 120 seconds gives the same freshness without rejected requests. The service uses host networking to reach Meridian on loopback, publishes no port, and runs as an unprivileged user on a read-only filesystem. `COLLECTOR_MACHINE` (default: the host name) labels the reports. `COLLECTOR_INTERVAL_S` (30 to 3600) changes the cadence. `TOKENFOLD_URL` must use https unless it is a loopback address.

## Notification Relay (optional)

Tokenfold includes an optional notification relay that forwards Claude Code hook events to [Home Assistant](https://www.home-assistant.io/) as mobile push notifications. Get notified when Claude finishes a response, needs permission, or asks a question.

### Server setup

Set these environment variables (or add to `.env`):

```bash
NOTIFY_TOKEN=a-random-secret         # Auth token for hook scripts
HA_URL=http://homeassistant.local:8123
HA_TOKEN=your-long-lived-access-token
HA_DEVICES=mobile_app_phone1,mobile_app_phone2
```

If these are left empty, the `/api/notify` endpoint still works but silently skips the HA relay.

### Claude Code hook setup

On each machine you want notifications from:

```bash
# Save your Tokenfold server URL and notify token
echo "https://your-tokenfold-server.example.com" > ~/.config/notify-relay-url
echo "your-notify-token" > ~/.config/notify-relay-token

# Copy the hook script
cp client/notify-relay.sh ~/notify-relay.sh
```

Then add to `~/.claude/settings.json`:

```json
{
  "hooks": {
    "Stop": [{ "hooks": [{ "type": "command", "command": "bash ~/notify-relay.sh", "timeout": 10 }] }],
    "Notification": [{ "hooks": [{ "type": "command", "command": "bash ~/notify-relay.sh", "timeout": 10 }] }]
  }
}
```

### Codex hook setup

```bash
# Copy the hook script
cp client/codex-notify-relay.sh ~/codex-notify-relay.sh
```

Add to `~/.codex/config.toml`:

```toml
notify = ["bash", "~/codex-notify-relay.sh"]
```

## Architecture

```
Claude Code CLI  ->  ~/.claude/projects/**/*.jsonl
                        |
              client/claude-stats-push.py  (cron, every 5min)
                        |
              POST /api/ingest  (X-API-Key auth, Claude JSONL batches)
              POST /api/ingest/pi (X-API-Key auth, typed Pi normalized batches)
              POST /api/provider-usage (X-API-Key auth, best-effort quota snapshots)
                        |
              app/ingest.py  (privacy-safe normalization and ID namespacing)
                        |
              SQLite  (WAL mode, events + tool_uses tables)
                        |
              app/aggregator.py  (cached rebuild on invalidation)
                        |
              GET /  (dashboard; GET /classic: the old one)
              GET /api/stats  (JSON API)
```

## API Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `GET` | `/` | Basic | Dashboard: Runway, Ledger, History, Lab (`/next` is an alias) |
| `GET` | `/classic` | Basic | The old dashboard |
| `GET` | `/api/stats` | Basic | Full stats JSON |
| `GET` | `/api/stats/version` | Basic | Cache version (for polling) |
| `POST` | `/api/ingest` | `X-API-Key` | Ingest Claude Code JSONL session events |
| `POST` | `/api/ingest/pi` | `X-API-Key` | Ingest typed, privacy-scrubbed Pi Agent events; provider-aware reported costs and required dotfleet `work`/`personal` account class |
| `POST` | `/api/desktop-metadata` | `X-API-Key` | Ingest Claude Desktop session metadata (macOS) |
| `POST` | `/api/usage` | `X-API-Key` | Push Anthropic OAuth usage/quota data (Claude-only; not Pi) |
| `POST` | `/api/usage/claude` | `X-API-Key` | Personal Claude quota observed through Meridian (Pi reporter and `quota-collector`) |
| `POST` | `/api/provider-usage` | `X-API-Key` | Merge best-effort Codex/OpenCode quota snapshots from Pi, filed under the reporter's `account_class` (work = enterprise scope, personal = personal scope) |
| `GET` | `/api/provider-limit-history` | Basic | Read one provider window. Use `scope`, `provider`, `bucket` and `hours` (default 168, maximum 9600). Use the exact window key from `/api/runway`. |
| `POST` | `/api/notify` | `Bearer` | Notification relay to Home Assistant |
| `GET` | `/health` | No | Health check |

## Development

```bash
pip install -r requirements.txt
STATS_API_KEY=test TOKENFOLD_ALLOW_UNAUTHENTICATED_DASHBOARD=1 uvicorn app.main:app --reload --host 127.0.0.1 --port 5000
```

## License

MIT
