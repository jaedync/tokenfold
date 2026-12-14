"""Multi-provider generalization tests across Runway, Now, Today, and selectors.

Verifies that subscription plans beyond Claude (OpenAI Codex, OpenCode Go,
Google AI Ultra, Antigravity, Local GPU) are first-class across binding rules,
live burn attribution, today breakdowns, trajectory bounds, and /next selectors.
"""
import json
import shutil
import subprocess
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import app.config
from app import agent_state
from app.runway_rules import binding
from app.tests._now_support import insert_event
from app.tests._support import TempDBTestCase

ROOT = Path(__file__).resolve().parents[2]
SELECT_JS = ROOT / "static" / "next" / "js" / "select.js"
LEDGER_MODEL_JS = ROOT / "static" / "next" / "js" / "panels" / "ledger-model.js"
NOW = 1_800_000_000.0
WEEK_S = 7 * 86400
FIVE_H_S = 5 * 3600


def _w(id_, provider, kind="long", pct=40.0, projected=None, resets_in=3 * 86400,
       reaches=None, tight=None, state="on", stale=False):
    pace = None if state is None else {
        "pace_state": state, "expected_pct": 50.0, "projected_pct": projected,
        "reaches_100_epoch": reaches, "elapsed_fraction": 0.5,
    }
    return {
        "id": id_, "provider": provider, "kind": kind, "pct": pct,
        "resets_at": NOW + resets_in, "pace": pace, "tight_epoch": tight,
        "stale": stale,
    }


class StaleCalmBindingTest(unittest.TestCase):
    def test_stale_claude_never_blocks_fresh_non_claude_hero_when_calm(self):
        # When Claude's quota snapshot is stale (expired OAuth or unused plan)
        # and a fresh Codex or OpenCode Go window exists, the fresh plan binds.
        ws = [
            _w("claude:seven_day", "claude", pct=20.0, projected=40.0, stale=True),
            _w("codex:primary", "codex", pct=30.0, projected=55.0, stale=False),
            _w("opencode-go:weekly", "opencode-go", pct=18.0, projected=35.0, stale=False),
        ]
        self.assertEqual(binding(ws, NOW), "codex:primary")

    def test_stale_at_risk_window_does_not_disrupt_calm_fresh_default(self):
        ws = [
            _w("claude:seven_day", "claude", pct=9.0, state="too_early", stale=False),
            _w("codex:primary", "codex", pct=95.0, projected=140.0,
               reaches=NOW + 3600, state="above", stale=True),
        ]
        self.assertEqual(binding(ws, NOW), "claude:seven_day")

    def test_google_ai_ultra_can_bind_as_hero(self):
        ws = [
            _w("google-ai-ultra:weekly", "google-ai-ultra", pct=45.0, projected=75.0, stale=False),
        ]
        self.assertEqual(binding(ws, NOW), "google-ai-ultra:weekly")


class GoogleAiUltraQuotaPlanTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()
        self.now = time.time()
        self.http = self.client()

    def test_google_ai_ultra_snapshot_costs_runway_and_trajectory(self):
        ts = datetime.fromtimestamp(self.now - 600, timezone.utc).isoformat().replace("+00:00", "Z")
        ingest = self.http.post(
            "/api/ingest/pi",
            json={
                "machine": "workstation", "account_class": "personal",
                "project_dir": "/proj", "session_file": "ultra.jsonl",
                "cursor": {"last_line_num": 0},
                "events": [{
                    "event_id": "u1", "timestamp": ts, "session_id": "s-ultra",
                    "kind": "assistant", "provider": "google-ai-ultra",
                    "model": "gemini-4-neon", "request_id": "req-ultra-1",
                    "usage": {"input": 1_000_000, "output": 100_000, "cost_total": 0.0},
                }],
            },
            headers={"X-API-Key": self.api_key},
        )
        self.assertEqual(ingest.status_code, 200, ingest.text)

        snap = self.http.post(
            "/api/provider-usage",
            json={
                "machine": "workstation", "account_class": "personal",
                "limits": [{
                    "provider": "google-ai-ultra",
                    "observed_at_epoch": self.now - 30,
                    "plan": "ultra",
                    "windows": [{
                        "key": "weekly", "label": "Weekly limit", "pct": 20.0,
                        "resets_at_epoch": self.now + 3 * 86400,
                        "window_seconds": WEEK_S,
                    }],
                }],
            },
            headers={"X-API-Key": self.api_key},
        )
        self.assertEqual(snap.status_code, 200, snap.text)

        rw = self.http.get("/api/runway?scope=personal")
        self.assertEqual(rw.status_code, 200, rw.text)
        body = rw.json()
        self.assertEqual(body["binding"], "google-ai-ultra:weekly")
        ws = {w["id"]: w for w in body["windows"]}
        ultra = ws["google-ai-ultra:weekly"]
        self.assertEqual(ultra["label"], "Google AI Ultra · Weekly limit")
        # 1M input ($3) + 100k output ($1.50) = $4.50 -> at 20%, $0.225/pt, $18 left.
        self.assertAlmostEqual(ultra["usd_spent"], 4.5, places=2)
        self.assertAlmostEqual(ultra["usd_per_point"], 0.225, places=4)
        self.assertAlmostEqual(ultra["usd_left"], 18.0, places=2)

        traj = self.http.get("/api/runway/trajectory", params={
            "scope": "personal", "window": "google-ai-ultra:weekly",
        })
        self.assertEqual(traj.status_code, 200, traj.text)
        self.assertEqual(traj.json()["window"], "google-ai-ultra:weekly")
        self.assertEqual(traj.json()["end"] - traj.json()["start"], WEEK_S)


class MultiProviderBindingRateAndNowTodayTest(TempDBTestCase):
    def setUp(self):
        super().setUp()
        self.freeze_pricing()
        agent_state.reset()
        import app.binding_rate as br
        import app.now_machines as nm
        import app.now_sessions as ns
        import app.today_typical as tt
        ns.reset_cache()
        br._CACHE.clear()
        nm.clear_cache()
        tt.clear_cache()
        for cache in (br._CACHE, nm._DIRECTORY, tt._PROFILE):
            p = mock.patch.object(cache, "wait_s", 5.0)
            p.start()
            self.addCleanup(p.stop)
        self.now = time.time()
        from app.main import app as fastapi_app
        self.http = TestClient(fastapi_app)

    def test_codex_binding_window_computes_live_session_burn_share(self):
        # Codex is the only / binding subscription plan: live Codex Pi sessions
        # must report share_of_binding_pct_per_h; Claude sessions must not.
        insert_event(
            self.conn, "c1", session="pi:ns1:codex-sid", ts=self.now - 600,
            model="gpt-6.3-astra", client="pi-agent", provider="openai-codex",
            reported_total=10.0, machine="laptop",
        )
        insert_event(
            self.conn, "c0", session="pi:ns1:codex-sid", ts=self.now - 7200,
            model="gpt-6.3-astra", client="pi-agent", provider="openai-codex",
            reported_total=10.0, machine="laptop",
        )
        insert_event(
            self.conn, "a1", session="claude-sid", ts=self.now - 600,
            inp=1_000_000, machine="laptop",
        )
        snap = {
            "provider": "codex",
            "observed_at_epoch": self.now - 30,
            "machine": "laptop",
            "windows": [{
                "key": "primary", "label": "7-day limit", "pct": 20.0,
                "resets_at_epoch": self.now + 3 * 86400, "window_seconds": WEEK_S,
            }],
        }
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('provider_usage', ?)",
            (json.dumps({"scopes": {"personal": {"codex": snap}}}),),
        )
        self.conn.commit()
        agent_state.update("codex-sid", "laptop", "proj", "working",
                           now=self.now - 5, model="openai-codex/gpt-6.3-astra")
        agent_state.update("claude-sid", "laptop", "proj", "working",
                           now=self.now - 5, model="claude-opus-4-8")

        r = self.http.get("/api/now?scope=personal")
        self.assertEqual(r.status_code, 200, r.text)
        by_id = {s["id"]: s for s in r.json()["sessions"]}
        # $20 total in window / 20% = $1/pt; $10 in last 30m -> $20/h -> 20 pts/h.
        self.assertEqual(by_id["codex-sid"]["family"], "gpt")
        self.assertEqual(by_id["codex-sid"]["provider"], "openai-codex")
        self.assertAlmostEqual(by_id["codex-sid"]["share_of_binding_pct_per_h"], 20.0, places=2)
        # Claude session does not burn the Codex limit window.
        self.assertEqual(by_id["claude-sid"]["share_of_binding_pct_per_h"], 0.0)

    def test_today_reports_accurate_families_for_all_providers(self):
        from app.summarizer import summarize_days
        from app.today import build_today

        t = self.now - 120
        rows = [
            ("e1", "s1", "gpt-6.3-astra", "pi-agent", "openai-codex", 5.0),
            ("e2", "s2", "deepseek-v4.1-flash", "pi-agent", "opencode-go", 4.0),
            ("e3", "s3", "glm-5.3", "pi-agent", "opencode-go", 3.0),
            ("e4", "s4", "gemini-4-neon", "pi-agent", "google-ai-ultra", 6.0),
            ("e5", "s5", "Qwen4-35B-A3B", "pi-agent", "fw01", 0.5),
            ("e6", "s6", "Inkling-2-Mini", "pi-agent", "fw01", 0.25),
        ]
        for eid, sid, model, client, prov, cost in rows:
            insert_event(
                self.conn, eid, session=sid, ts=t, model=model, client=client,
                provider=prov, reported_total=cost, machine="devbox",
            )
        summarize_days(None)
        body = build_today("personal", {"sessions": {}}, self.now)
        by_model = {m["model"]: m for m in body["by_model"]}
        self.assertEqual(by_model["GPT-6.3 Astra"]["family"], "gpt")
        self.assertEqual(by_model["DeepSeek V4.1 Flash"]["family"], "deepseek")
        self.assertEqual(by_model["GLM-5.3"]["family"], "glm")
        self.assertEqual(by_model["Gemini 4 Neon"]["family"], "gemini")
        self.assertEqual(by_model["Qwen4 35B A3B"]["family"], "qwen")
        self.assertEqual(by_model["Inkling 2 Mini"]["family"], "inkling")


class FrontendSelectorGeneralizationTest(unittest.TestCase):
    def test_short_window_and_room_elsewhere_follow_active_hero_provider(self):
        if not shutil.which("node"):
            self.skipTest("node unavailable")
        script = f"""
import assert from 'node:assert/strict';
import * as sel from {json.dumps(str(SELECT_JS))};
import {{ clientName }} from {json.dumps(str(LEDGER_MODEL_JS))};

const runway = {{
  scope: 'personal',
  binding: 'opencode-go:monthly',
  windows: [
    {{ id: 'claude:seven_day', provider: 'claude', kind: 'long', pct: 25 }},
    {{ id: 'claude:five_hour', provider: 'claude', kind: 'short', pct: 12 }},
    {{ id: 'opencode-go:five_hour', provider: 'opencode-go', kind: 'short', pct: 48 }},
    {{ id: 'opencode-go:monthly', provider: 'opencode-go', kind: 'long', pct: 91 }},
    {{ id: 'codex:primary', provider: 'codex', kind: 'long', pct: 15 }},
  ],
}};

const hero = sel.bindingWindow(runway);
assert.equal(hero.id, 'opencode-go:monthly');
// Short window follows the hero's provider when it has one!
assert.equal(sel.shortWindowFor(runway, hero).id, 'opencode-go:five_hour');
// Room elsewhere excludes the hero's provider (opencode-go), and INCLUDES Claude!
const elsewhere = sel.roomElsewhere(runway, hero).map((w) => w.provider).sort();
assert.deepEqual(elsewhere, ['claude', 'codex']);

// When the user has NO Claude plan at all, shortWindowFor still finds Codex's 5h window.
const noClaude = {{
  scope: 'personal',
  binding: 'codex:secondary',
  windows: [
    {{ id: 'codex:primary', provider: 'codex', kind: 'short', pct: 33 }},
    {{ id: 'codex:secondary', provider: 'codex', kind: 'long', pct: 64 }},
  ],
}};
assert.equal(sel.shortWindowFor(noClaude, sel.bindingWindow(noClaude)).id, 'codex:primary');

// Antigravity client display name.
assert.equal(clientName('antigravity'), 'Antigravity');
console.log('OK');
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
