"""Wave 9B server security hardening tests (TF-01, TF-02, TF-03, TF-07).

Covers:
- TF-01: Strict Pydantic validation on POST /api/notify, device regex/count
  allowlisting and HA_DEVICES intersection, non-event field allowlist, and
  sanitized 502 error responses without HA_URL or raw exception text.
- TF-02: Authentication enforcement on GET /api/light while preserving
  authorized dashboard/bearer/API-key callers and POST /api/light.
- TF-03: AGENT_STATE_READ_TOKEN read/write separation on GET /api/agent-state,
  GET /api/agent-events, GET /api/light, POST /api/notify, and POST /api/light.
- TF-07: Fail-closed dashboard auth when DASHBOARD_PASSWORD is unset unless
  explicit dev opt-in is enabled, plus docker-compose.yml fail-fast check.
"""
import asyncio
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx

from fastapi.testclient import TestClient

import app.agent_events as agent_events
import app.agent_state as agent_state
import app.config as config
import app.light as light
import app.notify as notify
from app.main import app
from app.tests._support import TempDBTestCase

ROOT = Path(__file__).resolve().parents[2]
API_KEY = "test-api-key"
NOTIFY_TOK = "test-notify-write-token"
READ_TOK = "test-agent-state-read-token"
HA_READ_TOK = "test-ha-read-token"


class TF01NotifyHardeningTest(unittest.TestCase):
    """TF-01: POST /api/notify schema, device allowlist, and 502 redaction."""

    def setUp(self):
        agent_state.reset()
        notify._reset_pending()
        self._saved_notify = notify._notify_token
        notify._notify_token = NOTIFY_TOK
        p_key = mock.patch.object(config, "STATS_API_KEY", API_KEY)
        p_key.start()
        self.addCleanup(p_key.stop)
        self.addCleanup(self._cleanup_notify)
        self._client = TestClient(app)

    def client(self):
        return self._client

    def _cleanup_notify(self):
        notify._notify_token = self._saved_notify
        notify._reset_pending()
        agent_state.reset()

    def _auth(self, token=NOTIFY_TOK):
        return {"Authorization": f"Bearer {token}"}

    def test_rejects_malformed_and_non_dict_json_bodies(self):
        c = self.client()
        r = c.post(
            "/api/notify",
            content="{not-json",
            headers={**self._auth(), "Content-Type": "application/json"},
        )
        self.assertEqual(r.status_code, 400)

        for body in ("[]", '"hello"', "123", "true", "null"):
            with self.subTest(body=body):
                r = c.post(
                    "/api/notify",
                    content=body,
                    headers={**self._auth(), "Content-Type": "application/json"},
                )
                self.assertIn(r.status_code, (400, 422))

    def test_rejects_device_traversal_metachars_and_non_list(self):
        bad_devices = [
            ["../script/pwn"],
            ["../../states/sensor.foo"],
            ["a/b"],
            ["a..b"],
            ["phone?x=1"],
            ["phone#frag"],
            ["Mobile_App_Phone"],
            [""],
            ["a" * 65],
            [123],
            "mobile_app_phone1",
            123,
            {"mobile_app_phone1": True},
            [f"dev_{i}" for i in range(17)],
        ]
        relay = mock.AsyncMock(return_value=[])
        with mock.patch.object(notify, "_relay_to_ha", relay):
            c = self.client()
            for devices in bad_devices:
                with self.subTest(devices=devices):
                    r = c.post(
                        "/api/notify",
                        json={"title": "hi", "message": "ok", "devices": devices},
                        headers=self._auth(),
                    )
                    self.assertIn(r.status_code, (400, 422), f"accepted {devices!r}")
                    r_evt = c.post(
                        "/api/notify",
                        json={
                            "event": "permission",
                            "project": "p",
                            "machine": "m",
                            "session_id": "s1",
                            "devices": devices,
                        },
                        headers=self._auth(),
                    )
                    self.assertIn(r_evt.status_code, (400, 422), f"event accepted {devices!r}")
        self.assertEqual(relay.await_count, 0)

    def test_rejects_raw_non_event_fields_outside_allowlist(self):
        relay = mock.AsyncMock(return_value=[])
        bad_payloads = [
            {"entity_id": "switch.office", "message": "toggle"},
            {"title": "ok", "message": "hi", "service": "shell_command.run"},
            {"title": "ok", "message": "hi", "target": {"entity_id": "light.all"}},
            {"event": None, "entity_id": "script.pwn"},
            {"title": 123, "message": "hi"},
            {"title": "ok", "message": ["not", "a", "string"]},
            {"title": "ok", "message": "hi", "data": "not-a-dict"},
        ]
        with mock.patch.object(notify, "_relay_to_ha", relay):
            c = self.client()
            for payload in bad_payloads:
                with self.subTest(payload=payload):
                    r = c.post("/api/notify", json=payload, headers=self._auth())
                    self.assertIn(r.status_code, (400, 422), f"accepted {payload!r}")
        self.assertEqual(relay.await_count, 0)

    def test_accepts_safe_non_event_fields_only(self):
        captured = []

        async def fake_relay(payload, devices=None):
            captured.append((payload, devices))
            return []

        with mock.patch.object(notify, "_relay_to_ha", fake_relay):
            c = self.client()
            r = c.post(
                "/api/notify",
                json={
                    "title": "Build done",
                    "message": "All green",
                    "data": {"tag": "ci"},
                    "devices": ["mobile_app_phone1"],
                },
                headers=self._auth(),
            )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            captured,
            [({"title": "Build done", "message": "All green", "data": {"tag": "ci"}},
              ["mobile_app_phone1"])],
        )

    def test_devices_intersected_with_configured_ha_devices_and_deduped(self):
        posted_urls = []

        class FakeClient:
            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, headers=None, json=None):
                posted_urls.append(url)
                req = httpx.Request("POST", url)
                return httpx.Response(200, request=req)

        with mock.patch.object(config, "HA_URL", "http://192.168.99.42:8123"), \
             mock.patch.object(config, "HA_TOKEN", "ha-secret"), \
             mock.patch.object(config, "HA_DEVICES", ["mobile_app_phone1", "mobile_app_phone2"]), \
             mock.patch.object(notify.httpx, "AsyncClient", FakeClient):
            c = self.client()
            # Intersection drops unlisted device and deduplicates repeats.
            r = c.post(
                "/api/notify",
                json={
                    "title": "t",
                    "message": "m",
                    "devices": ["mobile_app_phone1", "mobile_app_unlisted", "mobile_app_phone1"],
                },
                headers=self._auth(),
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(
                posted_urls,
                ["http://192.168.99.42:8123/api/services/notify/mobile_app_phone1"],
            )

            # Disjoint explicit devices must NOT fall back to all HA_DEVICES.
            posted_urls.clear()
            r2 = c.post(
                "/api/notify",
                json={"title": "t", "message": "m", "devices": ["mobile_app_unlisted"]},
                headers=self._auth(),
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(posted_urls, [])

    def test_unusable_ha_devices_do_not_open_the_allowlist(self):
        """HA_DEVICES names that fail the check must not mean "allow any name"."""
        with mock.patch.object(config, "HA_URL", "http://ha.invalid"), \
             mock.patch.object(config, "HA_TOKEN", "t"), \
             mock.patch.object(config, "HA_DEVICES", ["Mobile-App-A"]), \
             mock.patch.object(notify.httpx, "AsyncClient") as client:
            errors = asyncio.run(notify._relay_to_ha({"message": "x"}, ["persistent_notification"]))
        self.assertEqual(errors, [])
        client.assert_not_called()

    def test_502_error_redacts_ha_url_and_raw_exception(self):
        internal_url = "http://192.168.99.42:8123"

        class FailingClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, headers=None, json=None):
                req = httpx.Request("POST", url)
                resp = httpx.Response(500, request=req, text="secret internal trace")
                raise httpx.HTTPStatusError(
                    f"Server error '500' for url '{url}'", request=req, response=resp
                )

        with mock.patch.object(config, "HA_URL", internal_url), \
             mock.patch.object(config, "HA_TOKEN", "ha-secret-token"), \
             mock.patch.object(config, "HA_DEVICES", ["mobile_app_phone1"]), \
             mock.patch.object(notify.httpx, "AsyncClient", FailingClient):
            c = self.client()
            r = c.post(
                "/api/notify",
                json={"title": "t", "message": "m"},
                headers=self._auth(),
            )
        self.assertEqual(r.status_code, 502)
        body = r.text
        self.assertNotIn("192.168.99.42", body)
        self.assertNotIn("8123", body)
        self.assertNotIn("/api/services/notify/", body)
        self.assertNotIn("ha-secret-token", body)
        self.assertNotIn("500", body)
        self.assertIn("mobile_app_phone1", body)

    def test_post_light_rejects_non_dict_and_sanitizes_502(self):
        c = self.client()
        r = c.post(
            "/api/light",
            content="[]",
            headers={**self._auth(), "Content-Type": "application/json"},
        )
        self.assertIn(r.status_code, (400, 422))

        async def boom(**kwargs):
            raise RuntimeError("connect failed to http://192.168.99.42:8123/api/services")

        with mock.patch.object(light, "_set_light", boom):
            r2 = c.post(
                "/api/light",
                json={"state": "working", "session_id": "s1"},
                headers=self._auth(),
            )
        self.assertEqual(r2.status_code, 502)
        self.assertNotIn("192.168.99.42", r2.text)
        self.assertNotIn("8123", r2.text)


class TF02LightAuthTest(unittest.TestCase):
    """TF-02: GET /api/light requires auth; authorized callers and POST stay working."""

    api_key = API_KEY

    def setUp(self):
        light._active_sessions.clear()
        self._saved_notify = notify._notify_token
        notify._notify_token = NOTIFY_TOK
        p_key = mock.patch.object(config, "STATS_API_KEY", self.api_key)
        p_key.start()
        self.addCleanup(p_key.stop)
        self.addCleanup(self._cleanup)
        self._client = TestClient(app)

    def client(self):
        return self._client

    def _cleanup(self):
        notify._notify_token = self._saved_notify
        light._active_sessions.clear()

    def test_get_light_unauthenticated_returns_401_even_in_open_dev_mode(self):
        with mock.patch.object(config, "DASHBOARD_PASSWORD", ""), \
             mock.patch.object(config, "ALLOW_UNAUTHENTICATED_DASHBOARD", True):
            r = self.client().get("/api/light")
        self.assertEqual(r.status_code, 401)

    def test_get_light_wrong_credentials_returns_401(self):
        with mock.patch.object(config, "DASHBOARD_USER", "jaedyn"), \
             mock.patch.object(config, "DASHBOARD_PASSWORD", "pw"), \
             mock.patch.object(config, "AGENT_STATE_READ_TOKEN", READ_TOK):
            c = self.client()
            self.assertEqual(c.get("/api/light", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            self.assertEqual(c.get("/api/light", headers={"X-API-Key": "wrong"}).status_code, 401)
            self.assertEqual(c.get("/api/light", auth=("jaedyn", "wrong")).status_code, 401)

    def test_get_light_accepts_authorized_callers(self):
        with mock.patch.object(config, "DASHBOARD_USER", "jaedyn"), \
             mock.patch.object(config, "DASHBOARD_PASSWORD", "pw"), \
             mock.patch.object(config, "AGENT_STATE_READ_TOKEN", READ_TOK):
            c = self.client()
            for label, kwargs in (
                ("read-token bearer", {"headers": {"Authorization": f"Bearer {READ_TOK}"}}),
                ("stats-key bearer", {"headers": {"Authorization": f"Bearer {self.api_key}"}}),
                ("stats-key header", {"headers": {"X-API-Key": self.api_key}}),
                ("dashboard basic auth", {"auth": ("jaedyn", "pw")}),
            ):
                with self.subTest(caller=label):
                    r = c.get("/api/light", **kwargs)
                    self.assertEqual(r.status_code, 200)
                    body = r.json()
                    self.assertEqual(body["state"], "idle")
                    self.assertIn("config", body)

    def test_post_light_working_and_idle_preserved_for_notify_token(self):
        c = self.client()
        r = c.post(
            "/api/light",
            json={"state": "working", "session_id": "orbb-1"},
            headers={"Authorization": f"Bearer {NOTIFY_TOK}"},
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["active_sessions"], 1)
        r2 = c.post(
            "/api/light",
            json={"state": "idle", "session_id": "orbb-1"},
            headers={"Authorization": f"Bearer {NOTIFY_TOK}"},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["active_sessions"], 0)


class TF03TokenSeparationTest(unittest.TestCase):
    """TF-03: Dedicated AGENT_STATE_READ_TOKEN separates fleet reads from writes."""

    api_key = API_KEY

    def setUp(self):
        agent_state.reset()
        agent_events.reset()
        light._active_sessions.clear()
        self._saved_notify = notify._notify_token
        notify._notify_token = NOTIFY_TOK
        p_key = mock.patch.object(config, "STATS_API_KEY", self.api_key)
        p_key.start()
        self.addCleanup(p_key.stop)
        self.addCleanup(self._cleanup)
        self._client = TestClient(app)

    def client(self):
        return self._client

    def _cleanup(self):
        notify._notify_token = self._saved_notify
        agent_state.reset()
        agent_events.reset()
        light._active_sessions.clear()

    def test_separated_mode_blocks_notify_token_on_reads_and_read_token_on_writes(self):
        relay = mock.AsyncMock(return_value=[])
        with mock.patch.object(config, "AGENT_STATE_READ_TOKEN", READ_TOK), \
             mock.patch.object(config, "READ_API_KEY", HA_READ_TOK), \
             mock.patch.object(notify, "_relay_to_ha", relay):
            c = self.client()
            # Read token reads agent-state and light, and passes agent-events auth.
            self.assertEqual(
                c.get("/api/agent-state", headers={"Authorization": f"Bearer {READ_TOK}"}).status_code,
                200,
            )
            self.assertEqual(
                c.get("/api/light", headers={"Authorization": f"Bearer {READ_TOK}"}).status_code,
                200,
            )
            self.assertTrue(notify._check_read_auth(f"Bearer {READ_TOK}"))
            self.assertFalse(notify._check_read_auth(f"Bearer {HA_READ_TOK}"))
            self.assertTrue(notify._check_read_auth(f"Bearer {self.api_key}"))

            # Write-only NOTIFY_TOKEN is rejected on all fleet read endpoints.
            self.assertEqual(
                c.get("/api/agent-state", headers={"Authorization": f"Bearer {NOTIFY_TOK}"}).status_code,
                401,
            )
            self.assertEqual(
                c.get("/api/agent-events", headers={"Authorization": f"Bearer {NOTIFY_TOK}"}).status_code,
                401,
            )
            self.assertEqual(
                c.get("/api/light", headers={"Authorization": f"Bearer {NOTIFY_TOK}"}).status_code,
                401,
            )

            # Read-only tokens are rejected on all write endpoints.
            for tok in (READ_TOK, HA_READ_TOK):
                with self.subTest(read_tok=tok):
                    self.assertEqual(
                        c.post(
                            "/api/notify",
                            json={"title": "x", "message": "y"},
                            headers={"Authorization": f"Bearer {tok}"},
                        ).status_code,
                        401,
                    )
                    self.assertEqual(
                        c.post(
                            "/api/light",
                            json={"state": "working", "session_id": "s1"},
                            headers={"Authorization": f"Bearer {tok}"},
                        ).status_code,
                        401,
                    )

            # NOTIFY_TOKEN still succeeds on write endpoints.
            self.assertEqual(
                c.post(
                    "/api/notify",
                    json={"title": "x", "message": "y"},
                    headers={"Authorization": f"Bearer {NOTIFY_TOK}"},
                ).status_code,
                200,
            )
            self.assertEqual(
                c.post(
                    "/api/light",
                    json={"state": "working", "session_id": "s1"},
                    headers={"Authorization": f"Bearer {NOTIFY_TOK}"},
                ).status_code,
                200,
            )

    def test_back_compat_mode_allows_notify_token_reads_until_read_token_configured(self):
        with mock.patch.object(config, "AGENT_STATE_READ_TOKEN", ""), \
             mock.patch.object(config, "READ_API_KEY", HA_READ_TOK):
            c = self.client()
            # Existing cubestatusd holding NOTIFY_TOKEN keeps working before cutover.
            self.assertEqual(
                c.get("/api/agent-state", headers={"Authorization": f"Bearer {NOTIFY_TOK}"}).status_code,
                200,
            )
            self.assertEqual(
                c.get("/api/light", headers={"Authorization": f"Bearer {NOTIFY_TOK}"}).status_code,
                200,
            )
            # READ_API_KEY stays on /api/ha: no fleet reads and no writes.
            self.assertEqual(
                c.get("/api/agent-state", headers={"Authorization": f"Bearer {HA_READ_TOK}"}).status_code,
                401,
            )
            self.assertEqual(
                c.post(
                    "/api/notify",
                    json={"title": "x", "message": "y"},
                    headers={"Authorization": f"Bearer {HA_READ_TOK}"},
                ).status_code,
                401,
            )

    def test_empty_tokens_fail_closed(self):
        with mock.patch.object(config, "AGENT_STATE_READ_TOKEN", ""), \
             mock.patch.object(config, "READ_API_KEY", ""), \
             mock.patch.object(config, "STATS_API_KEY", ""):
            notify._notify_token = ""
            c = self.client()
            for hdr in ({}, {"Authorization": "Bearer "}):
                self.assertEqual(c.get("/api/agent-state", headers=hdr).status_code, 401)
                self.assertEqual(c.get("/api/agent-events", headers=hdr).status_code, 401)
                self.assertEqual(c.get("/api/light", headers=hdr).status_code, 401)
                self.assertEqual(c.post("/api/notify", json={"title": "x"}, headers=hdr).status_code, 401)
                self.assertEqual(c.post("/api/light", json={"state": "working"}, headers=hdr).status_code, 401)

    def test_non_ascii_headers_return_false_not_type_error(self):
        from fastapi.security import HTTPBasicCredentials
        import app.auth as auth
        with mock.patch.object(config, "DASHBOARD_PASSWORD", "secret"), \
             mock.patch.object(config, "AGENT_STATE_READ_TOKEN", READ_TOK):
            self.assertFalse(notify._check_auth("Bearer \u00e9"))
            self.assertFalse(notify._check_read_auth("Bearer \u00e9"))
            self.assertFalse(light._check_light_read_auth("Bearer \u00e9", "\u00e9", None))
            self.assertFalse(auth.check_dashboard_basic_auth(HTTPBasicCredentials(username="\u00e9", password="\u00e9")))


class TF07DashboardFailClosedTest(TempDBTestCase):
    """TF-07: Dashboard auth fails closed unless DASHBOARD_PASSWORD or dev opt-in is set."""

    def test_unset_password_fails_closed_by_default(self):
        with mock.patch.object(config, "DASHBOARD_PASSWORD", ""), \
             mock.patch.object(config, "ALLOW_UNAUTHENTICATED_DASHBOARD", False):
            c = self.client()
            for path in ("/", "/next", "/classic", "/api/stats", "/api/stats/version",
                         "/api/rate-limits", "/api/enterprise-budget"):
                with self.subTest(path=path):
                    r = c.get(path)
                    self.assertEqual(r.status_code, 503, path)
                    r_creds = c.get(path, auth=("admin", ""))
                    self.assertEqual(r_creds.status_code, 503, path)
            self.assertEqual(c.get("/health").status_code, 200)

    def test_dev_opt_in_opens_reads_but_keeps_writes_and_key_reveal_closed(self):
        with mock.patch.object(config, "DASHBOARD_PASSWORD", ""), \
             mock.patch.object(config, "ALLOW_UNAUTHENTICATED_DASHBOARD", True):
            c = self.client()
            self.assertEqual(c.get("/").status_code, 200)
            self.assertEqual(c.get("/api/stats").status_code, 200)
            self.assertEqual(c.post("/api/enterprise-budget", json={"budget_usd": 100}).status_code, 403)
            html = c.get("/classic").text
            self.assertNotIn(self.api_key, html)

    def test_config_default_for_allow_unauthenticated_dashboard_is_false(self):
        env = dict(os.environ)
        env.pop("TOKENFOLD_ALLOW_UNAUTHENTICATED_DASHBOARD", None)
        env.pop("DASHBOARD_PASSWORD", None)
        proc = subprocess.run(
            [sys.executable, "-c",
             "import app.config as c; assert c.ALLOW_UNAUTHENTICATED_DASHBOARD is False"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_docker_compose_requires_dashboard_password(self):
        compose = (ROOT / "docker-compose.yml").read_text()
        self.assertRegex(compose, r"DASHBOARD_PASSWORD=\$\{DASHBOARD_PASSWORD:\?[^}]*\}")


if __name__ == "__main__":
    unittest.main()
