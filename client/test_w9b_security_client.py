"""Wave 9B client and installer security hygiene tests (TF-04, TF-05, TF-06).

Covers:
- TF-04: Safe private temp verification logs in install-tokenfold-hook.sh and
  umask 077 atomic secret creation for notify-relay-token in install-hooks.sh.
- TF-05: _NoRedirect and HTTPS-or-loopback URL validation in
  claude-stats-push.py, backfill-transcripts.py, and relay-post.sh.
- TF-06: curl --proto '=https' --tlsv1.2 and exact 40-hex SHA validation in
  bootstrap.sh, tokenfold-update.sh, and tokenfold-usage-push.sh.
"""
import importlib.util
import json
import os
import pathlib
import shutil
import stat
import subprocess
import tarfile
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
BASH = shutil.which("bash") or "/bin/bash"
SH = shutil.which("sh") or "/bin/sh"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _start_redirect_server():
    """Start a loopback HTTP server that 302-redirects every POST to /stolen."""
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            hits.append((self.path, dict(self.headers)))
            if self.path == "/stolen":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
                return
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/stolen")
            self.end_headers()

        def do_GET(self):
            hits.append((self.path, dict(self.headers)))
            if self.path == "/stolen":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
                return
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/stolen")
            self.end_headers()

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, hits


class TF04InstallerHygieneTest(unittest.TestCase):
    """TF-04: No predictable /tmp log path and atomic 0600 secret creation."""

    def test_install_tokenfold_hook_has_no_predictable_tmp_verify_log(self):
        script = HERE / "install-tokenfold-hook.sh"
        text = script.read_text()
        self.assertNotIn("/tmp/tokenfold-push-verify.log", text)
        self.assertIn("mktemp", text)
        self.assertIn("umask 077", text)
        r = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        # Non-loopback plaintext HTTP URL is refused before any probe or install.
        with tempfile.TemporaryDirectory() as home:
            r_bad = subprocess.run(
                [BASH, str(script), "--url", "http://example.invalid", "--token", "tok", "--no-push"],
                capture_output=True,
                text=True,
                env={**os.environ, "HOME": home},
                timeout=15,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            self.assertIn("https://", r_bad.stderr)

    def test_install_hooks_creates_relay_token_with_umask_077_and_mode_600(self):
        script = HERE / "install-hooks.sh"
        text = script.read_text()
        self.assertIn("umask 077", text)
        r_syntax = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r_syntax.returncode, 0, r_syntax.stderr)
        if not shutil.which("jq"):
            self.skipTest("jq not installed")
        with tempfile.TemporaryDirectory() as home:
            # Run with permissive umask 000 to prove the script itself enforces 0600.
            cmd = f'umask 000 && exec "{BASH}" "{script}" "https://usage.example.com" "tok-secret"'
            r = subprocess.run(
                [BASH, "-c", cmd],
                capture_output=True,
                text=True,
                env={**os.environ, "HOME": home},
                timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            tok_file = pathlib.Path(home) / ".config" / "notify-relay-token"
            self.assertEqual(tok_file.read_text().strip(), "tok-secret")
            self.assertEqual(stat.S_IMODE(tok_file.stat().st_mode), 0o600)
            settings = pathlib.Path(home) / ".claude" / "settings.json"
            self.assertEqual(stat.S_IMODE(settings.stat().st_mode), 0o600)

    def test_installer_keeps_crontab_backup_and_settings_private(self):
        """The legacy cron line and settings.json env can hold the API key."""
        for extra in (["--no-push"], ["--cleanup-only"]):
            with self.subTest(args=extra), tempfile.TemporaryDirectory() as tmp:
                home, stubs = pathlib.Path(tmp) / "home", pathlib.Path(tmp) / "bin"
                (home / ".claude").mkdir(parents=True)
                stubs.mkdir()
                settings = home / ".claude" / "settings.json"
                settings.write_text('{"env": {"SECRET": "x"}}')
                settings.chmod(0o600)
                for name, body in (
                    ("crontab", 'if [ "$1" = -l ]; then echo "@daily true"; echo "* * * * * TOKENFOLD_API_KEY=k python3 claude-stats-push.py"; '
                                'else cat >/dev/null; fi'),
                    ("curl", "printf 200"),
                ):
                    (stubs / name).write_text(f"#!/bin/sh\n{body}\n")
                    (stubs / name).chmod(0o755)
                env = {**os.environ, "HOME": str(home), "PATH": f"{stubs}:{os.environ['PATH']}"}
                cmd = f'umask 022 && exec "{BASH}" "$@"'
                r = subprocess.run(
                    [BASH, "-c", cmd, "sh", str(HERE / "install-tokenfold-hook.sh"),
                     "--url", "https://example.invalid", "--token", "tok", *extra],
                    capture_output=True, text=True, env=env, timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                backups = list(home.glob(".tokenfold-crontab.bak-*"))
                self.assertEqual(len(backups), 1)
                for path in (backups[0], settings):
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600, path.name)


class TF05RedirectAndUrlValidationTest(unittest.TestCase):
    """TF-05: _NoRedirect and HTTPS-or-loopback validation on legacy pushers."""

    @classmethod
    def setUpClass(cls):
        cls.push = _load_module("csp_w9b", "claude-stats-push.py")
        cls.backfill = _load_module("bt_w9b", "backfill-transcripts.py")

    def test_claude_stats_push_url_validation(self):
        for good in (
            "https://usage.example.com",
            "https://usage.example.com:8443/prefix",
            "http://localhost:5000",
            "http://127.0.0.1:5055",
            "http://[::1]:5055",
        ):
            with self.subTest(good=good):
                self.assertTrue(self.push.validate_server_url(good))

        for bad in (
            "",
            "http://usage.example.com",
            "http://192.168.1.10:5000",
            "ftp://usage.example.com",
            "file:///etc/passwd",
            "https://user:pass@usage.example.com",
            "https://usage.example.com?x=1",
            "https://usage.example.com#frag",
            "https://usage.example.com?",
            "https://usage.example.com#",
            "https://usage.example.com:bad",
            "https://usage.example.com:99999",
            "https://usage.example.com/a\nb",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.push.validate_server_url(bad)

    def test_claude_stats_push_refuses_redirects_and_insecure_http(self):
        server, hits = _start_redirect_server()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_port}"

        with mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}), \
             mock.patch.object(self.push, "SERVER_URL", base), \
             mock.patch.object(self.push, "API_KEY", "secret-key"):
            res = self.push.push_batch("proj", "s.jsonl", 1, [], {})
            self.assertIsNone(res)
            res2 = self.push.push_desktop_sessions([{"last_activity_at_ms": 100}])
            self.assertIsNone(res2)

        paths = [p for p, _ in hits]
        self.assertIn("/api/ingest", paths)
        self.assertIn("/api/desktop-metadata", paths)
        self.assertNotIn("/stolen", paths)

        # Plaintext non-loopback HTTP is rejected before opening any socket.
        with mock.patch.object(self.push, "SERVER_URL", "http://example.invalid"), \
             mock.patch.object(self.push, "API_KEY", "secret-key"), \
             mock.patch.object(self.push, "_urlopen_no_redirect") as opener:
            self.assertIsNone(self.push.push_batch("proj", "s.jsonl", 1, [], {}))
            self.assertIsNone(self.push.push_desktop_sessions([{"last_activity_at_ms": 100}]))
            opener.assert_not_called()

    def test_backfill_url_validation_and_no_redirect(self):
        for good in ("https://usage.example.com", "http://127.0.0.1:5055", "http://localhost:5000"):
            self.assertTrue(self.backfill.validate_server_url(good))
        for bad in (
            "http://example.invalid",
            "ftp://example.invalid",
            "https://u:p@example.com",
            "https://example.com?",
            "https://example.com#",
            "https://example.com:bad",
            "https://example.com/a\nb",
        ):
            with self.assertRaises(ValueError):
                self.backfill.validate_server_url(bad)

        with self.assertRaises(ValueError):
            self.backfill.post("http://example.invalid", "k", {})

        server, hits = _start_redirect_server()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        base = f"http://127.0.0.1:{server.server_port}"
        with mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self.backfill.post(base, "secret-key", {"reroll": False})
        self.assertEqual(ctx.exception.code, 302)
        paths = [p for p, _ in hits]
        self.assertIn("/api/backfill", paths)
        self.assertNotIn("/stolen", paths)

    def test_relay_post_validates_url_and_refuses_insecure_schemes(self):
        script = HERE / "relay-post.sh"
        text = script.read_text()
        self.assertIn("--proto '=https'", text)
        self.assertIn("--tlsv1.2", text)
        r_syntax = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r_syntax.returncode, 0, r_syntax.stderr)

        for bad_url in (
            "http://example.invalid",
            "http://192.168.1.50:5055",
            "ftp://example.invalid",
            "file:///etc/passwd",
            "https://user:pass@example.invalid",
        ):
            with self.subTest(bad_url=bad_url):
                r = subprocess.run(
                    [BASH, str(script), "/api/notify", '{"title":"x"}'],
                    capture_output=True,
                    text=True,
                    env={
                        **os.environ,
                        "NOTIFY_RELAY_URL": bad_url,
                        "NOTIFY_RELAY_TOKEN": "tok",
                    },
                    timeout=15,
                )
                self.assertNotEqual(r.returncode, 0, f"accepted {bad_url!r}")

        # Endpoint path must start with '/' (prevents @evil.com authority hijack).
        for bad_ep in ("@evil.com", "api/notify", "/api/notify?x=1", "/api/../evil", ""):
            with self.subTest(bad_ep=bad_ep):
                r_ep = subprocess.run(
                    [BASH, str(script), bad_ep, '{"title":"x"}'],
                    capture_output=True,
                    text=True,
                    env={
                        **os.environ,
                        "NOTIFY_RELAY_URL": "http://localhost",
                        "NOTIFY_RELAY_TOKEN": "tok",
                    },
                    timeout=15,
                )
                self.assertNotEqual(r_ep.returncode, 0, f"accepted endpoint {bad_ep!r}")

        # Loopback HTTP succeeds without following redirects.
        server, hits = _start_redirect_server()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        r_redir = subprocess.run(
            [BASH, str(script), "/api/notify", '{"title":"x"}'],
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "no_proxy": "127.0.0.1",
                "NO_PROXY": "127.0.0.1",
                "NOTIFY_RELAY_URL": f"http://127.0.0.1:{server.server_port}",
                "NOTIFY_RELAY_TOKEN": "tok",
            },
            timeout=15,
        )
        # Server returns 302 (which curl without -L does not follow);
        # /stolen must never be hit.
        paths = [p for p, _ in hits]
        self.assertIn("/api/notify", paths)
        self.assertNotIn("/stolen", paths)


class TF06BootstrapAndUpdaterHardeningTest(unittest.TestCase):
    """TF-06: HTTPS TLS 1.2 enforcement and exact 40-hex SHA validation."""

    def test_bootstrap_enforces_https_tlsv12_and_rejects_plaintext_tarball(self):
        script = HERE / "bootstrap.sh"
        text = script.read_text()
        self.assertIn("--proto '=https'", text)
        self.assertIn("--tlsv1.2", text)
        self.assertIn("[!0123456789abcdef]", text)
        r_syntax = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r_syntax.returncode, 0, r_syntax.stderr)

        for bad in ("http://example.invalid/t.tar.gz", "ftp://example.invalid/t.tar.gz"):
            with self.subTest(bad=bad):
                r = subprocess.run(
                    [BASH, str(script), "--url", "https://usage.example.com"],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "TOKENFOLD_BOOTSTRAP_TARBALL": bad},
                    timeout=15,
                )
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("https", r.stderr.lower())

        # Optional SHA pin rejects non-40-hex values.
        for bad_sha in ("deadbeef", "a" * 39, "a" * 41, "A" * 40, "../main"):
            with self.subTest(bad_sha=bad_sha):
                r = subprocess.run(
                    [BASH, str(script), "--url", "https://usage.example.com"],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "TOKENFOLD_BOOTSTRAP_SHA": bad_sha},
                    timeout=15,
                )
                self.assertNotEqual(r.returncode, 0)

    def test_updater_enforces_https_tlsv12_and_exact_40_hex_sha(self):
        script = HERE / "tokenfold-update.sh"
        text = script.read_text()
        self.assertIn("--proto '=https'", text)
        self.assertIn("--tlsv1.2", text)
        self.assertIn("[!0123456789abcdef]", text)
        r_syntax = subprocess.run([SH, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r_syntax.returncode, 0, r_syntax.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp)
            hooks = home / ".claude" / "usage-telemetry"
            hooks.mkdir(parents=True)
            tardir = home / "tarballs"
            tardir.mkdir()

            for bad_sha in ("a", "deadbeef", "a" * 39, "a" * 41, "A" * 40):
                with self.subTest(bad_sha=bad_sha):
                    api = home / "api.json"
                    api.write_text(json.dumps([{"sha": bad_sha}]))
                    stub = "#!/bin/sh\necho ran > \"$HOME/.claude/usage-telemetry/ran\"\n"
                    with tarfile.open(tardir / bad_sha, "w:gz") as tf:
                        import io
                        info = tarfile.TarInfo(f"tokenfold-{bad_sha}/client/install-tokenfold-hook.sh")
                        info.size = len(stub.encode())
                        info.mode = 0o755
                        tf.addfile(info, io.BytesIO(stub.encode()))
                    env = {
                        **os.environ,
                        "HOME": str(home),
                        "TOKENFOLD_UPDATE_API": f"file://{api}",
                        "TOKENFOLD_UPDATE_TARBALL_BASE": f"file://{tardir}",
                    }
                    env.pop("TOKENFOLD_NO_UPDATE", None)
                    r = subprocess.run([SH, str(script)], capture_output=True, text=True, env=env, timeout=30)
                    self.assertEqual(r.returncode, 0)
                    self.assertFalse((hooks / "ran").exists(), f"ran installer for bad sha {bad_sha!r}")

            # Non-HTTPS API URL is rejected without executing anything.
            env_http = {
                **os.environ,
                "HOME": str(home),
                "TOKENFOLD_UPDATE_API": "http://example.invalid/commits",
                "TOKENFOLD_UPDATE_TARBALL_BASE": f"file://{tardir}",
            }
            env_http.pop("TOKENFOLD_NO_UPDATE", None)
            r_http = subprocess.run([SH, str(script)], capture_output=True, text=True, env=env_http, timeout=15)
            self.assertEqual(r_http.returncode, 0)
            self.assertFalse((hooks / "ran").exists())

    def test_usage_push_wrapper_validates_url_and_checks_updater_permissions(self):
        script = HERE / "tokenfold-usage-push.sh"
        r_syntax = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
        self.assertEqual(r_syntax.returncode, 0, r_syntax.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            home = pathlib.Path(tmp)
            cfg = home / ".config"
            cfg.mkdir()
            (cfg / "notify-relay-url").write_text("http://example.invalid\n")
            (cfg / "tokenfold-api-key").write_text("tok\n")
            ran_marker = home / "push-ran"
            fake_push = home / "fake-push.py"
            fake_push.write_text(
                f"from pathlib import Path; Path({str(ran_marker)!r}).write_text('ran')\n"
            )
            r = subprocess.run(
                [BASH, str(script)],
                capture_output=True,
                text=True,
                env={
                    **os.environ,
                    "HOME": str(home),
                    "TOKENFOLD_PUSH": str(fake_push),
                    "TOKENFOLD_NO_UPDATE": "1",
                },
                timeout=15,
            )
            self.assertEqual(r.returncode, 0)
            self.assertFalse(ran_marker.exists(), "wrapper spawned pusher for insecure non-loopback HTTP URL")
            log_text = (home / ".tokenfold-push.log").read_text()
            self.assertIn("refusing non-HTTPS", log_text)


if __name__ == "__main__":
    unittest.main()
