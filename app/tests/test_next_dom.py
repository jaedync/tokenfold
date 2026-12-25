"""Browser checks for /next in mock mode (next_dom.test.cjs).

Renders the real /next shell through the FastAPI app on an isolated DB, then
drives it in headless Chromium. Static files and fixtures come from the repo
through page.route; no live server, network or production data.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from app.tests._support import TempDBTestCase
from app.tests.test_dashboard_dom import find_playwright

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "app" / "tests"


def run_playwright_script(test_case, script, *, timeout=120, extra_env=None):
    playwright = find_playwright()
    if not playwright or not shutil.which("node"):
        test_case.skipTest("Playwright unavailable; set TOKENFOLD_PLAYWRIGHT to a playwright module path")
    env = dict(os.environ, TOKENFOLD_PLAYWRIGHT=playwright)
    if extra_env:
        env.update(extra_env)
    result = subprocess.run(["node", str(SCRIPTS / script)], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=timeout)
    test_case.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class NextBrowserTestCase(TempDBTestCase):
    def run_next_browser(self, script, *, timeout=240):
        playwright = find_playwright()
        if not playwright or not shutil.which("node"):
            self.skipTest("Playwright unavailable; set TOKENFOLD_PLAYWRIGHT to a playwright module path")
        response = self.client().get("/next?scope=personal")
        self.assertEqual(response.status_code, 200)
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp, "next.html")
            page.write_text(response.text)
            run_playwright_script(
                self,
                script,
                timeout=timeout,
                extra_env={
                    "TOKENFOLD_HTML_NEXT": str(page),
                    "TOKENFOLD_CSP_NEXT": response.headers.get("content-security-policy", ""),
                },
            )


class NextDomTest(NextBrowserTestCase):
    def test_runway_regions_in_browser(self):
        self.run_next_browser("next_dom.test.cjs")


if __name__ == "__main__":
    unittest.main()
