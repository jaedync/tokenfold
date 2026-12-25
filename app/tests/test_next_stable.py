"""Reflow checks for /next in mock mode (next_stable.test.cjs).

Renders the real shell through the FastAPI app on an isolated DB, then runs
several poll cycles with changing fixture values in headless Chromium.
Static files and fixtures come from the repo through page.route; no live
server, network or production data.
"""
import unittest

from app.tests.test_next_dom import NextBrowserTestCase


class NextStableTest(NextBrowserTestCase):
    def test_updates_do_not_reload_in_browser(self):
        self.run_next_browser("next_stable.test.cjs", timeout=400)


if __name__ == "__main__":
    unittest.main()
