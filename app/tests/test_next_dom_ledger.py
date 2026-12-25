"""Browser checks for the /next Ledger view in mock mode (next_dom_ledger.test.cjs).

Renders the real /next shell through the FastAPI app on an isolated DB, then
drives the Ledger in headless Chromium. Static files and fixtures come from
the repo through page.route; no live server, network or production data.
"""
import unittest

from app.tests.test_next_dom import NextBrowserTestCase


class NextLedgerDomTest(NextBrowserTestCase):
    def test_ledger_view_in_browser(self):
        self.run_next_browser("next_dom_ledger.test.cjs", timeout=300)


if __name__ == "__main__":
    unittest.main()
