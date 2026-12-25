"""Unit checks for static/next/js/feeds.js (next_feeds.test.cjs).

Runs feeds.js with a fake api on a blank page in headless Chromium; no server, network or
production data.
"""
import unittest

from app.tests.test_next_dom import run_playwright_script


class NextFeedsTest(unittest.TestCase):
    def test_feeds_in_browser(self):
        run_playwright_script(self, "next_feeds.test.cjs")


if __name__ == "__main__":
    unittest.main()
