"""Unit checks for patch() in static/next/js/dom.js (next_patch.test.cjs).

Runs dom.js on a blank page in headless Chromium; no server, network or
production data.
"""
import unittest

from app.tests.test_next_dom import run_playwright_script


class NextPatchTest(unittest.TestCase):
    def test_patch_in_browser(self):
        run_playwright_script(self, "next_patch.test.cjs")


if __name__ == "__main__":
    unittest.main()
