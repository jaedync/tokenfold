"""Browser checks for the History and Lab views of /next (next_dom_history_lab.test.cjs).

Same harness as test_next_dom: the real /next shell from the FastAPI app on an
isolated DB, static files and fixtures from the repo through page.route.
"""
import unittest

from app.tests.test_next_dom import NextBrowserTestCase


class NextHistoryLabDomTest(NextBrowserTestCase):
    def test_history_and_lab_in_browser(self):
        self.run_next_browser("next_dom_history_lab.test.cjs")


if __name__ == "__main__":
    unittest.main()
