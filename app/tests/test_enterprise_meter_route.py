"""GET /api/enterprise-meter: the monthly billing meter for machine readers
(the Pi footer), behind the ingest key instead of the dashboard login."""

import time
import unittest
from unittest.mock import patch

from app.tests._support import TempDBTestCase


class EnterpriseMeterRouteTest(TempDBTestCase):

    def _record(self, used_cents, limit_cents, epoch):
        from app.extra_usage import record_meter_reading
        record_meter_reading(self.conn, "vm-a", {
            "is_enabled": True, "monthly_limit": limit_cents,
            "used_credits": used_cents, "utilization": None}, epoch)

    def test_rejects_a_request_without_a_key(self):
        response = self.client().get("/api/enterprise-meter")
        self.assertEqual(response.status_code, 401)

    def test_returns_the_fresh_meter_with_the_ingest_key(self):
        self._record(33080.0, 300000, time.time() - 120)
        response = self.client().get("/api/enterprise-meter",
                                     headers={"X-API-Key": self.api_key})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["budget_usd"], 3000.0)
        self.assertEqual(body["spent_usd"], 330.8)
        self.assertEqual(body["source"], "meter")
        self.assertIsInstance(body["month_end_epoch"], int)
        self.assertAlmostEqual(body["updated_epoch"], time.time() - 120, delta=5)

    def test_refuses_the_read_key(self):
        # The fleet gives the read key to personal machines: work spend must
        # not reach them. Only the ingest key (work machines) reads the meter.
        import app.config as cfg
        self._record(100.0, 300000, time.time() - 60)
        with patch.object(cfg, "READ_API_KEY", "read-only-key-123"):
            response = self.client().get("/api/enterprise-meter",
                                         headers={"X-API-Key": "read-only-key-123"})
        self.assertEqual(response.status_code, 401)

    def test_no_meter_and_no_budget_is_an_empty_answer(self):
        response = self.client().get("/api/enterprise-meter",
                                     headers={"X-API-Key": self.api_key})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"budget_usd": None})

    def test_a_personal_locked_instance_exposes_no_work_meter(self):
        import app.config as cfg
        self._record(100.0, 300000, time.time() - 60)
        with patch.object(cfg, "LOCKED_SCOPE", "personal"):
            response = self.client().get("/api/enterprise-meter",
                                         headers={"X-API-Key": self.api_key})
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
