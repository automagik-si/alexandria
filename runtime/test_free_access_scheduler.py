#!/usr/bin/env python3
"""Unit tests for the Work-Conserving VTC Fair-Access Scheduler (`runtime/free_access_scheduler.py`)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parent
REPO_ROOT = RUNTIME_DIR.parent
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from free_access_scheduler import FreeRequest, WorkConservingFreeScheduler  # noqa: E402


class FreeAccessSchedulerTests(unittest.TestCase):
    def test_solo_user_gets_100pct_spare_capacity_when_idle_no_static_cap(self) -> None:
        cat = json.loads((REPO_ROOT / "alex-catalog.json").read_text(encoding="utf-8"))
        spec = cat["free_capacity_scheduler"]
        self.assertFalse(spec["static_rate_limit_when_idle"])
        self.assertEqual(spec["solo_user_spare_capacity_pct"], 100)

        sched = WorkConservingFreeScheduler(total_gpu_slots=4, decay_half_life_s=spec["decay_half_life_s"])
        reqs = [
            FreeRequest(request_id=f"solo-{i}", estimated_tokens=1000, arrived_at_s=float(i), verified_account_id="student-1")
            for i in range(4)
        ]
        admitted, deferred = sched.select_next_batch(reqs, now_s=10.0)
        self.assertEqual(len(admitted), 4)
        self.assertEqual(len(deferred), 0)

    def test_vtc_fairness_and_sybil_hierarchy_protect_verified_students_from_scraper_swarm(self) -> None:
        sched = WorkConservingFreeScheduler(total_gpu_slots=2)
        # Anonymous scraper on shared IP prefix burns 50,000 tokens first
        r_heavy = FreeRequest(request_id="scrap-1", estimated_tokens=50_000, arrived_at_s=1.0, ip_prefix="198.51.100.0/24", asn="AS64500")
        self.assertTrue(sched.admit_now(r_heavy, now_s=1.0).admitted)
        sched.complete_stream("scrap-1", actual_tokens=50_000, now_s=2.0)

        # Next wave: scraper sends 2 more requests from same /24, while 2 verified students (even on same /24 university WiFi!) arrive
        queue = [
            FreeRequest(request_id="scrap-2", estimated_tokens=2000, arrived_at_s=3.0, ip_prefix="198.51.100.0/24", asn="AS64500"),
            FreeRequest(request_id="scrap-3", estimated_tokens=2000, arrived_at_s=3.1, ip_prefix="198.51.100.0/24", asn="AS64500"),
            FreeRequest(request_id="student-a", estimated_tokens=1500, arrived_at_s=3.2, verified_account_id="amgk-passkey-a", ip_prefix="198.51.100.0/24"),
            FreeRequest(request_id="student-b", estimated_tokens=1500, arrived_at_s=3.3, verified_account_id="amgk-passkey-b", ip_prefix="198.51.100.0/24"),
        ]
        admitted, deferred = sched.select_next_batch(queue, now_s=4.0)
        self.assertEqual([r.request_id for r in admitted], ["student-a", "student-b"])
        self.assertEqual(len(deferred), 2)

        # After 1 half-life (1200s), scraper's VTC debt halves cleanly
        debt_t0 = sched.get_decayed_vtc(("ip_prefix_24_or_48", "198.51.100.0/24"), now_s=2.0)
        debt_half = sched.get_decayed_vtc(("ip_prefix_24_or_48", "198.51.100.0/24"), now_s=1202.0)
        self.assertAlmostEqual(debt_half, debt_t0 * 0.5, places=3)

    def test_aimd_paid_ttft_guard_stops_new_free_and_sheds_youngest_stream_first(self) -> None:
        sched = WorkConservingFreeScheduler(total_gpu_slots=4, paid_ttft_sla_ms=800.0)
        for idx, t in enumerate((10.0, 20.0, 30.0, 40.0), start=1):
            res = sched.admit_now(
                FreeRequest(request_id=f"free-{idx}", estimated_tokens=1000, arrived_at_s=t, verified_account_id=f"u-{idx}"),
                now_s=t,
            )
            self.assertTrue(res.admitted)

        # Paid spike occupies 2 slots and pushes p95 TTFT above 800ms -> free cap drops to 2 -> sheds YOUNGEST streams (free-4, free-3)
        shed = sched.update_paid_telemetry(paid_active_slots=2, paid_p95_ttft_ms=1150.0)
        self.assertEqual(shed, ("free-4", "free-3"))

        # New free request gets polite 503 Retry-After while saturated
        blocked = sched.admit_now(
            FreeRequest(request_id="free-5", estimated_tokens=500, arrived_at_s=45.0, verified_account_id="u-5"),
            now_s=45.0,
        )
        self.assertFalse(blocked.admitted)
        self.assertEqual(blocked.http_status, 503)
        self.assertEqual(blocked.retry_after_s, 5)
        self.assertEqual(blocked.reason, "stop_admitting_new_free")

        # True-up adjusts reserved tokens down cleanly when actual output is smaller
        sched.complete_stream("free-1", actual_tokens=300, now_s=50.0)
        self.assertLess(sched.get_decayed_vtc(("verified_account_id", "u-1"), now_s=50.0), 400.0)


if __name__ == "__main__":
    unittest.main()
