#!/usr/bin/env python3
"""Unit tests for Alexandria Cloud Resilience Core (`runtime/resilience.py`)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from resilience import ResilientPoolRouter, WorkerNode

REPO_ROOT = Path(__file__).resolve().parents[1]


class ResilienceCoreTests(unittest.TestCase):
    def test_resilience_policy_json_is_valid_and_complete(self) -> None:
        policy = json.loads((REPO_ROOT / "runtime" / "resilience-policy.json").read_text(encoding="utf-8"))
        lanes = {l["lane"]: l for l in policy["priority_lanes"]}
        self.assertLess(lanes["realtime_voice"]["priority"], lanes["paid_standard"]["priority"])
        self.assertLess(lanes["paid_standard"]["priority"], lanes["free_work_conserving"]["priority"])
        self.assertTrue(lanes["free_work_conserving"]["shed_under_pressure"])
        self.assertTrue(policy["circuit_breaker"]["retry_before_first_sse_token"])

    def test_prefix_affinity_pins_same_prefix_and_spills_on_bounded_load(self) -> None:
        workers = [
            WorkerNode("gpu-0", "http://w0:8000/v1", max_inflight=2),
            WorkerNode("gpu-1", "http://w1:8000/v1", max_inflight=2),
            WorkerNode("gpu-2", "http://w2:8000/v1", max_inflight=2),
        ]
        router = ResilientPoolRouter(workers)

        d1 = router.acquire(model_id="alex-eco", prefix_key="shared-8k-prefix-A")
        d2 = router.acquire(model_id="alex-eco", prefix_key="shared-8k-prefix-A")
        self.assertTrue(d1.admitted and d2.admitted)
        # Identical prefix deterministically hits the SAME warm Radix/KV GPU!
        self.assertEqual(d1.worker.worker_id, d2.worker.worker_id)
        self.assertFalse(d1.spilled_from_primary)
        self.assertFalse(d2.spilled_from_primary)

        # 3rd simultaneous request exceeds primary max_inflight=2 -> spills cleanly to ring neighbor!
        d3 = router.acquire(model_id="alex-eco", prefix_key="shared-8k-prefix-A")
        self.assertTrue(d3.admitted)
        self.assertTrue(d3.spilled_from_primary)
        self.assertNotEqual(d3.worker.worker_id, d1.worker.worker_id)

    def test_alex_free_uses_idle_capacity_and_yields_under_paid_pressure(self) -> None:
        workers = [
            WorkerNode("gpu-0", "http://w0:8000/v1", max_inflight=4),
            WorkerNode("gpu-1", "http://w1:8000/v1", max_inflight=4),
        ]
        router = ResilientPoolRouter(workers, free_shed_ratio=0.50)

        # When idle (0% util), alex-free is admitted freely with zero rate limit
        f1 = router.acquire(model_id="alex-free", prefix_key="free-user-1")
        self.assertTrue(f1.admitted)
        router.release_success(f1.worker.worker_id)

        # Fill 50% with paid traffic -> alex-free yields cleanly with Retry-After while paid still gets admitted!
        for i in range(4):
            p = router.acquire(model_id="alex-eco", prefix_key=f"paid-{i}")
            self.assertTrue(p.admitted)

        f2 = router.acquire(model_id="alex-free", prefix_key="free-user-2")
        self.assertFalse(f2.admitted)
        self.assertEqual(f2.reason, "alex_free_yielded_to_paid_pressure")
        self.assertEqual(f2.retry_after_s, 5)

        # Paid voice / eco traffic STILL admitted!
        v1 = router.acquire(model_id="alex-voice", prefix_key="voice-1")
        self.assertTrue(v1.admitted)

    def test_circuit_breaker_and_pre_token_transparent_failover_plus_recovery(self) -> None:
        now = [100.0]
        workers = [
            WorkerNode("gpu-0", "http://w0:8000/v1", max_inflight=4),
            WorkerNode("gpu-1", "http://w1:8000/v1", max_inflight=4),
        ]
        router = ResilientPoolRouter(workers, failure_threshold=2, cooldown_s=30.0, clock_fn=lambda: now[0])

        # First determine primary worker for this prefix
        probe = router.acquire(model_id="alex-eco", prefix_key="session-x")
        bad_id = probe.worker.worker_id
        router.release_success(bad_id)

        # Simulate primary worker returning 404/502 -> transparent failover succeeds on sibling worker!
        def call_upstream(w: WorkerNode) -> str:
            if w.worker_id == bad_id:
                raise ConnectionError("HTTP 404 transient worker restart")
            return f"ok-from-{w.worker_id}"

        chosen, out, attempts = router.execute_with_pre_token_failover(
            model_id="alex-eco", prefix_key="session-x", fn=call_upstream
        )
        self.assertEqual(attempts, 2)
        self.assertNotEqual(chosen.worker_id, bad_id)
        self.assertTrue(out.startswith("ok-from-"))

        # Second failure trips breaker OPEN
        router.release_failure(bad_id)
        self.assertEqual(router.workers[bad_id].breaker_state, "OPEN")

        # After 31s cooldown, breaker enters HALF_OPEN and closes on first healthy probe
        now[0] += 31.0
        self.assertTrue(router.workers[bad_id].is_admissible(now[0], 30.0))
        self.assertEqual(router.workers[bad_id].breaker_state, "HALF_OPEN")
        router.release_success(bad_id)
        self.assertEqual(router.workers[bad_id].breaker_state, "CLOSED")

    def test_graceful_drain_blocks_new_requests_without_killing_inflight(self) -> None:
        workers = [
            WorkerNode("gpu-0", "http://w0:8000/v1", max_inflight=4),
            WorkerNode("gpu-1", "http://w1:8000/v1", max_inflight=4),
        ]
        router = ResilientPoolRouter(workers)
        router.set_lifecycle("gpu-0", "DRAINING")
        for i in range(6):
            d = router.acquire(model_id="alex-eco", prefix_key=f"p-{i}")
            if d.admitted:
                self.assertEqual(d.worker.worker_id, "gpu-1")
                router.release_success(d.worker.worker_id)


if __name__ == "__main__":
    unittest.main()
