#!/usr/bin/env python3
"""Unit tests for Alexandria Cloud Resilience Core (`runtime/resilience.py`) & Joint Network Spec."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from resilience import (
    CanaryWindowMetrics,
    ResilientPoolRouter,
    RouterTelemetry,
    WorkerNode,
    evaluate_canary_rollback,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class ResilienceCoreTests(unittest.TestCase):
    def test_resilience_policy_and_network_spec_are_valid_and_aligned(self) -> None:
        policy = json.loads((REPO_ROOT / "runtime" / "resilience-policy.json").read_text(encoding="utf-8"))
        net_spec = json.loads((REPO_ROOT / "runtime" / "network-resilience-spec.json").read_text(encoding="utf-8"))

        lanes = {l["lane"]: l for l in policy["priority_lanes"]}
        self.assertLess(lanes["realtime_voice"]["priority"], lanes["paid_standard"]["priority"])
        self.assertLess(lanes["paid_standard"]["priority"], lanes["free_work_conserving"]["priority"])
        self.assertTrue(lanes["free_work_conserving"]["shed_under_pressure"])
        self.assertTrue(policy["circuit_breaker"]["retry_before_first_sse_token"])

        # Cross-spec alignment between resilience-policy.json and network-resilience-spec.json
        self.assertEqual(
            policy["circuit_breaker"]["failure_threshold_consecutive"],
            net_spec["data_plane_zero_loss"]["circuit_breaker"]["consecutive_failures_to_eject"],
        )
        self.assertEqual(
            policy["circuit_breaker"]["retry_budget_max_traffic_pct"],
            net_spec["data_plane_zero_loss"]["pre_first_token_failover"]["retry_budget_max_traffic_pct"],
        )
        self.assertEqual(net_spec["backbone"]["day_1"]["transport"], "nats_jetstream")
        self.assertEqual(len(net_spec["telemetry_contract"]["metrics"]), 10)
        # Metrics 1-6 and 10 MUST be measured at router (never self-reported by untrusted nodes)
        by_id = {m["id"]: m for m in net_spec["telemetry_contract"]["metrics"]}
        for mid in (1, 2, 3, 4, 5, 6, 10):
            self.assertEqual(by_id[mid]["measured_at"], "router")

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
        router = ResilientPoolRouter(workers, failure_threshold=3, cooldown_s=30.0, clock_fn=lambda: now[0])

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
        self.assertEqual(router.telemetry.request_outcome_total["retried_ok"], 1)

        # 2 more consecutive failures (total 3) trip breaker OPEN
        router.release_failure(bad_id)
        self.assertEqual(router.workers[bad_id].breaker_state, "CLOSED")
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

    def test_trusted_tier_isolation_never_fails_over_sensitive_prompts_to_community_nodes(self) -> None:
        workers = [
            WorkerNode("trusted-0", "http://t0:8000/v1", trust_tier="trusted"),
            WorkerNode("comm-0", "http://c0:8000/v1", trust_tier="community"),
            WorkerNode("comm-1", "http://c1:8000/v1", trust_tier="community"),
        ]
        router = ResilientPoolRouter(workers)

        seen_workers: list[str] = []

        def failing_trusted(w: WorkerNode) -> str:
            seen_workers.append(w.worker_id)
            raise ConnectionError("trusted-0 down")

        # Sensitive request MUST fail closed rather than leaking prompt to community nodes!
        with self.assertRaises(ConnectionError):
            router.execute_with_pre_token_failover(
                model_id="alex-code",
                prefix_key="sensitive-enterprise-prompt",
                fn=failing_trusted,
                require_trusted_tier=True,
            )
        self.assertEqual(seen_workers, ["trusted-0"])

        # Non-sensitive public request CAN still use community nodes freely
        d_pub = router.acquire(model_id="alex-free", prefix_key="public-prompt", require_trusted_tier=False)
        self.assertTrue(d_pub.admitted)

    def test_retry_budget_prevents_cascading_retry_storms(self) -> None:
        workers = [
            WorkerNode("gpu-0", "http://w0:8000/v1", max_inflight=8),
            WorkerNode("gpu-1", "http://w1:8000/v1", max_inflight=8),
        ]
        router = ResilientPoolRouter(
            workers,
            failure_threshold=100,
            retry_budget_max_traffic_pct=10.0,
            retry_budget_min_samples=10,
        )

        # Prime 10 healthy requests so retry budget (10% = 1 retry) is active
        for i in range(10):
            router.execute_with_pre_token_failover(
                model_id="alex-eco", prefix_key=f"ok-{i}", fn=lambda w: "ok"
            )

        # 1st retry (1/11 = 9.09% <= 10%) is allowed and succeeds on sibling
        first_seen: set[str] = set()

        def fail_once(w: WorkerNode) -> str:
            if not first_seen:
                first_seen.add(w.worker_id)
                raise ConnectionError("blip")
            return "ok"

        _, out, attempts = router.execute_with_pre_token_failover(
            model_id="alex-eco", prefix_key="retry-1", fn=fail_once
        )
        self.assertEqual(out, "ok")
        self.assertEqual(attempts, 2)

        # 2nd retry (2/12 = 16.6% > 10%) MUST be blocked by retry budget!
        with self.assertRaisesRegex(RuntimeError, "Retry budget exhausted"):
            router.execute_with_pre_token_failover(
                model_id="alex-eco",
                prefix_key="retry-2",
                fn=lambda w: (_ for _ in ()).throw(ConnectionError("outage")),
            )

    def test_pcie_host_fault_drains_entire_host_and_emits_nats_event(self) -> None:
        workers = [
            WorkerNode("hostA-gpu0", "http://a0:8000/v1", host_id="hostA"),
            WorkerNode("hostA-gpu1", "http://a1:8000/v1", host_id="hostA"),
            WorkerNode("hostB-gpu0", "http://b0:8000/v1", host_id="hostB"),
        ]
        router = ResilientPoolRouter(workers)
        event = router.drain_host("hostA", fault_reason="cuinit_999")
        self.assertEqual(event["nats_subject"], "node.health.fault.hostA")
        self.assertEqual(event["affected_workers"], ["hostA-gpu0", "hostA-gpu1"])
        self.assertFalse(event["contains_inference_token_bytes"])

        # All new traffic routes strictly to hostB
        for i in range(4):
            d = router.acquire(model_id="alex-eco", prefix_key=f"p-{i}")
            self.assertTrue(d.admitted)
            self.assertEqual(d.worker.worker_id, "hostB-gpu0")
            router.release_success(d.worker.worker_id)

    def test_hidden_known_answer_probe_quarantines_dishonest_community_node(self) -> None:
        workers = [
            WorkerNode("comm-bad", "http://cb:8000/v1", trust_tier="community"),
            WorkerNode("trusted-ok", "http://to:8000/v1", trust_tier="trusted"),
        ]
        router = ResilientPoolRouter(workers)

        # Passing hidden probe maintains reputation
        self.assertIsNone(router.record_hidden_probe("comm-bad", passed=True))
        self.assertFalse(router.workers["comm-bad"].quarantined)

        # Failing hidden known-answer probe immediately quarantines community node & slashes payout reputation
        evt = router.record_hidden_probe("comm-bad", passed=False)
        self.assertIsNotNone(evt)
        self.assertEqual(evt["action"], "quarantine_and_slash_payout")
        self.assertTrue(router.workers["comm-bad"].quarantined)
        self.assertEqual(router.workers["comm-bad"].lifecycle, "OFFLINE")
        self.assertLess(router.workers["comm-bad"].reputation_score, 0.5)

    def test_router_telemetry_and_four_step_arca_auto_rollback_trips(self) -> None:
        tel = RouterTelemetry()
        tel.record_request(outcome="ok", ttft_s=0.8, output_tps=110.0, prompt_tokens=1000, cached_prompt_tokens=850)
        tel.record_request(outcome="ok", ttft_s=1.2, output_tps=90.0, prompt_tokens=1000, cached_prompt_tokens=750)
        tel.record_wasted_tokens("abort", 42)
        tel.record_contract_violation("think_leak")
        snap = tel.snapshot()
        self.assertEqual(snap["measured_at"], "router")
        self.assertAlmostEqual(snap["prefix_cache_hit_ratio"], 0.80, places=3)
        self.assertEqual(snap["contract_violation_total"]["think_leak"], 1)

        baseline = CanaryWindowMetrics(
            recipe_hash="sha256:prev",
            deploy_gen="gen-10",
            total_requests=200,
            error_requests=2,  # 1.0%
            ttft_p95_seconds=1.0,
            prompt_tokens=100_000,
            cached_prompt_tokens=85_000,
        )

        # Healthy candidate promotes cleanly
        healthy = CanaryWindowMetrics(
            recipe_hash="sha256:cand-ok",
            deploy_gen="gen-11",
            total_requests=100,
            error_requests=2,  # 2.0% (+1.0 pp <= 2.0 pp)
            ttft_p95_seconds=1.3,  # 1.3x <= 1.5x
            prompt_tokens=50_000,
            cached_prompt_tokens=40_000,  # 80% >= 70%
        )
        ok_dec = evaluate_canary_rollback(baseline=baseline, candidate=healthy)
        self.assertFalse(ok_dec.should_rollback)
        self.assertEqual(ok_dec.actions, ("promote_canary_25_to_100",))

        # 1. Contract violation (think leak!) -> immediate rollback
        bad_leak = CanaryWindowMetrics(
            recipe_hash="sha256:cand-leak",
            deploy_gen="gen-11",
            total_requests=100,
            error_requests=1,
            ttft_p95_seconds=1.0,
            contract_violations={"think_leak": 1},
            prompt_tokens=50_000,
            cached_prompt_tokens=45_000,
        )
        dec_leak = evaluate_canary_rollback(baseline=baseline, candidate=bad_leak)
        self.assertTrue(dec_leak.should_rollback)
        self.assertEqual(dec_leak.nats_subject, "deploy.rollback")
        self.assertFalse(dec_leak.event_payload["contains_inference_token_bytes"])

        # 2. Prefix cache hit collapse (< 70%, e.g. missing --enable-cache-report) -> rollback
        bad_cache = CanaryWindowMetrics(
            recipe_hash="sha256:cand-nocache",
            deploy_gen="gen-11",
            total_requests=100,
            error_requests=1,
            ttft_p95_seconds=1.0,
            prompt_tokens=50_000,
            cached_prompt_tokens=100,  # 0.2% < 70%
        )
        dec_cache = evaluate_canary_rollback(baseline=baseline, candidate=bad_cache)
        self.assertTrue(dec_cache.should_rollback)
        self.assertTrue(any("prefix_cache_hit_pct" in r for r in dec_cache.tripped_rules))

        # 3. TTFT p95 > 1.5x baseline + error rate delta > 2pp -> both rules reported
        bad_perf = CanaryWindowMetrics(
            recipe_hash="sha256:cand-slow",
            deploy_gen="gen-11",
            total_requests=100,
            error_requests=5,  # 5.0% (+4.0 pp > 2.0 pp)
            ttft_p95_seconds=1.8,  # 1.8x > 1.5x
            prompt_tokens=50_000,
            cached_prompt_tokens=42_000,
        )
        dec_perf = evaluate_canary_rollback(baseline=baseline, candidate=bad_perf)
        self.assertTrue(dec_perf.should_rollback)
        self.assertEqual(len(dec_perf.tripped_rules), 2)


if __name__ == "__main__":
    unittest.main()
