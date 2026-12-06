#!/usr/bin/env python3
"""Unit tests for the Alexandria x Arca x Akasha/Jerry elastic scaling & admission controller."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

RUNTIME_DIR = Path(__file__).resolve().parent
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from elastic_autoscaler import (  # noqa: E402
    ReplicaSnapshot,
    ScalingEnvelope,
    evaluate_cluster,
    evaluate_post_scale_health,
    route_tenant_session,
)


class ElasticAutoscalerTests(unittest.TestCase):
    def test_contract_json_aligns_arca_and_jerry_invariants(self) -> None:
        doc = json.loads((RUNTIME_DIR / "elastic-scaling-contract.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["status"], "rfc_spec")
        self.assertEqual(doc["telemetry_trust_boundary"]["allowed_sources"], ["router", "node_cross_checked"])
        self.assertTrue(doc["alex_free_isolation_rule"]["never_triggers_paid_scale_out"])
        self.assertTrue(doc["phases"][2]["asymmetric_hysteresis"]["never_shrink_gpu_vram_under_active_kv"])
        self.assertEqual(doc["phases"][2]["asymmetric_hysteresis"]["protected_anchor_replicas"], 1)

    def test_rejects_guest_self_reported_telemetry_fail_closed(self) -> None:
        env = ScalingEnvelope(min_replicas=2, max_replicas=4, max_concurrent_streams_per_replica=32)
        reps = [
            ReplicaSnapshot("rep-1", inflight_paid=30, telemetry_source="guest_self_reported"),
            ReplicaSnapshot("rep-2", inflight_paid=30, telemetry_source="node_cross_checked"),
        ]
        self.assertFalse(reps[0].can_admit(env))
        dec = evaluate_cluster(reps, env)
        self.assertEqual(dec.action, "reject_untrusted_telemetry")

    def test_hard_admission_guard_blocks_saturated_high_rss_psi_or_draining(self) -> None:
        env = ScalingEnvelope(min_replicas=2, max_replicas=4, max_concurrent_streams_per_replica=8, rss_watermark_ratio=0.75)
        ok_rep = ReplicaSnapshot("rep-1", inflight_paid=5, rss_ratio=0.40, memory_psi_some_avg10=0.0)
        full_rep = ReplicaSnapshot("rep-2", inflight_paid=8, rss_ratio=0.40)
        oom_risk = ReplicaSnapshot("rep-3", inflight_paid=2, rss_ratio=0.76)
        psi_thrash = ReplicaSnapshot("rep-4", inflight_paid=2, rss_ratio=0.60, memory_psi_some_avg10=6.2)
        draining = ReplicaSnapshot("rep-5", state="draining", inflight_paid=1)

        self.assertTrue(ok_rep.can_admit(env))
        self.assertFalse(full_rep.can_admit(env))
        self.assertFalse(oom_risk.can_admit(env))
        self.assertFalse(psi_thrash.can_admit(env))
        self.assertFalse(draining.can_admit(env))
        self.assertEqual(draining.health_http_status(), 503)

        picked = route_tenant_session("hmac-tenant-a-sess-1", [full_rep, oom_risk, psi_thrash, draining, ok_rep], env)
        assert picked is not None
        self.assertEqual(picked.replica_id, "rep-1")

    def test_alex_free_never_triggers_paid_scale_out_and_throttles_on_early_pressure(self) -> None:
        env = ScalingEnvelope(min_replicas=2, max_replicas=6, max_concurrent_streams_per_replica=20)
        # Paid load is light (4/40 = 10%), while alex-free fills 30 slots (total 85% > 70%)
        reps = [
            ReplicaSnapshot("rep-1", inflight_paid=2, inflight_free=15, kv_cache_usage_pct=80.0),
            ReplicaSnapshot("rep-2", inflight_paid=2, inflight_free=15, paid_queue_wait_ms=12.0),
        ]
        dec = evaluate_cluster(reps, env)
        self.assertEqual(dec.action, "throttle_alex_free")
        self.assertEqual(dec.target_replicas, 2)
        self.assertFalse(dec.passkey_required)

    def test_psi_pressure_and_budget_cap_and_tier0_observe_only(self) -> None:
        env = ScalingEnvelope(
            min_replicas=2,
            max_replicas=4,
            max_concurrent_streams_per_replica=32,
            max_hourly_budget_usd=1.20,
        )
        reps = [
            ReplicaSnapshot("rep-1", inflight_paid=10, memory_psi_some_avg10=8.5, cost_usd_per_hr=0.50, gateway_runtime="python"),
            ReplicaSnapshot("rep-2", inflight_paid=10, memory_psi_some_avg10=0.0, cost_usd_per_hr=0.50),
        ]
        # Adding +$0.50 exceeds $1.20/hr budget ceiling -> fail closed to Passkey!
        dec_budget = evaluate_cluster(reps, env, next_replica_cost_usd_per_hr=0.50)
        self.assertEqual(dec_budget.action, "envelope_exhausted")
        self.assertTrue(dec_budget.passkey_required)
        self.assertIn("hourly_budget_ceiling_reached", dec_budget.alerts)
        self.assertTrue(any("rust_fallback_detected" in a for a in dec_budget.alerts))

        # With sufficient budget in Tier-0 observe_only -> records proposal instead of mutating!
        env_t0 = ScalingEnvelope(min_replicas=2, max_replicas=4, max_concurrent_streams_per_replica=32, autonomy_tier=0)
        dec_t0 = evaluate_cluster(reps, env_t0)
        self.assertEqual(dec_t0.action, "observe_proposal")
        self.assertEqual(dec_t0.proposed_action, "scale_out")
        self.assertEqual(dec_t0.target_replicas, 3)

    def test_cost_first_cache_coldest_victim_respects_protected_anchor_and_min_uptime(self) -> None:
        env = ScalingEnvelope(
            min_replicas=2,
            max_replicas=6,
            max_concurrent_streams_per_replica=100,
            min_replica_uptime_s=900.0,
            idle_soak_s=300.0,
        )
        reps = [
            # Expensive but protected anchor -> UNTOUCHABLE
            ReplicaSnapshot("rep-anchor", inflight_paid=1, cost_usd_per_hr=2.00, prefix_cache_hit_ratio=0.10, protected_anchor=True, uptime_s=3600),
            # Expensive but brand-new (<900s min uptime) -> UNTOUCHABLE
            ReplicaSnapshot("rep-young", inflight_paid=1, cost_usd_per_hr=1.50, prefix_cache_hit_ratio=0.10, uptime_s=400),
            # Eligible, warm cache (0.95)
            ReplicaSnapshot("rep-warm", inflight_paid=2, cost_usd_per_hr=1.00, prefix_cache_hit_ratio=0.95, uptime_s=2000),
            # Eligible, same cost, coldest cache (0.35) -> MUST BE PICKED FIRST
            ReplicaSnapshot("rep-cold", inflight_paid=3, cost_usd_per_hr=1.00, prefix_cache_hit_ratio=0.35, uptime_s=2000),
        ]
        dec = evaluate_cluster(reps, env, seconds_since_last_scale=600)
        self.assertEqual(dec.action, "start_drain")
        self.assertEqual(dec.drain_replica_id, "rep-cold")

        # Keep open SSE stream alive until inflight == 0, then reap
        reps[3].state = "draining"
        reps[3].inflight_paid = 1
        self.assertEqual(evaluate_cluster(reps, env, seconds_since_last_scale=600).action, "noop")
        reps[3].inflight_paid = 0
        dec_reap = evaluate_cluster(reps, env, seconds_since_last_scale=600)
        self.assertEqual(dec_reap.action, "terminate_drained")
        self.assertEqual(dec_reap.terminate_replica_ids, ["rep-cold"])

    def test_post_scale_t_plus_60s_auto_rollback_guard(self) -> None:
        rb1, r1 = evaluate_post_scale_health(healthz_ok=False, paid_p95_ttft_before_ms=200, paid_p95_ttft_after_ms=210, error_rate_after=0.0)
        self.assertTrue(rb1)
        self.assertIn("healthz", r1)

        rb2, r2 = evaluate_post_scale_health(healthz_ok=True, paid_p95_ttft_before_ms=200, paid_p95_ttft_after_ms=420, error_rate_after=0.0)
        self.assertTrue(rb2)
        self.assertIn("paid_ttft_degraded", r2)

        rb3, _ = evaluate_post_scale_health(healthz_ok=True, paid_p95_ttft_before_ms=200, paid_p95_ttft_after_ms=230, error_rate_after=0.005)
        self.assertFalse(rb3)


if __name__ == "__main__":
    unittest.main()
