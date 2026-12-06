#!/usr/bin/env python3
"""Unit tests for the Alexandria x Arca elastic scaling, admission & graceful drain controller."""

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
    route_tenant_session,
)


class ElasticAutoscalerTests(unittest.TestCase):
    def test_contract_json_carries_rfc_spec_status_and_rust_first_invariants(self) -> None:
        doc = json.loads((RUNTIME_DIR / "elastic-scaling-contract.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["status"], "rfc_spec")
        self.assertEqual(len(doc["phases"]), 4)
        self.assertEqual(doc["phases"][1]["invariants"]["rss_admission_watermark_ratio"], 0.75)
        self.assertTrue(doc["phases"][2]["triggers"]["shed_alex_free_via_aimd_before_scale_out"])
        self.assertEqual(
            doc["phases"][2]["autonomy_boundary"]["changing_envelope_caps"],
            "passkey_webauthn_required_fail_closed",
        )

    def test_hard_admission_guard_blocks_saturated_or_high_rss_or_draining_replicas(self) -> None:
        env = ScalingEnvelope(min_replicas=2, max_replicas=4, max_concurrent_streams_per_replica=8, rss_watermark_ratio=0.75)
        ok_rep = ReplicaSnapshot("rep-1", inflight_paid=5, rss_ratio=0.40)
        full_rep = ReplicaSnapshot("rep-2", inflight_paid=8, rss_ratio=0.40)
        oom_risk = ReplicaSnapshot("rep-3", inflight_paid=2, rss_ratio=0.76)
        draining = ReplicaSnapshot("rep-4", state="draining", inflight_paid=1, rss_ratio=0.20)

        self.assertTrue(ok_rep.can_admit(env))
        self.assertFalse(full_rep.can_admit(env))
        self.assertFalse(oom_risk.can_admit(env))
        self.assertFalse(draining.can_admit(env))
        self.assertEqual(draining.health_http_status(), 503)

        picked = route_tenant_session("hmac-tenant-a-sess-1", [full_rep, oom_risk, draining, ok_rep], env)
        self.assertIsNotNone(picked)
        assert picked is not None
        self.assertEqual(picked.replica_id, "rep-1")

    def test_throttles_alex_free_before_spinning_extra_replica(self) -> None:
        env = ScalingEnvelope(min_replicas=2, max_replicas=6, max_concurrent_streams_per_replica=10)
        reps = [
            ReplicaSnapshot("rep-1", inflight_paid=5, inflight_free=3, rss_ratio=0.40),
            ReplicaSnapshot("rep-2", inflight_paid=4, inflight_free=3, rss_ratio=0.40),
        ]
        dec = evaluate_cluster(reps, env)
        self.assertEqual(dec.action, "throttle_alex_free")
        self.assertFalse(dec.passkey_required)

    def test_scales_out_autonomously_inside_envelope_and_fails_closed_at_max(self) -> None:
        env = ScalingEnvelope(min_replicas=2, max_replicas=3, max_concurrent_streams_per_replica=10)
        reps = [
            ReplicaSnapshot("rep-1", inflight_paid=8, rss_ratio=0.60, gateway_runtime="python"),
            ReplicaSnapshot("rep-2", inflight_paid=8, rss_ratio=0.55, gateway_runtime="python"),
        ]
        dec = evaluate_cluster(reps, env)
        self.assertEqual(dec.action, "scale_out")
        self.assertEqual(dec.target_replicas, 3)
        self.assertFalse(dec.passkey_required)
        self.assertTrue(any("rust_fallback_detected" in a for a in dec.alerts))

        # At max_replicas=3 and saturated -> fail closed into passkey_required
        reps.append(ReplicaSnapshot("rep-3", inflight_paid=9, rss_ratio=0.65))
        dec_max = evaluate_cluster(reps, env)
        self.assertEqual(dec_max.action, "envelope_exhausted")
        self.assertTrue(dec_max.passkey_required)

    def test_graceful_scale_in_drains_least_loaded_and_reaps_only_at_zero_inflight(self) -> None:
        env = ScalingEnvelope(min_replicas=2, max_replicas=6, max_concurrent_streams_per_replica=100, scale_in_cooldown_s=180)
        reps = [
            ReplicaSnapshot("rep-1", inflight_paid=4, rss_ratio=0.20),
            ReplicaSnapshot("rep-2", inflight_paid=2, rss_ratio=0.20),
            ReplicaSnapshot("rep-3", inflight_paid=5, rss_ratio=0.20),
        ]
        dec = evaluate_cluster(reps, env, seconds_since_last_scale=240)
        self.assertEqual(dec.action, "start_drain")
        self.assertEqual(dec.drain_replica_id, "rep-2")

        # While draining still has 1 open SSE stream, do NOT terminate it!
        reps[1].state = "draining"
        reps[1].inflight_paid = 1
        reps[1].drain_elapsed_s = 30.0
        dec_wait = evaluate_cluster(reps, env, seconds_since_last_scale=240)
        self.assertEqual(dec_wait.action, "noop")

        # Once open SSE stream closes (inflight=0), terminate immediately to reclaim watts!
        reps[1].inflight_paid = 0
        dec_reap = evaluate_cluster(reps, env, seconds_since_last_scale=240)
        self.assertEqual(dec_reap.action, "terminate_drained")
        self.assertEqual(dec_reap.terminate_replica_ids, ["rep-2"])


if __name__ == "__main__":
    unittest.main()
