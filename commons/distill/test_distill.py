#!/usr/bin/env python3
"""Unit tests for the fail-closed Commons distillation, LGPD & idle-GPU gate (`commons/distill/`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

DISTILL_DIR = Path(__file__).resolve().parent
if str(DISTILL_DIR) not in sys.path:
    sys.path.insert(0, str(DISTILL_DIR))

from distill_pipeline import (
    CandidateTrace,
    admit_commons_trace,
    apply_withdrawal_tombstones,
    should_run_idle_distill,
)


class CommonsDistillPipelineTests(unittest.TestCase):
    def test_private_pods_profiles_and_non_opt_in_are_hard_rejected(self) -> None:
        for lane in ("arca_private_pod", "user_profile", "private_brain"):
            res = admit_commons_trace(
                CandidateTrace(
                    trace_id="t1",
                    contributor_hash="sha256:abc",
                    source_lane=lane,
                    consent_opt_in=True,
                    prompt="Solve 2+2",
                    completion="4",
                    verifier_reward=1.0,
                )
            )
            self.assertFalse(res.admitted)
            self.assertIn("rejected_source_lane", res.reason)

        no_consent = admit_commons_trace(
            CandidateTrace(
                trace_id="t2",
                contributor_hash="sha256:abc",
                source_lane="commons_opt_in",
                consent_opt_in=False,
                prompt="Solve 2+2",
                completion="4",
                verifier_reward=1.0,
            )
        )
        self.assertFalse(no_consent.admitted)

    def test_lgpd_health_legal_and_secrets_are_excluded_while_clean_opt_in_is_pii_scrubbed(self) -> None:
        health = admit_commons_trace(
            CandidateTrace(
                trace_id="t-lgpd",
                contributor_hash="sha256:abc",
                source_lane="commons_opt_in",
                consent_opt_in=True,
                prompt="Analise este prontuário médico do paciente.",
                completion="Resumo...",
                verifier_reward=0.95,
            )
        )
        self.assertFalse(health.admitted)
        self.assertEqual(health.reason, "rejected_lgpd_health_or_legal_default_exclusion")

        fake_tok = "sk" + "-synthetic-distill-" + "0000000001"
        secret = admit_commons_trace(
            CandidateTrace(
                trace_id="t-sec",
                contributor_hash="sha256:abc",
                source_lane="commons_opt_in",
                consent_opt_in=True,
                prompt=f"Use {fake_tok}",
                completion="Done",
                verifier_reward=0.95,
            )
        )
        self.assertFalse(secret.admitted)

        ok = admit_commons_trace(
            CandidateTrace(
                trace_id="t-ok",
                contributor_hash="sha256:c1",
                source_lane="commons_opt_in",
                consent_opt_in=True,
                prompt="Explain mod-11 validation on example CPF 529.982.247-25 and contact dev@example.org.",
                completion="Weighted sum mod 11 verifies the two check digits cleanly.",
                verifier_reward=0.92,
            )
        )
        self.assertTrue(ok.admitted)
        assert ok.record is not None
        self.assertEqual(ok.record["license"], "CC-BY-4.0")
        self.assertNotIn("529.982.247-25", ok.record["prompt"])
        self.assertNotIn("dev@example.org", ok.record["prompt"])
        self.assertEqual(ok.record["pii_manifests"]["prompt"]["removals_by_category"]["br_cpf"], 1)

    def test_withdrawal_tombstones_purge_contributor_records_cleanly(self) -> None:
        r1 = admit_commons_trace(
            CandidateTrace("tr-1", "sha256:c1", "commons_opt_in", True, "Explain Rust traits.", "Traits define shared behavior.", 0.9)
        ).record
        r2 = admit_commons_trace(
            CandidateTrace("tr-2", "sha256:c2", "commons_opt_in", True, "Explain consistent hashing.", "Virtual nodes balance keys.", 0.95)
        ).record
        assert r1 and r2

        kept, audit = apply_withdrawal_tombstones([r1, r2], withdrawn_contributors={"sha256:c1"})
        self.assertEqual(audit["purged_count"], 1)
        self.assertEqual(audit["purged_trace_ids"], ["tr-1"])
        self.assertEqual([r["trace_id"] for r in kept], ["tr-2"])

    def test_idle_gpu_distillation_scheduler_yields_immediately_to_paid_and_voice_traffic(self) -> None:
        ok, _ = should_run_idle_distill(paid_cluster_utilization=0.15, voice_queue_wait_ms=10.0)
        self.assertTrue(ok)

        # Hysteresis keeps running at 0.30, yields at >= 0.35
        keep, _ = should_run_idle_distill(paid_cluster_utilization=0.30, voice_queue_wait_ms=15.0, currently_running=True)
        self.assertTrue(keep)

        yielded, reason = should_run_idle_distill(paid_cluster_utilization=0.38, voice_queue_wait_ms=15.0, currently_running=True)
        self.assertFalse(yielded)
        self.assertEqual(reason, "yielded_to_paid_cluster_pressure")

        # Voice pressure immediately pauses distillation even at 0% paid util
        v_yield, v_reason = should_run_idle_distill(paid_cluster_utilization=0.05, voice_queue_wait_ms=75.0, currently_running=True)
        self.assertFalse(v_yield)
        self.assertEqual(v_reason, "yielded_to_realtime_voice_lane")


if __name__ == "__main__":
    unittest.main()
