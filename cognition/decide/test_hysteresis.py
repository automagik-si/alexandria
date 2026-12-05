#!/usr/bin/env python3
"""Unit tests for Thesis 1 Cache-Aware Session Hysteresis (`model: alex`)."""

from __future__ import annotations

import unittest

from hysteresis import CandidateDecision, SessionState, choose_route


class HysteresisTests(unittest.TestCase):
    def test_cold_turn_1_routes_and_attaches_sidecars(self) -> None:
        s = SessionState(session_id="s1", pinned_model=None, context_tokens=300)
        d = CandidateDecision(
            proposed_model="alex-cx",
            confidence=0.92,
            expected_gain_usd=0.001,
            target_prefill_usd_per_1m=0.156,
            target_prefill_wh_per_1m=20.0,
            needs_temporal_recall=True,
            has_pdf_attachment=True,
        )
        out = choose_route(s, d)
        self.assertEqual(out.chosen_model, "alex-cx")
        self.assertFalse(out.session_pinned_hit)
        self.assertEqual(out.sidecar_primitives, ("alex-date", "alex-ocr-triage"))

    def test_warm_60k_session_resists_low_gain_switch_and_preserves_cache(self) -> None:
        s = SessionState(session_id="s2", pinned_model="alex-eco", context_tokens=60_000)
        d = CandidateDecision(
            proposed_model="alex-code",
            confidence=0.71,
            expected_gain_usd=0.001,  # smaller than 60K prefill recompute cost (~$0.0094)
            target_prefill_usd_per_1m=0.156,
            target_prefill_wh_per_1m=25.0,
            proposes_memory_write=True,
        )
        out = choose_route(s, d)
        self.assertEqual(out.chosen_model, "alex-eco")
        self.assertTrue(out.session_pinned_hit)
        self.assertFalse(out.switched_model)
        self.assertEqual(out.estimated_prefill_tokens_saved, 60_000)
        self.assertGreater(out.estimated_wh_saved, 1.0)
        self.assertEqual(out.sidecar_primitives, ("alex-memory-guard",))

    def test_warm_session_switches_only_when_gain_clearly_beats_penalty(self) -> None:
        s = SessionState(session_id="s3", pinned_model="alex-eco", context_tokens=10_000)
        d = CandidateDecision(
            proposed_model="alex-vision",
            confidence=0.98,
            expected_gain_usd=0.05,  # clearly exceeds 10K prefill recompute cost (~$0.0019)
            target_prefill_usd_per_1m=0.187,
            target_prefill_wh_per_1m=30.0,
        )
        out = choose_route(s, d)
        self.assertEqual(out.chosen_model, "alex-vision")
        self.assertTrue(out.switched_model)


if __name__ == "__main__":
    unittest.main()
