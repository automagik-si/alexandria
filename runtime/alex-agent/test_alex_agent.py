#!/usr/bin/env python3
"""Unit tests for the portable Alex Agent runtime (`runtime/alex-agent/`)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from alex_agent import AlexAgentRuntime, CandidateDecision, SessionState, sanitize_for_log


class AlexAgentRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rt = AlexAgentRuntime()

    def test_spec_and_tools_align_with_akasha_coworker_boundaries(self) -> None:
        self.assertEqual(self.rt.spec["agent_id"], "alex")
        self.assertEqual(self.rt.spec["channels"]["whatsapp_bridge"]["max_bot_hops"], 1)
        self.assertTrue(self.rt.spec["tool_boundaries"]["never_execute_mutations_without_webauthn"])
        self.assertFalse(self.rt.spec["privacy_and_honesty_invariants"]["commons_sharing_for_user_profile"])
        self.assertTrue(self.rt.spec["privacy_and_honesty_invariants"]["zero_crypto_tokens"])
        self.assertEqual(len(self.rt.openai_tools_schema()), 8)

    def test_read_only_tools_ground_in_live_feeds_and_hide_internal_models(self) -> None:
        res_free = self.rt.dispatch_tool("lookup_model_card", {"model_id": "alex-free"})
        self.assertTrue(res_free["ok"])
        self.assertEqual(res_free["card"]["model_id"], "alex-free")

        # Internal-only license-gated roles MUST NEVER be offered via public tools
        res_internal = self.rt.dispatch_tool("lookup_model_card", {"model_id": "alex-tts-pt"})
        self.assertFalse(res_internal["ok"])

        listed = self.rt.dispatch_tool("list_public_models", {})
        self.assertTrue(listed["ok"])
        self.assertGreaterEqual(listed["count"], 25)
        ids = {m["model_id"] for m in listed["models"]}
        self.assertIn("alex-finops", ids)
        self.assertNotIn("alex-tts-pt", ids)

        price = self.rt.dispatch_tool(
            "estimate_fair_price",
            {"model_id": "alex-eco", "input_tokens": 100_000, "cached_tokens": 90_000, "output_tokens": 2_000},
        )
        self.assertTrue(price["ok"])
        self.assertGreater(price["estimated_usd"], 0.0)
        self.assertEqual(price["carbon_credits_status"], "proposal_until_first_public_receipt")

        rank = self.rt.dispatch_tool("check_engine_ranking", {})
        self.assertTrue(rank["ok"])
        self.assertGreaterEqual(rank["full_runs_count"] + rank["partial_runs_count"], 1)
        self.assertEqual(rank["clean_baseline_policy"]["canonical_judge"], "gemini-4-neon-medium")

        resil = self.rt.dispatch_tool("check_resilience_policy", {})
        self.assertTrue(resil["ok"])
        self.assertIn("realtime_voice", resil["priority_lanes"])

        carbon = self.rt.dispatch_tool("check_carbon_policy", {"region": "BR"})
        self.assertTrue(carbon["ok"])
        self.assertEqual(carbon["status"], "proposal_until_first_public_receipt")

    def test_all_fleet_mutations_fail_closed_into_webauthn_signature_required_proposals(self) -> None:
        for action in (
            "change_credit_floor_usd",
            "pause_scale_up",
            "change_min_anchor_gpus",
            "release_anchor",
            "enable_billing_method",
            "change_billing_policy",
        ):
            res = self.rt.dispatch_tool(
                "propose_fleet_action",
                {"action": action, "params": {"floorUsd": 50}, "rationale": "Owner requested safety cap"},
            )
            self.assertTrue(res["ok"])
            self.assertFalse(res["executed"])
            self.assertEqual(res["status"], "signature_required")
            self.assertTrue(res["requires_webauthn_passkey"])
            self.assertEqual(res["proposal"]["action"], action)

            # Even direct call by action name never executes directly!
            direct = self.rt.dispatch_tool(action, {"floorUsd": 50})
            self.assertFalse(direct["executed"])
            self.assertEqual(direct["status"], "signature_required")

    def test_jerry_delegation_enforces_single_bot_hop_limit(self) -> None:
        hop0 = self.rt.dispatch_tool("delegate_to_jerry_ops", {"query": "Qual o TTFT do alex-voice agora?"}, bot_hop=0)
        self.assertTrue(hop0["ok"])
        self.assertTrue(hop0["delegated"])
        self.assertEqual(hop0["target_coworker"], "wa-jerry")
        self.assertEqual(hop0["next_bot_hop"], 1)

        hop1 = self.rt.dispatch_tool("delegate_to_jerry_ops", {"query": "loop check"}, bot_hop=1)
        self.assertFalse(hop1["ok"])
        self.assertFalse(hop1["delegated"])

    def test_log_sanitizer_scrubs_secrets_and_brazilian_pii(self) -> None:
        fake_key = "sk" + "-synthetic-secret-" + "0000000001"
        raw = f"Bearer {fake_key} CPF 529.982.247-25 email user@example.org"
        clean = sanitize_for_log(raw)
        self.assertNotIn(fake_key, clean)
        self.assertNotIn("529.982.247-25", clean)
        self.assertNotIn("user@example.org", clean)

    def test_chat_payload_integrates_thesis1_hysteresis(self) -> None:
        warm_session = SessionState(session_id="s1", pinned_model="alex-eco", context_tokens=32_000)
        low_gain_switch = CandidateDecision(
            proposed_model="alex-fast",
            confidence=0.80,
            expected_gain_usd=0.001,
            target_prefill_usd_per_1m=0.50,
            target_prefill_wh_per_1m=60.0,
            needs_temporal_recall=True,
        )
        payload, meta = self.rt.build_chat_payload(
            [{"role": "user", "content": "What did we agree yesterday?"}],
            session=warm_session,
            candidate=low_gain_switch,
        )
        self.assertEqual(meta["mode"], "thesis_1_hysteresis")
        self.assertEqual(payload["model"], "alex-eco")
        self.assertFalse(meta["switched_model"])
        self.assertTrue(meta["session_pinned_hit"])
        self.assertIn("alex-date", meta["sidecar_primitives"])
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(len(payload["tools"]), 8)


if __name__ == "__main__":
    unittest.main()
