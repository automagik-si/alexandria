#!/usr/bin/env python3
"""Unit tests verifying the canonical Harness <-> Router <-> Serving contract and catalog parity."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "runtime" / "harness-serving-contract.json"
CATALOG_PATH = REPO_ROOT / "alex-catalog.json"
MODEL_CARDS_PATH = REPO_ROOT / "web" / "model-cards" / "model-cards.json"


class HarnessServingContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
        self.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        self.cards = json.loads(MODEL_CARDS_PATH.read_text(encoding="utf-8"))

    def test_contract_metadata_and_three_user_facing_tiers(self) -> None:
        self.assertEqual(self.contract["schema_version"], "1.0")
        self.assertEqual(self.contract["contract_id"], "alex-harness-serving-contract-v1")
        self.assertEqual(self.contract["status"], "locked_co_design")

        tiers = self.contract["user_facing_tiers"]
        tier_ids = [t["model_id"] for t in tiers]
        self.assertEqual(tier_ids, ["alex", "alex-eco", "alex-free"])

        defaults = [t["model_id"] for t in tiers if t.get("default")]
        self.assertEqual(defaults, ["alex"])

    def test_charter_honest_subagent_pools_and_fast_mode_gating(self) -> None:
        by_id = {t["model_id"]: t for t in self.contract["user_facing_tiers"]}

        # Paid auto tier routes task workers to internal alex-swarm
        self.assertEqual(by_id["alex"]["task_subagent_pool"], "alex-swarm")
        self.assertEqual(by_id["alex"]["fast_task_subagent_pool"], "alex-swarm")
        self.assertTrue(by_id["alex"]["fast_mode_allowed"])
        self.assertEqual(by_id["alex"]["fast_parent_pool"], "alex-fast")

        # Eco tier MUST stay strictly on alex-eco (fail-closes --fast; never silently bills swarm/fast)
        self.assertEqual(by_id["alex-eco"]["task_subagent_pool"], "alex-eco")
        self.assertFalse(by_id["alex-eco"]["fast_mode_allowed"])
        self.assertIsNone(by_id["alex-eco"]["fast_parent_pool"])
        self.assertIsNone(by_id["alex-eco"]["fast_task_subagent_pool"])
        self.assertEqual(by_id["alex-eco"]["task_concurrency"]["standard_default"], 4)
        self.assertEqual(by_id["alex-eco"]["task_concurrency"]["standard_burst_max"], 6)
        self.assertEqual(by_id["alex-eco"]["task_concurrency"]["fast_default"], 4)
        self.assertEqual(by_id["alex-eco"]["task_concurrency"]["fast_burst_max_dedicated_pool"], 6)

        # Free tier stays on spare capacity, fail-closes --fast, and caps output at 8192
        self.assertEqual(by_id["alex-free"]["parent_pool"], "alex-eco-spare")
        self.assertEqual(by_id["alex-free"]["task_subagent_pool"], "alex-eco-spare")
        self.assertFalse(by_id["alex-free"]["fast_mode_allowed"])
        self.assertIsNone(by_id["alex-free"]["fast_parent_pool"])
        self.assertIsNone(by_id["alex-free"]["fast_task_subagent_pool"])
        self.assertEqual(by_id["alex-free"]["default_max_output_tokens_override"], 8192)
        self.assertEqual(by_id["alex-free"]["hard_max_output_tokens_override"], 8192)
        self.assertEqual(by_id["alex-free"]["task_concurrency"]["standard_default"], 2)
        self.assertEqual(by_id["alex-free"]["task_concurrency"]["fast_burst_max_dedicated_pool"], 2)

    def test_parent_and_disposable_task_subagent_envelopes(self) -> None:
        limits = self.contract["context_and_output_limits"]
        parent = limits["parent_orchestrator"]
        self.assertEqual(parent["serving_context_window"], 131072)
        self.assertEqual(parent["default_max_output_tokens"], 16384)
        self.assertEqual(parent["hard_max_output_tokens"], 32768)
        self.assertTrue(parent["never_send_max_tokens_ge_context_window"])
        self.assertEqual(parent["compaction_trigger_tokens"]["min"], 92000)
        self.assertEqual(parent["compaction_trigger_tokens"]["max"], 98000)
        self.assertEqual(parent["verbatim_tail_compaction_landing_tokens"]["target"], 36700)
        self.assertEqual(parent["max_turns_policy"], "flexible_while_progressing")

        task = limits["task_subagent_disposable"]
        self.assertEqual(task["tool_name"], "task")
        self.assertEqual(task["telemetry_section"], "Task Bench")
        self.assertTrue(task["single_window_only"])
        self.assertFalse(task["compaction_allowed"])
        self.assertEqual(task["soft_context_cap"], 49152)
        self.assertEqual(task["hard_context_cap"], 65536)
        self.assertLess(task["soft_context_cap"], task["hard_context_cap"])
        self.assertLess(task["hard_context_cap"], parent["serving_context_window"])

    def test_speed_mode_and_http_header_security_invariants(self) -> None:
        speed = self.contract["speed_mode_policy"]
        self.assertEqual(speed["header"], "X-Alex-Speed")
        self.assertEqual(speed["allowed_values"], ["standard", "fast"])
        self.assertEqual(speed["default"], "standard")
        self.assertEqual(speed["fast_routing_and_hysteresis"]["paid_tiers_only"], ["alex"])
        self.assertIn("alex-eco", speed["fast_routing_and_hysteresis"]["non_fast_tier_behavior"])
        self.assertIn("alex-free", speed["fast_routing_and_hysteresis"]["non_fast_tier_behavior"])

        # DFlash2 remains honestly labelled license_audit_pending until upstream HF tag is confirmed
        dflash = speed["fast_routing_and_hysteresis"]["fast_pool_backends"]["dflash2_speculative_crossover"]
        self.assertIn("license_audit_pending", dflash["license_status"])

        headers = self.contract["http_header_contract"]
        self.assertIn("cache_salt = HMAC(edge_secret, tenant_id)", headers["security_invariant"])
        self.assertIn("HMAC(edge_secret, tenant_id || session_id)", headers["security_invariant"])
        for req_h in (
            "X-Alex-Session-ID",
            "X-Alex-Parent-Session-ID",
            "X-Alex-Role",
            "X-Alex-Speed",
            "X-Alex-Capabilities",
            "X-Alex-Context-Budget",
        ):
            self.assertIn(req_h, headers["request_headers_harness_to_router"])

        caps = self.contract["capabilities_routing_policy"]
        self.assertEqual(caps["header"], "X-Alex-Capabilities")
        self.assertEqual(
            caps["canonical_values"],
            ["text", "text,vision", "text,audio", "text,vision,audio"],
        )
        self.assertEqual(caps["default"], "text")
        self.assertTrue(caps["reverts_to_text_when_no_live_media_remains"])
        self.assertIn("2 most recent PNG", caps["media_retention_note"])
        hygiene = self.contract["prefix_cache_hygiene_invariants"]
        self.assertIn("24 KiB", hygiene["read_kv_tax_hygiene"])
        self.assertIn("200", hygiene["read_kv_tax_hygiene"])
        self.assertIn("65536", headers["request_headers_harness_to_router"]["X-Alex-Context-Budget"])
        self.assertIn("alex-eco-spare", headers["request_headers_harness_to_router"]["X-Alex-Role"])
        for resp_h in (
            "X-Alex-Pool-Served",
            "X-Alex-Speed-Applied",
            "X-Alex-Context-Window",
            "X-Alex-Max-Output-Tokens",
            "X-Alex-KV-Pressure",
            "X-Alex-Recommended-Workers",
            "X-Alex-Energy-Wh",
            "X-Alex-Cost-USD",
        ):
            self.assertIn(resp_h, headers["response_headers_router_to_harness"])
        self.assertIn("alex-eco-spare", headers["response_headers_router_to_harness"]["X-Alex-Pool-Served"])
        self.assertNotIn("alex-free", headers["response_headers_router_to_harness"]["X-Alex-Pool-Served"])

    def test_catalog_and_model_cards_harness_hints_match_contract(self) -> None:
        self.assertTrue(
            self.catalog["sources"]["harness_serving_contract_url"].endswith(
                "/runtime/harness-serving-contract.json"
            )
        )

        contract_tiers = {t["model_id"]: t for t in self.contract["user_facing_tiers"]}
        parent_cfg = self.contract["context_and_output_limits"]["parent_orchestrator"]
        task_cfg = self.contract["context_and_output_limits"]["task_subagent_disposable"]
        catalog_by_id = {m["model_id"]: m for m in self.catalog["public_roster"]}
        cards_by_id = {c["model_id"]: c for c in self.cards["cards"]}

        # Only the 3 user-facing tiers carry user_facing_tier=true harness_hints
        flagged_in_catalog = [
            m["model_id"]
            for m in self.catalog["public_roster"]
            if (m.get("harness_hints") or {}).get("user_facing_tier")
        ]
        self.assertEqual(set(flagged_in_catalog), {"alex", "alex-eco", "alex-free"})

        for mid, tier in contract_tiers.items():
            entry = catalog_by_id[mid]
            hints = entry["harness_hints"]
            tier_out_cap = entry["limits"]["max_output_tokens"]

            self.assertEqual(hints["default_tier"], bool(tier["default"]), mid)
            self.assertEqual(hints["contract_ref"], "runtime/harness-serving-contract.json", mid)
            self.assertEqual(hints["parent_serving_context_window"], parent_cfg["serving_context_window"], mid)
            self.assertEqual(hints["parent_serving_context_window"], entry["limits"]["max_input_tokens"], mid)
            expected_default_out = tier.get(
                "default_max_output_tokens_override",
                min(parent_cfg["default_max_output_tokens"], tier_out_cap),
            )
            expected_hard_out = tier.get(
                "hard_max_output_tokens_override",
                min(parent_cfg["hard_max_output_tokens"], tier_out_cap),
            )
            self.assertEqual(hints["default_max_output_tokens"], expected_default_out, mid)
            self.assertEqual(hints["hard_max_output_tokens"], expected_hard_out, mid)
            self.assertLessEqual(hints["hard_max_output_tokens"], tier_out_cap, mid)
            self.assertEqual(hints["compaction_trigger_tokens"]["min"], parent_cfg["compaction_trigger_tokens"]["min"])
            self.assertEqual(hints["compaction_trigger_tokens"]["max"], parent_cfg["compaction_trigger_tokens"]["max"])
            self.assertEqual(
                hints["verbatim_tail_landing_tokens"],
                parent_cfg["verbatim_tail_compaction_landing_tokens"]["target"],
            )
            self.assertEqual(hints["max_turns_policy"], parent_cfg["max_turns_policy"])
            self.assertEqual(hints["fast_mode_allowed"], tier["fast_mode_allowed"], mid)
            self.assertEqual(hints["speed_header"], self.contract["speed_mode_policy"]["header"], mid)
            self.assertEqual(hints["fast_parent_pool"], tier["fast_parent_pool"], mid)

            sub = hints["task_subagent"]
            self.assertEqual(sub["tool_name"], task_cfg["tool_name"], mid)
            self.assertEqual(sub["telemetry_section"], task_cfg["telemetry_section"], mid)
            self.assertEqual(sub["single_window_only"], task_cfg["single_window_only"], mid)
            self.assertEqual(sub["compaction_allowed"], task_cfg["compaction_allowed"], mid)
            self.assertEqual(sub["soft_context_cap"], task_cfg["soft_context_cap"], mid)
            self.assertEqual(sub["hard_context_cap"], task_cfg["hard_context_cap"], mid)
            expected_sub_default_out = tier.get(
                "default_max_output_tokens_override",
                min(task_cfg["default_max_output_tokens"], tier_out_cap),
            )
            expected_sub_hard_out = tier.get(
                "hard_max_output_tokens_override",
                min(task_cfg["hard_max_output_tokens"], tier_out_cap),
            )
            self.assertEqual(sub["default_max_output_tokens"], expected_sub_default_out, mid)
            self.assertEqual(sub["hard_max_output_tokens"], expected_sub_hard_out, mid)
            self.assertLessEqual(sub["hard_max_output_tokens"], tier_out_cap, mid)
            self.assertEqual(sub["standard_pool"], tier["task_subagent_pool"], mid)
            self.assertEqual(sub["fast_pool"], tier["fast_task_subagent_pool"], mid)
            self.assertEqual(sub["concurrency"], tier["task_concurrency"], mid)

            # Generated model-cards.json must carry byte-identical harness_hints
            self.assertEqual(cards_by_id[mid].get("harness_hints"), hints, mid)

    def test_model_promotion_and_slop_guardrails_locked(self) -> None:
        guardrails = self.contract["model_promotion_and_slop_guardrails"]
        self.assertEqual(guardrails["policy_name"], "humans_dont_deserve_slop_without_lobotomy_v1")
        self.assertTrue(guardrails["final_answer_slop_score"]["never_penalize_think_tokens"])
        gates = guardrails["hard_promotion_gates"]
        self.assertEqual(gates["deep_reasoning_regression_gate"]["max_allowed_regression_vs_base_pp"], 2.0)
        self.assertTrue(gates["strict_deploy_separation"]["separate_engine_and_weight_deploys"])
        self.assertEqual(gates["post_think_antislop_training_standard"]["think_span_loss_mask_pct"], 100.0)

        # Catalog Pool A must remain pristine Base Qwen4 (never AntiSlop merged onto reasoning core)
        alex_entry = next(m for m in self.catalog["public_roster"] if m["model_id"] == "alex")
        pool_a = alex_entry["weights"]["power_trio_pools"]["pool_a_core"]
        self.assertIn("Qwen4-35B-A3B-NVFP4", pool_a)
        self.assertNotIn("AntiSlop", pool_a)


if __name__ == "__main__":
    unittest.main()
