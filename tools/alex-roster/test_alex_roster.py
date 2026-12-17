#!/usr/bin/env python3
"""Unit tests verifying Alex Catalog & Fair Economics + Carbon Credit invariants."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from generate_litellm_pricing import (
    RosterInvariantError,
    build_litellm_model_list,
    compute_roster_pricing,
    validate_catalog,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class AlexRosterInvariantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text())
        self.econ = json.loads((REPO_ROOT / "gpu-economics.json").read_text())

    def test_live_catalog_passes_all_invariants(self) -> None:
        validate_catalog(self.catalog)
        pricing = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        ids = {p.model_id for p in pricing}
        for required in (
            "alex",
            "alex-free",
            "alex-eco",
            "alex-fast",
            "alex-swift",
            "alex-swarm",
            "alex-voice",
            "alex-vision",
            "alex-cx",
            "alex-code",
            "alex-translate",
            "alex-cyber-red",
            "alex-cyber-blue",
            "alex-finops",
            "alex-decide",
            "alex-decide-pro",
            "alex-date",
            "alex-memory-guard",
            "alex-ocr-triage",
            "alex-turn",
            "alex-embed-v1",
            "alex-embed-omni-v1",
            "alex-rerank",
            "alex-ocr",
            "alex-stt",
            "alex-tts",
            "alex-guard",
        ):
            self.assertIn(required, ids)

    def test_fish_audio_and_internal_models_never_emit_to_public_litellm(self) -> None:
        pricing = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        model_list = build_litellm_model_list(
            self.catalog,
            pricing,
            {
                "alex-eco": "http://eco:4100/v1",
                "alex-vision": "http://vis:4101/v1",
                "alex-fast": "http://ded:4102/v1",
                "alex-swarm": "http://ded:4102/v1",
                "alex-voice": "http://ded:4102/v1",
            },
        )
        emitted = {m["model_name"] for m in model_list}
        for forbidden in ("alex-tts-pt", "alex-tts-en", "alex-q8", "alex-dflash2", "alex-pii"):
            self.assertNotIn(forbidden, emitted)
        self.assertIn("alex", emitted)
        self.assertIn("alex-free", emitted)
        self.assertIn("alex-swift", emitted)
        self.assertIn("alex-cx", emitted)

        by_name = {m["model_name"]: m for m in model_list}
        # LiteLLM v1.112.2 requires pricing in litellm_params (not only model_info) for DB /model/new persistence!
        self.assertGreater(by_name["alex-eco"]["litellm_params"]["input_cost_per_token"], 0.0)
        self.assertGreater(by_name["alex-eco"]["litellm_params"]["output_cost_per_token"], 0.0)
        self.assertGreater(by_name["alex-eco"]["litellm_params"]["cache_read_input_token_cost"], 0.0)
        self.assertEqual(by_name["alex-free"]["litellm_params"]["output_cost_per_token"], 0.0)

    def test_license_gate_rejects_nc_or_unknown_in_public_roster(self) -> None:
        bad = copy.deepcopy(self.catalog)
        bad["public_roster"][0]["weights"]["license"] = "fish-audio-research-license"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad)

        bad2 = copy.deepcopy(self.catalog)
        bad2["public_roster"][0]["weights"]["license"] = "cc-by-nc-4.0"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad2)

    def test_immutable_embedding_requires_version_suffix(self) -> None:
        bad = copy.deepcopy(self.catalog)
        for entry in bad["public_roster"]:
            if entry["model_id"] == "alex-embed-v1":
                entry["model_id"] = "alex-embed"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad)

    def test_alex_free_charges_zero_to_user_but_tracks_energy_and_carbon(self) -> None:
        pricing = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)}
        free = pricing["alex-free"]
        self.assertEqual(free.input_pico_usd_per_token, 0)
        self.assertEqual(free.cache_read_pico_usd_per_token, 0)
        self.assertEqual(free.output_pico_usd_per_token, 0)
        self.assertGreater(free.wh_per_1m_out, 10.0)
        self.assertGreater(free.gco2e_per_1m_out, 1.0)
        self.assertGreater(free.carbon_usd_per_1m_out, 0.0)

    def test_all_llms_stay_on_qwen4_while_aligning_hardware(self) -> None:
        for entry in self.catalog["public_roster"]:
            if entry["class"] in ("auto_orchestrated", "llm_tier", "llm_specialist_seed"):
                weights = entry["weights"]
                self.assertEqual(weights["license"], "apache-2.0")
                self.assertTrue(
                    weights["repo"] == "Qwen/Qwen4-35B-A3B"
                    or weights.get("base_model") == "Qwen/Qwen4-35B-A3B",
                    f"{entry['model_id']} must stay on Qwen/Qwen4-35B-A3B family, got {weights}",
                )
                self.assertIn("min_per_stream_tps", entry["speed_sla"])

    def test_auto_router_policy_enforces_cache_aware_hysteresis(self) -> None:
        policy = self.catalog["auto_router_policy"]
        self.assertEqual(policy["model_id"], "alex")
        self.assertEqual(policy["decision_engine"], "alex-decide")
        self.assertGreaterEqual(policy["thesis_1_cache_aware_hysteresis"]["sticky_threshold_tokens"], 2048)

    def test_carbon_credits_labelled_proposal_until_public_receipt_exists(self) -> None:
        bad = copy.deepcopy(self.catalog)
        bad["economics"]["carbon_credits"]["status"] = "live"
        bad["economics"]["carbon_credits"]["first_public_retirement_receipt_url"] = None
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad)

        bad_enabled = copy.deepcopy(self.catalog)
        bad_enabled["economics"]["carbon_credits"]["enabled"] = True
        bad_enabled["economics"]["carbon_credits"]["first_public_retirement_receipt_url"] = None
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad_enabled)

    def test_por_dentro_tax_and_brazil_grid_carbon_delta(self) -> None:
        p0 = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.0, grid_region="GLOBAL_CONSERVATIVE")}
        p15 = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15, grid_region="GLOBAL_CONSERVATIVE")}
        pbr = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ, tax_rate=0.0, grid_region="BR")}

        # Por-dentro gross-up: p15 == p0 / (1 - 0.15)
        ratio = p15["alex-eco"].output_pico_usd_per_token / p0["alex-eco"].output_pico_usd_per_token
        self.assertAlmostEqual(ratio, 1.0 / 0.85, places=4)
        # Brazil clean hydro grid has <1/4 the gCO2e/1M of global conservative grid
        self.assertLess(pbr["alex-eco"].gco2e_per_1m_out, p0["alex-eco"].gco2e_per_1m_out * 0.3)

    def test_determinism_of_price_version(self) -> None:
        a = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        b = compute_roster_pricing(self.catalog, self.econ, tax_rate=0.15)
        self.assertEqual(a[0].price_version, b[0].price_version)
        self.assertEqual(a, b)

    def test_headroom_guardrail_defaults_opt_in_pre_call_and_validates_url(self) -> None:
        from generate_litellm_pricing import build_headroom_guardrail

        g = build_headroom_guardrail("http://127.0.0.1:8787/")
        self.assertEqual(g["guardrail_name"], "headroom-compression")
        self.assertEqual(g["litellm_params"]["guardrail"], "headroom")
        self.assertEqual(g["litellm_params"]["mode"], "pre_call")
        self.assertEqual(g["litellm_params"]["api_base"], "http://127.0.0.1:8787")
        self.assertFalse(g["litellm_params"]["default_on"])
        self.assertEqual(g["litellm_params"]["unreachable_fallback"], "fail_open")

        with self.assertRaises(ValueError):
            build_headroom_guardrail("ftp://invalid")

    def test_launch_at_cost_pricing_floor_and_checkout_iof_disclosure(self) -> None:
        pricing = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ)}
        eco = pricing["alex-eco"]
        blended = (3.0 * eco.input_usd_per_1m + eco.output_usd_per_1m) / 4.0
        self.assertLessEqual(blended, 0.0305, f"alex-eco launch at-cost blended must stay ~$0.03/1M, got {blended}")
        self.assertGreater(blended, 0.025)
        tax_policy = self.catalog["economics"]["tax_policy"]
        self.assertEqual(tax_policy["mode"], "itemized_at_checkout")
        self.assertEqual(tax_policy["default_tax_rate"], 0.0)
        self.assertAlmostEqual(tax_policy["brazil_international_card_iof_rate"], 0.0638, places=4)

    def test_alex_swift_hardware_attestation_receipt_honesty_and_exact_stats(self) -> None:
        from generate_model_cards import build_model_cards_document

        doc = build_model_cards_document(catalog=self.catalog, econ=self.econ)
        swift_card = next(c for c in doc["cards"] if c["model_id"] == "alex-swift")
        receipt = swift_card["live_receipt"]
        self.assertIsNotNone(receipt)
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertEqual(receipt["attestation_kind"], "hardware_throughput_probe")
        self.assertIsNone(receipt["quality_pass_rate"])
        self.assertIsNone(receipt["quality_pass_rate_pct"])
        self.assertIsNone(receipt["prompts_passed"])
        self.assertIsNone(receipt["prompts_total"])
        self.assertEqual(receipt["median_decode_tps"], 198.96)
        self.assertEqual(receipt["mean_decode_tps"], 195.4)
        self.assertEqual(receipt["mean_ttft_ms"], 35.4)
        self.assertEqual(receipt["max_ttft_ms"], 39.2)
        self.assertIsNone(receipt["p95_ttft_ms"])
        self.assertEqual(receipt["latency_scope"], "local_gpu_attestation")

        # UI renderers must handle null quality & local_gpu_attestation without WAN/undefined leaks
        for ui_path in (
            REPO_ROOT / "web" / "model-cards" / "AlexModelCards.tsx",
            REPO_ROOT / "web" / "model-cards" / "index.html",
        ):
            src = ui_path.read_text(encoding="utf-8")
            self.assertIn("Hardware attestation", src, str(ui_path))
            self.assertIn("local_gpu_attestation", src, str(ui_path))
            self.assertIn("local GPU TTFT", src, str(ui_path))

    def test_alex_tts_voxcpm2_apache2_public_promotion_and_drama3_quarantine(self) -> None:
        from generate_model_cards import build_model_cards_document

        public_by_id = {m["model_id"]: m for m in self.catalog["public_roster"]}
        self.assertIn("alex-tts", public_by_id)
        tts = public_by_id["alex-tts"]
        self.assertEqual(tts["stage"], "live_deployed")
        self.assertTrue(tts["sellable"])
        self.assertEqual(tts["weights"]["repo"], "openbmb/VoxCPM2")
        self.assertEqual(tts["weights"]["revision"], "7936080b41163874f38610f46f438e2c0757f9fd")
        self.assertEqual(tts["weights"]["license"], "apache-2.0")
        self.assertEqual(tts["weights"]["native_sample_rate_hz"], 48000)
        self.assertEqual(tts["weights"]["attribution"], "openbmb/VoxCPM2 (Apache-2.0)")
        self.assertEqual(tts["speed_sla"]["max_rtf"], 0.5)

        pricing = {p.model_id: p for p in compute_roster_pricing(self.catalog, self.econ)}
        tts_p = pricing["alex-tts"]
        self.assertEqual(tts_p.billing_mode, "per_audio_second_estimated")
        self.assertEqual(tts_p.license, "apache-2.0")
        self.assertGreater(tts_p.output_usd_per_1m, 0.0)
        self.assertGreater(tts_p.wh_per_1m_out, 0.0)

        doc = build_model_cards_document(catalog=self.catalog, econ=self.econ)
        tts_card = next(c for c in doc["cards"] if c["model_id"] == "alex-tts")
        self.assertEqual(tts_card["current_open_choice"]["repo"], "openbmb/VoxCPM2")
        self.assertEqual(tts_card["current_open_choice"]["license"], "apache-2.0")
        # live_deployed must keep live_receipt=None rather than fabricating unmeasured quality/WAN p95
        self.assertIsNone(tts_card["live_receipt"])

        internal_by_id = {m["model_id"]: m for m in self.catalog["internal_only_roster"]}
        for fish_id in ("alex-tts-pt", "alex-tts-en"):
            self.assertIn(fish_id, internal_by_id)
            self.assertEqual(internal_by_id[fish_id]["stage"], "internal_benchmark_only")
            self.assertFalse(internal_by_id[fish_id]["sellable"])
            self.assertFalse(internal_by_id[fish_id]["public_api_enabled"])
            self.assertNotIn(fish_id, public_by_id)

    def test_alex_free_is_omnimodal_and_not_forced_to_commons(self) -> None:
        public_by_id = {m["model_id"]: m for m in self.catalog["public_roster"]}
        alex = public_by_id["alex"]
        free = public_by_id["alex-free"]

        self.assertEqual(alex["modality"], "multimodal_auto")
        self.assertEqual(free["modality"], "multimodal_auto")
        self.assertNotEqual(free["consent_default"], "commons")
        self.assertEqual(free["consent_default"], "private_or_opt_in_commons")
        self.assertEqual(free["access"], "public_spare_capacity")

        isolation = self.catalog["consent_and_isolation"]
        self.assertIn("opt-in", isolation["commons_lane"].lower())
        self.assertIn("defaults to private", isolation["commons_lane"].lower())
        self.assertIn("spare-capacity", isolation["private_lane"].lower())
        self.assertNotIn("paid private no-train routing or free self-hosting", isolation["private_lane"].lower())

        bad_modality = copy.deepcopy(self.catalog)
        for entry in bad_modality["public_roster"]:
            if entry["model_id"] == "alex-free":
                entry["modality"] = "text"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad_modality)

        for bad_consent_val in ("commons", "arbitrary_lane", "", None):
            bad_consent = copy.deepcopy(self.catalog)
            for entry in bad_consent["public_roster"]:
                if entry["model_id"] == "alex-free":
                    if bad_consent_val is None:
                        entry.pop("consent_default", None)
                    else:
                        entry["consent_default"] = bad_consent_val
            with self.assertRaises(RosterInvariantError):
                validate_catalog(bad_consent)

        bad_access = copy.deepcopy(self.catalog)
        for entry in bad_access["public_roster"]:
            if entry["model_id"] == "alex-free":
                entry["access"] = "open_commons"
        with self.assertRaises(RosterInvariantError):
            validate_catalog(bad_access)


if __name__ == "__main__":
    unittest.main()
