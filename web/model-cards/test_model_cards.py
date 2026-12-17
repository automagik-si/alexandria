#!/usr/bin/env python3
"""Unit tests verifying Open Intelligence Model Cards invariants and freshness."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "alex-roster"))

from generate_model_cards import build_model_cards_document  # noqa: E402


class OpenIntelligenceModelCardsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text(encoding="utf-8"))
        self.econ = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
        self.baseline = json.loads(
            (REPO_ROOT / "intelligence-score" / "baselines" / "2026-12-05-qwen4-live-post-fix.json").read_text(
                encoding="utf-8"
            )
        )
        self.cards_path = REPO_ROOT / "web" / "model-cards" / "model-cards.json"
        self.cards_doc = json.loads(self.cards_path.read_text(encoding="utf-8"))

    def test_every_public_model_has_transparent_card_and_no_internal_models_leak(self) -> None:
        catalog_public_ids = [m["model_id"] for m in self.catalog["public_roster"]]
        card_ids = [c["model_id"] for c in self.cards_doc["cards"]]
        self.assertEqual(card_ids, catalog_public_ids)
        self.assertGreaterEqual(len(card_ids), 25)
        self.assertIn("alex-finops", card_ids)
        self.assertIn("alex-tts", card_ids)

        for forbidden in ("alex-tts-pt", "alex-tts-en", "alex-q8", "alex-dflash2", "alex-pii"):
            self.assertNotIn(forbidden, card_ids)

    def test_every_card_shows_open_choice_hf_link_permissive_license_and_give_back_pledge(self) -> None:
        allowlist = {lic.lower() for lic in self.catalog["license_policy"]["public_billing_allowlist"]}
        self.assertIn("Hugging Face", self.cards_doc["open_intelligence_pledge"])

        for card in self.cards_doc["cards"]:
            choice = card["current_open_choice"]
            self.assertTrue(choice["huggingface_url"].startswith("https://huggingface.co/"), card["model_id"])
            self.assertIn(choice["license"].lower(), allowlist, card["model_id"])
            self.assertIn(choice["origin"]["type"], ("inherited_open_weights", "alexandria_open_weights"))
            self.assertTrue(choice["origin"]["published_openly_on_huggingface"])
            self.assertTrue(card["evolution"]["will_publish_own_weights_to_hf"])
            self.assertEqual(card["economics"]["carbon_status"], "proposal_until_first_public_receipt")

    def test_live_verified_roles_carry_real_live_receipts(self) -> None:
        by_id = {c["model_id"]: c for c in self.cards_doc["cards"]}

        # Hard honesty invariant: stage=="live_verified" IFF live_receipt exists and verdict=="PASS"
        for card in self.cards_doc["cards"]:
            receipt = card["live_receipt"]
            if card["stage"] == "live_verified":
                self.assertIsNotNone(receipt, f"live_verified role {card['model_id']} missing live_receipt")
                self.assertEqual(
                    receipt["verdict"],
                    "PASS",
                    f"live_verified role {card['model_id']} cannot have non-PASS verdict {receipt['verdict']}",
                )
            if receipt is not None and receipt["verdict"] == "REJECT":
                self.assertNotEqual(
                    card["stage"],
                    "live_verified",
                    f"REJECT receipt on {card['model_id']} cannot be marked live_verified",
                )

        # Verify expected live-measured roles carry real telemetry & alex-guard points to live HF repo
        for live_role in ("alex", "alex-free", "alex-eco", "alex-fast", "alex-voice", "alex-cx"):
            receipt = by_id[live_role]["live_receipt"]
            self.assertIsNotNone(receipt, f"Missing live receipt on {live_role}")
            self.assertGreater(receipt["median_decode_tps"], 50.0)

        self.assertEqual(by_id["alex-guard"]["current_open_choice"]["repo"], "Qwen/Qwen3Guard-Gen-0.6B")
        self.assertEqual(by_id["alex"]["modality"], "multimodal_auto")
        self.assertEqual(by_id["alex-free"]["modality"], "multimodal_auto")
        self.assertEqual(by_id["alex-free"]["access"], "public_spare_capacity")
        self.assertEqual(by_id["alex-free"]["consent_default"], "private_or_opt_in_commons")
        self.assertEqual(by_id["alex"]["creator_model_card_reference"]["benchmarks"]["GPQA"]["score"], 86.9)
        self.assertIn("verifiable Open Intelligence", self.cards_doc["open_intelligence_pledge"])

    def test_committed_model_cards_json_matches_fresh_generator_output(self) -> None:
        fresh = build_model_cards_document(
            catalog=self.catalog,
            econ=self.econ,
            live_baseline=self.baseline,
        )
        self.assertEqual(self.cards_doc, fresh)

    def test_model_cards_pricing_and_version_match_open_json_exactly(self) -> None:
        open_doc = json.loads((REPO_ROOT / "web" / "open-json" / "open.json").read_text(encoding="utf-8"))
        self.assertEqual(self.cards_doc["price_version"], open_doc["price_version"])
        self.assertEqual(self.cards_doc["effective_tax_rate"], open_doc["effective_tax_rate"])
        open_by_id = {m["model_id"]: m for m in open_doc["models"]}
        for card in self.cards_doc["cards"]:
            mid = card["model_id"]
            self.assertIn(mid, open_by_id)
            om = open_by_id[mid]
            ec = card["economics"]
            self.assertEqual(ec["input_usd_per_1m"], om["input_usd_per_1m"], f"input mismatch on {mid}")
            self.assertEqual(ec["cache_read_usd_per_1m"], om["cache_read_usd_per_1m"], f"cache mismatch on {mid}")
            self.assertEqual(ec["output_usd_per_1m"], om["output_usd_per_1m"], f"output mismatch on {mid}")


if __name__ == "__main__":
    unittest.main()
