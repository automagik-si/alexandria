#!/usr/bin/env python3
"""Unit tests for Alexandria `/open.json` transparency schema, generator, and Charter honesty invariants."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

OPEN_DIR = Path(__file__).resolve().parent
REPO_ROOT = OPEN_DIR.parents[1]
if str(OPEN_DIR) not in sys.path:
    sys.path.insert(0, str(OPEN_DIR))

from generate_open_json import build_open_json


class OpenJsonTransparencyTests(unittest.TestCase):
    def test_committed_open_json_matches_fresh_generator_output(self) -> None:
        fresh = build_open_json(REPO_ROOT)
        committed = json.loads((OPEN_DIR / "open.json").read_text(encoding="utf-8"))
        self.assertEqual(committed, fresh)

    def test_charter_honesty_and_privacy_invariants_hold(self) -> None:
        doc = json.loads((OPEN_DIR / "open.json").read_text(encoding="utf-8"))
        schema = json.loads((OPEN_DIR / "open-json-schema.json").read_text(encoding="utf-8"))
        for req_key in schema["required"]:
            self.assertIn(req_key, doc)

        # Carbon credits MUST remain Proposal (disabled) with 0 verified tonnes until a public receipt exists
        cc = doc["fair_economics"]["carbon_credits"]
        self.assertFalse(cc["enabled"])
        self.assertNotIn("funds 200%", cc["note"].lower())

        ledger = doc["sustainability_ledger"]
        self.assertEqual(ledger["status"], "proposal_until_first_public_receipt")
        self.assertIsNone(ledger["first_public_retirement_receipt_url"])
        self.assertEqual(ledger["retired_tonnes_verified"], 0.0)
        self.assertEqual(ledger["receipts"], [])
        self.assertTrue(ledger["zero_crypto_tokens"])

        # Every model in open.json carries billing_mode + pricing_basis and valid live HF repo
        by_id = {m["model_id"]: m for m in doc["models"]}
        for m in doc["models"]:
            self.assertIn("billing_mode", m)
            self.assertIn(m["pricing_basis"], ("measured_hardware_pricing", "estimated_until_measured_receipt"))
        self.assertEqual(by_id["alex-guard"]["base_model"], "Qwen/Qwen3Guard-Gen-0.6B")

        # User Commons datasets MUST remain honestly "None yet"
        ds = doc["commons_datasets"]
        self.assertEqual(ds["status"], "None yet")
        self.assertEqual(ds["user_datasets_published"], 0)
        self.assertTrue(ds["zero_user_data_in_operational_traces"])

        # Sovereignty & two-boundary privacy
        priv = doc["sovereignty_and_privacy"]
        self.assertEqual(priv["trusted_external_edge_and_mesh"], ["cloudflare", "tailscale"])
        self.assertFalse(priv["arca_private_pods_shared_to_commons"])
        self.assertFalse(priv["user_profile_shared_to_commons"])
        self.assertTrue(priv["zero_crypto_tokens"])

        # Live measured saturation receipt must contain real non-zero verified totals
        sat = doc["measured_receipts"]["cluster_saturation_2026_12_05"]
        self.assertEqual(sat["requests_total"], 548)
        self.assertEqual(sat["http_200"], 548)
        self.assertEqual(sat["cot_leaks"], 0)
        self.assertGreater(sat["peak_combined_tps"], 4000.0)

    def test_internal_models_never_leak_into_public_open_json(self) -> None:
        catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text(encoding="utf-8"))
        internal_ids = {m["id"] for m in catalog.get("internal_only_models", [])}
        doc = json.loads((OPEN_DIR / "open.json").read_text(encoding="utf-8"))
        public_ids = {m["model_id"] for m in doc["models"]}

        self.assertGreaterEqual(len(public_ids), 25)
        self.assertEqual(public_ids.intersection(internal_ids), set())


if __name__ == "__main__":
    unittest.main()
