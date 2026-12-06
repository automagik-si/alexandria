#!/usr/bin/env python3
"""Unit tests for Alexandria's physics-based 2x Verified Carbon Removal ledger."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SUST_DIR = Path(__file__).resolve().parent
if str(SUST_DIR) not in sys.path:
    sys.path.insert(0, str(SUST_DIR))

from carbon_ledger import (  # noqa: E402
    RetirementReceipt,
    calculate_inference_impact,
    compute_ledger_summary,
    load_grid_factors,
    validate_retirement_receipt,
)


class CarbonLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gf = load_grid_factors()

    def test_unknown_region_fails_closed_to_global_conservative_and_brazil_is_cleaner(self) -> None:
        imp_unknown = calculate_inference_impact(
            model_id="alex-free",
            measured_gpu_wh_per_1m=14.5,
            output_tokens=1_000_000,
            cached_tokens_saved=500_000,
            grid_region="ZZ_UNKNOWN",
            grid_factors=self.gf,
        )
        imp_br = calculate_inference_impact(
            model_id="alex-free",
            measured_gpu_wh_per_1m=14.5,
            output_tokens=1_000_000,
            cached_tokens_saved=500_000,
            grid_region="BR",
            grid_factors=self.gf,
        )
        self.assertEqual(imp_unknown.grid_region, "GLOBAL_CONSERVATIVE")
        self.assertEqual(imp_unknown.grid_gco2e_per_kwh, 400.0)
        self.assertEqual(imp_br.grid_region, "BR")
        self.assertEqual(imp_br.grid_gco2e_per_kwh, 90.0)
        # Brazil grid emits >4x less carbon for identical 1M tokens
        self.assertGreater(imp_unknown.gco2e_emitted, imp_br.gco2e_emitted * 4.0)
        # 2x retirement obligation holds cleanly even for alex-free
        self.assertAlmostEqual(imp_br.gco2e_to_retire_2x, imp_br.gco2e_emitted * 2.0, places=5)
        self.assertGreater(imp_br.wh_avoided_by_cache, 0.0)
        self.assertGreater(imp_br.gco2e_avoided_by_cache, 0.0)

    def test_honesty_invariant_stays_proposal_with_zero_receipts_and_blocks_crypto(self) -> None:
        imp = calculate_inference_impact(
            model_id="alex-eco",
            measured_gpu_wh_per_1m=25.46,
            output_tokens=10_000_000,
            grid_region="BR",
            grid_factors=self.gf,
        )
        summary_empty = compute_ledger_summary(impacts=[imp], receipts=[], grid_factors=self.gf)
        self.assertEqual(summary_empty["status"], "proposal_until_first_public_receipt")
        self.assertIsNone(summary_empty["first_public_retirement_receipt_url"])
        self.assertFalse(summary_empty["net_carbon_negative_verified"])
        self.assertEqual(summary_empty["retired_tonnes_verified"], 0.0)
        self.assertGreater(summary_empty["unretired_obligation_tonnes_co2e"], 0.0)

        # Zero-crypto policy MUST reject tokenized/blockchain offsets
        bad_crypto = RetirementReceipt(
            receipt_id="bad-1",
            registry="Toucan Blockchain ERC-20",
            serial_number="0xdeadbeef",
            tonnes_co2e_retired=1.0,
            public_receipt_url="https://example.org/on-chain/1",
            retired_at_utc="2026-12-06T10:00:00Z",
        )
        with self.assertRaises(ValueError):
            validate_retirement_receipt(bad_crypto)

        # Valid public third-party registry retirement >= 2x obligation turns net_carbon_negative True
        good_rec = RetirementReceipt(
            receipt_id="puro-2026-001",
            registry="Puro.earth CORC (Biochar)",
            serial_number="PURO-BR-2026-0001",
            tonnes_co2e_retired=0.1,
            public_receipt_url="https://registry.puro.earth/retirements/PURO-BR-2026-0001",
            retired_at_utc="2026-12-06T11:00:00Z",
        )
        summary_live = compute_ledger_summary(impacts=[imp], receipts=[good_rec], grid_factors=self.gf)
        self.assertEqual(summary_live["status"], "live_verified")
        self.assertTrue(summary_live["net_carbon_negative_verified"])
        self.assertEqual(summary_live["unretired_obligation_tonnes_co2e"], 0.0)
        self.assertEqual(
            summary_live["first_public_retirement_receipt_url"],
            "https://registry.puro.earth/retirements/PURO-BR-2026-0001",
        )


if __name__ == "__main__":
    unittest.main()
