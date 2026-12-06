#!/usr/bin/env python3
"""Unit tests for the Qwen4-35B-A3B calibrated roofline projector."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ECON_DIR = Path(__file__).resolve().parent
if str(ECON_DIR) not in sys.path:
    sys.path.insert(0, str(ECON_DIR))

import qwen4_roofline as qr  # noqa: E402


class Qwen4RooflineTests(unittest.TestCase):
    def test_calibration_matches_live_verified_silicon_anchors(self) -> None:
        rows = qr.calibrate()
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertTrue(row["within_tolerance"], msg=f"Calibration drift on {row}")

    def test_catalog_projections_carry_honesty_tag_and_monotonic_bands(self) -> None:
        rows = [qr.project(*entry) for entry in qr.CANDIDATE_CATALOG]
        self.assertGreaterEqual(len(rows), 10)
        for r in rows:
            self.assertEqual(r["evidence_state"], "projected_unmeasured")
            self.assertEqual(r["model"], "Qwen/Qwen4-35B-A3B")
            self.assertLessEqual(r["tok_s_conservative"], r["tok_s_base"])
            self.assertLessEqual(r["tok_s_base"], r["tok_s_ceiling"])
            self.assertGreater(r["breakeven_dph_vs_pro6000_runpod"], 0.0)
            self.assertAlmostEqual(r["cogs_50pct_spot"], round(r["cogs_100pct_spot"] * 2.0, 4), places=3)

    def test_mi300x_unlocks_hbm_ple_and_beats_h100_cogs(self) -> None:
        by_name = {entry[0]: qr.project(*entry) for entry in qr.CANDIDATE_CATALOG}
        mi300x = by_name["AMD MI300X 192GB (FP8+BF16KV)"]
        h100 = by_name["NVIDIA H100 80GB (FP8+BF16KV)"]
        self.assertTrue(mi300x["ple_in_hbm"])
        self.assertFalse(h100["ple_in_hbm"])
        self.assertLess(mi300x["cogs_100pct_spot"], h100["cogs_100pct_spot"])

    def test_live_datacenter_receipts_verify_energy_and_cost_arithmetic(self) -> None:
        receipts = qr.LIVE_DATACENTER_RECEIPTS
        self.assertEqual(len(receipts), 4)
        by_id = {r["id"]: r for r in receipts}
        self.assertIn("a100-sxm4-80gb-nvfp4-bf16kv", by_id)
        self.assertIn("b200-180gb-nvfp4-fp8kv", by_id)
        for r in receipts:
            self.assertEqual(r["evidence_state"], "live_verified")
            self.assertEqual(r["model"], "Qwen/Qwen4-35B-A3B")
            expected_wh_out = (r["avg_power_w"] * (1_000_000.0 / 3600.0)) / r["agg_output_tok_s"]
            expected_wh_tot = (r["avg_power_w"] * (1_000_000.0 / 3600.0)) / r["agg_total_tok_s"]
            expected_usd_out = (r["dph_spot_usd"] * (1_000_000.0 / 3600.0)) / r["agg_output_tok_s"]
            self.assertAlmostEqual(r["wh_per_1m_output"], expected_wh_out, delta=0.25)
            self.assertAlmostEqual(r["wh_per_1m_total"], expected_wh_tot, delta=0.15)
            self.assertAlmostEqual(r["usd_per_1m_output_spot"], expected_usd_out, delta=0.002)
        self.assertLess(by_id["a100-sxm4-80gb-nvfp4-bf16kv"]["usd_per_1m_output_spot"], 0.065)
        self.assertGreater(by_id["b200-180gb-nvfp4-fp8kv"]["agg_total_tok_s"], 47000.0)

    def test_rejects_non_positive_inputs(self) -> None:
        with self.assertRaises(ValueError):
            qr.project("bad", "nvfp4", 0, 1.0, 100, 300, 1.0, 1.0)
        with self.assertRaises(ValueError):
            qr.project("bad", "q2_k", 96, 1.8, 1000, 300, 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
