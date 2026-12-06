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

    def test_rejects_non_positive_inputs(self) -> None:
        with self.assertRaises(ValueError):
            qr.project("bad", "nvfp4", 0, 1.0, 100, 300, 1.0, 1.0)
        with self.assertRaises(ValueError):
            qr.project("bad", "q2_k", 96, 1.8, 1000, 300, 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
