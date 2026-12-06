#!/usr/bin/env python3
"""Unit tests for the Qwen4-35B-A3B v2.1 FINAL 3-way triangle roofline projector & live receipts."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ECON_DIR = Path(__file__).resolve().parent
if str(ECON_DIR) not in sys.path:
    sys.path.insert(0, str(ECON_DIR))

import qwen4_roofline as qr  # noqa: E402


class Qwen4RooflineTests(unittest.TestCase):
    def test_v21_backtest_fits_47_live_batch_points_across_7_gpu_configs(self) -> None:
        bt = qr.backtest()
        self.assertEqual(bt["schema_version"], "2.1")
        self.assertEqual(bt["batch_points_scored"], 47)
        self.assertEqual(bt["gpu_configs_covered"], 7)
        self.assertLess(bt["batch_e2e_rmspe_pct"], 7.0)
        self.assertLess(bt["batch_decode_rmspe_pct"], 8.5)

        # Peak points across all 3 live triangle GPUs + Max-Q/CMP170 fit tightly
        by_key = {(p["label"], p["concurrency"]): p for p in bt["points"]}
        for key in (
            ("B200_N4F", 256),
            ("B200_N4B", 256),
            ("B200_FP8B", 256),
            ("P6KS_N4F", 160),
            ("P6KS_N4B", 160),
            ("P6KS_FP8B", 128),
            ("A100_SXM4", 141),
            ("P6KMQ_N4F", 128),
            ("CMP170", 64),
        ):
            self.assertLessEqual(
                abs(by_key[key]["e2e_error_pct"]),
                11.0,
                msg=f"Peak fit drift on {key}: {by_key[key]}",
            )

    def test_catalog_projections_carry_honesty_tag_and_monotonic_bands(self) -> None:
        for in_tok, out_tok in ((1302, 384), (50, 512)):
            rows = [
                qr.project(*entry[:11], in_tok=in_tok, out_tok=out_tok, max_c_override=entry[11])
                for entry in qr.CANDIDATE_CATALOG
            ]
            self.assertGreaterEqual(len(rows), 18)
            for r in rows:
                self.assertEqual(r["evidence_state"], "projected_unmeasured")
                self.assertEqual(r["model"], "Qwen/Qwen4-35B-A3B")
                self.assertLessEqual(r["out_tok_s_cons"], r["out_tok_s_base"])
                self.assertLessEqual(r["out_tok_s_base"], r["out_tok_s_ceil"])
                self.assertGreater(r["breakeven_dph_vs_pro6000_runpod"], 0.0)
                self.assertAlmostEqual(
                    r["cogs_out_50pct_spot"],
                    round(r["cogs_out_100pct_spot"] * 2.0, 4),
                    places=3,
                )

    def test_radix_prefix_cache_decode_workload_delivers_over_2x_cogs_drop(self) -> None:
        for key in ("A100-SXM4-80GB", "PRO 6000 Srv 600W (NVFP4+BF16)", "B200 180GB (NVFP4+FP8)"):
            entry = next(e for e in qr.CANDIDATE_CATALOG if key in e[0])
            api = qr.project(*entry[:11], in_tok=1302, out_tok=384, max_c_override=entry[11])
            dec = qr.project(*entry[:11], in_tok=50, out_tok=512, max_c_override=entry[11])
            self.assertGreater(api["cogs_out_100pct_spot"] / dec["cogs_out_100pct_spot"], 2.2)

    def test_mi355x_mxfp4_beats_mi300x_h200_h100_and_tpu_on_api_cogs(self) -> None:
        by_name = {
            entry[0]: qr.project(*entry[:11], in_tok=1302, out_tok=384, max_c_override=entry[11])
            for entry in qr.CANDIDATE_CATALOG
        }
        mi355x = by_name["1x AMD MI355X 288GB (MXFP4+FP8)"]
        for other in (
            "1x AMD MI300X 192GB (FP8+BF16)",
            "1x NVIDIA H200 141GB (FP8+BF16)",
            "1x NVIDIA H100 80GB (FP8+BF16)",
            "1x Google TPU v7 Ironwood 192GB",
        ):
            self.assertLess(mi355x["cogs_out_100pct_spot"], by_name[other]["cogs_out_100pct_spot"])

    def test_live_datacenter_receipts_verify_energy_and_cost_arithmetic(self) -> None:
        receipts = qr.LIVE_DATACENTER_RECEIPTS
        self.assertEqual(len(receipts), 7)
        by_id = {r["id"]: r for r in receipts}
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
        self.assertLess(
            by_id["pro6000-server-96gb-nvfp4-fp8kv"]["usd_per_1m_output_spot"],
            by_id["b200-180gb-nvfp4-fp8kv"]["usd_per_1m_output_spot"],
        )
        self.assertGreater(by_id["b200-180gb-nvfp4-fp8kv"]["agg_total_tok_s"], 47000.0)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            qr.project("bad", "sm100", "nvfp4", "bf16", 0, 1.0, 300, 1.0, 1.0)
        with self.assertRaises(ValueError):
            qr.project("bad", "sm100", "q2_k", "bf16", 96, 1.8, 300, 1.0, 1.0)
        with self.assertRaises(ValueError):
            qr.project("bad", "unknown_arch", "nvfp4", "bf16", 96, 1.8, 300, 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
