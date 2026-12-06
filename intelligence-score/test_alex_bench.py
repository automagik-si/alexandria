#!/usr/bin/env python3
"""Unit tests for the 3-pillar Alex-Bench aggregator (`intelligence-score/alex_bench.py`)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCORE_DIR = Path(__file__).resolve().parent
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

from alex_bench import build_alex_bench, compute_composite, render_markdown


class AlexBenchTests(unittest.TestCase):
    def test_composite_stays_null_until_all_three_pillars_have_verified_scores(self) -> None:
        self.assertEqual(compute_composite(30.4, None, None), (None, None, 1))
        self.assertEqual(compute_composite(30.4, 80.0, None), (None, None, 2))
        self.assertEqual(compute_composite(30.4, 80.0, 69.6), (180.0, 60.0, 3))

    def test_build_alex_bench_has_exact_three_pillars_and_zero_fabricated_aa_or_unfold_scores(self) -> None:
        ranking = json.loads((SCORE_DIR / "engine-quality-ranking.json").read_text(encoding="utf-8"))
        mock_unfold = {
            "built_utc": "2026-10-26T02:25:07Z",
            "criteria": {"of": 24},
            "progress": {"bench_version": "v0.1.3", "index_pct": 23.7, "held_out_pct": 0.0, "skills_total": 19},
            "runs": [
                {"name": "Granite 4.1 3B", "quant": "Q4_K_M", "license": "Apache-2.0", "runtime": "llama.cpp (local)", "decisions_ok": 24, "p95_scored": 410.0, "passed": True}
            ],
            "voice_expression": {
                "cases": "tasks/voice-expression/cases.jsonl (160 dev cases: 83 en, 77 pt)",
                "rows": [
                    {"name": "Granite 4.2 8B", "where": "local", "expression": 64.4, "say_acc": 68.0, "latency_p50_ms": 510},
                    {"name": "Celeris 1 Magnus", "where": "cloud", "expression": 93.9, "say_acc": 95.6, "latency_p50_ms": 1444},
                ],
            },
        }
        doc = build_alex_bench(engine_ranking=ranking, unfold_data=mock_unfold)
        self.assertEqual(doc["composite_policy"]["pillar_ids"], ["realism_mark", "unfold_bench", "artificial_analysis"])
        self.assertEqual(doc["reference_gpu_default"], "rtx-5090-32gb")
        self.assertEqual(doc["reference_benchmark_policy"]["reference_gpu"], "rtx-5090-32gb")
        self.assertTrue(doc["reference_benchmark_policy"]["heterogeneous_production_fleet"])
        self.assertEqual(doc["pillars"]["realism_mark"]["status"], "live_verified")
        self.assertEqual(doc["pillars"]["unfold_bench"]["status"], "live_upstream_awaiting_alex_submission")
        self.assertEqual(doc["pillars"]["artificial_analysis"]["status"], "pending_verified_snapshot")

        m0 = doc["models"][0]
        self.assertEqual(m0["model"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(m0["pillars_complete"], "1/3")
        self.assertIsNone(m0["alex_bench_sum_300"])
        self.assertIsNone(m0["alex_bench_mean_100"])
        self.assertIsNone(m0["pillars"]["unfold_bench"]["score_0_100"])
        self.assertIsNone(m0["pillars"]["artificial_analysis"]["intelligence_index_0_100"])
        self.assertGreaterEqual(m0["pillars"]["realism_mark"]["full_5_of_5_stacks_evaluated"], 4)
        self.assertIsNotNone(m0["pillars"]["realism_mark"]["reference_5090_stack"])
        self.assertIn("5090", m0["pillars"]["realism_mark"]["reference_5090_stack"]["recipe_id"])

        md = render_markdown(doc)
        self.assertIn("Alex-Bench", md)
        self.assertIn("weunfold/unfold-bench", md)
        self.assertIn("pending_verified_snapshot", md)


if __name__ == "__main__":
    unittest.main()
