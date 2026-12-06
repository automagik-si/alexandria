#!/usr/bin/env python3
"""Unit tests for the Realism Mark v2.0 x GPU Economics knowledge loop (`engine_quality_loop.py`)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCORE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCORE_DIR.parent
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

from engine_quality_loop import build_engine_quality_ranking, render_markdown


class EngineQualityLoopTests(unittest.TestCase):
    def test_strips_submitter_handles_and_run_ids_and_matches_recipe_card_metadata(self) -> None:
        mock_lb = {
            "rows": [
                {
                    "user": "private-submitter-handle",
                    "system_key": "private-submitter-handle / omp / local/alex-swarm / high / recipe:qwen4-35b-a3b/rtx-5090-32gb/strata-q4-kv",
                    "model": "local/alex-swarm",
                    "harness": "omp",
                    "effort": "high",
                    "scenes_completed": 2,
                    "scenes_passed": 1,
                    "scenes_total": 5,
                    "score": 1650.0,
                    "avg_scene_score": 4120.0,
                    "recipe": {
                        "id": "qwen4-35b-a3b/rtx-5090-32gb/strata-q4-kv",
                        "model": "Qwen/Qwen4-35B-A3B",
                        "engine": "Strata",
                        "engine_version": "0.9",
                        "weights_quant": "Q4_K_M",
                        "kv_quant": "q4_0",
                        "hardware_gpus": "1x RTX 5090 32GB",
                    },
                    "scene_scores": [
                        {
                            "id": "r-rain-window",
                            "label": "R1",
                            "completed": True,
                            "passed": True,
                            "score": 4120.0,
                            "judge_score": 33.5,
                            "judge_model": "opus",
                            "run_id": "r-rain-window/20261205_private-host-alias",
                        }
                    ],
                },
                {
                    "user": "private-submitter-handle",
                    "system_key": "private-submitter-handle / omp / Qwen/Qwen4-35B-A3B / high / recipe:qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv",
                    "model": "Qwen/Qwen4-35B-A3B",
                    "harness": "omp",
                    "effort": "high",
                    "scenes_completed": 5,
                    "scenes_total": 5,
                    "avg_scene_score": 4700.0,
                    "avg_judge_score": 35.0,
                    "score_gate": 2000,
                    "score_perf": 1500,
                    "score_orch": 600,
                    "recipe": {
                        "id": "qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv",
                        "model": "Qwen/Qwen4-35B-A3B",
                        "engine": "SGLang",
                        "kv_quant": "bf16",
                        "hardware_gpus": "1x CMP 170HX 64GB",
                    },
                    "scene_scores": [],
                },
            ]
        }
        econ = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
        doc = build_engine_quality_ranking(leaderboard=mock_lb, econ=econ, model_filter="qwen")

        # Full 5/5 ranked separately from 2/5 partial arm (which matched via recipe.model even though model=local/alex-swarm!)
        self.assertEqual(doc["full_runs_count"], 1)
        self.assertEqual(doc["partial_runs_count"], 1)
        self.assertEqual(doc["in_progress_partial_runs"][0]["engine"], "Strata")
        self.assertEqual(doc["in_progress_partial_runs"][0]["scenes_passed"], 1)
        self.assertEqual(doc["in_progress_partial_runs"][0]["avg_judge_score"], 33.5)

        serialized = json.dumps(doc) + render_markdown(doc)
        self.assertNotIn("private-submitter-handle", serialized)
        self.assertNotIn("private-host-alias", serialized)


if __name__ == "__main__":
    unittest.main()
