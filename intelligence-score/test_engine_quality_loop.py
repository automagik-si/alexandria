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

from engine_quality_loop import (
    build_engine_quality_ranking,
    infer_metadata_from_recipe_id,
    render_markdown,
    resolve_econ_entry,
)


class EngineQualityLoopTests(unittest.TestCase):
    def test_filters_legacy_opus_and_pre_cutoff_runs_and_strips_handles(self) -> None:
        mock_lb = {
            "rows": [
                # 1. LEGACY pre-Full-Think / Opus run -> MUST BE PURGED!
                {
                    "user": "private-submitter-handle",
                    "system_key": "private-submitter-handle / omp / local/alex-swarm / high / recipe:qwen4-35b-a3b/rtx-4060-ti-16gb-x2/strata-swarm-6x131k-pipedmtp",
                    "model": "local/alex-swarm",
                    "harness": "omp",
                    "effort": "high",
                    "judge_model": "claude-opus-4-6",
                    "latest_run_id": "r-rain-window/20261205-210000_omp_qwen",
                    "scenes_completed": 5,
                    "scenes_passed": 5,
                    "scenes_total": 5,
                    "score": 4586.0,
                    "avg_scene_score": 4586.0,
                    "recipe": {
                        "id": "qwen4-35b-a3b/rtx-4060-ti-16gb-x2/strata-swarm-6x131k-pipedmtp",
                        "model": "Qwen/Qwen4-35B-A3B",
                        "engine": "Strata",
                        "weights_quant": "UD-IQ4_XS",
                        "kv_quant": "q4_0",
                    },
                    "scene_scores": [
                        {
                            "id": "r-rain-window",
                            "label": "R1",
                            "completed": True,
                            "passed": True,
                            "score": 4586.0,
                            "judge_score": 30.4,
                            "judge_model": "claude-opus-4-6",
                            "run_id": "r-rain-window/20261205-210000_private-host-alias",
                        }
                    ],
                },
                # 2. REJECT run -> MUST BE PURGED!
                {
                    "model": "Qwen/Qwen4-35B-A3B",
                    "verdict": "REJECT",
                    "judge_model": "gemini-4-neon-medium",
                    "latest_run_id": "r-rain-window/20261206-090000_omp_qwen",
                    "scenes_completed": 5,
                    "scenes_total": 5,
                    "score": 1000.0,
                    "recipe": {"id": "qwen4-35b-a3b/rtx-5090-32gb/bad-run", "model": "Qwen/Qwen4-35B-A3B"},
                    "scene_scores": [],
                },
                # 3. Clean Full-Think + Gemini 4 Neon Medium in-progress arm (2/5) -> KEPT in partial
                {
                    "user": "private-submitter-handle",
                    "system_key": "private-submitter-handle / omp / local/alex-swarm / high / recipe:qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k-vision-loop",
                    "model": "local/alex-swarm",
                    "harness": "omp",
                    "effort": "high",
                    "judge_model": "gemini-4-neon-medium",
                    "latest_run_id": "r-wet-lot/20261206-091444_omp_qwen-qwen4-35b-a3b",
                    "scenes_completed": 2,
                    "scenes_passed": 2,
                    "scenes_total": 5,
                    "score": 1734.0,
                    "avg_scene_score": 4335.0,
                    "recipe": {
                        "id": "qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k-vision-loop",
                        "model": "Qwen/Qwen4-35B-A3B",
                        "engine": "Strata",
                        "weights_quant": "UD-IQ4_XS",
                        "kv_quant": "q4_0",
                        "hardware_gpus": "1x RTX 5090 32GB",
                    },
                    "scene_scores": [
                        {
                            "id": "r-rain-window",
                            "label": "R1",
                            "completed": True,
                            "passed": True,
                            "score": 4342.0,
                            "judge_score": 42.0,
                            "judge_model": "gemini-4-neon-medium",
                            "run_id": "r-rain-window/20261206-081902_private-host-alias",
                        },
                        {
                            "id": "r-wet-lot",
                            "label": "R3",
                            "completed": True,
                            "passed": True,
                            "score": 4238.0,
                            "judge_score": 45.0,
                            "judge_model": "gemini-4-neon-medium",
                            "run_id": "r-wet-lot/20261206-091444_private-host-alias",
                        },
                    ],
                },
                # 4. Clean Full-Think + Gemini 4 Neon Medium 5/5 full run -> RANKED #1
                {
                    "user": "private-submitter-handle",
                    "system_key": "private-submitter-handle / omp / Qwen/Qwen4-35B-A3B / high / recipe:qwen4-35b-a3b/cmp-170hx-64gb/sglang-sm80-bf16kv",
                    "model": "Qwen/Qwen4-35B-A3B",
                    "harness": "omp",
                    "effort": "high",
                    "judge_model": "gemini-4-neon-medium",
                    "latest_run_id": "dusk-regatta/20261206-090413_omp_qwen-qwen4-35b-a3b",
                    "scenes_completed": 5,
                    "scenes_total": 5,
                    "avg_scene_score": 4100.0,
                    "avg_judge_score": 48.0,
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

        # 2 legacy/REJECT rows purged fail-closed; 1 clean 5/5 ranked + 1 clean 2/5 partial
        self.assertEqual(doc["legacy_runs_filtered_out"], 2)
        self.assertEqual(doc["full_runs_count"], 1)
        self.assertEqual(doc["partial_runs_count"], 1)
        self.assertEqual(doc["ranked_full_runs"][0]["avg_judge_score"], 48.0)
        self.assertEqual(doc["in_progress_partial_runs"][0]["engine"], "Strata")
        self.assertEqual(doc["in_progress_partial_runs"][0]["avg_judge_score"], 43.5)
        self.assertEqual(doc["in_progress_partial_runs"][0]["peak_scene_judge_score"], 45.0)

        serialized = json.dumps(doc) + render_markdown(doc)
        self.assertNotIn("private-submitter-handle", serialized)
        self.assertNotIn("private-host-alias", serialized)
        self.assertNotIn("claude-opus", serialized.lower())
        self.assertNotIn("30.4", serialized)

    def test_infers_metadata_from_recipe_id_and_resolves_eval_suffix_econ(self) -> None:
        inferred = infer_metadata_from_recipe_id(
            "qwen4-35b-a3b/rtx-pro-6000-96gb/sglang-sm120-fp8-bf16kv-native-vision"
        )
        self.assertEqual(inferred["engine"], "SGLang")
        self.assertEqual(inferred["gpu"], "1× NVIDIA RTX PRO 6000 96GB")
        self.assertEqual(inferred["weights_quant"], "FP8")
        self.assertEqual(inferred["kv_quant"], "bf16")

        econ_map = {"qwen4-35b-a3b/cmp-170hx-64gb/strata-6x131k-fp16kv": {"engine": "Strata"}}
        self.assertIsNotNone(
            resolve_econ_entry("qwen4-35b-a3b/cmp-170hx-64gb/strata-6x131k-fp16kv-vision-loop", econ_map)
        )
        self.assertIsNone(
            resolve_econ_entry("qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k-vision-loop", econ_map)
        )


if __name__ == "__main__":
    unittest.main()
