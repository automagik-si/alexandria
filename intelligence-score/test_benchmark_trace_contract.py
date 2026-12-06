#!/usr/bin/env python3
"""Unit tests for the contamination-safe benchmark trace & quantization curve contract."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_trace_contract as btc  # noqa: E402

QUANT_BENCH_PATH = Path(__file__).resolve().parent / "quant_benchmarks.json"


class BenchmarkTraceContractTests(unittest.TestCase):
    def test_committed_quant_benchmarks_passes_contract_and_carries_sha256_digests(self) -> None:
        doc = json.loads(QUANT_BENCH_PATH.read_text(encoding="utf-8"))
        self.assertEqual(btc.validate_quant_benchmarks(doc), [])
        self.assertEqual(doc["schema_version"], "2.0")
        self.assertEqual(doc["sovereign_archive_receipt"]["archived_jsonl_files"], 44)
        self.assertEqual(doc["sovereign_archive_receipt"]["archived_requests"], 7214)
        self.assertEqual(len(doc["arms"]), 5)
        self.assertEqual(len(doc["silicon_roofline_1302_384"]), 7)
        self.assertIn("alex-harness", doc["showdown_1_alex_harness_vs_omp_bf16_tp2"]["winner"])
        suites = doc["models"]["Qwen/Qwen4-35B-A3B"]["suites"]
        # Every completed arm carries a verified 64-hex raw_jsonl_sha256 & multi-run stats
        for sdoc in suites.values():
            for arm in sdoc["arms"]:
                self.assertRegex(arm["raw_jsonl_sha256"], r"^[0-9a-f]{64}$")
                if arm["status"] == "completed":
                    self.assertGreaterEqual(arm["n_runs"], 1)
        # Verify all 5 32K GPQA-Diamond arms (including full BF16 TP=2 gold anchor) are 198/198 completed
        gpqa_32k = [a for a in suites["gpqa_diamond"]["arms"] if a.get("max_tokens") == 32768]
        self.assertEqual(len(gpqa_32k), 5)
        for a in gpqa_32k:
            self.assertEqual(a["status"], "completed")
            self.assertEqual(a["items_completed"], 198)

    def test_multi_run_stats_and_direct_vs_gateway_parity(self) -> None:
        stats = btc.compute_multi_run_stats([40.0, 44.0, 43.0, 42.0, 46.0])
        self.assertEqual(stats["n_runs"], 5)
        self.assertEqual(stats["median"], 43.0)
        self.assertEqual(stats["mean"], 43.0)
        self.assertEqual(stats["min"], 40.0)
        self.assertEqual(stats["max"], 46.0)

        arms = [
            {
                "weights_quant": "NVFP4",
                "kv_dtype": "bf16",
                "max_tokens": 32768,
                "temperature": 1.0,
                "status": "completed",
                "routing_mode": "direct",
                "median": 83.3,
            },
            {
                "weights_quant": "NVFP4",
                "kv_dtype": "bf16",
                "max_tokens": 32768,
                "temperature": 1.0,
                "status": "completed",
                "routing_mode": "llm.automagik.si",
                "median": 83.0,
            },
            {
                "weights_quant": "FP8",
                "kv_dtype": "bf16",
                "max_tokens": 32768,
                "temperature": 1.0,
                "status": "completed",
                "routing_mode": "direct",
                "median": 86.0,
            },
            {
                "weights_quant": "FP8",
                "kv_dtype": "bf16",
                "max_tokens": 32768,
                "temperature": 1.0,
                "status": "completed",
                "routing_mode": "llm.automagik.si",
                "median": 81.5,
            },
        ]
        pairs = btc.compute_direct_vs_gateway_parity(arms, metric_key="score_pct", max_regression_pp=2.0)
        by_wq = {p["weights_quant"]: p for p in pairs}
        self.assertTrue(by_wq["NVFP4"]["parity_pass"])
        self.assertAlmostEqual(by_wq["NVFP4"]["delta_gateway_minus_direct"], -0.3)
        self.assertFalse(by_wq["FP8"]["parity_pass"])
        self.assertAlmostEqual(by_wq["FP8"]["delta_gateway_minus_direct"], -4.5)

    def test_rejects_partial_arm_claimed_completed_and_bad_multi_run_math(self) -> None:
        doc = json.loads(QUANT_BENCH_PATH.read_text(encoding="utf-8"))
        mutated = copy.deepcopy(doc)
        fp8_gpqa = [
            a
            for a in mutated["models"]["Qwen/Qwen4-35B-A3B"]["suites"]["gpqa_diamond"]["arms"]
            if a["arm_id"] == "qwen4-fp8-bf16kv-32k"
        ][0]
        fp8_gpqa["items_completed"] = 88
        fp8_gpqa["solved"] = 76
        fp8_gpqa["score_pct"] = 86.4
        fp8_gpqa["status"] = "completed"
        ifb0 = mutated["models"]["Qwen/Qwen4-35B-A3B"]["suites"]["ifbench"]["arms"][0]
        ifb0["median"] = 99.9
        errs = btc.validate_quant_benchmarks(mutated)
        self.assertTrue(any("status='completed' forbidden" in e for e in errs))
        self.assertTrue(any("median (99.9) outside" in e for e in errs))

    def test_rejects_raw_prompt_and_gpqa_canary_leak(self) -> None:
        doc = json.loads(QUANT_BENCH_PATH.read_text(encoding="utf-8"))
        mutated = copy.deepcopy(doc)
        arm = mutated["models"]["Qwen/Qwen4-35B-A3B"]["suites"]["ifbench"]["arms"][0]
        arm["prompt"] = "leaked benchmark question"
        arm["notes"] = f"accidental canary {btc.FORBIDDEN_CANARIES[0]}"
        errs = btc.validate_quant_benchmarks(mutated)
        self.assertTrue(any("forbidden raw benchmark text field" in e for e in errs))
        self.assertTrue(any("anti-contamination canary leaked" in e for e in errs))

    def test_summarize_raw_jsonl_strips_all_raw_text_and_hashes_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "sample.jsonl"
            rows = [
                {
                    "item_id": "q001",
                    "prompt": f"Confidential science question {btc.FORBIDDEN_CANARIES[0]}",
                    "response": "Detailed chain of thought reasoning...",
                    "passed": True,
                    "truncated": False,
                    "prompt_tokens": 120,
                    "completion_tokens": 900,
                    "latency_ms": 1820,
                    "gateway_trace_id": "trace-abc-001",
                },
                {
                    "item_id": "q002",
                    "prompt": "Another question",
                    "response": "Cut off output...",
                    "passed": False,
                    "finish_reason": "length",
                    "prompt_tokens": 110,
                    "completion_tokens": 16384,
                    "latency_ms": 21500,
                    "gateway_trace_id": "trace-abc-002",
                },
            ]
            raw_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            manifest = btc.summarize_raw_jsonl(
                raw_path,
                suite_id="gpqa_diamond",
                model="Qwen/Qwen4-35B-A3B",
                quant="FP8",
                kv_dtype="bf16",
                routing_mode="llm.automagik.si",
            )
            serialized = json.dumps(manifest)
            self.assertNotIn("Confidential science question", serialized)
            self.assertNotIn("Detailed chain of thought", serialized)
            self.assertNotIn(btc.FORBIDDEN_CANARIES[0], serialized)
            self.assertEqual(manifest["items_completed"], 2)
            self.assertEqual(manifest["passed_count"], 1)
            self.assertEqual(manifest["truncated_count"], 1)
            self.assertEqual(manifest["score_pct"], 50.0)
            self.assertEqual(manifest["items"][0]["gateway_trace_id"], "trace-abc-001")
            self.assertEqual(len(manifest["raw_jsonl_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
