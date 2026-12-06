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
    def test_committed_quant_benchmarks_passes_contract(self) -> None:
        doc = json.loads(QUANT_BENCH_PATH.read_text(encoding="utf-8"))
        self.assertEqual(btc.validate_quant_benchmarks(doc), [])
        suites = doc["models"]["Qwen/Qwen4-35B-A3B"]["suites"]
        # Verify partial FP8 GPQA arm stays honestly marked in_progress
        fp8_gpqa = [a for a in suites["gpqa_diamond"]["arms"] if a["arm_id"] == "qwen4-fp8-bf16kv-32k"][0]
        self.assertEqual(fp8_gpqa["status"], "in_progress")
        self.assertLess(fp8_gpqa["items_completed"], fp8_gpqa["items_total"])

    def test_rejects_partial_arm_claimed_completed(self) -> None:
        doc = json.loads(QUANT_BENCH_PATH.read_text(encoding="utf-8"))
        mutated = copy.deepcopy(doc)
        fp8_gpqa = [
            a
            for a in mutated["models"]["Qwen/Qwen4-35B-A3B"]["suites"]["gpqa_diamond"]["arms"]
            if a["arm_id"] == "qwen4-fp8-bf16kv-32k"
        ][0]
        fp8_gpqa["status"] = "completed"
        errs = btc.validate_quant_benchmarks(mutated)
        self.assertTrue(any("status='completed' forbidden" in e for e in errs))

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
                routing_mode="llm_gateway",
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
