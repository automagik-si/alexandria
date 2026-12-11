#!/usr/bin/env python3
"""Unit tests for Operation Crush Luna v1 confirmatory battery, graders, & paired stats.

Pure Python 3.12 stdlib (`unittest` only). Runs cleanly in bare GitHub Actions runners.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from graders import (  # noqa: E402
    grade_aime25,
    grade_bfcl_v3,
    grade_e0_r7_item,
    grade_gpqa_diamond,
    grade_ifbench,
    grade_item,
    grade_livecodebench,
    grade_polyglot_code,
)
from paired import (  # noqa: E402
    compare_arms,
    compute_direct_gpu_cost_per_solved,
    holm_bonferroni,
    load_receipt_jsonl,
    mcnemar_exact,
    newcombe_paired_ci,
    verify_receipts_manifest,
)


class TestStatisticalGates(unittest.TestCase):
    def test_mcnemar_exact_known_binomial_values(self) -> None:
        # b=10, c=0 -> 2 * (1 / 2^10) = 2 / 1024 = 0.001953125
        self.assertAlmostEqual(mcnemar_exact(10, 0), 2.0 / 1024.0, places=12)
        self.assertAlmostEqual(mcnemar_exact(0, 10), 2.0 / 1024.0, places=12)
        # b=5, c=5 -> 1.0
        self.assertEqual(mcnemar_exact(5, 5), 1.0)
        # b=0, c=0 -> 1.0
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        # b=1, c=0 -> 2 * (1/2) = 1.0
        self.assertEqual(mcnemar_exact(1, 0), 1.0)
        # b=6, c=0 -> 2 / 64 = 0.03125
        self.assertAlmostEqual(mcnemar_exact(6, 0), 0.03125, places=12)
        with self.assertRaises(ValueError):
            mcnemar_exact(-1, 3)

    def test_holm_bonferroni_monotonicity_and_adjustment(self) -> None:
        raw = [0.01, 0.04, 0.03, 0.005]
        # sorted: 0.005 (*4=0.02), 0.01 (*3=0.03), 0.03 (*2=0.06), 0.04 (*1=0.04 -> monotonic max=0.06)
        adj = holm_bonferroni(raw)
        self.assertAlmostEqual(adj[3], 0.02, places=12)
        self.assertAlmostEqual(adj[0], 0.03, places=12)
        self.assertAlmostEqual(adj[2], 0.06, places=12)
        self.assertAlmostEqual(adj[1], 0.06, places=12)
        # Every adjusted p >= raw p and <= 1.0
        for r, a in zip(raw, adj):
            self.assertGreaterEqual(a, r)
            self.assertLessEqual(a, 1.0)
        self.assertEqual(holm_bonferroni([]), [])

    def test_newcombe_paired_ci_bounds_and_symmetry(self) -> None:
        # Zero difference symmetry: b == c -> CI symmetric around 0
        lo_sym, hi_sym = newcombe_paired_ci(a=50, b=10, c=10, d=30)
        self.assertAlmostEqual(lo_sym, -hi_sym, places=9)
        self.assertLess(lo_sym, 0.0)
        self.assertGreater(hi_sym, 0.0)

        # Positive gain containment: point estimate (b-c)/n inside [lo, hi]
        a, b, c, d = 100, 35, 5, 60
        diff = (b - c) / (a + b + c + d)
        lo, hi = newcombe_paired_ci(a, b, c, d)
        self.assertGreaterEqual(lo, -1.0)
        self.assertLessEqual(hi, 1.0)
        self.assertLess(lo, diff)
        self.assertGreater(hi, diff)
        self.assertGreater(lo, 0.0)

        # Degenerate n=0
        self.assertEqual(newcombe_paired_ci(0, 0, 0, 0), (0.0, 0.0))

    def test_direct_gpu_cost_per_solved_formula_and_zero_solved(self) -> None:
        # ($/hr / (agg_tok_s * util * 3600)) * total_out_tokens / n_solved
        # Example: $3.60/hr, 1000 tok/s, util=1.0 -> $3.60 / 3,600,000 tok = $1e-6/tok
        # 100,000 tokens / 10 solved = $0.01/solved
        cost = compute_direct_gpu_cost_per_solved(
            hourly_rate_usd=3.60,
            agg_tok_s=1000.0,
            utilization=1.0,
            total_out_tokens=100_000,
            n_solved=10,
        )
        self.assertIsNotNone(cost)
        self.assertAlmostEqual(cost, 0.01, places=12)

        # n_solved == 0 MUST return None (never inf or finite)
        self.assertIsNone(compute_direct_gpu_cost_per_solved(3.60, 1000.0, 0.85, 50_000, 0))
        self.assertIsNone(compute_direct_gpu_cost_per_solved(3.60, 0.0, 0.85, 50_000, 10))

    def test_alex_router_receipt_v1_and_offline_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            a_path = td_p / "arm_a.jsonl"
            b_path = td_p / "arm_b.jsonl"
            rows_a = [
                {
                    "schema_version": "alex-router-receipt-v1",
                    "id": "aime25_01",
                    "stratum": "aime25",
                    "arm_id": "R0",
                    "config_sha256": "a" * 64,
                    "domain": "math",
                    "initial_effort": "high",
                    "final_effort": "high",
                    "backend": "primary",
                    "radix_prefix_preserved": True,
                    "grammar_constrained": False,
                    "spin_loop_cut": False,
                    "spin_loop_max_cos": 0.42,
                    "local_attempts": 1,
                    "heavy_attempts": 0,
                    "escalated": False,
                    "escalation_reason": "",
                    "maj_votes": [],
                    "maj_winner": None,
                    "prompt_tokens": 500,
                    "completion_tokens": 4000,
                    "ttft_ms": 40.0,
                    "wall_ms": 2000.0,
                    "passed": False,
                },
                {
                    "schema_version": "alex-router-receipt-v1",
                    "id": "aime25_02",
                    "stratum": "aime25",
                    "arm_id": "R0",
                    "config_sha256": "a" * 64,
                    "prompt_tokens": 500,
                    "cached_tokens": 480,
                    "completion_tokens": 1000,
                    "timeout": True,  # timeout MUST force passed=False even if passed=True
                    "passed": True,
                },
            ]
            rows_b = [
                {
                    "schema_version": "alex-router-receipt-v1",
                    "id": "aime25_01",
                    "stratum": "aime25",
                    "arm_id": "R3",
                    "config_sha256": "b" * 64,
                    "prompt_tokens": 500,
                    "cached_tokens": 490,
                    "completion_tokens": 1200,
                    "escalated": True,
                    "spin_loop_cut": True,
                    "passed": True,
                },
                {
                    "schema_version": "alex-router-receipt-v1",
                    "id": "aime25_02",
                    "stratum": "aime25",
                    "arm_id": "R3",
                    "config_sha256": "b" * 64,
                    "prompt_tokens": 500,
                    "completion_tokens": 1100,
                    "passed": True,
                },
            ]
            a_path.write_text("\n".join(json.dumps(r) for r in rows_a) + "\n", encoding="utf-8")
            b_path.write_text("\n".join(json.dumps(r) for r in rows_b) + "\n", encoding="utf-8")

            rec_a = load_receipt_jsonl(a_path)
            rec_b = load_receipt_jsonl(b_path)
            # cached_tokens optional defaults to 0; timeout forced to False
            self.assertEqual(rec_a["aime25_01"]["cached_tokens"], 0)
            self.assertFalse(rec_a["aime25_02"]["passed"])

            arms_cfg = json.loads((SUITE_DIR / "arms.yaml").read_text(encoding="utf-8"))
            report = compare_arms(rec_a, rec_b, hardware_profiles=arms_cfg["hardware_profiles"])
            self.assertEqual(report["overall"]["arm_a_solved"], 0)
            self.assertEqual(report["overall"]["arm_b_solved"], 2)
            # Arm A solved=0 -> Direct GPU cost MUST be None
            self.assertIsNone(
                report["overall"]["direct_gpu_cost_pre_margin"]["b200_datacenter"]["arm_a_direct_gpu_usd_per_solved"]
            )
            self.assertIsNotNone(
                report["overall"]["direct_gpu_cost_pre_margin"]["b200_datacenter"]["arm_b_direct_gpu_usd_per_solved"]
            )

            # Offline SHA256SUMS verifier test (pass + tamper fail)
            sha_a = hashlib.sha256(a_path.read_bytes()).hexdigest()
            sums = td_p / "SHA256SUMS"
            sums.write_text(f"{sha_a}  arm_a.jsonl\n", encoding="utf-8")
            ok, errs = verify_receipts_manifest(sums)
            self.assertTrue(ok, errs)
            a_path.write_text("tampered\n", encoding="utf-8")
            ok2, errs2 = verify_receipts_manifest(sums)
            self.assertFalse(ok2)
            self.assertTrue(any("MISMATCH" in e for e in errs2))


class TestGraders(unittest.TestCase):
    def test_aime25_positive_and_negative(self) -> None:
        self.assertTrue(grade_aime25("<think>working...</think>Therefore \\boxed{042}.", 42)["passed"])
        self.assertTrue(grade_aime25("Final answer: 713", "713")["passed"])
        # Fail closed on unclosed <think>
        self.assertFalse(grade_aime25("<think>42", 42)["passed"])
        # Fail closed on out-of-range integer (> 999)
        self.assertFalse(grade_aime25("\\boxed{1042}", 1042)["passed"])
        # Wrong value
        self.assertFalse(grade_aime25("\\boxed{41}", 42)["passed"])

    def test_gpqa_diamond_positive_and_negative(self) -> None:
        self.assertTrue(grade_gpqa_diamond("<think>eliminate A,C,D</think>Answer: B", "B")["passed"])
        self.assertTrue(grade_gpqa_diamond("Resposta: C", "C")["passed"])
        self.assertTrue(grade_gpqa_diamond("The answer is \\boxed{D}.", "D")["passed"])
        self.assertTrue(grade_gpqa_diamond("Reasoning...\nA", "A")["passed"])
        # Fail closed on empty / unclosed think / wrong choice
        self.assertFalse(grade_gpqa_diamond("<think>Answer: B", "B")["passed"])
        self.assertFalse(grade_gpqa_diamond("Answer: A", "B")["passed"])
        self.assertFalse(grade_gpqa_diamond("No letter given.", "B")["passed"])

    def test_livecodebench_stdin_and_functional(self) -> None:
        # Stdin positive
        resp_stdin = "```python\nn = int(input())\nprint(n * 2)\n```"
        cases = [
            {"input": "3\n", "output": "6\n", "testtype": "stdin"},
            {"input": "10\n", "output": "20\n", "testtype": "stdin"},
        ]
        self.assertTrue(grade_livecodebench(resp_stdin, cases)["passed"])
        # Stdin negative (fails second case)
        resp_bad = "```python\nprint(6)\n```"
        self.assertFalse(grade_livecodebench(resp_bad, cases)["passed"])
        # Timeout fail-closed
        resp_loop = "```python\nwhile True:\n    pass\n```"
        res_to = grade_livecodebench(resp_loop, cases, timeout_s=0.3)
        self.assertFalse(res_to["passed"])
        self.assertIn("timeout", res_to["reason"])

        # Functional positive
        resp_fn = "```python\nclass Solution:\n    def addTwo(self, a: int, b: int) -> int:\n        return a + b\n```"
        fn_cases = [{"input": "2\n3\n", "output": "5", "testtype": "functional"}]
        self.assertTrue(grade_livecodebench(resp_fn, fn_cases, func_name="addTwo")["passed"])
        # Missing code block fail-closed
        self.assertFalse(grade_livecodebench("print(6)", cases)["passed"])

    def test_polyglot_code_python_positive_and_fail_closed(self) -> None:
        test_spec = {
            "solution_filename": "adder.py",
            "test_filename": "test_adder.py",
            "test_code": (
                "import unittest\n"
                "from adder import add\n"
                "class T(unittest.TestCase):\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add(2, 3), 5)\n"
            ),
        }
        good = "```python\ndef add(a, b):\n    return a + b\n```"
        bad = "```python\ndef add(a, b):\n    return a - b\n```"
        self.assertTrue(grade_polyglot_code(good, "python", test_spec)["passed"])
        self.assertFalse(grade_polyglot_code(bad, "python", test_spec)["passed"])
        self.assertFalse(grade_polyglot_code("", "python", test_spec)["passed"])
        self.assertFalse(grade_polyglot_code(good, "unknown_lang", test_spec)["passed"])

    def test_ifbench_positive_and_fail_closed_unimplemented(self) -> None:
        # Word count range + options + no whitespace
        self.assertTrue(
            grade_ifbench("one two three four", ["count:word_count_range"], [{"min_words": 3, "max_words": 5}])["passed"]
        )
        self.assertFalse(
            grade_ifbench("one two", ["count:word_count_range"], [{"min_words": 3, "max_words": 5}])["passed"]
        )
        self.assertTrue(
            grade_ifbench("CompactToken123", ["format:no_whitespace"], [{}])["passed"]
        )
        self.assertFalse(
            grade_ifbench("Has Space", ["format:no_whitespace"], [{}])["passed"]
        )
        # Fail-closed on unimplemented constraint (NEVER fake-pass!)
        res_unimpl = grade_ifbench("anything", ["nonexistent:future_constraint"], [{}])
        self.assertFalse(res_unimpl["passed"])
        self.assertIn("unimplemented_constraint", res_unimpl["reason"])

    def test_bfcl_v3_positive_and_negative(self) -> None:
        gt = [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}]
        # JSON call format (optional unit omitted)
        self.assertTrue(
            grade_bfcl_v3('[{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}]', gt, "simple")["passed"]
        )
        # Python call syntax format
        self.assertTrue(
            grade_bfcl_v3("[calculate_triangle_area(base=10, height=5, unit='units')]", gt, "simple")["passed"]
        )
        # Wrong value
        self.assertFalse(
            grade_bfcl_v3('[{"name": "calculate_triangle_area", "arguments": {"base": 99, "height": 5}}]', gt, "simple")["passed"]
        )
        # Irrelevance abstention positive & hallucinated call negative
        self.assertTrue(grade_bfcl_v3("None of the provided tools can answer this request.", [], "irrelevance")["passed"])
        self.assertFalse(
            grade_bfcl_v3('[{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}]', [], "irrelevance")["passed"]
        )

    def test_e0_r7_anchor_and_unified_dispatcher(self) -> None:
        tool_item = {
            "id": "e0_r7_tool_json_01",
            "stratum": "e0_r7_anchor",
            "grader": "e0_r7_anchor",
            "metadata": {"pillar": "tool_json"},
            "reference": {
                "pillar": "tool_json",
                "gold": {
                    "tool": "weather_forecast",
                    "arguments": {"city": "Curitiba", "days": 5, "unit": "celsius"},
                },
            },
        }
        good_json = '{"tool": "weather_forecast", "arguments": {"city": "Curitiba", "days": 5, "unit": "celsius"}}'
        bad_enum = '{"tool": "weather_forecast", "arguments": {"city": "Curitiba", "days": 5, "unit": "kelvin"}}'
        self.assertTrue(grade_item(tool_item, good_json)["passed"])
        self.assertFalse(grade_item(tool_item, bad_enum)["passed"])

        gsm_item = {
            "id": "e0_r7_gsm8k_01",
            "grader": "e0_r7_anchor",
            "metadata": {"pillar": "gsm8k"},
            "reference": {"pillar": "gsm8k", "gold": "125"},
        }
        self.assertTrue(grade_e0_r7_item("Total is \\boxed{125}.", gsm_item)["passed"])
        self.assertFalse(grade_e0_r7_item("Total is \\boxed{124}.", gsm_item)["passed"])


class TestFrozenPinsAndArmsSchema(unittest.TestCase):
    def test_battery_pins_schema_and_exact_1332_total(self) -> None:
        pins_path = SUITE_DIR / "battery_pins.json"
        self.assertTrue(pins_path.is_file(), "Missing battery_pins.json")
        pins = json.loads(pins_path.read_text(encoding="utf-8"))
        self.assertEqual(pins["battery_id"], "crush-luna-v1")
        self.assertEqual(pins["total_items"], 1332)
        self.assertEqual(len(pins["tasks_lock_sha256"]), 64)
        self.assertEqual(
            pins["e0_r7_structural_sha256"],
            "0c507437678bf489f91b1be624a089cae8ff309c875835314e5658fd34b0c7fe",
        )
        expected_counts = {
            "aime25": 30,
            "gpqa_diamond": 198,
            "livecodebench": 175,
            "polyglot_code": 225,
            "ifbench": 294,
            "bfcl_v3": 200,
            "e0_r7_anchor": 210,
        }
        self.assertEqual(set(pins["strata"].keys()), set(expected_counts.keys()))
        total = 0
        for name, exp_n in expected_counts.items():
            entry = pins["strata"][name]
            self.assertEqual(entry["count"], exp_n, f"Stratum {name} count mismatch")
            self.assertEqual(len(entry["stratum_sha256"]), 64)
            total += entry["count"]
        self.assertEqual(total, 1332)

    def test_arms_yaml_schema_and_customer_neutrality(self) -> None:
        arms_path = SUITE_DIR / "arms.yaml"
        raw = arms_path.read_text(encoding="utf-8")
        cfg = json.loads(raw)
        self.assertEqual(cfg["schema_version"], "alex-router-v1")
        self.assertEqual(cfg["receipt_schema_version"], "alex-router-receipt-v1")
        for req_arm in ("R0", "R1", "R2", "R3", "R4", "gpt_6_luna_xhigh", "claude_haiku_5_5_xhigh"):
            self.assertIn(req_arm, cfg["arms"])
        for r_arm in ("R0", "R1", "R2", "R3", "R4"):
            arm = cfg["arms"][r_arm]
            self.assertEqual(arm["schema_version"], "alex-router-v1")
            for section in ("primary_engine", "heavy_engine", "effort_router", "spin_loop", "cascade"):
                self.assertIn(section, arm)
        for hw in (
            "b200_datacenter",
            "b300_datacenter",
            "pro6000_verda_spot",
            "pro6000_nebius_spot",
            "pro6000_mtp_edge",
        ):
            self.assertIn(hw, cfg["hardware_profiles"])
        pol = cfg["escalation_policy"]
        self.assertEqual(pol["max_local_attempts"], 2)
        self.assertEqual(pol["max_heavy_attempts"], 1)
        self.assertEqual(pol["target_heavy_rate_pct"], [10, 12])
        self.assertFalse(pol["oracle_cheating"])

        # Customer-neutral & zero-private-path hygiene check across all files in suite
        forbidden_home = "/" + "home" + "/"
        forbidden_harness = "." + "herdr"
        for p in SUITE_DIR.rglob("*"):
            if not p.is_file() or p.suffix in (".pyc",):
                continue
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn(forbidden_home, txt, f"Private home path leaked in {p.name}")
            self.assertNotIn(forbidden_harness, txt, f"Internal harness ref leaked in {p.name}")


if __name__ == "__main__":
    unittest.main()
