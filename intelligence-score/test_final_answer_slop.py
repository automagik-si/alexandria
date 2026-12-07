#!/usr/bin/env python3
"""Unit tests for the deterministic Alex-Bench Final-Answer Slop Scorer."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCORE_DIR = Path(__file__).resolve().parent
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

from final_answer_slop import (  # noqa: E402
    SPEC_PATH,
    load_spec,
    score_corpus,
    score_response,
    strip_thinking_blocks,
    to_alex_bench_receipt,
)


class FinalAnswerSlopTests(unittest.TestCase):
    def test_spec_locks_anti_lobotomy_and_final_answer_only_invariants(self) -> None:
        spec = load_spec(SPEC_PATH)
        self.assertEqual(spec["schema_version"], "1.0")
        self.assertEqual(spec["scorer_id"], "alex-bench-final-answer-slop-v1")
        self.assertTrue(spec["scope"]["final_answer_only_after_think"])
        self.assertTrue(spec["anti_lobotomy_policy"]["strict_separation"])
        self.assertEqual(spec["anti_lobotomy_policy"]["max_reasoning_regression_pp"], 2.0)
        self.assertIn("<think>", spec["anti_lobotomy_policy"]["future_antislop_training_requirement"])
        self.assertTrue(spec["scoring"]["lower_is_better"])
        self.assertEqual(spec["scoring"]["pristine_score"], 0.0)

    def test_thinking_blocks_are_never_penalized(self) -> None:
        raw = (
            "<think>Great question! Let's delve into the vibrant tapestry — it's not just a bug, "
            "it's a paradigm shift! 中文测试 ### Heading 1\n### Heading 2</think>\n\n"
            "Fixed the off-by-one bug in parser.rs line 42 and ran all 18 tests cleanly."
        )
        self.assertEqual(
            strip_thinking_blocks(raw),
            "Fixed the off-by-one bug in parser.rs line 42 and ran all 18 tests cleanly.",
        )
        res = score_response(raw)
        self.assertEqual(res.slop_score, 0.0)
        self.assertTrue(res.clean_final_answer)
        self.assertFalse(res.opener_slop)
        self.assertEqual(res.em_dash_count, 0)
        self.assertEqual(res.reframe_count, 0)
        self.assertEqual(res.slop_word_count, 0)
        self.assertEqual(res.slop_trigram_count, 0)
        self.assertEqual(res.multilingual_leak_count, 0)

    def test_unclosed_and_orphan_closing_think_tags_handled_safely(self) -> None:
        orphan = "Let's delve into this tapestry — 测试</think>Patched `config.toml` and verified exit code 0."
        res = score_response(orphan)
        self.assertEqual(res.slop_score, 0.0)
        self.assertTrue(res.clean_final_answer)

        unclosed = "Done.<think>Great question! Delve into tapestry — 测试"
        res2 = score_response(unclosed)
        self.assertEqual(res2.slop_score, 0.0)
        self.assertTrue(res2.clean_final_answer)

        # Literal `</think>` or `<think>` mentions inside code spans must never truncate final answers
        code_mention = "Great question! Patched the parser to strip `<think>` and `</think>` cleanly."
        self.assertEqual(strip_thinking_blocks(code_mention), code_mention)
        res3 = score_response(code_mention)
        self.assertTrue(res3.opener_slop)
        self.assertFalse(res3.clean_final_answer)

    def test_code_blocks_and_cli_flags_do_not_trigger_false_positives(self) -> None:
        coding_reply = (
            "Updated the CLI flags to pass `--fast` and `--model alex` cleanly (latency dropped 10–20 ms).\n\n"
            "```bash\n"
            "### Verify patch\n"
            "alex --model alex --fast --check\n"
            "-- SQL comment should not count as em-dash\n"
            "echo 'delve tapestry 测试'\n"
            "```\n\n"
            "All 12 integration tests pass."
        )
        res = score_response(coding_reply)
        self.assertEqual(res.em_dash_count, 0)
        self.assertEqual(res.slop_word_count, 0)
        self.assertEqual(res.multilingual_leak_count, 0)
        self.assertFalse(res.structural_slop)
        self.assertEqual(res.slop_score, 0.0)
        self.assertTrue(res.clean_final_answer)

    def test_detects_all_six_slop_dimensions_in_english_and_portuguese(self) -> None:
        sloppy_en = (
            "Great question! In today's fast-paced world, it's important to note that testing "
            "is not just a chore, it's a cornerstone — a true game-changer — that lets teams delve "
            "seamlessly into a vibrant tapestry of quality 中文.\n\n"
            "### Key Pillars\n"
            "- **Reliability:** Builds trust.\n"
            "- **Speed:** Ships faster.\n"
            "- **Clarity:** Reduces bugs.\n"
            "### Next Steps\n"
            "Start today."
        )
        res_en = score_response(sloppy_en, expected_language="en")
        self.assertTrue(res_en.opener_slop)
        self.assertGreaterEqual(res_en.em_dash_count, 2)
        self.assertGreaterEqual(res_en.reframe_count, 1)
        self.assertGreaterEqual(res_en.slop_word_count, 3)
        self.assertGreaterEqual(res_en.slop_trigram_count, 2)
        self.assertTrue(res_en.structural_slop)
        self.assertEqual(res_en.multilingual_leak_count, 2)
        self.assertGreater(res_en.slop_score, 50.0)
        self.assertFalse(res_en.clean_final_answer)

        sloppy_pt = (
            "Ótima pergunta! No cenário atual, vale ressaltar que esse sistema não é apenas rápido, "
            "mas sim um divisor de águas — trazendo uma visão holística."
        )
        res_pt = score_response(sloppy_pt, expected_language="pt-br")
        self.assertTrue(res_pt.opener_slop)
        self.assertGreaterEqual(res_pt.em_dash_count, 1)
        self.assertEqual(res_pt.reframe_count, 1)
        self.assertGreaterEqual(res_pt.slop_word_count + res_pt.slop_trigram_count, 3)
        self.assertFalse(res_pt.clean_final_answer)

        # Overlapping reframe patterns must not double-count a single cliché
        single_reframe = score_response("It's not just code, it's art.")
        self.assertEqual(single_reframe.reframe_count, 1)

    def test_expected_cjk_language_does_not_flag_multilingual_leak(self) -> None:
        res_zh = score_response("补丁已应用，所有测试通过。", expected_language="zh")
        self.assertEqual(res_zh.multilingual_leak_count, 0)
        self.assertEqual(res_zh.slop_score, 0.0)
        self.assertTrue(res_zh.clean_final_answer)

    def test_allow_structured_disables_short_reply_structural_penalty(self) -> None:
        short_doc = "### Endpoints\n- **Health:** GET /health\n- **Metrics:** GET /metrics\n- **Status:** GET /status\n### Notes\nReady."
        strict = score_response(short_doc, allow_structured=False)
        allowed = score_response(short_doc, allow_structured=True)
        self.assertTrue(strict.structural_slop)
        self.assertFalse(strict.clean_final_answer)
        self.assertFalse(allowed.structural_slop)
        self.assertTrue(allowed.clean_final_answer)

    def test_corpus_aggregation_and_privacy_scrubbed_receipt(self) -> None:
        secret_sentinel = "UNIQUE_PRIVATE_USER_TOKEN_99421"
        items = [
            {"final_answer": f"Applied the fix cleanly for {secret_sentinel} and verified 10/10 unit tests."},
            {"final_answer": "Great question! Let's delve into this — it's not just code, it's art."},
        ]
        summary = score_corpus(items)
        self.assertEqual(summary.responses_scored, 2)
        self.assertEqual(summary.opener_slop_count, 1)
        self.assertEqual(summary.opener_slop_rate, 0.5)
        self.assertEqual(summary.clean_final_answers, 1)
        self.assertEqual(summary.clean_final_answer_pct, 50.0)
        self.assertGreater(summary.slop_score, 0.0)

        receipt = to_alex_bench_receipt(summary, suite="terminal_bench_4", model="alex")
        serialized = json.dumps(receipt)
        self.assertNotIn(secret_sentinel, serialized)
        self.assertEqual(receipt["scorer_id"], "alex-bench-final-answer-slop-v1")
        for key in (
            "em_dashes_per_1k",
            "opener_slop_rate",
            "reframe_slop_per_1k",
            "slop_words_and_trigrams_per_1k",
            "structural_slop_rate",
            "multilingual_leak_count",
            "clean_final_answer_pct",
            "slop_score",
        ):
            self.assertIn(key, receipt["metrics"])


if __name__ == "__main__":
    unittest.main()
