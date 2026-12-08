#!/usr/bin/env python3
"""Unit tests for data-driven Final-Answer Slop v2 (zero hardcoded word lists) & Alex-Bench PT-BR."""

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
    build_reference_profile,
    load_spec,
    score_corpus,
    score_response_density,
    strip_thinking_blocks,
    to_alex_bench_receipt,
)

PTBR_SPEC_PATH = SCORE_DIR / "alex-bench-ptbr-spec.json"


class DataDrivenFinalAnswerSlopTests(unittest.TestCase):
    def test_zero_hardcoded_word_lists_and_anti_lobotomy_invariants(self) -> None:
        spec_text = SPEC_PATH.read_text(encoding="utf-8")
        spec = load_spec(SPEC_PATH)
        self.assertEqual(spec["schema_version"], "2.0")
        self.assertEqual(spec["scorer_id"], "alex-bench-final-answer-slop-v2-data-driven")
        self.assertTrue(spec["design_invariants"]["zero_hardcoded_word_lists"])
        self.assertTrue(spec["design_invariants"]["deterministic_zero_llm_judge"])
        self.assertTrue(spec["design_invariants"]["final_answer_only_after_think"])
        self.assertTrue(spec["design_invariants"]["zero_ptbr_bias_in_global_score"])

        # Hard guard: NO hardcoded buzzword / opener / phrase arrays anywhere in spec or scorer!
        self.assertNotIn("patterns", spec)
        for forbidden_key in ("slop_words", "slop_trigrams", "opener_slop_prefixes", "reframe_slop_regexes"):
            self.assertNotIn(forbidden_key, spec_text)
        scorer_code = (SCORE_DIR / "final_answer_slop.py").read_text(encoding="utf-8")
        for forbidden_lit in ("great question", "tapestry", "ótima pergunta", "vale ressaltar"):
            self.assertNotIn(forbidden_lit, scorer_code.lower())

        # Anti-lobotomy guardrails locked
        anti = spec["anti_lobotomy_policy"]
        self.assertTrue(anti["strict_separation"])
        self.assertEqual(anti["max_reasoning_regression_pp"], 2.0)
        self.assertTrue(anti["separate_engine_and_weight_deploys"])
        self.assertIn("<think>", anti["future_antislop_training_requirement"])

    def test_thinking_blocks_never_penalized_and_code_mentions_preserved(self) -> None:
        raw = (
            "<think>Let us pause — think — rethink — ### Heading 1\n### Heading 2\n中文思考</think>\n\n"
            "Fixed the off-by-one bug in parser.rs line 42 and passed all 18 tests cleanly."
        )
        self.assertEqual(
            strip_thinking_blocks(raw),
            "Fixed the off-by-one bug in parser.rs line 42 and passed all 18 tests cleanly.",
        )
        summary = score_corpus([raw])
        self.assertEqual(summary.em_dash_total, 0)
        self.assertEqual(summary.headings_total, 0)
        self.assertEqual(summary.unexpected_script_leak_count, 0)
        self.assertEqual(summary.slop_index, 0.0)
        self.assertEqual(summary.unslop_score, 100.0)

        # Unclosed & orphan closing tags
        self.assertEqual(strip_thinking_blocks("reasoning — 中文</think>Patched cleanly."), "Patched cleanly.")
        self.assertEqual(strip_thinking_blocks("Done.<think>reasoning — 中文"), "Done.")

        # Literal `</think>` mentions inside inline code spans (both inside and outside <think>)
        code_mention = "Patched the parser to strip `<think>` and `</think>` blocks cleanly."
        self.assertEqual(strip_thinking_blocks(code_mention), code_mention)
        nested_think = "<think>Make sure we handle `</think>` properly — 测试</think>Patched cleanly."
        self.assertEqual(strip_thinking_blocks(nested_think), "Patched cleanly.")

    def test_code_blocks_and_cli_flags_do_not_trigger_density_false_positives(self) -> None:
        coding_reply = (
            "Updated the CLI flags to pass `--fast` and `--model alex` cleanly (latency dropped 10–20 ms).\n\n"
            "```bash\n"
            "### Verify patch\n"
            "alex --model alex --fast --check\n"
            "-- SQL comment should not count as em-dash\n"
            "echo '测试'\n"
            "```\n\n"
            "All 12 integration tests pass."
        )
        dm, _ = score_response_density(coding_reply)
        self.assertEqual(dm.em_dash_count, 0)
        self.assertEqual(dm.heading_count, 0)
        self.assertEqual(dm.bold_bullet_count, 0)
        self.assertEqual(dm.unexpected_script_leak_count, 0)

        # Four-backtick CommonMark fence containing a nested three-backtick fence must stay fully excluded
        nested_fence = (
            "Example markdown snippet:\n\n"
            "````markdown\n"
            "```bash\n"
            "echo ok\n"
            "```\n"
            "### Heading inside outer 4-backtick fence — 中文\n"
            "````\n\n"
            "Done."
        )
        dm2, _ = score_response_density(nested_fence)
        self.assertEqual(dm2.em_dash_count, 0)
        self.assertEqual(dm2.heading_count, 0)
        self.assertEqual(dm2.unexpected_script_leak_count, 0)

    def test_cross_prompt_opener_entropy_and_template_collapse_without_word_lists(self) -> None:
        # Unrelated prompts where a collapsed model repeats the exact same opening & phrasing
        # (using synthetic neutral words never present in any lexicon — proving 100% data-driven!)
        collapsed_answers = [
            "Alpha beta! Gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi.",
            "Alpha beta! Gamma delta epsilon zeta eta rho sigma tau upsilon phi chi psi omega one.",
            "Alpha beta! Gamma delta epsilon zeta eta two three four five six seven eight nine ten.",
            "Alpha beta! Gamma delta epsilon zeta eta eleven twelve thirteen fourteen fifteen sixteen.",
            "Alpha beta! Gamma delta epsilon zeta eta seventeen eighteen nineteen twenty twentyone.",
            "Alpha beta! Gamma delta epsilon zeta eta red orange yellow green blue indigo violet.",
        ]
        diverse_answers = [
            "Restart nginx after editing the upstream timeout so idle workers flush cleanly.",
            "Binary search cuts worst-case lookup latency from linear time to logarithmic steps.",
            "Brazil's hydro grid lowers carbon intensity per million output tokens dramatically.",
            "Always verify SHA-256 digests on downloaded artifacts before deploying to production.",
            "Cold prefix routing pins sessions so RadixAttention preserves multi-turn KV cache hits.",
            "Separate engine upgrades from weight changes so regressions isolate immediately.",
        ]

        collapsed = score_corpus(collapsed_answers)
        diverse = score_corpus(diverse_answers)

        self.assertEqual(collapsed.opener_entropy_norm, 0.0)
        self.assertEqual(collapsed.top_opener_share, 1.0)
        self.assertGreater(collapsed.cross_prompt_trigram_reuse_rate or 0.0, 0.25)
        self.assertGreater(collapsed.cross_prompt_4gram_reuse_rate or 0.0, 0.20)

        self.assertEqual(diverse.opener_entropy_norm, 1.0)
        self.assertAlmostEqual(diverse.top_opener_share or 0.0, 1.0 / 6.0, places=3)
        self.assertEqual(diverse.cross_prompt_trigram_reuse_rate, 0.0)
        self.assertEqual(diverse.cross_prompt_4gram_reuse_rate, 0.0)
        self.assertLess(diverse.slop_index, collapsed.slop_index)
        self.assertGreater(diverse.unslop_score, collapsed.unslop_score)

    def test_pre2022_reference_corpus_log_odds_and_kl_divergence(self) -> None:
        human_corpus = [
            "The bridge crossed the river near the old mill where workers gathered each morning.",
            "Rain fell steadily across the valley while farmers checked the irrigation channels.",
            "Trains arrived on schedule every hour carrying grain, timber, and passengers south.",
            "Scientists recorded temperature readings across forty coastal stations over ten years.",
            "Local libraries expanded evening hours so students could read quiet history volumes.",
        ] * 10
        ref_profile = build_reference_profile(
            human_corpus,
            corpus_id="synthetic-pre2022-test-corpus",
            language="en",
            pre_2022_verified=True,
        )
        self.assertTrue(ref_profile["pre_2022_verified"])
        self.assertEqual(len(ref_profile["profile_sha256"]), 64)

        natural_outputs = [
            "The train crossed the bridge near the valley station while steady rain fell.",
            "Workers checked the timber and grain shipments every morning on schedule.",
        ]
        overrep_outputs = [
            "Zorblax quuxify zorblax quuxify zorblax quuxify zorblax quuxify zorblax quuxify.",
            "Zorblax quuxify zorblax quuxify zorblax quuxify zorblax quuxify zorblax quuxify.",
        ]

        nat_sum = score_corpus(natural_outputs, reference_profile=ref_profile)
        over_sum = score_corpus(overrep_outputs, reference_profile=ref_profile)
        no_ref_sum = score_corpus(overrep_outputs, reference_profile=None)

        # Missing reference stays honestly null
        self.assertIsNone(no_ref_sum.reference_kl_nats)
        self.assertIsNone(no_ref_sum.overrepresented_token_share_z3)

        # Over-represented synthetic tokens spike Monroe log-odds z >= 3 and KL divergence cleanly
        self.assertIsNotNone(over_sum.reference_kl_nats)
        self.assertGreater(over_sum.reference_kl_nats or 0.0, nat_sum.reference_kl_nats or 0.0)
        self.assertGreater(over_sum.overrepresented_token_share_z3 or 0.0, 0.8)
        self.assertEqual(nat_sum.overrepresented_token_share_z3, 0.0)
        self.assertGreater(over_sum.slop_index, nat_sum.slop_index)

    def test_density_script_leaks_and_privacy_scrubbed_receipt(self) -> None:
        secret = "PRIVATE_USER_TOKEN_88312"
        sloppy_fmt = (
            f"Summary for {secret} — item one — item two — item three — 中文!\n\n"
            "### Part A\n- **One:** First.\n- **Two:** Second.\n- **Three:** Third.\n### Part B\nDone!"
        )
        summary = score_corpus([sloppy_fmt], expected_language="en")
        self.assertGreater(summary.em_dashes_per_1k, 2.0)
        self.assertGreater(summary.headings_per_1k, 2.0)
        self.assertGreater(summary.bold_bullets_per_1k, 2.0)
        self.assertEqual(summary.unexpected_script_leak_count, 2)
        self.assertGreater(summary.slop_index, 30.0)

        # Target CJK language does not false-positive on CJK characters
        zh_sum = score_corpus(["补丁已应用，所有测试通过。"], expected_language="zh")
        self.assertEqual(zh_sum.unexpected_script_leak_count, 0)
        self.assertEqual(zh_sum.slop_index, 0.0)

        # Privacy-scrubbed receipt never contains raw input text
        receipt = to_alex_bench_receipt(summary, suite="terminal_bench_4", model="alex")
        serialized = json.dumps(receipt)
        self.assertNotIn(secret, serialized)
        self.assertEqual(receipt["schema_version"], "2.0")
        self.assertEqual(receipt["scorer_id"], "alex-bench-final-answer-slop-v2-data-driven")

    def test_alex_bench_ptbr_spec_honors_brazilian_datasets_with_zero_global_bias(self) -> None:
        ptbr = json.loads(PTBR_SPEC_PATH.read_text(encoding="utf-8"))
        self.assertEqual(ptbr["section_id"], "alex-bench-ptbr-v1")
        self.assertTrue(ptbr["global_composite_policy"]["zero_ptbr_bias_in_global_score"])
        self.assertEqual(ptbr["global_composite_policy"]["global_composite_ptbr_weight"], 0.0)

        ids = {d["id"]: d for d in ptbr["datasets"]}
        for req in ("enem", "bluex", "oab", "revalida", "assin2", "poeta", "unfold_voice_ptbr", "ptbr_final_answer_unslop_brwac"):
            self.assertIn(req, ids)
        # Honesty rule: unmeasured Brazilian academic exams must stay strictly null until run
        for planned in ("revalida", "poeta"):
            self.assertEqual(ids[planned]["status"], "planned_clean_eval")
            self.assertIsNone(ids[planned]["latest_measured_score"])
        self.assertEqual(ids["enem"]["status"], "live_verified")
        self.assertAlmostEqual(ids["enem"]["latest_measured_score"], 94.5)
        self.assertEqual(ids["bluex"]["status"], "live_verified")
        self.assertAlmostEqual(ids["bluex"]["latest_measured_score"], 91.0)
        self.assertEqual(ids["oab"]["status"], "live_verified")
        self.assertAlmostEqual(ids["oab"]["latest_measured_score"], 58.5)
        self.assertEqual(ids["assin2"]["status"], "live_verified")
        self.assertAlmostEqual(ids["assin2"]["latest_measured_score"], 96.5)
        self.assertEqual(ids["unfold_voice_ptbr"]["status"], "live_verified")


if __name__ == "__main__":
    unittest.main()
