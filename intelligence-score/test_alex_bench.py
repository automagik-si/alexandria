#!/usr/bin/env python3
"""Unit tests for the 3-pillar Alex-Bench aggregator (`intelligence-score/alex_bench.py`)."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

SCORE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCORE_DIR.parent
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

from alex_bench import LUNA_MAX_FOOTNOTE, build_alex_bench, compute_composite, render_markdown


class AlexBenchTests(unittest.TestCase):
    def test_composite_stays_null_until_all_three_pillars_have_verified_scores(self) -> None:
        self.assertEqual(compute_composite(50.0, None, None), (None, None, 1))
        self.assertEqual(compute_composite(None, 92.3, 24.75), (None, None, 2))
        self.assertEqual(compute_composite(50.0, 92.3, 24.75), (167.05, 55.68, 3))

    def test_build_alex_bench_enforces_clean_baseline_and_three_pillars(self) -> None:
        ranking = json.loads((SCORE_DIR / "engine-quality-ranking.json").read_text(encoding="utf-8"))
        receipts = json.loads((SCORE_DIR / "pillar-receipts.json").read_text(encoding="utf-8"))
        frontier = json.loads((SCORE_DIR / "frontier-landscape.json").read_text(encoding="utf-8"))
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
        doc = build_alex_bench(
            engine_ranking=ranking,
            unfold_data=mock_unfold,
            pillar_receipts=receipts,
            frontier_landscape=frontier,
        )
        self.assertEqual(doc["schema_version"], "2.0")
        self.assertEqual(doc["feed_status"], "published")
        self.assertEqual(doc["composite_policy"]["pillar_ids"], ["realism_mark", "unfold_bench", "artificial_analysis"])
        self.assertEqual(doc["reference_gpu_default"], "rtx-5090-32gb")
        self.assertEqual(doc["clean_baseline_policy"]["canonical_judge"], "gemini-4-neon-medium")
        self.assertEqual(doc["pillars"]["unfold_bench"]["status"], "live_verified")
        self.assertEqual(doc["pillars"]["artificial_analysis"]["status"], "self_evaluated_unverified")
        slop_policy = doc["final_answer_slop_policy"]
        self.assertEqual(slop_policy["scorer_id"], "alex-bench-final-answer-slop-v2-data-driven")
        self.assertTrue(slop_policy["zero_hardcoded_word_lists"])
        self.assertTrue(slop_policy["deterministic_zero_llm_judge"])
        self.assertTrue(slop_policy["final_answer_only_after_think"])
        self.assertTrue(slop_policy["zero_ptbr_bias_in_global_score"])
        self.assertIn("unslop_score", slop_policy["metrics"])
        self.assertIn("opener_entropy_norm", slop_policy["metrics"])
        self.assertIn("reference_kl_nats", slop_policy["metrics"])
        ptbr = doc["alex_bench_ptbr"]
        self.assertEqual(ptbr["section_id"], "alex-bench-ptbr-v1")
        self.assertEqual(ptbr["global_composite_policy"]["global_composite_ptbr_weight"], 0.0)

        m0 = doc["models"][0]
        self.assertEqual(m0["model"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(m0["pillars"]["unfold_bench"]["score_0_100"], 92.3)
        self.assertEqual(m0["pillars"]["unfold_bench"]["memory_decide"]["decisions_ok"], 24)
        self.assertEqual(m0["pillars"]["artificial_analysis"]["intelligence_index_0_100"], 24.75)
        self.assertEqual(m0["pillars"]["artificial_analysis"]["status"], "self_evaluated_unverified")
        self.assertEqual(m0["pillars"]["artificial_analysis"]["base_anchor_aa_v5_0_2"], 24.71)
        self.assertEqual(m0["pillars"]["artificial_analysis"]["measured_public_weight_pct"], 15.0)
        self.assertEqual(m0["pillars"]["artificial_analysis"]["inherited_base_weight_pct"], 85.0)
        self.assertGreaterEqual(m0["pillars"]["artificial_analysis"]["open_aa_mirror"]["completed_receipts"][0]["solved"], 25)
        self.assertEqual(m0["official_model_card_reference"]["creator"], "Alibaba / Qwen")
        self.assertEqual(m0["official_model_card_reference"]["benchmarks"]["GPQA"]["score"], 86.9)
        self.assertEqual(m0["official_model_card_reference"]["benchmarks"]["DeepSWE v1.1"]["score"], 61.8)

        platform = json.loads((SCORE_DIR / "open-benchmarks-platform-spec.json").read_text(encoding="utf-8"))
        self.assertEqual(platform["site_surface"]["primary_route"], "/alexandria/benchmarks/")
        self.assertEqual(platform["human_verified_arenas"]["identity_provider"], "https://id.automagik.si")
        arena_ids = [a["id"] for a in platform["human_verified_arenas"]["arenas"]]
        self.assertIn("visual-realism", arena_ids)
        self.assertIn("helpful-support", arena_ids)
        self.assertIn("natural-voice", arena_ids)
        self.assertIn("plain-clarity", arena_ids)
        self.assertIn("live-app-craft", arena_ids)
        http_contract = platform["human_verified_arenas"]["engine_http_contract"]
        self.assertEqual(http_contract["oauth_client"]["client_id"], "realism-bench")
        self.assertEqual(http_contract["oauth_client"]["required_amr"], ["webauthn"])
        self.assertEqual(http_contract["multi_arena_endpoints"]["cast_vote"], "POST /api/v1/arenas/{id}/vote")
        self.assertEqual(http_contract["status"], "shipped_in_repo_pending_prod_deploy")

        # Frontier landscape includes real-world high/xhigh spectrum (ZERO Max effort variants) with Luna high & xhigh
        fl_models = {row["id"]: row for row in doc["frontier_landscape"]["models"]}
        self.assertTrue(doc["frontier_landscape"].get("forbid_max_effort"))
        for req_id in (
            "claude-opus-5.5-xhigh",
            "gpt-6.2-sol-xhigh",
            "gemini-4-hydrogen-xhigh",
            "claude-sonnet-5.5-xhigh",
            "claude-haiku-5.5-xhigh",
            "deepseek-4.1-flash-high",
            "alex-qwen4-35b-a3b",
            "gpt-6-luna-xhigh",
            "gpt-6-luna-high",
        ):
            self.assertIn(req_id, fl_models)
        # Fail-closed guard: never include Max effort variants in benchmark comparisons
        for row in doc["frontier_landscape"]["models"]:
            self.assertNotEqual(str(row.get("effort", "")).lower(), "max")
            self.assertNotIn("(max)", row["model"].lower())
            self.assertNotIn("max", [k.lower() for k in (row.get("effort_variants") or {}).keys()])
        for peer in m0["pillars"]["artificial_analysis"]["reference_peers"]:
            self.assertNotEqual(str(peer.get("effort", "")).lower(), "max")
            self.assertNotIn("(max)", peer["model"].lower())
        # Exact self-evaluated AA v5.0.2 = 24.75 (unverified, not frontier) + canonical Luna footnote
        self.assertEqual(fl_models["alex-qwen4-35b-a3b"]["aa_intelligence_index_v5_0_2"], 24.75)
        self.assertEqual(fl_models["alex-qwen4-35b-a3b"]["verification_status"], "self_evaluated_unverified")
        self.assertFalse(fl_models["alex-qwen4-35b-a3b"]["is_frontier"])
        self.assertIsNone(fl_models["alex-qwen4-35b-a3b"]["aa_task_cost_usd"])
        self.assertIsNone(fl_models["alex-qwen4-35b-a3b"]["aa_task_time_min"])
        self.assertEqual(fl_models["alex-qwen4-35b-a3b"]["pricing_usd_per_1m"]["label"], "Direct GPU cost (pre-margin)")
        self.assertEqual(fl_models["gpt-6-luna-xhigh"]["aa_task_cost_usd"], 0.1)
        self.assertEqual(fl_models["gpt-6-luna-xhigh"]["aa_task_time_min"], 5.1)
        self.assertIn(LUNA_MAX_FOOTNOTE, doc["frontier_landscape"]["effort_policy"])
        self.assertEqual(doc["frontier_landscape"]["luna_max_footnote"], LUNA_MAX_FOOTNOTE)
        self.assertIsNone(doc["frontier_landscape"].get("headline_comparisons"))
        self.assertEqual(fl_models["claude-sonnet-5.5-xhigh"]["pricing_usd_per_1m"]["cache_read"], 0.1)
        for row in doc["frontier_landscape"]["models"]:
            p = row.get("pricing_usd_per_1m")
            if p and p.get("input") is not None and p.get("output") is not None:
                expected_3_to_1 = (3.0 * float(p["input"]) + float(p["output"])) / 4.0
                self.assertAlmostEqual(float(p["blended_3_to_1"]), expected_3_to_1, places=3)
        self.assertEqual(fl_models["claude-opus-5.5-xhigh"]["verification_status"], "external_aa_unverified_by_alexandria")
        self.assertEqual(fl_models["gemini-4-hydrogen-xhigh"]["aa_intelligence_index_v5_0_2"], 54.0)

        # Ensure zero legacy Opus runs and zero retired P0 marketing claims leak into alex-bench
        serialized = json.dumps(doc) + render_markdown(doc)
        lowered = serialized.lower()
        self.assertNotIn("opus_rubric", lowered)
        self.assertNotIn("30.4", serialized)
        self.assertNotIn("nobody runs max", lowered)
        self.assertNotIn("beats gpt-6 luna", lowered)
        self.assertNotIn("85.45", serialized)
        self.assertNotIn("85% lower", lowered)
        self.assertNotIn("85.5% lower", lowered)
        self.assertIn("Direct GPU cost (pre-margin)", serialized)
        self.assertIn("Alex-Bench", serialized)
        self.assertIn("weunfold/unfold-bench", serialized)
        self.assertIn("92.3", serialized)

    def test_alex_evolution_and_aa_v502_self_eval_invariants(self) -> None:
        doc = json.loads((Path(__file__).resolve().parent / "alex-bench.json").read_text(encoding="utf-8"))
        evo = doc.get("alex_evolution")
        self.assertIsInstance(evo, dict)
        self.assertEqual(evo["product_model"], "alex")
        self.assertGreaterEqual(len(evo["milestones"]), 7)
        latest = evo["milestones"][-1]
        self.assertEqual(latest["id"], "U6")
        self.assertAlmostEqual(latest["open_mirror_mean_2suite_pct"], 87.17)
        self.assertAlmostEqual(latest["open_mirror_mean_3suite_pct"], 86.9)
        self.assertAlmostEqual(latest["aime_2025_pct"], 96.67)
        self.assertAlmostEqual(latest["gpqa_diamond_pct"], 86.36)
        self.assertAlmostEqual(latest["ifbench_300_strict_pct"], 77.67)
        self.assertAlmostEqual(latest["ifbench_clarity_pct"], 93.38)
        self.assertAlmostEqual(latest["lm_head_voice_clarity_pct"], 100.0)
        self.assertAlmostEqual(latest["kv_capacity_fp4_block16_131k_sessions"], 62.27)
        self.assertAlmostEqual(latest["hle_diamond_16k_diagnostic_pct"], 4.67)
        self.assertAlmostEqual(latest["ptbr_4exam_mean_pct"], 85.12)
        self.assertAlmostEqual(latest["ptbr_enem_200_pct"], 94.5)
        self.assertAlmostEqual(latest["ptbr_bluex_200_pct"], 91.0)
        self.assertAlmostEqual(latest["ptbr_oab_200_pct"], 58.5)
        self.assertAlmostEqual(latest["ptbr_assin2_200_pct"], 96.5)
        self.assertAlmostEqual(latest["aa_v5_0_2_score"], 24.75)
        self.assertEqual(latest["wh_per_1m_out"], evo["milestones"][0]["wh_per_1m_out"])
        self.assertGreaterEqual(len(evo["alex_rankings"]), 9)
        suite_ids = {s["suite_id"] for s in evo["alex_rankings"]}
        self.assertIn("gpqa_diamond_198", suite_ids)
        self.assertIn("bluex_ptbr", suite_ids)
        self.assertIn("oab_ptbr", suite_ids)
        self.assertIn("assin2_ptbr", suite_ids)
        self.assertNotIn("aa_v502_self_eval", evo)

        self_eval = doc.get("aa_v502_self_eval")
        self.assertIsInstance(self_eval, dict)
        self.assertEqual(self_eval["schema_version"], "aa-v5.0.2-exact-10term-v2")
        self.assertEqual(self_eval["verification_status"], "self_evaluated_unverified")
        self.assertAlmostEqual(self_eval["base_anchor_aa_v5_0_2"], 24.71)
        self.assertAlmostEqual(self_eval["measured_public_weight_pct"], 15.0)
        self.assertAlmostEqual(self_eval["aa_v5_0_2_self_evaluated_unverified"], 24.75)
        self.assertEqual(self_eval["max_public_runnable_weight_pct"], 55.0)
        self.assertEqual(len(self_eval["components"]), 10)
        total_weight = sum(c["weight_pct"] for c in self_eval["components"])
        self.assertAlmostEqual(total_weight, 100.0)
        public_weight = sum(c["weight_pct"] for c in self_eval["components"] if c["public_runnable"])
        self.assertAlmostEqual(public_weight, 55.0)
        measured_weight = sum(c["weight_pct"] for c in self_eval["components"] if c["candidate_pct"] is not None)
        self.assertAlmostEqual(measured_weight, 15.0)
        for comp in self_eval["components"]:
            self.assertIsNotNone(comp["base_qwen4_pct"])
            if not comp["public_runnable"]:
                self.assertEqual(comp["weighted_delta_pts"], 0.0)

        ptbr = doc.get("alex_bench_ptbr")
        enem = next(d for d in ptbr["datasets"] if d["id"] == "enem")
        self.assertEqual(enem["status"], "live_verified")
        self.assertAlmostEqual(enem["latest_measured_score"], 94.5)
        bluex = next(d for d in ptbr["datasets"] if d["id"] == "bluex")
        self.assertEqual(bluex["status"], "live_verified")
        self.assertAlmostEqual(bluex["latest_measured_score"], 91.0)
        oab = next(d for d in ptbr["datasets"] if d["id"] == "oab")
        self.assertEqual(oab["status"], "live_verified")
        self.assertAlmostEqual(oab["latest_measured_score"], 58.5)
        assin2 = next(d for d in ptbr["datasets"] if d["id"] == "assin2")
        self.assertEqual(assin2["status"], "live_verified")
        self.assertAlmostEqual(assin2["latest_measured_score"], 96.5)

        aa_vis_path = SCORE_DIR / "aa-visual-benchmarks.json"
        standalone_vis_raw = aa_vis_path.read_text(encoding="utf-8")
        standalone_vis = json.loads(standalone_vis_raw)
        self.assertNotRegex(standalone_vis_raw, r"(?i)\(\s*max\s*\)|\bqwen4\s+max\b|-max\b")
        self.assertNotRegex(standalone_vis_raw, r"(?i)RTX\s*5090|RTX\s*PRO\s*6000|RTX\s*PRO\s*5000|CMP\s*170HX")

        aa_vis = doc.get("aa_visual_benchmarks")
        self.assertIsInstance(aa_vis, dict)
        self.assertEqual(aa_vis, standalone_vis)
        ranking_for_build = json.loads((SCORE_DIR / "engine-quality-ranking.json").read_text(encoding="utf-8"))
        self.assertEqual(build_alex_bench(engine_ranking=ranking_for_build)["aa_visual_benchmarks"], standalone_vis)
        self.assertTrue(aa_vis["zero_max_policy"])
        vis_raw = json.dumps(aa_vis)
        self.assertNotRegex(vis_raw, r"(?i)\(\s*max\s*\)|\bqwen4\s+max\b|-max\b")
        self.assertNotRegex(vis_raw, r"(?i)RTX\s*5090|RTX\s*PRO\s*6000|RTX\s*PRO\s*5000|CMP\s*170HX")
        self.assertGreaterEqual(len(aa_vis["aa_models_landscape"]), 20)
        self.assertTrue(any(m.get("is_alex") for m in aa_vis["aa_models_landscape"]))
        self.assertTrue(any(m.get("is_vanilla_base") for m in aa_vis["aa_models_landscape"]))
        h2h_intel = aa_vis["head_to_head_3up"]["intelligence_open_mirror"]["entries"]
        vanilla_h2h = next(e for e in h2h_intel if e["group"] == "vanilla")
        self.assertAlmostEqual(vanilla_h2h["value"], 74.9)
        self.assertIn("GPQA 86.4%", vanilla_h2h["detail"])
        inkling_h2h = next(e for e in h2h_intel if "Inkling-2" in e["label"])
        self.assertAlmostEqual(inkling_h2h["value"], 81.0)
        inkling_land = next(m for m in aa_vis["aa_models_landscape"] if m["id"] == "inkling-2-small")
        self.assertAlmostEqual(inkling_land["open_mirror_3suite_pct"], 81.02)
        self.assertAlmostEqual(inkling_land["ifbench_pct"], 67.0)
        self.assertAlmostEqual(inkling_land["gpqa_pct"], 89.39)
        self.assertAlmostEqual(inkling_land["aime25_pct"], 86.67)
        hle_comp = next(c for c in self_eval["components"] if c["key"] == "hle_diamond")
        self.assertIsNone(hle_comp["candidate_pct"])
        self.assertAlmostEqual(hle_comp["diagnostic_16k_cap_pct"], 4.67)
        rankings_by_id = {s["suite_id"]: s["entries"] for s in evo["alex_rankings"]}
        for suite_id in ("ifbench_300", "gpqa_diamond_198", "aime_2025", "enem_ptbr", "unslop_clarity"):
            self.assertTrue(any("Inkling-2-Small" in e["name"] for e in rankings_by_id[suite_id]), suite_id)
        for suite_id in ("bluex_ptbr", "oab_ptbr", "assin2_ptbr"):
            self.assertFalse(any("Inkling-2-Small" in e["name"] for e in rankings_by_id[suite_id]), suite_id)
        k2 = next(m for m in aa_vis["aa_models_landscape"] if m["id"] == "k2-horizon-375b-a23b")
        self.assertIsNone(k2["blended_usd_per_1m"])
        self.assertIsNone(k2["cost_per_task_usd"])
        self.assertIsNone(k2["cost_breakdown_usd"])
        self.assertIn("Direct GPU cost (pre-margin)", aa_vis["head_to_head_3up"]["cost_usd_per_1m"]["subtitle"])
        self.assertEqual(aa_vis["luna_max_footnote"], LUNA_MAX_FOOTNOTE)
        task_models = {m["id"]: m for m in aa_vis["task_cost_time_comparisons"]["models"]}
        self.assertEqual(task_models["gpt-6-luna-xhigh"]["aa_task_cost_usd"], 0.1)
        self.assertEqual(task_models["gpt-6-luna-xhigh"]["aa_task_time_min"], 5.1)
        self.assertIn("claude-haiku-5.5-xhigh", task_models)
        self.assertEqual(task_models["qwen4-35b-a3b"]["aa_task_cost_usd"], 0.55)
        self.assertIsNone(task_models["model-alex-power-trio-v2"]["aa_task_cost_usd"])
        self.assertIsNone(task_models["model-alex-power-trio-v2"]["aa_task_time_min"])
        self.assertEqual(task_models["model-alex-power-trio-v2"]["status"], "pending_matched_run")
        self.assertFalse(task_models["model-alex-power-trio-v2"]["is_frontier"])
        self.assertIsNotNone(doc["pillars"]["unfold_bench"]["upstream_summary"]["bench_version"])
        self.assertEqual(len(aa_vis["coding_agents_harnesses"]["harnesses"]), 14)
        self.assertIsNone(aa_vis["coding_agents_harnesses"]["alex_harness_status"]["index_score"])
        for suite_key in ("ifbench", "gpqa_diamond", "aime_2025"):
            entries = aa_vis["eval_vertical_leaderboards"][suite_key]["entries"]
            self.assertGreaterEqual(len(entries), 15)
            self.assertTrue(any(e["group"] == "alex" for e in entries))
            self.assertTrue(any(e["group"] == "vanilla" for e in entries))

    def test_verified_systems_receipts_sha256_parity_and_p0_diligence_invariants(self) -> None:
        doc = json.loads((SCORE_DIR / "alex-bench.json").read_text(encoding="utf-8"))
        manifest_path = SCORE_DIR / "receipts" / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], "2.0")
        self.assertEqual(doc["feed_status"], "published")
        self.assertTrue(doc["frontier_landscape"]["forbid_max_effort"])
        for row in doc["frontier_landscape"]["models"]:
            self.assertNotEqual(str(row.get("effort", "")).lower(), "max")
            self.assertNotIn("(max)", row["model"].lower())
        self.assertIn(LUNA_MAX_FOOTNOTE, doc["frontier_landscape"]["effort_policy"])
        self.assertEqual(doc["frontier_landscape"]["luna_max_footnote"], LUNA_MAX_FOOTNOTE)

        vsr = doc.get("verified_systems_receipts")
        self.assertIsInstance(vsr, dict)
        self.assertEqual(vsr["manifest_path"], "intelligence-score/receipts/MANIFEST.json")
        self.assertEqual(vsr["architecture_guide_path"], "docs/ARCHITECTURE-AND-BENCHMARKS.md")
        self.assertTrue((REPO_ROOT / vsr["architecture_guide_path"]).is_file())

        wyn = vsr["watch_your_norms"]
        self.assertEqual(wyn["battery_n"], 210)
        self.assertAlmostEqual(wyn["high_effort"]["overall_acc_pct"], 74.76)
        self.assertAlmostEqual(wyn["high_effort"]["ptbr_acc_pct"], 85.0)
        self.assertAlmostEqual(wyn["xhigh_effort"]["overall_acc_pct"], 76.67)
        self.assertIn("sglang_norm_topk_hook.py", wyn["hook_source_url"])
        self.assertIn("sglang/issues/57122", wyn["upstream_issue_url"])
        self.assertIn("2612.13386", wyn["paper_url"])

        sk = vsr["stemkey_256_deep"]
        self.assertAlmostEqual(sk["bundle_mib"], 34.16)
        self.assertAlmostEqual(sk["recall_at_5_pct"], 94.23)
        self.assertAlmostEqual(sk["recall_at_1_pct"], 62.5)
        self.assertEqual(sk["spin_loop_detector"]["tp"], 200)
        self.assertEqual(sk["spin_loop_detector"]["fp"], 0)
        self.assertEqual(sk["softgist_m8_status"], "EXPERIMENTAL")

        code = vsr["public_runtime_code"]
        self.assertIn("splice.rs", code["expert_splice_rs"])
        self.assertIn("crash.rs", code["expert_crash_tests_rs"])
        self.assertIn("dataguard.rs", code["dataguard_rs"])
        self.assertIn("crypto.rs", code["vault_crypto_rs"])
        self.assertIn("simworld", code["simworld_dir"])

        # Byte-exact SHA-256 parity check on all 4 published receipts
        self.assertEqual(len(manifest["receipts"]), 4)
        self.assertEqual(len(vsr["receipts"]), 4)
        for rec in manifest["receipts"]:
            fp = REPO_ROOT / rec["path"]
            self.assertTrue(fp.is_file(), rec["path"])
            raw = fp.read_bytes()
            self.assertEqual(len(raw), rec["bytes"], rec["path"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), rec["sha256"], rec["path"])
        self.assertEqual(
            {r["path"]: r["sha256"] for r in vsr["receipts"]},
            {r["path"]: r["sha256"] for r in manifest["receipts"]},
        )


if __name__ == "__main__":
    unittest.main()
