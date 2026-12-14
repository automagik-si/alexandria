#!/usr/bin/env python3
"""Unit tests for the consolidated `recipes/` leaderboard and canonical feeds."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import build_recipes_readme as gen  # noqa: E402


class RecipesDirectoryTests(unittest.TestCase):
    def test_readme_matches_generator_output_byte_for_byte(self) -> None:
        recipes_doc = json.loads((REPO_ROOT / "recipes.json").read_text(encoding="utf-8"))
        econ_doc = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
        expected = gen.render_readme(recipes_doc, econ_doc)
        actual = (REPO_ROOT / "recipes" / "README.md").read_text(encoding="utf-8")
        self.assertEqual(actual, expected)

    def test_all_recipes_are_represented_in_rankings_and_tables(self) -> None:
        recipes_doc = json.loads((REPO_ROOT / "recipes.json").read_text(encoding="utf-8"))
        econ_doc = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
        rows = gen.enrich_recipes(recipes_doc, econ_doc)
        self.assertGreaterEqual(len(rows), 33)
        readme = (REPO_ROOT / "recipes" / "README.md").read_text(encoding="utf-8")
        for row in rows:
            if row["provisional"] or row["category"] != "llm" or row["solo_tps"] is None:
                self.assertIn(row["id"], readme)
            else:
                self.assertIn(row["gpu_name"], readme)
                self.assertIn(f"{row['solo_tps']:.1f}", readme)

    def test_provisional_profiles_excluded_from_verified_badge_and_rankings(self) -> None:
        recipes_doc = json.loads((REPO_ROOT / "recipes.json").read_text(encoding="utf-8"))
        econ_doc = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
        rows = gen.enrich_recipes(recipes_doc, econ_doc)
        verified_rows = [r for r in rows if not r["provisional"]]
        provisional_rows = [r for r in rows if r["provisional"]]
        self.assertGreaterEqual(len(provisional_rows), 2)

        readme = (REPO_ROOT / "recipes" / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"verified%20recipes-{len(verified_rows)}-2E6B4B.svg", readme)
        self.assertNotIn(f"verified%20recipes-{len(rows)}-2E6B4B.svg", readme)

        solo_hdr = "## 1. Solo Decode Ranking"
        swarm_hdr = "## 2. Swarm Throughput & Energy Ranking"
        spec_hdr = "## 3. Compound, Voice, Router & STT Recipes"
        prov_hdr = "## Provisional Profiles (Pending Single-Request 262K Admission Receipt)"
        self.assertIn(prov_hdr, readme)

        verified_rankings_block = readme[readme.index(solo_hdr) : readme.index(prov_hdr)]
        provisional_block = readme[readme.index(prov_hdr) : readme.index("## 1-Command Quickstarts")]

        self.assertIn(swarm_hdr, verified_rankings_block)
        self.assertIn(spec_hdr, verified_rankings_block)
        for row in provisional_rows:
            self.assertNotIn(row["id"], verified_rankings_block)
            self.assertNotIn(row["quant"], verified_rankings_block)
            self.assertIn(row["id"], provisional_block)
            self.assertIn("Pending 262K single-request admission receipt", provisional_block)
        self.assertNotIn("256K × 6", verified_rankings_block)
        self.assertNotIn("256K × 6", provisional_block)

    def test_no_verified_profile_has_pending_full_context_admission_probe(self) -> None:
        recipes_doc = json.loads((REPO_ROOT / "recipes.json").read_text(encoding="utf-8"))
        for rec in recipes_doc["recipes"]:
            if gen.is_provisional(rec):
                continue
            vm = rec.get("verified_metrics") or {}
            adm = vm.get("full_context_admission")
            if isinstance(adm, dict):
                probe = str(adm.get("single_request_262k_admission_probe") or "").lower()
                self.assertNotIn("pending", probe, f"Verified recipe {rec['id']} has pending 262k probe")
                self.assertNotIn("unmeasured", probe, f"Verified recipe {rec['id']} has unmeasured 262k probe")

    def test_canonical_feeds_point_to_alexandria_not_retired_repo(self) -> None:
        for rel in ("recipes.json", "gpu-economics.json", "jerry-pools.json", "recipes/README.md"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("github.com/namastex888/inference-recipes", text, rel)
            self.assertNotIn("raw.githubusercontent.com/namastex888/inference-recipes", text, rel)

    def test_gpu_economics_preserves_reference_gpu_rig_classes_and_calculator_schema(self) -> None:
        econ_doc = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
        self.assertEqual(econ_doc["defaults"].get("reference_gpu"), "rtx-5090-32gb")
        self.assertGreaterEqual(len(econ_doc["entries"]), 15)
        self.assertEqual(len(econ_doc.get("roofline_entries", [])), 6)
        self.assertGreaterEqual(len(econ_doc.get("tts_entries", [])), 1)
        self.assertTrue(econ_doc["gpus"]["rtx-5090-32gb"].get("is_reference_gpu"))
        for entry in econ_doc["entries"]:
            measured = entry["measured"]
            self.assertGreater(measured.get("prefill_tps", 0), 0, entry["recipe_id"])
            watts = measured["wall_watts"]
            self.assertIn("idle", watts, f"{entry['recipe_id']}.idle")
            if watts["idle"] is not None:
                self.assertGreater(watts["idle"], 0, f"{entry['recipe_id']}.idle must be null or > 0 (never 0.0)")
            for k in ("solo", "saturated"):
                self.assertGreater(watts.get(k, -1), 0, f"{entry['recipe_id']}.{k}")
        for slug, info in econ_doc["gpus"].items():
            self.assertIn("rig_class", info, f"Missing rig_class on {slug}")

    def test_pro6000_vllm_fp8_mtp3_honesty_for_null_idle_and_262k_admission(self) -> None:
        econ_doc = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
        recipes_doc = json.loads((REPO_ROOT / "recipes.json").read_text(encoding="utf-8"))
        econ_by_id = {e["recipe_id"]: e for e in econ_doc["entries"]}
        recipes_by_id = {r["id"]: r for r in recipes_doc["recipes"]}

        for rid in (
            "swift-qwen4-35b-a3b/rtx-pro-6000-96gb/vllm-fp8-bf16kv-262k-mtp3",
            "qwen4-35b-a3b/rtx-pro-6000-96gb/vllm-fp8-bf16kv-262k-mtp3",
        ):
            self.assertIsNone(econ_by_id[rid]["measured"]["wall_watts"]["idle"], rid)
            self.assertFalse(recipes_by_id[rid].get("verified"), rid)
            self.assertEqual(recipes_by_id[rid].get("status"), "provisional-57k-probe", rid)
            adm = recipes_by_id[rid]["verified_metrics"]["full_context_admission"]
            self.assertEqual(adm["startup_kv_cache_size_tokens"], 1665501, rid)
            self.assertEqual(adm["startup_num_gpu_blocks"], 1690, rid)
            self.assertEqual(adm["live_prompt_sweep_tokens"], 57037, rid)
            self.assertEqual(adm["single_request_262k_admission_probe"], "unmeasured / pending", rid)


if __name__ == "__main__":
    unittest.main()
