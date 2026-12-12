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
            if row["category"] != "llm" or row["solo_tps"] is None:
                self.assertIn(row["id"], readme)
            else:
                self.assertIn(row["gpu_name"], readme)
                self.assertIn(f"{row['solo_tps']:.1f}", readme)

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
            for k in ("idle", "solo", "saturated"):
                self.assertGreaterEqual(measured["wall_watts"].get(k, -1), 0, f"{entry['recipe_id']}.{k}")
        for slug, info in econ_doc["gpus"].items():
            self.assertIn("rig_class", info, f"Missing rig_class on {slug}")


if __name__ == "__main__":
    unittest.main()
