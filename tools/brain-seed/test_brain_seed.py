#!/usr/bin/env python3
"""Unit tests for the Alexandria Brain knowledge pack compiler & ingestor."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_alexandria_brain_pack as pack  # noqa: E402
import ingest_alexandria_brain as ingest  # noqa: E402


class BrainSeedTests(unittest.TestCase):
    def test_pack_is_deterministic_and_covers_all_recipes_and_feeds(self) -> None:
        docs_a, manifest_a = pack.build_pack()
        docs_b, manifest_b = pack.build_pack()
        self.assertEqual(manifest_a["bundle_sha256"], manifest_b["bundle_sha256"])
        self.assertEqual(len(docs_a), manifest_a["document_count"])
        recipes_count = len(json.loads((pack.REPO_ROOT / "recipes.json").read_text(encoding="utf-8"))["recipes"])
        self.assertEqual(manifest_a["categories"]["recipe"], recipes_count)
        self.assertEqual(manifest_a["categories"]["catalog"], 1)
        self.assertEqual(manifest_a["categories"]["benchmark"], 3)
        self.assertGreaterEqual(manifest_a["categories"]["scroll"], 3)
        ids = {d["id"] for d in docs_a}
        self.assertIn("recipe:qwen4-35b-a3b/rtx-5090-32gb/strata-dedicated-6x131k", ids)
        self.assertIn("recipe:zelo-v3/rtx-pro-6000-maxq-96gb/sglang-bf16-fp8-omnimodal", ids)
        self.assertIn("catalog:open-roster", ids)
        self.assertIn("bench:alex-bench", ids)

    def test_write_pack_materializes_jsonl_manifest_and_markdown_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pack"
            manifest = pack.write_pack(out)
            jsonl = (out / "alexandria-brain-pack.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(jsonl), manifest["document_count"])
            saved_manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["bundle_sha256"], manifest["bundle_sha256"])
            md_files = list((out / "docs").glob("*.md"))
            self.assertEqual(len(md_files), manifest["document_count"])

    def test_leak_scanner_blocks_private_ips_paths_and_tokens(self) -> None:
        for sample in [
            "ssh root@" + "100.64" + ".1.2",
            "host " + "10.0" + ".1.2",
            "path " + "/ho" + "me/example/secret.key",
            "token " + "sk-" + "1234567890abcdefghijklmno",
            "config " + ".her" + "dr/state",
        ]:
            with self.assertRaises(ValueError):
                pack._scan_leaks("test:leak", sample)

    def test_ingest_url_validation_and_dry_run(self) -> None:
        self.assertEqual(ingest._validate_url("https://brain.automagik.si/"), "https://brain.automagik.si")
        self.assertEqual(ingest._validate_url("http://127.0.0.1:8080"), "http://127.0.0.1:8080")
        for bad in ["http://example.com", "https://u:p" + "@brain.automagik.si", "ftp://brain.automagik.si"]:
            with self.assertRaises(ValueError):
                ingest._validate_url(bad)
        self.assertEqual(ingest.main(["--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
