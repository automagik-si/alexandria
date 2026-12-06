#!/usr/bin/env python3
"""Unit tests for the Open Human Arena Manifest Builder & humanitarian prompt decks."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCORE_DIR = Path(__file__).resolve().parent
if str(SCORE_DIR) not in sys.path:
    sys.path.insert(0, str(SCORE_DIR))

import arena_manifest_builder as amb  # noqa: E402


class ArenaManifestBuilderTests(unittest.TestCase):
    def test_shipped_humanitarian_prompt_decks_pass_strict_bilingual_validation(self) -> None:
        for rel in ("arenas/plain-clarity-prompts.json", "arenas/live-app-craft-prompts.json"):
            deck = json.loads((SCORE_DIR / rel).read_text(encoding="utf-8"))
            self.assertEqual(amb.validate_prompt_deck(deck), [], msg=f"{rel} failed validation")

    def test_validates_text_audio_and_sandboxed_web_manifests_matching_realism_bench(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. text_ab (plain-clarity)
            text_manifest = {
                "schema_version": "arena-manifest.v1",
                "arena_id": "plain-clarity",
                "title": "Plain Clarity (EN + PT-BR)",
                "modality": "text_ab",
                "items": [
                    {
                        "item_id": "clarity-en-01",
                        "lang": "en",
                        "context_label": "Health literacy",
                        "prompt_text": "Explain HbA1c calmly.",
                        "candidates": [
                            {"system_key": "sys-alpha", "model": "Qwen/Qwen4-35B-A3B", "response_text": "Plain calm explanation A."},
                            {"system_key": "sys-beta", "model": "Open/Model-B", "response_text": "Plain calm explanation B."},
                        ],
                    }
                ],
            }
            self.assertEqual(amb.validate_arena_manifest(text_manifest, dir_name="plain-clarity"), [])

            # 2. audio_ab (natural-voice with voice-arena-manifest.v1 + opaque hashed filenames)
            voice_dir = root / "natural-voice"
            (voice_dir / "assets").mkdir(parents=True)
            clip_a = b"OggS-fake-opus-a"
            clip_b = b"OggS-fake-opus-b"
            rel_a = amb.opaque_asset_filename("v-01", "sys-alpha", ".opus", clip_a)
            rel_b = amb.opaque_asset_filename("v-01", "sys-beta", ".opus", clip_b)
            (voice_dir / rel_a).write_bytes(clip_a)
            (voice_dir / rel_b).write_bytes(clip_b)
            voice_manifest = {
                "schema_version": "voice-arena-manifest.v1",
                "arena_id": "natural-voice",
                "title": "Natural Human Voice (EN + PT-BR)",
                "items": [
                    {
                        "item_id": "v-01",
                        "lang": "pt-BR",
                        "context_label": "Warm greeting",
                        "prompt_text": "Diga bom dia com calma.",
                        "candidates": [
                            {"system_key": "sys-alpha", "model": "Qwen/Qwen4-35B-A3B", "audio_file": rel_a, "duration_ms": 2100},
                            {"system_key": "sys-beta", "model": "Open/Model-B", "audio_file": rel_b, "duration_ms": 2300},
                        ],
                    }
                ],
            }
            self.assertEqual(
                amb.validate_arena_manifest(voice_manifest, dir_name="natural-voice", arena_dir=voice_dir),
                [],
            )

            # 3. sandboxed_web_ab (live-app-craft) — passes self-contained HTML, rejects external CDN URLs
            web_dir = root / "live-app-craft"
            (web_dir / "assets").mkdir(parents=True)
            good_html = b"<!doctype html><html><head><title>Tool</title></head><body><button>Start</button></body></html>"
            bad_html = b'<!doctype html><html><head><script src="https://cdn.example.com/app.js"></script></head></html>'
            w_good = amb.opaque_asset_filename("app-01", "sys-alpha", ".html", good_html)
            w_other = amb.opaque_asset_filename("app-01", "sys-beta", ".html", good_html + b" ")
            w_bad = amb.opaque_asset_filename("app-01", "sys-gamma", ".html", bad_html)
            (web_dir / w_good).write_bytes(good_html)
            (web_dir / w_other).write_bytes(good_html + b" ")
            (web_dir / w_bad).write_bytes(bad_html)

            web_ok = {
                "schema_version": "arena-manifest.v1",
                "arena_id": "live-app-craft",
                "title": "Live App Craft",
                "modality": "sandboxed_web_ab",
                "items": [
                    {
                        "item_id": "app-01",
                        "lang": "en",
                        "context_label": "Breathing timer",
                        "prompt_text": "Build an offline timer.",
                        "candidates": [
                            {"system_key": "sys-alpha", "model": "Qwen/Qwen4-35B-A3B", "asset_file": w_good},
                            {"system_key": "sys-beta", "model": "Open/Model-B", "asset_file": w_other},
                        ],
                    }
                ],
            }
            self.assertEqual(
                amb.validate_arena_manifest(web_ok, dir_name="live-app-craft", arena_dir=web_dir),
                [],
            )

            web_ok["items"][0]["candidates"][1]["asset_file"] = w_bad
            errs = amb.validate_arena_manifest(web_ok, dir_name="live-app-craft", arena_dir=web_dir)
            self.assertTrue(any("external http(s) src/href forbidden" in e for e in errs))

    def test_rejects_reserved_id_leaky_filenames_and_path_traversal(self) -> None:
        bad_manifest = {
            "schema_version": "arena-manifest.v1",
            "arena_id": "visual-realism",
            "title": "Bad",
            "modality": "audio_ab",
            "items": [
                {
                    "item_id": "x-01",
                    "lang": "en",
                    "context_label": "Test",
                    "prompt_text": "Say hi",
                    "candidates": [
                        {"system_key": "bad|key", "model": "M1", "audio_file": "../escape.opus"},
                        {"system_key": "ok-key", "model": "M2", "audio_file": "assets/qwen4-nvfp4.opus"},
                    ],
                }
            ],
        }
        errs = amb.validate_arena_manifest(bad_manifest)
        self.assertTrue(any("reserved" in e for e in errs))
        self.assertTrue(any("invalid system_key" in e for e in errs))
        self.assertTrue(any("traversal" in e for e in errs))
        self.assertTrue(any("may leak model/engine identity" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
