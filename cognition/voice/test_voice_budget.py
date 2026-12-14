#!/usr/bin/env python3
"""Unit tests for the bilingual voice streaming chunker & latency budget (`cognition/voice/`)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

VOICE_DIR = Path(__file__).resolve().parent
if str(VOICE_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_DIR))

from voice_budget import SentenceStreamChunker, compute_voice_turn_budget


class VoicePipelineTests(unittest.TestCase):
    def test_voice_pipeline_spec_enforces_non_thinking_and_permissive_public_track(self) -> None:
        spec = json.loads((VOICE_DIR / "voice-pipeline-spec.json").read_text(encoding="utf-8"))
        self.assertFalse(spec["stages"]["llm_voice_brain"]["enable_thinking"])
        self.assertEqual(spec["stages"]["llm_voice_brain"]["license"], "apache-2.0")
        self.assertEqual(spec["stages"]["turn_detection"]["license"], "bsd-2-clause")
        self.assertEqual(spec["stages"]["speech_to_text"]["license"], "mit")
        self.assertEqual(spec["stages"]["text_to_speech_public_track"]["license"], "apache-2.0")
        self.assertEqual(spec["stages"]["text_to_speech_public_track"]["primary_model"], "openbmb/VoxCPM2")
        self.assertIn("openbmb/VoxCPM2", spec["stages"]["text_to_speech_public_track"]["models"])
        self.assertEqual(spec["stages"]["text_to_speech_primary_assistant_track"]["role"], "alex-tts")
        self.assertEqual(spec["stages"]["text_to_speech_primary_assistant_track"]["license"], "apache-2.0")
        self.assertEqual(spec["stages"]["text_to_speech_primary_assistant_track"]["native_sample_rate_hz"], 48000)
        self.assertEqual(
            spec["stages"]["text_to_speech_internal_benchmark_track"]["status"],
            "internal_benchmark_only",
        )
        self.assertFalse(spec["stages"]["text_to_speech_internal_benchmark_track"]["public_tts_resale_allowed"])

    def test_streaming_chunker_splits_cleanly_without_breaking_abbreviations_decimals_or_urls(self) -> None:
        chunker = SentenceStreamChunker(min_chunk_chars=18, max_clause_chars=120)
        tokens = [
            "Olá ", "Dr. ", "Silva, ", "o ", "preço ", "é ", "R$ ", "10,50 ",
            "na ", "versão ", "v1.2 ", "em ", "https://llm.automagik.si ",
            "hoje. ", "Tudo ", "pronto ", "para ", "testar! ", "Vamos?"
        ]
        out: list[str] = []
        for tok in tokens:
            out.extend(chunker.push(tok))
        out.extend(chunker.flush())

        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], "Olá Dr. Silva, o preço é R$ 10,50 na versão v1.2 em https://llm.automagik.si hoje.")
        self.assertEqual(out[1], "Tudo pronto para testar!")
        self.assertEqual(out[2], "Vamos?")

    def test_streaming_chunker_soft_splits_long_clauses_for_low_first_audio_latency(self) -> None:
        chunker = SentenceStreamChunker(min_chunk_chars=18, max_clause_chars=55)
        long_sentence = (
            "Quando o pool local acorda na região mais próxima, "
            "a latência cai imediatamente para menos de meio segundo."
        )
        chunks = chunker.push(long_sentence) + chunker.flush()
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].endswith(","))

    def test_voice_turn_budget_proves_regional_pop_vs_cross_ocean_physics(self) -> None:
        # Local regional PoP with persistent HTTP/2 (0ms TLS, 25ms RTT) -> sub-500ms!
        local_warm = compute_voice_turn_budget(
            network_rtt_ms=25.0,
            tls_handshake_ms=0.0,
            llm_ttft_ms=110.0,
            first_clause_tokens=12,
            llm_decode_tps=140.0,
        )
        self.assertTrue(local_warm.meets_sub_500ms_target)
        self.assertLess(local_warm.total_voice_to_voice_ms, 450.0)

        # Cross-ocean cold TLS (180ms RTT + 49ms TLS + 220ms TTFT) -> breaches 500ms!
        cross_ocean = compute_voice_turn_budget(
            network_rtt_ms=180.0,
            tls_handshake_ms=49.0,
            llm_ttft_ms=220.0,
            first_clause_tokens=12,
            llm_decode_tps=140.0,
        )
        self.assertFalse(cross_ocean.meets_sub_500ms_target)
        self.assertGreater(cross_ocean.total_voice_to_voice_ms, 600.0)


if __name__ == "__main__":
    unittest.main()
