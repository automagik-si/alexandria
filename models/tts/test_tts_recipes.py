#!/usr/bin/env python3
"""Unit & in-process mock-HTTP integration tests for Alexandria's TTS adoption stack (`models/tts/`).

Verifies:
  1. License hard-gate: fishaudio/drama-3 fail-closed internal-only guard, 403 public billing rejection,
     and Apache-2.0 eligibility for Qwen3-TTS-12Hz-1.7B-Base & cloud0day3/spero-1.
  2. OpenAI `/v1/audio/speech` schema validation, streaming PCM & WAV header handling,
     TTFA/RTF/chunk jitter metrics, concurrency sweep, and barge-in cancel latency in `tts_bench.py`.
  3. Cross-spec consistency across `models/tts/tts-adoption-spec.json`,
     `cognition/voice/voice-pipeline-spec.json`, and `alex-catalog.json` (plus Honesty Charter tags).
  4. Pipecat pluggable TTS wiring in `models/qwen4/client-profiles/pipecat/pipecat_qwen4_voice.py`.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

TTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TTS_DIR.parents[1]

for extra_path in (
    TTS_DIR,
    TTS_DIR / "qwen3-tts",
    TTS_DIR / "fishaudio-drama3",
    REPO_ROOT / "models" / "qwen4" / "client-profiles" / "pipecat",
):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

import pipecat_qwen4_voice as pipecat_voice  # noqa: E402
import serve_openai_fish as fish_srv  # noqa: E402
import serve_openai_tts as pub_srv  # noqa: E402
import tts_bench  # noqa: E402


def _start_server_thread(server: Any) -> tuple[str, threading.Thread]:
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return f"http://{host}:{port}", thread


class TTSLicenseHardGateTests(unittest.TestCase):
    def test_fishaudio_guard_fails_closed_without_internal_env_or_when_public_billing_enabled(self) -> None:
        # Missing env -> MUST refuse
        with self.assertRaises(fish_srv.LicensePolicyViolation):
            fish_srv.enforce_internal_demo_license_guard({})

        # Explicit 0 -> MUST refuse
        with self.assertRaises(fish_srv.LicensePolicyViolation):
            fish_srv.enforce_internal_demo_license_guard({"ALEX_INTERNAL_DEMO_ONLY": "0"})

        # Public billing enabled alongside internal flag -> MUST refuse
        with self.assertRaises(fish_srv.LicensePolicyViolation):
            fish_srv.enforce_internal_demo_license_guard(
                {"ALEX_INTERNAL_DEMO_ONLY": "1", "ALEX_PUBLIC_BILLING": "1"}
            )

        # Public API enabled -> MUST refuse
        with self.assertRaises(fish_srv.LicensePolicyViolation):
            fish_srv.enforce_internal_demo_license_guard(
                {"ALEX_INTERNAL_DEMO_ONLY": "1", "ALEX_PUBLIC_API_ENABLED": "true"}
            )

        # Strict internal-only mode with public billing off -> allowed (State 3: Section II)
        self.assertEqual(
            fish_srv.enforce_fish_license_guard({"ALEX_INTERNAL_DEMO_ONLY": "1", "ALEX_PUBLIC_BILLING": "0"}),
            fish_srv.LICENSE_SCOPE_INTERNAL,
        )
        self.assertEqual(
            fish_srv.enforce_fish_license_guard({"ALEX_FISH_LICENSE_SCOPE": "internal-demo-non-commercial"}),
            fish_srv.LICENSE_SCOPE_INTERNAL,
        )

        # State 1: public-tts-resale-api -> ALWAYS HARD BLOCKED (Section III(c))
        with self.assertRaises(fish_srv.LicensePolicyViolation):
            fish_srv.enforce_fish_license_guard({"ALEX_FISH_LICENSE_SCOPE": "public-tts-resale-api"})
        with self.assertRaises(fish_srv.LicensePolicyViolation):
            fish_srv.enforce_fish_license_guard(
                {
                    "ALEX_FISH_LICENSE_SCOPE": "product-assistant-voice",
                    "ALEX_FISH_ANNUAL_REV_UNDER_500K": "1",
                    "ALEX_PUBLIC_TTS_RESALE": "1",
                }
            )

        # State 2: product-assistant-voice -> requires <$500K/yr attestation or commercial license ID (Section III(a)-(b) & III(c)(1))
        with self.assertRaises(fish_srv.LicensePolicyViolation):
            fish_srv.enforce_fish_license_guard({"ALEX_FISH_LICENSE_SCOPE": "product-assistant-voice"})
        self.assertEqual(
            fish_srv.enforce_fish_license_guard(
                {
                    "ALEX_FISH_LICENSE_SCOPE": "product-assistant-voice",
                    "ALEX_FISH_ANNUAL_REV_UNDER_500K": "1",
                    "ALEX_PUBLIC_TTS_RESALE": "0",
                }
            ),
            fish_srv.LICENSE_SCOPE_PRODUCT_ASSISTANT,
        )
        self.assertEqual(
            fish_srv.enforce_fish_license_guard(
                {
                    "ALEX_FISH_LICENSE_SCOPE": "product-assistant-voice",
                    "ALEX_FISH_COMMERCIAL_LICENSE_ID": "FACL-COMM-2026-001",
                }
            ),
            fish_srv.LICENSE_SCOPE_PRODUCT_ASSISTANT,
        )

    def test_fishaudio_cli_process_exits_nonzero_when_guard_violated(self) -> None:
        script = str(TTS_DIR / "fishaudio-drama3" / "serve_openai_fish.py")
        env_missing = {k: v for k, v in os.environ.items() if not k.startswith("ALEX_")}
        env_missing["PYTHONDONTWRITEBYTECODE"] = "1"
        proc1 = subprocess.run([sys.executable, script, "--backend", "mock"], env=env_missing, capture_output=True, text=True)
        self.assertNotEqual(proc1.returncode, 0)
        self.assertIn("HARD BLOCK", proc1.stdout + proc1.stderr)

        env_billed = dict(env_missing)
        env_billed["ALEX_INTERNAL_DEMO_ONLY"] = "1"
        env_billed["ALEX_PUBLIC_BILLING"] = "1"
        proc2 = subprocess.run([sys.executable, script, "--backend", "mock"], env=env_billed, capture_output=True, text=True)
        self.assertNotEqual(proc2.returncode, 0)
        self.assertIn("ALEX_PUBLIC_BILLING", proc2.stdout + proc2.stderr)

    def test_public_tts_service_rejects_fishaudio_and_unconsented_voices(self) -> None:
        with self.assertRaises(ValueError):
            pub_srv.PublicTTSService(model_id="alex-tts-fish-demo", backend=pub_srv.MockTTSBackend())

        # Valid Apache-2.0 services construct cleanly
        qwen_svc = pub_srv.PublicTTSService(model_id="alex-tts-qwen3", backend=pub_srv.MockTTSBackend())
        spero_svc = pub_srv.PublicTTSService(model_id="alex-tts-spero1", backend=pub_srv.MockTTSBackend())
        self.assertEqual(qwen_svc.model_meta["license"], "apache-2.0")
        self.assertTrue(qwen_svc.model_meta["public_commercial_eligible"])
        self.assertEqual(spero_svc.model_meta["license"], "apache-2.0")
        self.assertTrue(spero_svc.model_meta["public_commercial_eligible"])

        # Voice provenance policy blocks FishAudio synthetic outputs & unverified rights
        with self.assertRaises(ValueError):
            pub_srv.validate_voice_profile(
                {
                    "voice_id": "alex-bad-fish-clone",
                    "language": "pt-BR",
                    "actor_consent_contract_id": "none",
                    "commercial_rights_verified": True,
                    "synthetic_fishaudio_origin": True,
                    "sample_rate_hz": 24000,
                }
            )
        with self.assertRaises(ValueError):
            pub_srv.validate_voice_profile(
                {
                    "voice_id": "alex-unconsented",
                    "language": "pt-BR",
                    "actor_consent_contract_id": "pending",
                    "commercial_rights_verified": False,
                    "synthetic_fishaudio_origin": False,
                    "sample_rate_hz": 24000,
                }
            )
        good_vp = pub_srv.validate_voice_profile(
            {
                "voice_id": "alex-ptbr-consented-v1",
                "language": "pt-BR",
                "actor_consent_contract_id": "CONTRACT-VOICE-PTBR-001",
                "commercial_rights_verified": True,
                "synthetic_fishaudio_origin": False,
                "sample_rate_hz": 24000,
                "reference_transcript": "Olá, eu sou o Alex.",
            }
        )
        self.assertEqual(good_vp.voice_id, "alex-ptbr-consented-v1")


class OpenAISpeechProtocolAndBenchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pub_service = pub_srv.PublicTTSService(
            model_id="alex-tts-qwen3",
            backend=pub_srv.MockTTSBackend(chunk_ms=60, chunk_delay_ms=2.0, ttfa_delay_ms=4.0),
        )
        self.pub_service.warmup()
        self.pub_server = pub_srv.create_stdlib_server(self.pub_service, host="127.0.0.1", port=0)
        self.pub_url, _ = _start_server_thread(self.pub_server)

        self.fish_env = {"ALEX_INTERNAL_DEMO_ONLY": "1", "ALEX_PUBLIC_BILLING": "0"}
        self.fish_service = fish_srv.InternalFishTTSService(
            backend=fish_srv.MockFishBackend(chunk_ms=60, chunk_delay_ms=2.0),
            env=self.fish_env,
        )
        self.fish_server = fish_srv.create_stdlib_server(self.fish_service, host="127.0.0.1", port=0)
        self.fish_url, _ = _start_server_thread(self.fish_server)

    def tearDown(self) -> None:
        self.pub_server.shutdown()
        self.pub_server.server_close()
        self.fish_server.shutdown()
        self.fish_server.server_close()

    def test_speech_request_validation_and_wav_header_structure(self) -> None:
        with self.assertRaises(pub_srv.SpeechRequestError):
            pub_srv.validate_speech_request({"model": "alex-tts-qwen3", "input": "   "})
        with self.assertRaises(pub_srv.SpeechRequestError):
            pub_srv.validate_speech_request({"model": "alex-tts-qwen3", "input": "hi", "response_format": "flac"})
        with self.assertRaises(pub_srv.SpeechRequestError):
            pub_srv.validate_speech_request({"model": "alex-tts-qwen3", "input": "hi", "speed": 9.5})
        with self.assertRaises(pub_srv.SpeechRequestError) as ctx:
            pub_srv.validate_speech_request(
                {"model": "unknown-model", "input": "hi"},
                allowed_models={"alex-tts-qwen3"},
            )
        self.assertEqual(ctx.exception.status_code, 404)

        hdr = pub_srv.build_streaming_wav_header(sample_rate=24000, channels=1, bits_per_sample=16)
        self.assertEqual(len(hdr), 44)
        self.assertEqual(hdr[:4], b"RIFF")
        self.assertEqual(hdr[8:12], b"WAVE")
        sr = struct.unpack("<I", hdr[24:28])[0]
        self.assertEqual(sr, 24000)

    def test_public_qwen3_streaming_pcm_wav_metrics_and_tts_bench_receipt(self) -> None:
        # Run full tts_bench against local mock Qwen3-TTS server (PCM + concurrency 1,2 + barge-in)
        receipt = tts_bench.run_benchmark(
            base_url=self.pub_url,
            model="alex-tts-qwen3",
            voice="alex-ptbr-default",
            language="all",
            response_format="pcm",
            concurrencies=[1, 2],
            barge_in_runs=3,
            gpu_label="local-ci-mock",
        )
        self.assertEqual(receipt["schema_version"], "tts_bench_receipt_v1")
        self.assertEqual(receipt["honesty_status"], "mock_local_smoke")
        self.assertTrue(receipt["readiness"]["ready"])
        self.assertEqual(receipt["license_scope"], pub_srv.LICENSE_SCOPE_PUBLIC)
        self.assertEqual(receipt["commercial_allowed"], "true")

        c1 = receipt["concurrency_results"][0]
        self.assertEqual(c1["concurrency"], 1)
        self.assertEqual(c1["requests_failed"], 0)
        self.assertEqual(c1["requests_ok"], len(tts_bench.BILINGUAL_CORPUS))
        self.assertGreater(c1["ttfa_ms"]["p50"], 0.0)
        self.assertGreater(c1["total_audio_seconds"], 1.0)
        self.assertIsNotNone(c1["rtf"]["p50"])
        self.assertGreater(c1["chunk_jitter_ms"]["samples"], 0)
        self.assertIsNotNone(c1["chunk_jitter_ms"]["p95"])

        c2 = receipt["concurrency_results"][1]
        self.assertEqual(c2["concurrency"], 2)
        self.assertEqual(c2["requests_failed"], 0)

        # Barge-in cancellation probe
        self.assertEqual(receipt["barge_in"]["ok"], 3)
        self.assertIsNotNone(receipt["barge_in"]["cancel_close_ms_p95"])
        self.assertTrue(receipt["cekura_gate"]["passed"])

        # WAV streaming check (verify 44-byte RIFF header stripped cleanly by benchmark)
        wav_sample = tts_bench.measure_single_stream(
            self.pub_url,
            model="alex-tts-qwen3",
            voice="alex-ptbr-default",
            prompt=tts_bench.BILINGUAL_CORPUS[0],
            response_format="wav",
        )
        self.assertTrue(wav_sample.ok)
        self.assertGreater(wav_sample.audio_bytes, 0)
        self.assertEqual(wav_sample.audio_bytes % 2, 0)
        self.assertIsNotNone(wav_sample.audio_duration_s)

        # Verify Prometheus & JSON /metrics endpoints
        port = self.pub_server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/metrics?format=json")
            r = conn.getresponse()
            self.assertEqual(r.status, 200)
            metrics_json = json.loads(r.read().decode("utf-8"))
            self.assertGreaterEqual(metrics_json["requests_total"], len(tts_bench.BILINGUAL_CORPUS))
            self.assertTrue(metrics_json["warmup_completed"])

            conn.request("GET", "/metrics")
            r2 = conn.getresponse()
            self.assertEqual(r2.status, 200)
            prom_text = r2.read().decode("utf-8")
            self.assertIn("alex_tts_ttfa_ms_p50", prom_text)
        finally:
            conn.close()

    def test_fishaudio_internal_headers_and_403_on_public_billing_header(self) -> None:
        # Normal internal demo call succeeds and stamps non-commercial headers
        sample = tts_bench.measure_single_stream(
            self.fish_url,
            model="alex-tts-fish-demo",
            voice="speaker:0",
            prompt=tts_bench.BILINGUAL_CORPUS[0],
            response_format="wav",
        )
        self.assertTrue(sample.ok)
        self.assertEqual(sample.license_scope, fish_srv.LICENSE_SCOPE_INTERNAL)
        self.assertEqual(sample.commercial_allowed, "false")

        # Request carrying X-Alex-Public-Billing: 1 MUST be hard-blocked with 403
        port = self.fish_server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            body = json.dumps({"model": "alex-tts-fish-demo", "input": "Teste interno", "voice": "speaker:0"})
            conn.request(
                "POST",
                "/v1/audio/speech",
                body=body.encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "X-Alex-Public-Billing": "1",
                },
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 403)
            self.assertEqual(resp.getheader("X-Alex-License-Scope"), fish_srv.LICENSE_SCOPE_INTERNAL)
            self.assertEqual(resp.getheader("X-Alex-Commercial-Allowed"), "false")
            resp.read()

            # Speaker tag formatting helper
            self.assertEqual(fish_srv.format_speaker_tagged_text("Oi", "speaker:3"), "<|speaker:3|>Oi")
            self.assertEqual(fish_srv.format_speaker_tagged_text("<|speaker:1|>Oi", "speaker:3"), "<|speaker:1|>Oi")
        finally:
            conn.close()


class SpecConsistencyAndPipecatTests(unittest.TestCase):
    def test_tts_spec_aligns_with_voice_pipeline_spec_and_alex_catalog(self) -> None:
        tts_spec = json.loads((TTS_DIR / "tts-adoption-spec.json").read_text(encoding="utf-8"))
        voice_spec = json.loads((REPO_ROOT / "cognition/voice/voice-pipeline-spec.json").read_text(encoding="utf-8"))
        catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text(encoding="utf-8"))

        by_hf = {m["hf_repo"]: m for m in tts_spec["models"]}
        public_voice_models = voice_spec["stages"]["text_to_speech_public_track"]["models"]
        for hf_repo in public_voice_models:
            self.assertIn(hf_repo, by_hf)
            entry = by_hf[hf_repo]
            self.assertEqual(entry["license"], "apache-2.0")
            self.assertTrue(entry["public_commercial_eligible"])
            self.assertTrue(entry["hosted_service_allowed"])

        # Primary assistant & public TTS in voice-pipeline-spec.json MUST align with Apache-2.0 openbmb/VoxCPM2
        primary_stage = voice_spec["stages"]["text_to_speech_primary_assistant_track"]
        self.assertEqual(primary_stage["role"], "alex-tts")
        self.assertIn("alex-tts-voxcpm2", primary_stage["aliases"])
        self.assertEqual(primary_stage["models"], ["openbmb/VoxCPM2"])
        self.assertEqual(primary_stage["license"], "apache-2.0")
        self.assertEqual(primary_stage["native_sample_rate_hz"], 48000)
        self.assertTrue(primary_stage["public_tts_resale_allowed"])
        self.assertTrue(primary_stage["product_assistant_allowed"])
        self.assertEqual(primary_stage["attribution_header"], "openbmb/VoxCPM2 (Apache-2.0)")

        public_stage = voice_spec["stages"]["text_to_speech_public_track"]
        self.assertEqual(public_stage["role"], "alex-tts")
        self.assertEqual(public_stage["primary_model"], "openbmb/VoxCPM2")
        self.assertIn("openbmb/VoxCPM2", public_stage["models"])
        self.assertEqual(public_stage["native_sample_rate_hz"], 48000)

        internal_stage = voice_spec["stages"]["text_to_speech_internal_benchmark_track"]
        self.assertEqual(internal_stage["status"], "internal_benchmark_only")
        self.assertEqual(internal_stage["role"], "alex-tts-drama3")
        self.assertEqual(internal_stage["native_sample_rate_hz"], 44100)
        self.assertFalse(internal_stage["public_tts_resale_allowed"])
        self.assertEqual(internal_stage["attribution_required"], "Built with Fish Audio")

        # FishAudio Drama 3 MUST remain quarantined to internal benchmark / NC evaluation and blocked from public TTS resale!
        fish_entry = by_hf["fishaudio/drama-3"]
        self.assertEqual(fish_entry["role_priority"], "internal_benchmark_only")
        self.assertEqual(
            fish_entry["catalog_alignment"]["voice_pipeline_spec_stage"],
            "text_to_speech_internal_benchmark_track",
        )
        self.assertFalse(fish_entry["catalog_alignment"]["first_party_assistant_pipeline_enabled"])
        self.assertFalse(fish_entry["public_commercial_eligible"])
        self.assertFalse(fish_entry["hosted_service_allowed"])
        self.assertTrue(fish_entry["product_assistant_allowed"])
        self.assertEqual(fish_entry["architecture"]["sample_rate_hz"], 44100)
        self.assertEqual(fish_entry["architecture"]["supported_output_sample_rates_hz"], [44100, 24000, 16000])
        self.assertEqual(fish_entry["quant_hf_repo"], "fishaudio/drama-3-int4")

        # Qwen3-TTS and spero-1 demoted to optional Apache-2.0 fallback for standalone public TTS-as-a-Service resale only
        self.assertEqual(
            by_hf["Qwen/Qwen3-TTS-12Hz-1.7B-Base"]["role_priority"],
            "optional_apache2_fallback_public_tts_resale_only",
        )
        self.assertEqual(
            by_hf["cloud0day3/spero-1"]["role_priority"],
            "optional_apache2_fallback_public_tts_resale_only",
        )

        # Live public Apache-2.0 primary: openbmb/VoxCPM2 (48,000 Hz, pinned SHA, commercial-ready)
        self.assertEqual(tts_spec["wire_contract"]["request_fields"]["primary_native_sample_rate_hz"], 48000)
        self.assertIn(48000, tts_spec["wire_contract"]["request_fields"]["supported_output_sample_rates_hz"])
        vox_entry = by_hf["openbmb/VoxCPM2"]
        self.assertEqual(vox_entry["alex_model_id"], "alex-tts")
        self.assertEqual(vox_entry["role_priority"], "primary_public_apache2_tts")
        self.assertEqual(vox_entry["hf_revision"], "7936080b41163874f38610f46f438e2c0757f9fd")
        self.assertEqual(vox_entry["license"], "apache-2.0")
        self.assertTrue(vox_entry["public_commercial_eligible"])
        self.assertTrue(vox_entry["hosted_service_allowed"])
        self.assertEqual(vox_entry["architecture"]["sample_rate_hz"], 48000)
        self.assertEqual(vox_entry["attribution_header"], "openbmb/VoxCPM2 (Apache-2.0)")

        public_catalog_repos = {m.get("weights", {}).get("repo") for m in catalog["public_roster"]}
        self.assertIn("openbmb/VoxCPM2", public_catalog_repos)
        self.assertNotIn("fishaudio/drama-3", public_catalog_repos)
        self.assertNotIn("fishaudio/drama-3-int4", public_catalog_repos)

        internal_catalog_repos = {m.get("weights", {}).get("repo") for m in catalog["internal_only_roster"]}
        self.assertIn("fishaudio/drama-3", internal_catalog_repos)

        # Honesty Charter: live_verified requires real GPU receipt fields; all unmeasured profiles must remain projected_unmeasured
        for model in tts_spec["models"]:
            for gpu, prof in model["vram_profiles"].items():
                if model["hf_repo"] == "fishaudio/drama-3" and gpu == "rtx_5090_32gb":
                    self.assertEqual(prof["status"], "live_verified")
                    self.assertEqual(prof["docker_image"], "hongccc/sglang-omni:dev")
                    self.assertEqual(prof["peak_vram_mib"], 29913)
                    self.assertEqual(prof["plain_streaming_44100hz"]["c1"]["ttfa_p50_ms"], 40.7)
                    self.assertEqual(prof["cloned_ptbr_en_radix_cached_44100hz"]["c1"]["ttfa_p50_ms"], 52.1)
                    self.assertEqual(prof["barge_in_cancel_ms"]["p95"], 0.19)
                    self.assertTrue(prof["receipt_url"].startswith("https://"))
                elif model["hf_repo"] == "openbmb/VoxCPM2" and gpu == "rtx_3090_24gb":
                    self.assertEqual(prof["status"], "live_verified")
                    self.assertEqual(prof["vram_gib"], 5.31)
                    self.assertEqual(prof["vram_mib"], 5437)
                    self.assertEqual(round(prof["vram_mib"] / 1024.0, 2), prof["vram_gib"])
                    self.assertEqual(prof["local_rtf_c1_min"], 0.472)
                    self.assertEqual(prof["local_rtf_c1_max"], 0.48)
                    self.assertEqual(prof["sample_rate_hz"], 48000)
                    self.assertTrue(prof["receipt_url"].startswith("https://"))
                elif model["hf_repo"] == "openbmb/VoxCPM2" and gpu == "rtx_pro_6000_96gb":
                    self.assertEqual(prof["status"], "live_verified")
                    self.assertEqual(prof["vram_gb"], 6.18)
                    self.assertEqual(prof["local_rtf_c1"], 0.294)
                    self.assertTrue(prof["receipt_url"].startswith("https://"))
                else:
                    self.assertIn(
                        prof["status"],
                        ("projected_unmeasured", "unsupported_insufficient_vram"),
                        f"Unmeasured GPU profile {model['alex_model_id']}/{gpu} missing honesty tag",
                    )
            recipe_dir = REPO_ROOT / model["serving_stack"]["recipe_dir"]
            if "env_profile" in model["serving_stack"]:
                self.assertTrue((recipe_dir / "Dockerfile").is_file())
                self.assertTrue((recipe_dir / "docker-compose.yml").is_file())
                self.assertTrue((REPO_ROOT / model["serving_stack"]["env_profile"]).is_file())
            else:
                self.assertTrue((REPO_ROOT / model["serving_stack"]["recipe_card"]).is_file())

    def test_pipecat_pluggable_tts_wiring_and_fail_closed_fishaudio_guard(self) -> None:
        # Primary default: Apache-2.0 openbmb/VoxCPM2 (`alex-tts` & alias `alex-tts-voxcpm2`, 48000 Hz native)
        default_cfg = pipecat_voice.build_alex_tts_config(env={})
        self.assertEqual(default_cfg["model"], "alex-tts")
        self.assertEqual(default_cfg["license"], "apache-2.0")
        self.assertEqual(default_cfg["native_sample_rate"], 48000)
        self.assertEqual(default_cfg["sample_rate"], 48000)
        self.assertEqual(default_cfg["base_url"], "https://llm.automagik.si/v1")
        self.assertEqual(default_cfg["attribution"], "openbmb/VoxCPM2 (Apache-2.0)")
        self.assertTrue(default_cfg["public_commercial_eligible"])
        self.assertTrue(default_cfg["public_tts_resale_allowed"])
        self.assertTrue(default_cfg["product_assistant_allowed"])

        vox_alias_cfg = pipecat_voice.build_alex_tts_config(
            model="alex-tts-voxcpm2",
            sample_rate=24000,
            env={},
        )
        self.assertEqual(vox_alias_cfg["model"], "alex-tts-voxcpm2")
        self.assertEqual(vox_alias_cfg["license"], "apache-2.0")
        self.assertEqual(vox_alias_cfg["native_sample_rate"], 48000)
        self.assertEqual(vox_alias_cfg["sample_rate"], 24000)
        self.assertTrue(vox_alias_cfg["public_commercial_eligible"])
        self.assertTrue(vox_alias_cfg["product_assistant_allowed"])

        qwen_cfg = pipecat_voice.build_alex_tts_config(
            model="alex-tts-qwen3",
            base_url="http://127.0.0.1:8100/v1",
            env={},
        )
        self.assertEqual(qwen_cfg["model"], "alex-tts-qwen3")
        self.assertEqual(qwen_cfg["license"], "apache-2.0")
        self.assertTrue(qwen_cfg["public_commercial_eligible"])
        self.assertEqual(qwen_cfg["sample_rate"], 24000)

        spero_cfg = pipecat_voice.build_alex_tts_config(
            model="alex-tts-spero1",
            base_url="http://127.0.0.1:8101/v1",
            env={},
        )
        self.assertEqual(spero_cfg["model"], "alex-tts-spero1")
        self.assertEqual(spero_cfg["voice"], "spero-f1")
        self.assertTrue(spero_cfg["public_commercial_eligible"])

        # Internal benchmark / FACL v1.0 gated model: alex-tts-drama3 requires explicit opt-in & blocks public resale
        with self.assertRaises(PermissionError):
            pipecat_voice.build_alex_tts_config(model="alex-tts-drama3", env={})
        with self.assertRaises(PermissionError):
            pipecat_voice.build_alex_tts_config(
                model="alex-tts-drama3",
                env={
                    "ALEX_FISH_LICENSE_SCOPE": "product-assistant-voice",
                    "ALEX_FISH_ANNUAL_REV_UNDER_500K": "1",
                    "ALEX_PUBLIC_TTS_RESALE": "1",
                },
            )
        drama_cfg = pipecat_voice.build_alex_tts_config(
            model="alex-tts-drama3",
            env={
                "ALEX_FISH_LICENSE_SCOPE": "product-assistant-voice",
                "ALEX_FISH_ANNUAL_REV_UNDER_500K": "1",
            },
        )
        self.assertEqual(drama_cfg["model"], "alex-tts-drama3")
        self.assertEqual(drama_cfg["native_sample_rate"], 44100)
        self.assertEqual(drama_cfg["sample_rate"], 24000)
        self.assertTrue(drama_cfg["product_assistant_allowed"])
        self.assertFalse(drama_cfg["public_tts_resale_allowed"])
        self.assertEqual(drama_cfg["attribution"], "Built with Fish Audio")

        # FishAudio internal demo fails closed unless BOTH allow_internal_demo=True AND ALEX_INTERNAL_DEMO_ONLY=1
        with self.assertRaises(PermissionError):
            pipecat_voice.build_alex_tts_config(model="alex-tts-fish-demo", env={})
        with self.assertRaises(PermissionError):
            pipecat_voice.build_alex_tts_config(
                model="alex-tts-fish-demo",
                allow_internal_demo=True,
                env={},
            )
        with self.assertRaises(PermissionError):
            pipecat_voice.build_alex_tts_config(
                model="alex-tts-fish-demo",
                allow_internal_demo=True,
                env={"ALEX_INTERNAL_DEMO_ONLY": "1", "ALEX_PUBLIC_BILLING": "1"},
            )
        fish_cfg = pipecat_voice.build_alex_tts_config(
            model="alex-tts-fish-demo",
            allow_internal_demo=True,
            env={"ALEX_INTERNAL_DEMO_ONLY": "1", "ALEX_PUBLIC_BILLING": "0"},
        )
        self.assertFalse(fish_cfg["public_commercial_eligible"])
        self.assertEqual(fish_cfg["model"], "alex-tts-fish-demo")

    def test_bilingual_corpus_covers_ptbr_currency_acronyms_and_en(self) -> None:
        pt_prompts = tts_bench.select_corpus("pt-BR")
        en_prompts = tts_bench.select_corpus("en")
        self.assertGreaterEqual(len(pt_prompts), 4)
        self.assertGreaterEqual(len(en_prompts), 4)
        joined_pt = " ".join(p["text"] for p in pt_prompts)
        self.assertIn("R$ 10,50", joined_pt)
        self.assertIn("PIX", joined_pt)
        self.assertIn("CPF", joined_pt)

    def test_dockerfiles_and_compose_match_verified_blackwell_stacks(self) -> None:
        qwen_df = (TTS_DIR / "qwen3-tts/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("cuda12.8", qwen_df, "qwen3-tts/Dockerfile must target CUDA 12.8+ for Blackwell SM120")
        self.assertIn("-devel", qwen_df, "qwen3-tts/Dockerfile must use -devel image with nvcc/headers")
        self.assertNotIn("cuda12.4", qwen_df)

        fish_df = (TTS_DIR / "fishaudio-drama3/Dockerfile").read_text(encoding="utf-8")
        self.assertIn("FROM hongccc/sglang-omni:dev", fish_df)
        self.assertIn('PATH="/opt/sglang/bin:/usr/local/bin:${PATH}"', fish_df)
        self.assertIn('uv pip install --python /opt/sglang/bin/python3 --prerelease=allow -e ".[fishaudio]"', fish_df)
        self.assertIn("/opt/sglang/bin/sgl-omni", fish_df)
        self.assertIn("ffmpeg", fish_df.split("AS openai-guard-gateway", 1)[1])
        self.assertIn("ALEX_FISH_LICENSE_SCOPE=product-assistant-voice", fish_df)
        self.assertNotIn("cuda12.8", fish_df)

        fish_compose = (TTS_DIR / "fishaudio-drama3/docker-compose.yml").read_text(encoding="utf-8")
        for required_flag in (
            "--preprocessing.total_reserve_bytes",
            "--preprocessing.factory.reference_encode_graph_max_seconds",
            "--tts_engine.gpu_memory_fraction",
            "--tts_engine.factory.max_running_requests",
            "--tts_engine.factory.max_new_tokens",
            "--vocoder.gpu_memory_fraction",
            "--vocoder.factory.stream_slot_count",
            "--vocoder.factory.non_streaming_cuda_graph_max_frames",
            "/root/.triton",
            "/root/.cache",
        ):
            self.assertIn(required_flag, fish_compose, f"docker-compose.yml missing verified 32GB flag/cache: {required_flag}")

        env_text = (TTS_DIR / "qwen3-tts/.env.qwen3-tts-1.7b-pt-en.example").read_text(encoding="utf-8")
        self.assertIn("INSTALL_FLASH_ATTN=0", env_text)
        self.assertIn("QWEN3_ATTN_IMPL=sdpa", env_text)
        self.assertIn("QWEN3_TTS_DEFAULT_REF_AUDIO=", env_text)
        self.assertIn("QWEN3_TTS_DEFAULT_REF_TEXT=", env_text)

    def test_qwen3_base_checkpoint_never_calls_custom_voice_and_fails_cleanly_without_voices(self) -> None:
        clone_calls: list[dict[str, Any]] = []

        class FakeBaseQwen3Model:
            config = types.SimpleNamespace(tts_model_type="base")

            def get_supported_speakers(self) -> list[str]:
                return []

            def generate_custom_voice(self, **kwargs: Any) -> Any:
                raise AssertionError("generate_custom_voice must NEVER be called on a -Base checkpoint")

            def generate_voice_clone(self, **kwargs: Any) -> tuple[list[list[float]], int]:
                clone_calls.append(kwargs)
                return ([[0.0, 0.1, -0.1, 0.0] * 240], 24000)

        backend = pub_srv.Qwen3TTSBackend(model_path="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        backend._model = FakeBaseQwen3Model()
        service = pub_srv.PublicTTSService(model_id="alex-tts-qwen3", backend=backend, voice_profiles={})
        server = pub_srv.create_stdlib_server(service, host="127.0.0.1", port=0)
        _, port = server.server_address[:2]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps(
                {"model": "alex-tts-qwen3", "input": "Teste sem voices.json", "voice": "alex-ptbr-default"}
            ).encode("utf-8")

            # 1) Without voices.json or QWEN3_TTS_DEFAULT_REF_AUDIO -> clean HTTP 400 JSON (no KeyError!)
            with mock.patch.dict(os.environ, {"QWEN3_TTS_DEFAULT_REF_AUDIO": "", "QWEN3_TTS_DEFAULT_REF_TEXT": ""}):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("POST", "/v1/audio/speech", body=body, headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    err_doc = json.loads(resp.read().decode("utf-8"))
                finally:
                    conn.close()
                self.assertEqual(resp.status, 400)
                msg = err_doc["error"]["message"]
                self.assertIn("voices.json", msg)
                self.assertIn("QWEN3_TTS_DEFAULT_REF_AUDIO", msg)

            # 2) With QWEN3_TTS_DEFAULT_REF_AUDIO + TEXT -> cleanly routes to generate_voice_clone
            with mock.patch.dict(
                os.environ,
                {
                    "QWEN3_TTS_DEFAULT_REF_AUDIO": "/voices/default.wav",
                    "QWEN3_TTS_DEFAULT_REF_TEXT": "Olá, esta é a voz de referência.",
                },
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("POST", "/v1/audio/speech", body=body, headers={"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    audio_bytes = resp.read()
                finally:
                    conn.close()
                self.assertEqual(resp.status, 200)
                self.assertGreater(len(audio_bytes), 0)
                self.assertEqual(len(clone_calls), 1)
                self.assertEqual(clone_calls[0]["ref_audio"], "/voices/default.wav")
        finally:
            server.shutdown()
            server.server_close()

    def test_get_single_model_endpoint_200_and_404_on_both_servers(self) -> None:
        pub_service = pub_srv.PublicTTSService(model_id="alex-tts-qwen3", backend=pub_srv.MockTTSBackend())
        pub_server = pub_srv.create_stdlib_server(pub_service, host="127.0.0.1", port=0)
        _, pub_port = pub_server.server_address[:2]
        threading.Thread(target=pub_server.serve_forever, daemon=True).start()

        fish_env = {"ALEX_INTERNAL_DEMO_ONLY": "1", "ALEX_PUBLIC_BILLING": "0"}
        fish_service = fish_srv.InternalFishTTSService(backend=fish_srv.MockFishBackend(), env=fish_env)
        fish_server = fish_srv.create_stdlib_server(fish_service, host="127.0.0.1", port=0)
        _, fish_port = fish_server.server_address[:2]
        threading.Thread(target=fish_server.serve_forever, daemon=True).start()

        try:
            for port, ok_paths, expected_scope in (
                (
                    pub_port,
                    ("/v1/models/alex-tts-qwen3", "/v1/models/Qwen%2FQwen3-TTS-12Hz-1.7B-Base"),
                    pub_srv.LICENSE_SCOPE_PUBLIC,
                ),
                (
                    fish_port,
                    ("/v1/models/alex-tts-fish-demo", "/v1/models/fishaudio%2Fdrama-3-int4"),
                    fish_srv.LICENSE_SCOPE_INTERNAL,
                ),
            ):
                for path in ok_paths:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    try:
                        conn.request("GET", path)
                        resp = conn.getresponse()
                        doc = json.loads(resp.read().decode("utf-8"))
                    finally:
                        conn.close()
                    self.assertEqual(resp.status, 200, f"Expected 200 for {path}")
                    self.assertEqual(doc["object"], "model")
                    self.assertEqual(resp.getheader("X-Alex-License-Scope"), expected_scope)

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/v1/models/does-not-exist-999")
                    resp = conn.getresponse()
                    err = json.loads(resp.read().decode("utf-8"))
                finally:
                    conn.close()
                self.assertEqual(resp.status, 404)
                self.assertIn("error", err)
                self.assertEqual(resp.getheader("X-Alex-License-Scope"), expected_scope)
        finally:
            pub_server.shutdown()
            pub_server.server_close()
            fish_server.shutdown()
            fish_server.server_close()

    def test_transcode_pcm_stream_terminates_ffmpeg_before_joining_writer_on_barge_in(self) -> None:
        terminated = threading.Event()
        events: list[str] = []

        class BlockingStdin:
            def write(self, data: bytes) -> int:
                # Simulates a full OS pipe that blocks until ffmpeg is terminated!
                terminated.wait(timeout=3.0)
                raise BrokenPipeError("ffmpeg terminated")

            def flush(self) -> None:
                return None

            def close(self) -> None:
                events.append("stdin_closed")

        class FakeStdout:
            def __init__(self) -> None:
                self._sent = False

            def read(self, n: int) -> bytes:
                if not self._sent:
                    self._sent = True
                    return b"OggS-fake-opus-frame"
                return b""

            def close(self) -> None:
                return None

        class FakeStderr:
            def close(self) -> None:
                return None

        class FakePopen:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                self.stdin = BlockingStdin()
                self.stdout = FakeStdout()
                self.stderr = FakeStderr()
                self._rc: int | None = None

            def poll(self) -> int | None:
                return self._rc

            def terminate(self) -> None:
                events.append("proc_terminated")
                self._rc = -15
                terminated.set()

            def kill(self) -> None:
                self.terminate()

            def wait(self, timeout: float | None = None) -> int:
                return self._rc or 0

        def infinite_pcm() -> Any:
            while True:
                yield b"\x00\x00" * 480

        with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"), mock.patch(
            "subprocess.Popen", side_effect=FakePopen
        ):
            gen = pub_srv.transcode_pcm_stream(infinite_pcm(), sample_rate=24000, target_format="opus")
            first = next(gen)
            self.assertEqual(first, b"OggS-fake-opus-frame")
            t0 = time.perf_counter()
            gen.close()
            close_elapsed_s = time.perf_counter() - t0

        self.assertIn("proc_terminated", events)
        # Must unblock immediately rather than stalling for writer_thread.join(timeout=2.0)
        self.assertLess(close_elapsed_s, 0.5)

    def test_tts_bench_normalizes_v1_base_url_and_marks_failed_probes_honestly(self) -> None:
        for raw in (
            "http://127.0.0.1:8100",
            "http://127.0.0.1:8100/",
            "http://127.0.0.1:8100/v1",
            "http://127.0.0.1:8100/v1/",
        ):
            self.assertEqual(tts_bench.normalize_base_url(raw), "http://127.0.0.1:8100")

        # Live test against local mock server using a `/v1/` suffixed base URL (must NOT hit /v1/v1/...)
        svc = pub_srv.PublicTTSService(
            model_id="alex-tts-qwen3",
            backend=pub_srv.MockTTSBackend(chunk_ms=60, chunk_delay_ms=1.0, ttfa_delay_ms=2.0),
        )
        srv = pub_srv.create_stdlib_server(svc, host="127.0.0.1", port=0)
        base_url, _ = _start_server_thread(srv)
        try:
            url_with_v1 = f"{base_url}/v1/"
            readiness = tts_bench.probe_readiness(url_with_v1)
            self.assertTrue(readiness["ready"])
            sample = tts_bench.measure_single_stream(
                url_with_v1,
                model="alex-tts-qwen3",
                voice="alex-ptbr-default",
                prompt=tts_bench.BILINGUAL_CORPUS[0],
            )
            self.assertTrue(sample.ok)
            self.assertEqual(sample.status_code, 200)
        finally:
            srv.shutdown()
            srv.server_close()

        # Failed / unreachable probe MUST NEVER claim measured_live_endpoint
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]

        failed_receipt = tts_bench.run_benchmark(
            base_url=f"http://127.0.0.1:{closed_port}/v1",
            model="alex-tts-qwen3",
            language="en",
            concurrencies=[1],
            barge_in_runs=1,
        )
        self.assertFalse(failed_receipt["readiness"]["ready"])
        self.assertEqual(failed_receipt["honesty_status"], "live_probe_failed")
        self.assertNotEqual(failed_receipt["honesty_status"], "measured_live_endpoint")

    def test_drama3_product_assistant_scope_44100hz_resample_and_vq_codes(self) -> None:
        assistant_env = {
            "ALEX_FISH_LICENSE_SCOPE": "product-assistant-voice",
            "ALEX_FISH_ANNUAL_REV_UNDER_500K": "1",
            "ALEX_PUBLIC_TTS_RESALE": "0",
        }
        registry = {
            "alex-ptbr": fish_srv.FishVoiceReference(
                voice_id="alex-ptbr",
                speaker_id=2,
                vq_codes=[[10, 20, 30], [40, 50, 60]],
                reference_text="Olá, eu sou o Alex.",
                consent_verified=True,
                consent_contract_id="CONSENT-PTBR-001",
            )
        }
        svc = fish_srv.FishDrama3TTSService(
            backend=fish_srv.MockFishBackend(sample_rate=44100, chunk_ms=40, chunk_delay_ms=1.0),
            model_id="alex-tts-drama3",
            hf_repo="fishaudio/drama-3-int4",
            default_sample_rate=44100,
            env=assistant_env,
            voice_registry=registry,
        )
        srv = fish_srv.create_stdlib_server(svc, host="127.0.0.1", port=0)
        base_url, _ = _start_server_thread(srv)
        port = srv.server_address[1]
        try:
            # 1) Native 44100 Hz WAV + attribution & product-assistant-voice headers
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            body = json.dumps(
                {
                    "model": "alex-tts-drama3",
                    "input": "Olá! Este é o Alex falando em 44.1 kHz nativo.",
                    "voice": "alex-ptbr",
                    "response_format": "wav",
                }
            ).encode("utf-8")
            conn.request("POST", "/v1/audio/speech", body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("X-Alex-License-Scope"), "product-assistant-voice")
            self.assertEqual(resp.getheader("X-Alex-Hosted-Service-Allowed"), "false")
            self.assertEqual(resp.getheader("X-Alex-Product-Assistant-Allowed"), "true")
            self.assertEqual(resp.getheader("X-Alex-Attribution"), "Built with Fish Audio")
            self.assertEqual(resp.getheader("X-Alex-Native-Sample-Rate"), "44100")
            self.assertEqual(resp.getheader("X-Alex-Sample-Rate"), "44100")
            self.assertEqual(resp.getheader("X-Alex-VQ-Codes-Used"), "true")
            wav_native = resp.read()
            conn.close()
            self.assertEqual(struct.unpack("<I", wav_native[24:28])[0], 44100)

            # 2) Optional streaming resample to 24000 Hz (Pipecat) & 16000 Hz (telephony)
            for target_sr in (24000, 16000):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                req_body = json.dumps(
                    {
                        "model": "alex-tts-drama3",
                        "input": "Testing streaming resample for Pipecat and telephony.",
                        "voice": "speaker:0",
                        "response_format": "wav",
                        "sample_rate": target_sr,
                        "vq_codes": [[1, 2, 3], [4, 5, 6]],
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/audio/speech", body=req_body, headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                self.assertEqual(r.getheader("X-Alex-Sample-Rate"), str(target_sr))
                self.assertEqual(r.getheader("X-Alex-Native-Sample-Rate"), "44100")
                self.assertEqual(r.getheader("X-Alex-VQ-Codes-Used"), "true")
                wav_rs = r.read()
                conn.close()
                self.assertEqual(struct.unpack("<I", wav_rs[24:28])[0], target_sr)
                # Resampled audio length scales proportionally (~target_sr / 44100)
                ratio = (len(wav_rs) - 44) / float(len(wav_native) - 44)
                expected_ratio = target_sr / 44100.0
                self.assertGreater(ratio, expected_ratio * 0.65)
                self.assertLess(ratio, expected_ratio * 1.45)

            # 3) Standalone third-party public TTS resale scope MUST STILL RETURN 403 even on product-assistant-voice server!
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(
                "POST",
                "/v1/audio/speech",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Alex-TTS-Scope": "public-tts-resale-api",
                },
            )
            blocked = conn.getresponse()
            self.assertEqual(blocked.status, 403)
            blocked.read()
            conn.close()

            # 4) Verify SGLang-Omni v0.2.0 payload builder matches POST /v1/audio/speech schema (NO top-level vq_codes!)
            parsed_req = fish_srv.validate_fish_speech_request(
                {"model": "alex-tts-drama3", "input": "Oi Alex", "voice": "alex-ptbr", "sample_rate": 24000},
                voice_registry=registry,
            )
            sg_payload = fish_srv.build_sglang_omni_payload(parsed_req)
            self.assertEqual(sg_payload["input"], "<|speaker:2|>Oi Alex")
            self.assertEqual(sg_payload["response_format"], "pcm")
            self.assertTrue(sg_payload["stream"])
            self.assertNotIn("text", sg_payload)
            self.assertNotIn("format", sg_payload)
            self.assertNotIn("streaming", sg_payload)
            self.assertNotIn("vq_codes", sg_payload)
            self.assertEqual(sg_payload["references"][0]["vq_codes"], [[10, 20, 30], [40, 50, 60]])
            self.assertEqual(sg_payload["references"][0]["text"], "Olá, eu sou o Alex.")

            # 5) Verify SGLangOmniFishBackend posts to POST /v1/audio/speech (NOT /v1/tts!)
            seen_req: dict[str, Any] = {}

            class FakeUpstreamResp:
                def __init__(self) -> None:
                    self._chunks = [b"\x01\x00" * 64, b""]

                def read(self, n: int = 4096) -> bytes:
                    return self._chunks.pop(0) if self._chunks else b""

                def __enter__(self) -> FakeUpstreamResp:
                    return self

                def __exit__(self, *args: Any) -> None:
                    return None

            def fake_urlopen(http_req: Any, timeout: float = 60.0) -> FakeUpstreamResp:
                seen_req["url"] = http_req.full_url
                seen_req["method"] = http_req.get_method()
                seen_req["body"] = json.loads(http_req.data.decode("utf-8"))
                return FakeUpstreamResp()

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                upstream_backend = fish_srv.SGLangOmniFishBackend("http://127.0.0.1:8000")
                chunks = list(upstream_backend.stream_pcm16_native(parsed_req, threading.Event()))
            self.assertEqual(seen_req["url"], "http://127.0.0.1:8000/v1/audio/speech")
            self.assertEqual(seen_req["method"], "POST")
            self.assertEqual(seen_req["body"]["input"], "<|speaker:2|>Oi Alex")
            self.assertNotIn("vq_codes", seen_req["body"])
            self.assertEqual(len(chunks), 1)

            # 6) Premature HTTP 200 guard: missing ffmpeg returns clean 503 JSON, unreachable upstream returns 502 JSON!
            with mock.patch("shutil.which", return_value=None):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                opus_body = json.dumps(
                    {"model": "alex-tts-drama3", "input": "Teste opus", "voice": "speaker:0", "response_format": "opus"}
                ).encode("utf-8")
                conn.request("POST", "/v1/audio/speech", body=opus_body, headers={"Content-Type": "application/json"})
                err_resp = conn.getresponse()
                err_json = json.loads(err_resp.read().decode("utf-8"))
                conn.close()
                self.assertEqual(err_resp.status, 503)
                self.assertIn("ffmpeg", err_json["error"]["message"])

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                dead_port = s.getsockname()[1]
            dead_svc = fish_srv.FishDrama3TTSService(
                backend=fish_srv.SGLangOmniFishBackend(f"http://127.0.0.1:{dead_port}", timeout_s=2.0),
                env=assistant_env,
            )
            dead_srv = fish_srv.create_stdlib_server(dead_svc, host="127.0.0.1", port=0)
            _, dead_srv_port = dead_srv.server_address[:2]
            threading.Thread(target=dead_srv.serve_forever, daemon=True).start()
            try:
                for fmt in ("pcm", "wav"):
                    conn = http.client.HTTPConnection("127.0.0.1", dead_srv_port, timeout=5)
                    req_b = json.dumps(
                        {"model": "alex-tts-drama3", "input": "Teste upstream offline", "response_format": fmt}
                    ).encode("utf-8")
                    conn.request("POST", "/v1/audio/speech", body=req_b, headers={"Content-Type": "application/json"})
                    r502 = conn.getresponse()
                    b502 = json.loads(r502.read().decode("utf-8"))
                    conn.close()
                    self.assertEqual(r502.status, 502, f"Expected clean 502 JSON for format={fmt}")
                    self.assertIn("error", b502)
            finally:
                dead_srv.shutdown()
                dead_srv.server_close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
