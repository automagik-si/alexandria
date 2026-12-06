#!/usr/bin/env python3
"""OpenAI-compatible streaming TTS server for Apache-2.0 public models:
  - Qwen/Qwen3-TTS-12Hz-1.7B-Base (PT-BR + EN, zero-shot voice clone & streaming)
  - cloud0day3/spero-1 (Apache-2.0 EN fine-tune of Qwen3-TTS-12Hz-1.7B-Base)

Wire contract (zero protocol reinvention):
  - POST /v1/audio/speech  (model, input, voice, response_format=pcm|wav|opus|mp3, speed, stream)
  - GET  /v1/models
  - GET  /health
  - GET  /metrics          (Prometheus text; ?format=json for structured TTFA/RTF summary)

Runs with FastAPI + Uvicorn in GPU containers and falls back cleanly to Python stdlib
ThreadingHTTPServer (with chunked transfer encoding) for zero-dependency local testing.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, unquote, urlparse

DEFAULT_SAMPLE_RATE = 24000
SUPPORTED_RESPONSE_FORMATS = ("pcm", "wav", "opus", "mp3")
MAX_INPUT_CHARS = 8192
MIN_SPEED = 0.25
MAX_SPEED = 4.0
LICENSE_SCOPE_PUBLIC = "public-commercial-apache-2.0"

# Registry of Apache-2.0 public TTS models served by this adapter.
PUBLIC_APACHE2_MODELS: dict[str, dict[str, Any]] = {
    "alex-tts-qwen3": {
        "hf_repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "backend": "qwen3_tts",
        "license": "apache-2.0",
        "license_scope": LICENSE_SCOPE_PUBLIC,
        "public_commercial_eligible": True,
        "sample_rate_hz": 24000,
        "languages": ["pt-BR", "en", "es", "zh", "ja", "ko", "de", "fr", "ru", "it"],
        "default_voice": "alex-ptbr-default",
    },
    "alex-tts-spero1": {
        "hf_repo": "cloud0day3/spero-1",
        "backend": "spero1",
        "license": "apache-2.0",
        "license_scope": LICENSE_SCOPE_PUBLIC,
        "public_commercial_eligible": True,
        "sample_rate_hz": 24000,
        "languages": ["en-US"],
        "default_voice": "spero-f1",
    },
}


class SpeechRequestError(ValueError):
    """Raised when an incoming /v1/audio/speech payload fails validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SpeechRequest:
    model: str
    input_text: str
    voice: str
    response_format: str = "pcm"
    speed: float = 1.0
    stream: bool = True
    language: str = "auto"
    instructions: str | None = None
    reference_audio_id: str | None = None


@dataclass(frozen=True)
class VoiceProfile:
    voice_id: str
    language: str
    actor_consent_contract_id: str
    commercial_rights_verified: bool
    synthetic_fishaudio_origin: bool
    sample_rate_hz: int
    reference_wav_path: str | None = None
    reference_wav_sha256: str | None = None
    reference_transcript: str | None = None


def validate_voice_profile(raw: dict[str, Any]) -> VoiceProfile:
    """Enforce consent-verified human voice-actor provenance for public Alex voices."""
    required = (
        "voice_id",
        "language",
        "actor_consent_contract_id",
        "commercial_rights_verified",
        "synthetic_fishaudio_origin",
        "sample_rate_hz",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise ValueError(f"Voice profile missing required fields: {missing}")
    if raw["commercial_rights_verified"] is not True:
        raise ValueError(f"Voice profile {raw['voice_id']!r} lacks verified commercial rights")
    if raw["synthetic_fishaudio_origin"] is not False:
        raise ValueError(
            f"Voice profile {raw['voice_id']!r} violates policy: FishAudio outputs may never seed public voices"
        )
    return VoiceProfile(
        voice_id=str(raw["voice_id"]),
        language=str(raw["language"]),
        actor_consent_contract_id=str(raw["actor_consent_contract_id"]),
        commercial_rights_verified=True,
        synthetic_fishaudio_origin=False,
        sample_rate_hz=int(raw["sample_rate_hz"]),
        reference_wav_path=raw.get("reference_wav_path"),
        reference_wav_sha256=raw.get("reference_wav_sha256"),
        reference_transcript=raw.get("reference_transcript"),
    )


def load_voice_profiles(path: str | Path | None) -> dict[str, VoiceProfile]:
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    doc = json.loads(p.read_text(encoding="utf-8"))
    items = doc.get("voices", doc) if isinstance(doc, dict) else doc
    out: dict[str, VoiceProfile] = {}
    if isinstance(items, list):
        for item in items:
            vp = validate_voice_profile(item)
            out[vp.voice_id] = vp
    elif isinstance(items, dict):
        for vid, item in items.items():
            merged = dict(item)
            merged.setdefault("voice_id", vid)
            vp = validate_voice_profile(merged)
            out[vp.voice_id] = vp
    return out


def validate_speech_request(
    payload: Any,
    *,
    default_model: str = "alex-tts-qwen3",
    default_voice: str = "alex-ptbr-default",
    allowed_models: set[str] | None = None,
) -> SpeechRequest:
    """Validate an OpenAI-compatible POST /v1/audio/speech JSON payload."""
    if not isinstance(payload, dict):
        raise SpeechRequestError("JSON body must be an object", 400)

    raw_model = payload.get("model") or default_model
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise SpeechRequestError("Field 'model' must be a non-empty string", 400)
    model = raw_model.strip()
    if allowed_models is not None and model not in allowed_models:
        raise SpeechRequestError(
            f"Unsupported model {model!r}; available: {sorted(allowed_models)}",
            404,
        )

    raw_input = payload.get("input")
    if not isinstance(raw_input, str) or not raw_input.strip():
        raise SpeechRequestError("Field 'input' must be a non-empty string", 400)
    input_text = raw_input.strip()
    if len(input_text) > MAX_INPUT_CHARS:
        raise SpeechRequestError(
            f"Field 'input' exceeds max length ({MAX_INPUT_CHARS} chars)",
            400,
        )

    raw_voice = payload.get("voice") or default_voice
    if not isinstance(raw_voice, str) or not raw_voice.strip():
        raise SpeechRequestError("Field 'voice' must be a non-empty string", 400)

    raw_fmt = str(payload.get("response_format", "pcm")).strip().lower()
    if raw_fmt not in SUPPORTED_RESPONSE_FORMATS:
        raise SpeechRequestError(
            f"Unsupported response_format {raw_fmt!r}; choose from {list(SUPPORTED_RESPONSE_FORMATS)}",
            400,
        )

    raw_speed = payload.get("speed", 1.0)
    try:
        speed = float(raw_speed)
    except (TypeError, ValueError) as exc:
        raise SpeechRequestError("Field 'speed' must be numeric", 400) from exc
    if not (MIN_SPEED <= speed <= MAX_SPEED):
        raise SpeechRequestError(
            f"Field 'speed' must be between {MIN_SPEED} and {MAX_SPEED}",
            400,
        )

    stream = bool(payload.get("stream", True))
    language = str(payload.get("language", "auto")).strip() or "auto"
    instructions = payload.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise SpeechRequestError("Field 'instructions' must be a string when provided", 400)
    ref_id = payload.get("reference_audio_id")
    if ref_id is not None and not isinstance(ref_id, str):
        raise SpeechRequestError("Field 'reference_audio_id' must be a string when provided", 400)

    return SpeechRequest(
        model=model,
        input_text=input_text,
        voice=raw_voice.strip(),
        response_format=raw_fmt,
        speed=speed,
        stream=stream,
        language=language,
        instructions=instructions,
        reference_audio_id=ref_id,
    )


def build_streaming_wav_header(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    channels: int = 1,
    bits_per_sample: int = 16,
    data_size: int = 0xFFFFFFFF,
) -> bytes:
    """Build a standard 44-byte RIFF/WAVE PCM header.

    Uses 0xFFFFFFFF sentinel lengths by default for chunked streaming WAV, or exact
    byte counts when `data_size` is known ahead of time.
    """
    byte_rate = sample_rate * channels * (bits_per_sample // 8)
    block_align = channels * (bits_per_sample // 8)
    riff_size = 0xFFFFFFFF if data_size == 0xFFFFFFFF else (36 + data_size)
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM format
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )


def content_type_for_format(response_format: str) -> str:
    return {
        "pcm": "audio/pcm",
        "wav": "audio/wav",
        "opus": "audio/ogg",
        "mp3": "audio/mpeg",
    }[response_format]


def float32_to_pcm16_bytes(samples: Any) -> bytes:
    """Convert float32 waveform (-1..1) to signed 16-bit little-endian PCM bytes."""
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        clipped = np.clip(arr, -1.0, 1.0)
        return (clipped * 32767.0).astype("<i2").tobytes()
    except ImportError:
        out = bytearray()
        for val in samples:
            f = max(-1.0, min(1.0, float(val)))
            out.extend(struct.pack("<h", int(round(f * 32767.0))))
        return bytes(out)


def transcode_pcm_stream(
    pcm_chunks: Iterator[bytes],
    *,
    sample_rate: int,
    target_format: str,
) -> Iterator[bytes]:
    """Wrap raw PCM16 chunks into WAV or transcode to Opus/MP3 via ffmpeg."""
    if target_format == "pcm":
        yield from pcm_chunks
        return
    if target_format == "wav":
        yield build_streaming_wav_header(sample_rate=sample_rate)
        yield from pcm_chunks
        return

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"ffmpeg is required to encode response_format={target_format!r}; install ffmpeg or request pcm/wav"
        )
    codec_args = (
        ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg"]
        if target_format == "opus"
        else ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"]
    )
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        *codec_args,
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None

    def _writer() -> None:
        try:
            for chunk in pcm_chunks:
                if proc.poll() is not None:
                    break
                if chunk:
                    proc.stdin.write(chunk)
                    proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError):
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    writer_thread = threading.Thread(target=_writer, daemon=True)
    writer_thread.start()
    try:
        while True:
            buf = proc.stdout.read(4096)
            if not buf:
                break
            yield buf
    finally:
        # Terminate/kill ffmpeg FIRST and close pipes BEFORE joining writer_thread so
        # mid-stream barge-in cancellation unblocks stdin immediately without a 2s stall.
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
        for pipe in (proc.stdout, proc.stdin, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        writer_thread.join(timeout=2.0)


class MetricsCollector:
    """Thread-safe TTFA/RTF/request metrics with Prometheus and JSON output."""

    def __init__(self, model_id: str, license_scope: str) -> None:
        self.model_id = model_id
        self.license_scope = license_scope
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_failed = 0
        self.requests_cancelled = 0
        self.audio_seconds_total = 0.0
        self.ttfa_ms_samples: deque[float] = deque(maxlen=512)
        self.rtf_samples: deque[float] = deque(maxlen=512)
        self.warmup_completed = False
        self.warmup_ms: float | None = None

    def record_success(self, ttfa_ms: float, audio_seconds: float, total_seconds: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.audio_seconds_total += max(0.0, audio_seconds)
            self.ttfa_ms_samples.append(ttfa_ms)
            if audio_seconds > 0.0:
                self.rtf_samples.append(total_seconds / audio_seconds)

    def record_failure(self) -> None:
        with self._lock:
            self.requests_total += 1
            self.requests_failed += 1

    def record_cancel(self) -> None:
        with self._lock:
            self.requests_cancelled += 1

    @staticmethod
    def _percentile(values: list[float], pct: float) -> float | None:
        if not values:
            return None
        s = sorted(values)
        idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
        return round(s[idx], 2)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            ttfa = list(self.ttfa_ms_samples)
            rtf = list(self.rtf_samples)
            return {
                "model": self.model_id,
                "license_scope": self.license_scope,
                "warmup_completed": self.warmup_completed,
                "warmup_ms": round(self.warmup_ms, 2) if self.warmup_ms is not None else None,
                "requests_total": self.requests_total,
                "requests_failed": self.requests_failed,
                "requests_cancelled": self.requests_cancelled,
                "audio_seconds_total": round(self.audio_seconds_total, 3),
                "ttfa_ms_p50": self._percentile(ttfa, 50.0),
                "ttfa_ms_p95": self._percentile(ttfa, 95.0),
                "rtf_p50": self._percentile(rtf, 50.0),
                "rtf_p95": self._percentile(rtf, 95.0),
            }

    def render_prometheus(self) -> str:
        snap = self.snapshot()
        labels = f'model="{self.model_id}",license_scope="{self.license_scope}"'
        lines = [
            "# HELP alex_tts_requests_total Total /v1/audio/speech requests.",
            "# TYPE alex_tts_requests_total counter",
            f"alex_tts_requests_total{{{labels}}} {snap['requests_total']}",
            "# HELP alex_tts_requests_failed_total Failed /v1/audio/speech requests.",
            "# TYPE alex_tts_requests_failed_total counter",
            f"alex_tts_requests_failed_total{{{labels}}} {snap['requests_failed']}",
            "# HELP alex_tts_requests_cancelled_total Client-cancelled barge-in TTS streams.",
            "# TYPE alex_tts_requests_cancelled_total counter",
            f"alex_tts_requests_cancelled_total{{{labels}}} {snap['requests_cancelled']}",
            "# HELP alex_tts_audio_seconds_total Total synthesized audio seconds.",
            "# TYPE alex_tts_audio_seconds_total counter",
            f"alex_tts_audio_seconds_total{{{labels}}} {snap['audio_seconds_total']}",
        ]
        if snap["ttfa_ms_p50"] is not None:
            lines.extend(
                [
                    "# HELP alex_tts_ttfa_ms_p50 Rolling p50 time-to-first-audio in ms.",
                    "# TYPE alex_tts_ttfa_ms_p50 gauge",
                    f"alex_tts_ttfa_ms_p50{{{labels}}} {snap['ttfa_ms_p50']}",
                    "# HELP alex_tts_ttfa_ms_p95 Rolling p95 time-to-first-audio in ms.",
                    "# TYPE alex_tts_ttfa_ms_p95 gauge",
                    f"alex_tts_ttfa_ms_p95{{{labels}}} {snap['ttfa_ms_p95']}",
                ]
            )
        if snap["rtf_p50"] is not None:
            lines.extend(
                [
                    "# HELP alex_tts_rtf_p50 Rolling p50 real-time factor.",
                    "# TYPE alex_tts_rtf_p50 gauge",
                    f"alex_tts_rtf_p50{{{labels}}} {snap['rtf_p50']}",
                ]
            )
        return "\n".join(lines) + "\n"


class BaseTTSBackend:
    """Abstract streaming PCM16 TTS backend."""

    backend_name: str = "base"
    sample_rate: int = DEFAULT_SAMPLE_RATE

    def warmup(self) -> None:
        return None

    def validate_request(
        self,
        req: SpeechRequest,
        *,
        voice_profile: VoiceProfile | None,
    ) -> None:
        return None

    def stream_pcm16(
        self,
        req: SpeechRequest,
        *,
        voice_profile: VoiceProfile | None,
        cancel_event: threading.Event,
    ) -> Iterator[bytes]:
        raise NotImplementedError


class MockTTSBackend(BaseTTSBackend):
    """Deterministic sine-wave PCM16 streaming backend for CI and local integration tests."""

    backend_name = "mock"

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_ms: int = 80,
        chunk_delay_ms: float = 4.0,
        ttfa_delay_ms: float = 8.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_ms = max(20, int(chunk_ms))
        self.chunk_delay_ms = max(0.0, float(chunk_delay_ms))
        self.ttfa_delay_ms = max(0.0, float(ttfa_delay_ms))

    def stream_pcm16(
        self,
        req: SpeechRequest,
        *,
        voice_profile: VoiceProfile | None,
        cancel_event: threading.Event,
    ) -> Iterator[bytes]:
        if self.ttfa_delay_ms > 0:
            if cancel_event.wait(self.ttfa_delay_ms / 1000.0):
                return
        # Deterministic duration proportional to input length & speed (0.4s..4.0s).
        duration_s = max(0.4, min(4.0, (len(req.input_text) / 18.0) / req.speed))
        total_samples = int(duration_s * self.sample_rate)
        chunk_samples = max(240, int((self.chunk_ms / 1000.0) * self.sample_rate))
        digest = int(hashlib.sha256(f"{req.model}:{req.voice}".encode("utf-8")).hexdigest()[:4], 16)
        freq_hz = 220.0 + (digest % 220)

        idx = 0
        chunk_num = 0
        while idx < total_samples:
            if cancel_event.is_set():
                return
            if chunk_num > 0 and self.chunk_delay_ms > 0:
                if cancel_event.wait(self.chunk_delay_ms / 1000.0):
                    return
            end = min(total_samples, idx + chunk_samples)
            buf = bytearray((end - idx) * 2)
            for i, s in enumerate(range(idx, end)):
                val = int(round(0.2 * math.sin(2.0 * math.pi * freq_hz * (s / self.sample_rate)) * 32767.0))
                struct.pack_into("<h", buf, i * 2, val)
            yield bytes(buf)
            idx = end
            chunk_num += 1


class Qwen3TTSBackend(BaseTTSBackend):
    """Production PyTorch BF16 + FlashAttention-2 backend for Qwen/Qwen3-TTS-12Hz-1.7B-Base."""

    backend_name = "qwen3_tts"

    def __init__(
        self,
        *,
        model_path: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device_map: str = "cuda:0",
        attn_implementation: str = "flash_attention_2",
        chunk_ms: int = 80,
    ) -> None:
        self.model_path = model_path
        self.device_map = device_map
        self.attn_implementation = attn_implementation
        self.chunk_ms = chunk_ms
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self._model: Any = None
        self._prompt_cache: dict[str, Any] = {}
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            import torch  # type: ignore
            from qwen_tts import Qwen3TTSModel  # type: ignore

            self._model = Qwen3TTSModel.from_pretrained(
                self.model_path,
                device_map=self.device_map,
                dtype=torch.bfloat16,
                attn_implementation=self.attn_implementation,
            )
            return self._model

    def warmup(self) -> None:
        self._ensure_loaded()

    @staticmethod
    def _resolve_language(lang: str) -> str:
        low = lang.lower()
        mapping = {
            "auto": "Auto",
            "pt": "Portuguese",
            "pt-br": "Portuguese",
            "portuguese": "Portuguese",
            "en": "English",
            "en-us": "English",
            "english": "English",
            "es": "Spanish",
            "spanish": "Spanish",
        }
        return mapping.get(low, lang)

    def _get_or_build_clone_prompt(self, model: Any, vp: VoiceProfile) -> Any:
        cache_key = f"{vp.voice_id}:{vp.reference_wav_path}:{vp.reference_wav_sha256}"
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]
        if not vp.reference_wav_path or not vp.reference_transcript:
            return None
        prompt = model.create_voice_clone_prompt(
            ref_audio=vp.reference_wav_path,
            ref_text=vp.reference_transcript,
            x_vector_only_mode=False,
        )
        self._prompt_cache[cache_key] = prompt
        return prompt

    def _supported_speakers(self, model: Any | None = None) -> list[str]:
        m = model if model is not None else self._model
        if m is None:
            return []
        getter = getattr(m, "get_supported_speakers", None)
        if callable(getter):
            try:
                speakers = getter()
                if speakers:
                    return [str(s) for s in speakers]
            except Exception:
                return []
        return []

    def _is_base_variant(self, model: Any | None = None) -> bool:
        m = model if model is not None else self._model
        if m is not None:
            inner = getattr(m, "model", m)
            cfg = getattr(inner, "config", None) or getattr(m, "config", None)
            tts_type = getattr(cfg, "tts_model_type", None)
            if isinstance(tts_type, str):
                return tts_type.strip().lower() == "base"
            if not self._supported_speakers(m):
                return True
        low_path = self.model_path.lower()
        return low_path.endswith("-base") or "/base" in low_path or "1.7b-base" in low_path or "0.6b-base" in low_path

    @staticmethod
    def _default_ref_from_env() -> tuple[str, str]:
        ref_audio = os.environ.get("QWEN3_TTS_DEFAULT_REF_AUDIO", "").strip()
        ref_text = os.environ.get("QWEN3_TTS_DEFAULT_REF_TEXT", "").strip()
        return ref_audio, ref_text

    def validate_request(
        self,
        req: SpeechRequest,
        *,
        voice_profile: VoiceProfile | None,
    ) -> None:
        if voice_profile is not None and voice_profile.reference_wav_path and voice_profile.reference_transcript:
            return
        if self._is_base_variant():
            ref_audio, ref_text = self._default_ref_from_env()
            if not ref_audio or not ref_text:
                raise SpeechRequestError(
                    "Qwen3-TTS Base checkpoint requires a consented voice reference clip. "
                    f"Voice {req.voice!r} was not found in voices.json (ALEX_VOICES_FILE), and "
                    "QWEN3_TTS_DEFAULT_REF_AUDIO / QWEN3_TTS_DEFAULT_REF_TEXT are not configured.",
                    status_code=400,
                )

    def stream_pcm16(
        self,
        req: SpeechRequest,
        *,
        voice_profile: VoiceProfile | None,
        cancel_event: threading.Event,
    ) -> Iterator[bytes]:
        model = self._ensure_loaded()
        self.validate_request(req, voice_profile=voice_profile)
        language = self._resolve_language(req.language)
        clone_prompt = self._get_or_build_clone_prompt(model, voice_profile) if voice_profile else None

        # Prefer native streaming generator when available in qwen-tts; otherwise chunk sentence synthesis.
        if hasattr(model, "generate_voice_clone_stream") and clone_prompt is not None:
            for audio_chunk, sr in model.generate_voice_clone_stream(
                text=req.input_text,
                language=language,
                voice_clone_prompt=clone_prompt,
            ):
                if cancel_event.is_set():
                    return
                self.sample_rate = int(sr)
                yield float32_to_pcm16_bytes(audio_chunk)
            return

        if clone_prompt is not None:
            wavs, sr = model.generate_voice_clone(
                text=req.input_text,
                language=language,
                voice_clone_prompt=clone_prompt,
            )
        elif not self._is_base_variant(model) and self._supported_speakers(model):
            wavs, sr = model.generate_custom_voice(
                text=req.input_text,
                language=language,
                speaker=req.voice,
                instruct=req.instructions or "",
            )
        else:
            ref_audio, ref_text = self._default_ref_from_env()
            if not ref_audio or not ref_text:
                raise SpeechRequestError(
                    "Qwen3-TTS Base checkpoint requires a consented voice reference clip in voices.json "
                    "(ALEX_VOICES_FILE) or both QWEN3_TTS_DEFAULT_REF_AUDIO and QWEN3_TTS_DEFAULT_REF_TEXT.",
                    status_code=400,
                )
            wavs, sr = model.generate_voice_clone(
                text=req.input_text,
                language=language,
                ref_audio=ref_audio,
                ref_text=ref_text,
            )

        self.sample_rate = int(sr)
        pcm_all = float32_to_pcm16_bytes(wavs[0])
        chunk_bytes = max(960, int((self.chunk_ms / 1000.0) * self.sample_rate) * 2)
        for offset in range(0, len(pcm_all), chunk_bytes):
            if cancel_event.is_set():
                return
            yield pcm_all[offset : offset + chunk_bytes]


class Spero1Backend(BaseTTSBackend):
    """Production Apache-2.0 Triton single-graph streaming backend for cloud0day3/spero-1."""

    backend_name = "spero1"

    def __init__(
        self,
        *,
        repo_id: str = "cloud0day3/spero-1",
        base_model: str | None = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device: str = "cuda:0",
        quality: str = "fast",
    ) -> None:
        self.repo_id = repo_id
        self.base_model = base_model
        self.device = device
        self.quality = quality
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self._tts: Any = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> Any:
        if self._tts is not None:
            return self._tts
        with self._lock:
            if self._tts is not None:
                return self._tts
            from spero_tts import SperoTTS  # type: ignore

            self._tts = SperoTTS(
                self.repo_id,
                base_model=self.base_model,
                device=self.device,
                quality=self.quality,
            )
            self.sample_rate = int(self._tts.sample_rate)
            return self._tts

    def warmup(self) -> None:
        tts = self._ensure_loaded()
        for _ in tts.stream("Warmup check.", voice="spero-f1"):
            break

    def stream_pcm16(
        self,
        req: SpeechRequest,
        *,
        voice_profile: VoiceProfile | None,
        cancel_event: threading.Event,
    ) -> Iterator[bytes]:
        tts = self._ensure_loaded()
        voice = req.voice if req.voice in getattr(tts, "voices", ("spero-f1", "spero-m1")) else "spero-f1"
        for chunk_f32 in tts.stream(req.input_text, voice=voice, normalize=True, sample_rate=self.sample_rate):
            if cancel_event.is_set():
                return
            yield float32_to_pcm16_bytes(chunk_f32)


@dataclass
class PublicTTSService:
    """Core service state shared by both FastAPI and stdlib HTTP servers."""

    model_id: str
    backend: BaseTTSBackend
    voice_profiles: dict[str, VoiceProfile] = field(default_factory=dict)
    metrics: MetricsCollector = field(init=False)
    model_meta: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        if self.model_id not in PUBLIC_APACHE2_MODELS:
            raise ValueError(
                f"PublicTTSService only serves verified Apache-2.0 models {sorted(PUBLIC_APACHE2_MODELS)}; got {self.model_id!r}"
            )
        self.model_meta = dict(PUBLIC_APACHE2_MODELS[self.model_id])
        self.metrics = MetricsCollector(self.model_id, LICENSE_SCOPE_PUBLIC)

    def warmup(self) -> None:
        t0 = time.perf_counter()
        self.backend.warmup()
        self.metrics.warmup_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.warmup_completed = True

    def allowed_models(self) -> set[str]:
        return {self.model_id, self.model_meta["hf_repo"]}

    def response_headers(self, response_format: str) -> dict[str, str]:
        return {
            "Content-Type": content_type_for_format(response_format),
            "X-Alex-TTS-Model": self.model_id,
            "X-Alex-License-Scope": LICENSE_SCOPE_PUBLIC,
            "X-Alex-Commercial-Allowed": "true",
            "X-Alex-Sample-Rate": str(self.backend.sample_rate),
            "Cache-Control": "no-store",
        }

    def model_object(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "object": "model",
            "owned_by": "alexandria-open-intelligence",
            "hf_repo": self.model_meta["hf_repo"],
            "license": self.model_meta["license"],
            "license_scope": LICENSE_SCOPE_PUBLIC,
            "public_commercial_eligible": True,
            "sample_rate_hz": self.backend.sample_rate,
        }

    def models_payload(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [self.model_object()],
        }

    def get_model_payload(self, model_name: str) -> dict[str, Any] | None:
        if model_name in self.allowed_models():
            obj = self.model_object()
            obj["id"] = model_name
            return obj
        return None

    def validate_backend_request(self, req: SpeechRequest) -> None:
        vp = self.voice_profiles.get(req.reference_audio_id or req.voice)
        self.backend.validate_request(req, voice_profile=vp)

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": self.model_id,
            "hf_repo": self.model_meta["hf_repo"],
            "backend": self.backend.backend_name,
            "license": self.model_meta["license"],
            "license_scope": LICENSE_SCOPE_PUBLIC,
            "public_commercial_eligible": True,
            "warmup_completed": self.metrics.warmup_completed,
            "registered_voices": sorted(self.voice_profiles.keys()),
        }

    def stream_audio(
        self,
        req: SpeechRequest,
        cancel_event: threading.Event,
    ) -> Iterator[bytes]:
        t0 = time.perf_counter()
        first_chunk_ms: float | None = None
        pcm_bytes_total = 0
        vp = self.voice_profiles.get(req.reference_audio_id or req.voice)

        def _counting_pcm() -> Iterator[bytes]:
            nonlocal first_chunk_ms, pcm_bytes_total
            for chunk in self.backend.stream_pcm16(req, voice_profile=vp, cancel_event=cancel_event):
                if cancel_event.is_set():
                    return
                if chunk:
                    if first_chunk_ms is None:
                        first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                    pcm_bytes_total += len(chunk)
                    yield chunk

        try:
            for out_chunk in transcode_pcm_stream(
                _counting_pcm(),
                sample_rate=self.backend.sample_rate,
                target_format=req.response_format,
            ):
                if cancel_event.is_set():
                    self.metrics.record_cancel()
                    return
                yield out_chunk
            total_s = time.perf_counter() - t0
            audio_s = pcm_bytes_total / float(self.backend.sample_rate * 2)
            self.metrics.record_success(
                ttfa_ms=first_chunk_ms if first_chunk_ms is not None else total_s * 1000.0,
                audio_seconds=audio_s,
                total_seconds=total_s,
            )
        except Exception:
            if cancel_event.is_set():
                self.metrics.record_cancel()
            else:
                self.metrics.record_failure()
                raise


def create_stdlib_server(service: PublicTTSService, host: str = "127.0.0.1", port: int = 8100) -> ThreadingHTTPServer:
    """Create a stdlib ThreadingHTTPServer implementing the OpenAI /v1/audio/speech contract."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("X-Alex-License-Scope", LICENSE_SCOPE_PUBLIC)
            self.send_header("X-Alex-Commercial-Allowed", "true")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(HTTPStatus.OK, service.health_payload())
                return
            if parsed.path == "/v1/models":
                self._send_json(HTTPStatus.OK, service.models_payload())
                return
            if parsed.path.startswith("/v1/models/"):
                model_name = unquote(parsed.path[len("/v1/models/") :]).strip("/")
                found = service.get_model_payload(model_name)
                if found is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": {"message": f"Model {model_name!r} not found"}},
                    )
                    return
                self._send_json(HTTPStatus.OK, found)
                return
            if parsed.path == "/metrics":
                qs = parse_qs(parsed.query)
                if qs.get("format", [""])[0] == "json":
                    self._send_json(HTTPStatus.OK, service.metrics.snapshot())
                    return
                raw = service.metrics.render_prometheus().encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/v1/audio/speech":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                payload = json.loads(raw.decode("utf-8"))
                req = validate_speech_request(
                    payload,
                    default_model=service.model_id,
                    default_voice=service.model_meta["default_voice"],
                    allowed_models=service.allowed_models(),
                )
                service.validate_backend_request(req)
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid JSON body"}})
                return
            except SpeechRequestError as exc:
                self._send_json(exc.status_code, {"error": {"message": str(exc)}})
                return

            cancel_event = threading.Event()
            headers = service.response_headers(req.response_format)
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for chunk in service.stream_audio(req, cancel_event):
                    if not chunk:
                        continue
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_event.set()
                service.metrics.record_cancel()

    return ThreadingHTTPServer((host, port), Handler)


def create_fastapi_app(service: PublicTTSService) -> Any:
    """Create a FastAPI ASGI application for high-concurrency GPU deployment."""
    from fastapi import FastAPI, Request  # type: ignore
    from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse  # type: ignore

    app = FastAPI(title="Alexandria Public Apache-2.0 OpenAI TTS Server", version="1.0.0")

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            service.health_payload(),
            headers={"X-Alex-License-Scope": LICENSE_SCOPE_PUBLIC, "X-Alex-Commercial-Allowed": "true"},
        )

    @app.get("/v1/models")
    async def models() -> JSONResponse:
        return JSONResponse(
            service.models_payload(),
            headers={"X-Alex-License-Scope": LICENSE_SCOPE_PUBLIC, "X-Alex-Commercial-Allowed": "true"},
        )

    @app.get("/v1/models/{model_name:path}")
    async def get_model(model_name: str) -> JSONResponse:
        found = service.get_model_payload(unquote(model_name).strip("/"))
        headers = {"X-Alex-License-Scope": LICENSE_SCOPE_PUBLIC, "X-Alex-Commercial-Allowed": "true"}
        if found is None:
            return JSONResponse(
                {"error": {"message": f"Model {model_name!r} not found"}},
                status_code=404,
                headers=headers,
            )
        return JSONResponse(found, headers=headers)

    @app.get("/metrics")
    async def metrics(format: str = "prometheus") -> Any:
        if format == "json":
            return JSONResponse(service.metrics.snapshot())
        return PlainTextResponse(service.metrics.render_prometheus(), media_type="text/plain; version=0.0.4")

    @app.post("/v1/audio/speech")
    async def audio_speech(request: Request) -> Any:
        try:
            payload = await request.json()
            req = validate_speech_request(
                payload,
                default_model=service.model_id,
                default_voice=service.model_meta["default_voice"],
                allowed_models=service.allowed_models(),
            )
            service.validate_backend_request(req)
        except SpeechRequestError as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=exc.status_code)
        except Exception:
            return JSONResponse({"error": {"message": "Invalid JSON body"}}, status_code=400)

        cancel_event = threading.Event()

        def _gen() -> Iterator[bytes]:
            try:
                yield from service.stream_audio(req, cancel_event)
            finally:
                cancel_event.set()

        return StreamingResponse(
            _gen(),
            media_type=content_type_for_format(req.response_format),
            headers=service.response_headers(req.response_format),
        )

    return app


def build_backend_from_env(backend_kind: str, model_path: str) -> BaseTTSBackend:
    if backend_kind == "mock":
        return MockTTSBackend()
    if backend_kind == "spero1":
        return Spero1Backend(
            repo_id=model_path or "cloud0day3/spero-1",
            base_model=os.environ.get("SPERO_BASE_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
            device=os.environ.get("TTS_DEVICE", "cuda:0"),
            quality=os.environ.get("SPERO_QUALITY", "fast"),
        )
    if backend_kind == "qwen3_tts":
        return Qwen3TTSBackend(
            model_path=model_path or "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
            device_map=os.environ.get("TTS_DEVICE", "cuda:0"),
            attn_implementation=os.environ.get("QWEN3_ATTN_IMPL", "flash_attention_2"),
        )
    raise ValueError(f"Unsupported backend {backend_kind!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=os.environ.get("TTS_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("TTS_PORT", "8100")))
    ap.add_argument(
        "--model-id",
        default=os.environ.get("ALEX_TTS_MODEL_ID", "alex-tts-qwen3"),
        choices=sorted(PUBLIC_APACHE2_MODELS.keys()),
    )
    ap.add_argument(
        "--backend",
        default=os.environ.get("TTS_BACKEND", ""),
        help="Backend engine: qwen3_tts | spero1 | mock (defaults to model-id's native backend)",
    )
    ap.add_argument("--model-path", default=os.environ.get("TTS_MODEL_PATH", ""))
    ap.add_argument("--voices-file", default=os.environ.get("ALEX_VOICES_FILE", ""))
    ap.add_argument("--skip-warmup", action="store_true", default=os.environ.get("TTS_SKIP_WARMUP") == "1")
    ap.add_argument("--stdlib-server", action="store_true")
    args = ap.parse_args()

    meta = PUBLIC_APACHE2_MODELS[args.model_id]
    backend_kind = args.backend or meta["backend"]
    model_path = args.model_path or meta["hf_repo"]
    backend = build_backend_from_env(backend_kind, model_path)
    voices = load_voice_profiles(args.voices_file)
    service = PublicTTSService(model_id=args.model_id, backend=backend, voice_profiles=voices)
    if not args.skip_warmup:
        service.warmup()

    if not args.stdlib_server:
        try:
            import uvicorn  # type: ignore

            app = create_fastapi_app(service)
            uvicorn.run(app, host=args.host, port=args.port, log_level="info")
            return 0
        except ImportError:
            pass

    server = create_stdlib_server(service, host=args.host, port=args.port)
    print(f"Serving {service.model_id} ({backend.backend_name}) on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
