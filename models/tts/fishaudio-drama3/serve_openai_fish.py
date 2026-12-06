#!/usr/bin/env python3
"""Fail-closed internal-demo-only OpenAI /v1/audio/speech adapter for FishAudio Drama 3
(`fishaudio/drama-3` & `fishaudio/drama-3-int4`).

HARD LICENSE GUARD (VERIFIED 2026-12-06 against Fish Audio Community License Agreement v1.0):
  - Section III(c) prohibits ANY Hosted Service (third-party API/SDK/model hosting) regardless
    of revenue without a separate written commercial license from Fish Audio.
  - This server REFUSES TO START unless ALEX_INTERNAL_DEMO_ONLY=1 AND ALEX_PUBLIC_BILLING!=1
    (and ALEX_PUBLIC_API_ENABLED!=1).
  - Every HTTP response emits:
      X-Alex-License-Scope: internal-demo-non-commercial
      X-Alex-Commercial-Allowed: false
      X-Alex-License-Name: fish-audio-research-license
  - Any request carrying public billing headers (X-Alex-Public-Billing: 1) is rejected with 403.
  - NEVER use FishAudio outputs to generate training datasets for public Alex voices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator, Mapping
from urllib.parse import parse_qs, unquote, urlparse

DEFAULT_SAMPLE_RATE = 24000
SUPPORTED_RESPONSE_FORMATS = ("pcm", "wav", "opus", "mp3")
MAX_INPUT_CHARS = 8192
MIN_SPEED = 0.25
MAX_SPEED = 4.0

LICENSE_SCOPE_INTERNAL = "internal-demo-non-commercial"
LICENSE_NAME_FISHAUDIO = "fish-audio-research-license"

ALLOWED_INTERNAL_MODEL_IDS = {
    "alex-tts-fish-demo",
    "alex-tts-pt",
    "alex-tts-en",
    "fishaudio/drama-3",
    "fishaudio/drama-3-int4",
}

TRUTHY_VALUES = {"1", "true", "yes", "on", "enabled"}


class LicensePolicyViolation(RuntimeError):
    """Raised when internal-demo-only license boundaries are violated."""


class FishSpeechRequestError(ValueError):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_truthy(val: str | None) -> bool:
    return (val or "").strip().lower() in TRUTHY_VALUES


def enforce_internal_demo_license_guard(env: Mapping[str, str] | None = None) -> None:
    """Fail-closed guard preventing FishAudio Drama 3 from ever running in public billing mode."""
    source = os.environ if env is None else env
    if _is_truthy(source.get("ALEX_PUBLIC_BILLING")):
        raise LicensePolicyViolation(
            "HARD BLOCK: ALEX_PUBLIC_BILLING is enabled. fishaudio/drama-3 and fishaudio/drama-3-int4 "
            "are prohibited from public billing and Hosted Services under Fish Audio Community License v1.0 Section III(c)."
        )
    if _is_truthy(source.get("ALEX_PUBLIC_API_ENABLED")):
        raise LicensePolicyViolation(
            "HARD BLOCK: ALEX_PUBLIC_API_ENABLED is set. fishaudio/drama-3 must remain strictly internal-demo-only."
        )
    if (source.get("ALEX_INTERNAL_DEMO_ONLY") or "").strip() != "1":
        raise LicensePolicyViolation(
            "HARD BLOCK: ALEX_INTERNAL_DEMO_ONLY=1 is mandatory to run fishaudio/drama-3. "
            "Refusing to start in ambiguous or public mode."
        )


def internal_license_headers() -> dict[str, str]:
    return {
        "X-Alex-License-Scope": LICENSE_SCOPE_INTERNAL,
        "X-Alex-Commercial-Allowed": "false",
        "X-Alex-License-Name": LICENSE_NAME_FISHAUDIO,
        "X-Alex-Training-Use-Allowed": "false",
    }


def check_request_headers_for_public_billing(headers: Mapping[str, str]) -> None:
    """Reject any request stamped for public commercial billing."""
    lowered = {k.lower(): v for k, v in headers.items()}
    if _is_truthy(lowered.get("x-alex-public-billing")):
        raise LicensePolicyViolation(
            "HTTP 403 HARD BLOCK: X-Alex-Public-Billing request rejected by internal-demo-only FishAudio server."
        )
    billing_tier = (lowered.get("x-alex-billing-tier") or "").strip().lower()
    if billing_tier in ("paid", "public", "commercial", "billed"):
        raise LicensePolicyViolation(
            f"HTTP 403 HARD BLOCK: X-Alex-Billing-Tier={billing_tier!r} rejected by internal-demo-only FishAudio server."
        )


@dataclass(frozen=True)
class FishSpeechRequest:
    model: str
    input_text: str
    voice: str = "speaker:0"
    response_format: str = "pcm"
    speed: float = 1.0
    stream: bool = True
    references: list[dict[str, str]] = field(default_factory=list)


def validate_fish_speech_request(
    payload: Any,
    *,
    default_model: str = "alex-tts-fish-demo",
) -> FishSpeechRequest:
    if not isinstance(payload, dict):
        raise FishSpeechRequestError("JSON body must be an object", 400)
    raw_model = str(payload.get("model") or default_model).strip()
    if raw_model not in ALLOWED_INTERNAL_MODEL_IDS:
        raise FishSpeechRequestError(
            f"Unsupported internal FishAudio model {raw_model!r}; allowed: {sorted(ALLOWED_INTERNAL_MODEL_IDS)}",
            404,
        )
    raw_input = payload.get("input")
    if not isinstance(raw_input, str) or not raw_input.strip():
        raise FishSpeechRequestError("Field 'input' must be a non-empty string", 400)
    text = raw_input.strip()
    if len(text) > MAX_INPUT_CHARS:
        raise FishSpeechRequestError(f"Field 'input' exceeds max length ({MAX_INPUT_CHARS})", 400)
    voice = str(payload.get("voice") or "speaker:0").strip()
    fmt = str(payload.get("response_format", "pcm")).strip().lower()
    if fmt not in SUPPORTED_RESPONSE_FORMATS:
        raise FishSpeechRequestError(
            f"Unsupported response_format {fmt!r}; choose from {list(SUPPORTED_RESPONSE_FORMATS)}",
            400,
        )
    try:
        speed = float(payload.get("speed", 1.0))
    except (TypeError, ValueError) as exc:
        raise FishSpeechRequestError("Field 'speed' must be numeric", 400) from exc
    if not (MIN_SPEED <= speed <= MAX_SPEED):
        raise FishSpeechRequestError(f"Field 'speed' must be between {MIN_SPEED} and {MAX_SPEED}", 400)
    refs = payload.get("references") or []
    if not isinstance(refs, list):
        raise FishSpeechRequestError("Field 'references' must be a list when provided", 400)
    return FishSpeechRequest(
        model=raw_model,
        input_text=text,
        voice=voice,
        response_format=fmt,
        speed=speed,
        stream=bool(payload.get("stream", True)),
        references=refs,
    )


def format_speaker_tagged_text(text: str, voice: str) -> str:
    """Attach FishAudio Drama 3 speaker tag `<|speaker:N|>` if not already present."""
    if "<|speaker:" in text:
        return text
    if voice.startswith("speaker:"):
        idx = voice.split(":", 1)[1]
        if idx.isdigit() and 0 <= int(idx) <= 15:
            return f"<|speaker:{int(idx)}|>{text}"
    return text


def build_streaming_wav_header(
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    channels: int = 1,
    bits_per_sample: int = 16,
    data_size: int = 0xFFFFFFFF,
) -> bytes:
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
        1,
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


class FishMetrics:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._lock = threading.Lock()
        self.requests_total = 0
        self.requests_blocked = 0
        self.requests_cancelled = 0
        self.ttfa_ms: deque[float] = deque(maxlen=256)

    def record_ok(self, ttfa_ms: float) -> None:
        with self._lock:
            self.requests_total += 1
            self.ttfa_ms.append(ttfa_ms)

    def record_blocked(self) -> None:
        with self._lock:
            self.requests_blocked += 1

    def record_cancelled(self) -> None:
        with self._lock:
            self.requests_cancelled += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            vals = sorted(self.ttfa_ms)
            p50 = round(vals[len(vals) // 2], 2) if vals else None
            return {
                "model": self.model_id,
                "license_scope": LICENSE_SCOPE_INTERNAL,
                "commercial_allowed": False,
                "requests_total": self.requests_total,
                "requests_blocked": self.requests_blocked,
                "requests_cancelled": self.requests_cancelled,
                "ttfa_ms_p50": p50,
            }


class BaseFishBackend:
    backend_name = "base"
    sample_rate = DEFAULT_SAMPLE_RATE

    def stream_audio(self, req: FishSpeechRequest, cancel_event: threading.Event) -> Iterator[bytes]:
        raise NotImplementedError


class MockFishBackend(BaseFishBackend):
    """Deterministic internal mock backend for unit & integration testing."""

    backend_name = "mock"

    def __init__(self, *, sample_rate: int = DEFAULT_SAMPLE_RATE, chunk_ms: int = 80, chunk_delay_ms: float = 4.0) -> None:
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.chunk_delay_ms = chunk_delay_ms

    def stream_audio(self, req: FishSpeechRequest, cancel_event: threading.Event) -> Iterator[bytes]:
        if req.response_format == "wav":
            yield build_streaming_wav_header(sample_rate=self.sample_rate)
        duration_s = max(0.4, min(3.5, (len(req.input_text) / 18.0) / req.speed))
        total_samples = int(duration_s * self.sample_rate)
        chunk_samples = max(240, int((self.chunk_ms / 1000.0) * self.sample_rate))
        digest = int(hashlib.sha256(f"{req.model}:{req.voice}".encode("utf-8")).hexdigest()[:4], 16)
        freq = 260.0 + (digest % 180)
        idx = 0
        while idx < total_samples:
            if cancel_event.is_set():
                return
            if idx > 0 and self.chunk_delay_ms > 0 and cancel_event.wait(self.chunk_delay_ms / 1000.0):
                return
            end = min(total_samples, idx + chunk_samples)
            buf = bytearray((end - idx) * 2)
            for i, s in enumerate(range(idx, end)):
                val = int(round(0.2 * math.sin(2.0 * math.pi * freq * (s / self.sample_rate)) * 32767.0))
                struct.pack_into("<h", buf, i * 2, val)
            yield bytes(buf)
            idx = end


class SGLangOmniFishBackend(BaseFishBackend):
    """Proxies unified OpenAI /v1/audio/speech requests to SGLang-Omni (`POST /v1/tts`)."""

    backend_name = "sglang_omni"

    def __init__(self, upstream_url: str, *, timeout_s: float = 60.0, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.upstream_url = upstream_url.rstrip("/")
        self.timeout_s = timeout_s
        self.sample_rate = sample_rate

    def stream_audio(self, req: FishSpeechRequest, cancel_event: threading.Event) -> Iterator[bytes]:
        upstream_payload: dict[str, Any] = {
            "text": format_speaker_tagged_text(req.input_text, req.voice),
            "format": req.response_format,
            "streaming": req.stream,
        }
        if req.references:
            upstream_payload["references"] = req.references

        raw_body = json.dumps(upstream_payload).encode("utf-8")
        http_req = urllib.request.Request(
            f"{self.upstream_url}/v1/tts",
            data=raw_body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": content_type_for_format(req.response_format),
            },
        )
        with urllib.request.urlopen(http_req, timeout=self.timeout_s) as resp:
            while not cancel_event.is_set():
                chunk = resp.read(4096)
                if not chunk:
                    break
                yield chunk


@dataclass
class InternalFishTTSService:
    """Fail-closed internal-only FishAudio Drama 3 service."""

    backend: BaseFishBackend
    model_id: str = "alex-tts-fish-demo"
    hf_repo: str = "fishaudio/drama-3-int4"
    env: Mapping[str, str] | None = None
    metrics: FishMetrics = field(init=False)

    def __post_init__(self) -> None:
        enforce_internal_demo_license_guard(self.env)
        self.metrics = FishMetrics(self.model_id)

    def health_payload(self) -> dict[str, Any]:
        enforce_internal_demo_license_guard(self.env)
        return {
            "status": "ok",
            "model": self.model_id,
            "hf_repo": self.hf_repo,
            "backend": self.backend.backend_name,
            "license": LICENSE_NAME_FISHAUDIO,
            "license_scope": LICENSE_SCOPE_INTERNAL,
            "public_commercial_eligible": False,
            "internal_demo_only": True,
        }

    def model_object(self, model_name: str | None = None) -> dict[str, Any]:
        return {
            "id": model_name or self.model_id,
            "object": "model",
            "owned_by": "alexandria-internal-demo-only",
            "hf_repo": self.hf_repo,
            "license": LICENSE_NAME_FISHAUDIO,
            "license_scope": LICENSE_SCOPE_INTERNAL,
            "public_commercial_eligible": False,
            "hosted_service_allowed": False,
        }

    def models_payload(self) -> dict[str, Any]:
        enforce_internal_demo_license_guard(self.env)
        return {
            "object": "list",
            "data": [self.model_object()],
        }

    def get_model_payload(self, model_name: str) -> dict[str, Any] | None:
        enforce_internal_demo_license_guard(self.env)
        if model_name in ALLOWED_INTERNAL_MODEL_IDS or model_name in (self.model_id, self.hf_repo):
            return self.model_object(model_name)
        return None


def create_stdlib_server(
    service: InternalFishTTSService,
    host: str = "127.0.0.1",
    port: int = 8102,
) -> ThreadingHTTPServer:
    """Create a fail-closed stdlib ThreadingHTTPServer for FishAudio Drama 3."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in internal_license_headers().items():
                self.send_header(k, v)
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
                snap = service.metrics.snapshot()
                raw = (
                    f'alex_tts_requests_total{{model="{service.model_id}",license_scope="{LICENSE_SCOPE_INTERNAL}"}} '
                    f"{snap['requests_total']}\n"
                    f'alex_tts_requests_blocked_total{{model="{service.model_id}"}} {snap["requests_blocked"]}\n'
                ).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in internal_license_headers().items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            if parsed.path != "/v1/audio/speech":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})
                return
            try:
                enforce_internal_demo_license_guard(service.env)
                check_request_headers_for_public_billing(dict(self.headers.items()))
            except LicensePolicyViolation as exc:
                service.metrics.record_blocked()
                self.close_connection = True
                self._send_json(HTTPStatus.FORBIDDEN, {"error": {"message": str(exc)}})
                return

            try:
                payload = json.loads(raw.decode("utf-8"))
                req = validate_fish_speech_request(payload, default_model=service.model_id)
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "Invalid JSON body"}})
                return
            except FishSpeechRequestError as exc:
                self._send_json(exc.status_code, {"error": {"message": str(exc)}})
                return

            cancel_event = threading.Event()
            t0 = time.perf_counter()
            first_ms: float | None = None
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type_for_format(req.response_format))
            self.send_header("X-Alex-TTS-Model", service.model_id)
            self.send_header("X-Alex-Sample-Rate", str(service.backend.sample_rate))
            for k, v in internal_license_headers().items():
                self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for chunk in service.backend.stream_audio(req, cancel_event):
                    if not chunk:
                        continue
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000.0
                    self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                service.metrics.record_ok(first_ms if first_ms is not None else (time.perf_counter() - t0) * 1000.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_event.set()
                service.metrics.record_cancelled()

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    try:
        enforce_internal_demo_license_guard()
    except LicensePolicyViolation as exc:
        print(f"ERROR: {exc}", flush=True)
        return 78  # EX_CONFIG fail-closed exit

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=os.environ.get("FISH_GATEWAY_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("FISH_GATEWAY_PORT", "8102")))
    ap.add_argument("--model-id", default=os.environ.get("ALEX_TTS_MODEL_ID", "alex-tts-fish-demo"))
    ap.add_argument("--hf-repo", default=os.environ.get("FISH_MODEL_PATH", "fishaudio/drama-3-int4"))
    ap.add_argument("--backend", default=os.environ.get("FISH_BACKEND", "sglang_omni"), choices=["sglang_omni", "mock"])
    ap.add_argument("--upstream-url", default=os.environ.get("FISH_UPSTREAM_URL", "http://fishaudio-drama3-engine:8000"))
    args = ap.parse_args()

    backend: BaseFishBackend = (
        MockFishBackend() if args.backend == "mock" else SGLangOmniFishBackend(args.upstream_url)
    )
    service = InternalFishTTSService(backend=backend, model_id=args.model_id, hf_repo=args.hf_repo)
    server = create_stdlib_server(service, host=args.host, port=args.port)
    print(
        f"[INTERNAL-DEMO-ONLY] Serving {service.model_id} ({service.hf_repo}) on http://{args.host}:{args.port} "
        f"[license_scope={LICENSE_SCOPE_INTERNAL}]",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
