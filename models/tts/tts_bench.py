#!/usr/bin/env python3
"""Executable stdlib OpenAI `/v1/audio/speech` TTS benchmark & readiness probe.

Measures:
  - TTFA (Time-To-First-Audio, ms: p50 / p95 / max)
  - RTF (Real-Time Factor: wall_s / audio_s, p50 / p95)
  - Chunk inter-arrival jitter (p50 / p95 / max ms)
  - Barge-in cancel latency (mid-stream abort time-to-close ms)
  - Concurrency scaling across configurable worker levels (e.g. 1,2,4,8)
  - Bilingual PT-BR + EN pronunciation & cadence corpus (currency R$ 10,50, acronyms, CX)

Emits verifiable JSON receipts compatible with Cekura `tts-bench` and `intelligence-score/`.
Zero external dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import http.client
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_SAMPLE_RATE = 24000
WAV_HEADER_BYTES = 44

BILINGUAL_CORPUS: list[dict[str, str]] = [
    {
        "id": "ptbr_currency_brl",
        "language": "pt-BR",
        "category": "currency_and_numbers",
        "text": "Olá! O pagamento de R$ 10,50 via PIX foi confirmado hoje às 14h30 sem nenhuma taxa extra.",
    },
    {
        "id": "ptbr_brazilian_acronyms",
        "language": "pt-BR",
        "category": "acronyms",
        "text": "Para concluir o cadastro, confirme seu CPF, o CNPJ da empresa e o CEP conforme a LGPD.",
    },
    {
        "id": "ptbr_technical_terms",
        "language": "pt-BR",
        "category": "technical",
        "text": "A API em HTTP/2 manteve o cache KV quente com latência abaixo de 95 milissegundos no cluster.",
    },
    {
        "id": "ptbr_natural_cx",
        "language": "pt-BR",
        "category": "natural_cx",
        "text": "Sem problema nenhum! Já remarquei a sua entrega para quinta-feira de manhã e aviso uma hora antes.",
    },
    {
        "id": "en_currency_and_numbers",
        "language": "en",
        "category": "currency_and_numbers",
        "text": "Your refund of $10.50 for order number 4082 has been issued and should arrive within two business days.",
    },
    {
        "id": "en_technical_acronyms",
        "language": "en",
        "category": "technical",
        "text": "The WebRTC voice lane streams 24 kHz PCM audio over HTTP/2 with a p95 TTFA target under 120 ms.",
    },
    {
        "id": "en_natural_cx",
        "language": "en",
        "category": "natural_cx",
        "text": "No problem at all. I've moved your appointment to Thursday morning, and someone will call ahead.",
    },
    {
        "id": "en_bilingual_bridge",
        "language": "en",
        "category": "voice_bridge",
        "text": "Got it! I've handed that refactor off to the background agent and I'll update you the moment it finishes.",
    },
]


@dataclass
class StreamSample:
    prompt_id: str
    language: str
    status_code: int
    ok: bool
    ttfa_ms: float
    total_ms: float
    audio_bytes: int
    audio_duration_s: float | None
    rtf: float | None
    chunk_count: int
    chunk_inter_arrival_ms: list[float]
    license_scope: str | None = None
    commercial_allowed: str | None = None
    error: str | None = None


@dataclass
class BargeInSample:
    prompt_id: str
    ok: bool
    ttfa_ms: float
    cancel_close_ms: float
    bytes_before_cancel: int
    error: str | None = None


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    val = ordered[lo] + (ordered[hi] - ordered[lo]) * frac
    return round(val, 3)


def summarize_samples(samples: list[StreamSample], wall_seconds: float) -> dict[str, Any]:
    ok_samples = [s for s in samples if s.ok]
    ttfas = [s.ttfa_ms for s in ok_samples]
    rtfs = [s.rtf for s in ok_samples if s.rtf is not None]
    all_gaps = [g for s in ok_samples for g in s.chunk_inter_arrival_ms]
    total_audio_s = sum(s.audio_duration_s or 0.0 for s in ok_samples)

    return {
        "requests_total": len(samples),
        "requests_ok": len(ok_samples),
        "requests_failed": len(samples) - len(ok_samples),
        "wall_seconds": round(wall_seconds, 4),
        "total_audio_seconds": round(total_audio_s, 4),
        "aggregate_realtime_speedup": round(total_audio_s / wall_seconds, 3) if wall_seconds > 0 else 0.0,
        "ttfa_ms": {
            "p50": percentile(ttfas, 50.0),
            "p95": percentile(ttfas, 95.0),
            "max": round(max(ttfas), 3) if ttfas else None,
            "mean": round(statistics.mean(ttfas), 3) if ttfas else None,
        },
        "rtf": {
            "p50": percentile(rtfs, 50.0),
            "p95": percentile(rtfs, 95.0),
            "max": round(max(rtfs), 4) if rtfs else None,
            "mean": round(statistics.mean(rtfs), 4) if rtfs else None,
        },
        "chunk_jitter_ms": {
            "samples": len(all_gaps),
            "p50": percentile(all_gaps, 50.0),
            "p95": percentile(all_gaps, 95.0),
            "max": round(max(all_gaps), 3) if all_gaps else None,
        },
    }


def normalize_base_url(base_url: str) -> str:
    """Normalize a TTS base URL so both `http://host:8100` and `http://host:8100/v1/`
    resolve `/health`, `/v1/models`, and `/v1/audio/speech` cleanly with zero `/v1/v1` doubling.
    """
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned


def _open_connection(base_url: str, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
    normalized = normalize_base_url(base_url)
    parsed = urlparse(normalized)
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme == "https":
        port = parsed.port or 443
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout_s)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    prefix = parsed.path.rstrip("/")
    return conn, prefix


def probe_readiness(base_url: str, *, api_key: str | None = None, timeout_s: float = 10.0) -> dict[str, Any]:
    """Query GET /health and GET /v1/models on the target TTS server."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    result: dict[str, Any] = {"base_url": base_url, "health": None, "models": None, "ready": False}
    for key, path in (("health", "/health"), ("models", "/v1/models")):
        conn, prefix = _open_connection(base_url, timeout_s)
        try:
            conn.request("GET", f"{prefix}{path}", headers=headers)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            parsed_body = json.loads(body) if body else {}
            result[key] = {
                "status_code": resp.status,
                "license_scope": resp.getheader("X-Alex-License-Scope"),
                "commercial_allowed": resp.getheader("X-Alex-Commercial-Allowed"),
                "body": parsed_body,
            }
        except Exception as exc:
            result[key] = {"status_code": 0, "error": str(exc)}
        finally:
            conn.close()

    h = result["health"] or {}
    m = result["models"] or {}
    result["ready"] = h.get("status_code") == 200 and m.get("status_code") == 200
    return result


def measure_single_stream(
    base_url: str,
    *,
    model: str,
    voice: str,
    prompt: dict[str, str],
    response_format: str = "pcm",
    speed: float = 1.0,
    sample_rate_fallback: int = DEFAULT_SAMPLE_RATE,
    api_key: str | None = None,
    timeout_s: float = 30.0,
    read_size: int = 4096,
) -> StreamSample:
    """Measure TTFA, RTF, and chunk inter-arrival jitter for one streaming /v1/audio/speech call."""
    payload = {
        "model": model,
        "input": prompt["text"],
        "voice": voice,
        "response_format": response_format,
        "speed": speed,
        "stream": True,
        "language": prompt["language"],
    }
    raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "*/*",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn, prefix = _open_connection(base_url, timeout_s)
    t0 = time.perf_counter()
    try:
        conn.request("POST", f"{prefix}/v1/audio/speech", body=raw_body, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        license_scope = resp.getheader("X-Alex-License-Scope")
        commercial_allowed = resp.getheader("X-Alex-Commercial-Allowed")
        sr_hdr = resp.getheader("X-Alex-Sample-Rate")
        sample_rate = int(sr_hdr) if (sr_hdr and sr_hdr.isdigit()) else sample_rate_fallback

        if status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            elapsed = (time.perf_counter() - t0) * 1000.0
            return StreamSample(
                prompt_id=prompt["id"],
                language=prompt["language"],
                status_code=status,
                ok=False,
                ttfa_ms=round(elapsed, 3),
                total_ms=round(elapsed, 3),
                audio_bytes=0,
                audio_duration_s=None,
                rtf=None,
                chunk_count=0,
                chunk_inter_arrival_ms=[],
                license_scope=license_scope,
                commercial_allowed=commercial_allowed,
                error=f"HTTP {status}: {err_body[:200]}",
            )

        ttfa_ms: float | None = None
        last_chunk_t: float | None = None
        inter_arrival: list[float] = []
        raw_total = 0
        chunk_count = 0
        header_buf = bytearray()

        while True:
            chunk = resp.read(read_size)
            if not chunk:
                break
            now = time.perf_counter()
            if response_format == "wav" and len(header_buf) < WAV_HEADER_BYTES:
                need = WAV_HEADER_BYTES - len(header_buf)
                header_buf.extend(chunk[:need])
                audio_part = chunk[need:]
            else:
                audio_part = chunk

            if audio_part:
                if ttfa_ms is None:
                    ttfa_ms = (now - t0) * 1000.0
                elif last_chunk_t is not None:
                    inter_arrival.append(round((now - last_chunk_t) * 1000.0, 3))
                last_chunk_t = now
                raw_total += len(audio_part)
                chunk_count += 1

        total_ms = (time.perf_counter() - t0) * 1000.0
        audio_duration_s: float | None = None
        rtf: float | None = None
        if response_format in ("pcm", "wav") and raw_total > 0:
            audio_duration_s = round(raw_total / float(sample_rate * 2), 4)
            if audio_duration_s > 0:
                rtf = round((total_ms / 1000.0) / audio_duration_s, 4)

        return StreamSample(
            prompt_id=prompt["id"],
            language=prompt["language"],
            status_code=status,
            ok=raw_total > 0,
            ttfa_ms=round(ttfa_ms if ttfa_ms is not None else total_ms, 3),
            total_ms=round(total_ms, 3),
            audio_bytes=raw_total,
            audio_duration_s=audio_duration_s,
            rtf=rtf,
            chunk_count=chunk_count,
            chunk_inter_arrival_ms=inter_arrival,
            license_scope=license_scope,
            commercial_allowed=commercial_allowed,
            error=None if raw_total > 0 else "Empty audio stream",
        )
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return StreamSample(
            prompt_id=prompt["id"],
            language=prompt["language"],
            status_code=0,
            ok=False,
            ttfa_ms=round(elapsed, 3),
            total_ms=round(elapsed, 3),
            audio_bytes=0,
            audio_duration_s=None,
            rtf=None,
            chunk_count=0,
            chunk_inter_arrival_ms=[],
            error=str(exc),
        )
    finally:
        conn.close()


def measure_barge_in_cancel(
    base_url: str,
    *,
    model: str,
    voice: str,
    prompt: dict[str, str],
    response_format: str = "pcm",
    api_key: str | None = None,
    timeout_s: float = 20.0,
) -> BargeInSample:
    """Abort an active TTS audio stream right after the first chunk (simulating user barge-in)."""
    payload = {
        "model": model,
        "input": prompt["text"] + " " + prompt["text"],
        "voice": voice,
        "response_format": response_format,
        "stream": True,
        "language": prompt["language"],
    }
    raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn, prefix = _open_connection(base_url, timeout_s)
    t0 = time.perf_counter()
    try:
        conn.request("POST", f"{prefix}/v1/audio/speech", body=raw_body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            return BargeInSample(
                prompt_id=prompt["id"],
                ok=False,
                ttfa_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                cancel_close_ms=0.0,
                bytes_before_cancel=0,
                error=f"HTTP {resp.status}: {err[:200]}",
            )

        first_chunk = resp.read(2048)
        t_first = time.perf_counter()
        ttfa_ms = (t_first - t0) * 1000.0

        # Immediately abort stream & close TCP socket (barge-in interrupt).
        t_cancel_start = time.perf_counter()
        resp.close()
        conn.close()
        cancel_close_ms = (time.perf_counter() - t_cancel_start) * 1000.0
        return BargeInSample(
            prompt_id=prompt["id"],
            ok=len(first_chunk) > 0,
            ttfa_ms=round(ttfa_ms, 3),
            cancel_close_ms=round(cancel_close_ms, 3),
            bytes_before_cancel=len(first_chunk),
            error=None if first_chunk else "No audio received before barge-in",
        )
    except Exception as exc:
        conn.close()
        return BargeInSample(
            prompt_id=prompt["id"],
            ok=False,
            ttfa_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            cancel_close_ms=0.0,
            bytes_before_cancel=0,
            error=str(exc),
        )


def select_corpus(language: str) -> list[dict[str, str]]:
    low = language.strip().lower()
    if low in ("all", "bilingual", "auto"):
        return list(BILINGUAL_CORPUS)
    if low in ("pt", "pt-br", "portuguese"):
        return [p for p in BILINGUAL_CORPUS if p["language"].lower().startswith("pt")]
    if low in ("en", "en-us", "english"):
        return [p for p in BILINGUAL_CORPUS if p["language"].lower().startswith("en")]
    raise ValueError(f"Unsupported language filter {language!r}; use all | pt-BR | en")


def run_concurrency_level(
    base_url: str,
    *,
    model: str,
    voice: str,
    prompts: list[dict[str, str]],
    concurrency: int,
    response_format: str = "pcm",
    speed: float = 1.0,
    api_key: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    work_items = [prompts[i % len(prompts)] for i in range(max(len(prompts), concurrency))]
    samples: list[StreamSample] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                measure_single_stream,
                base_url,
                model=model,
                voice=voice,
                prompt=p,
                response_format=response_format,
                speed=speed,
                api_key=api_key,
            )
            for p in work_items
        ]
        for fut in concurrent.futures.as_completed(futs):
            samples.append(fut.result())
    wall_s = time.perf_counter() - t0
    summary = summarize_samples(samples, wall_s)
    summary["concurrency"] = concurrency
    summary["samples"] = [asdict(s) for s in samples]
    return summary


def evaluate_cekura_gate(
    c1_summary: dict[str, Any],
    barge_in_p95_ms: float | None,
    targets: dict[str, Any],
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    ttfa_p50 = (c1_summary.get("ttfa_ms") or {}).get("p50")
    ttfa_p95 = (c1_summary.get("ttfa_ms") or {}).get("p95")
    rtf_p95 = (c1_summary.get("rtf") or {}).get("p95")
    jitter_p95 = (c1_summary.get("chunk_jitter_ms") or {}).get("p95")

    checks["zero_errors"] = c1_summary.get("requests_failed", 1) == 0
    checks["ttfa_p50_pass"] = ttfa_p50 is not None and ttfa_p50 <= float(targets["ttfa_p50_ms_max"])
    checks["ttfa_p95_pass"] = ttfa_p95 is not None and ttfa_p95 <= float(targets["ttfa_p95_ms_max"])
    checks["rtf_p95_pass"] = rtf_p95 is not None and rtf_p95 <= float(targets["rtf_p95_max"])
    checks["chunk_jitter_p95_pass"] = (
        jitter_p95 is None or jitter_p95 <= float(targets["chunk_jitter_p95_ms_max"])
    )
    checks["barge_in_cancel_p95_pass"] = (
        barge_in_p95_ms is not None and barge_in_p95_ms <= float(targets["barge_in_cancel_p95_ms_max"])
    )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "targets": targets,
    }


def run_benchmark(
    *,
    base_url: str,
    model: str,
    voice: str = "alex-ptbr-default",
    language: str = "all",
    response_format: str = "pcm",
    speed: float = 1.0,
    concurrencies: list[int] | None = None,
    barge_in_runs: int = 3,
    gpu_label: str = "unspecified",
    api_key: str | None = None,
) -> dict[str, Any]:
    prompts = select_corpus(language)
    levels = concurrencies or [1]
    normalized_url = normalize_base_url(base_url)
    readiness = probe_readiness(normalized_url, api_key=api_key)
    health_body = (readiness.get("health") or {}).get("body") or {}
    backend_name = health_body.get("backend", "unknown")

    concurrency_results: list[dict[str, Any]] = []
    for c in levels:
        concurrency_results.append(
            run_concurrency_level(
                normalized_url,
                model=model,
                voice=voice,
                prompts=prompts,
                concurrency=c,
                response_format=response_format,
                speed=speed,
                api_key=api_key,
            )
        )

    total_ok = sum(r["requests_ok"] for r in concurrency_results)
    if not readiness.get("ready") or total_ok < 1:
        honesty_status = "live_probe_failed"
    elif backend_name == "mock":
        honesty_status = "mock_local_smoke"
    else:
        honesty_status = "measured_live_endpoint"

    barge_in_samples = [
        measure_barge_in_cancel(
            normalized_url,
            model=model,
            voice=voice,
            prompt=prompts[i % len(prompts)],
            response_format=response_format,
            api_key=api_key,
        )
        for i in range(max(1, barge_in_runs))
    ]
    cancel_times = [b.cancel_close_ms for b in barge_in_samples if b.ok]
    barge_in_summary = {
        "runs": len(barge_in_samples),
        "ok": sum(1 for b in barge_in_samples if b.ok),
        "cancel_close_ms_p50": percentile(cancel_times, 50.0),
        "cancel_close_ms_p95": percentile(cancel_times, 95.0),
        "cancel_close_ms_max": round(max(cancel_times), 3) if cancel_times else None,
        "samples": [asdict(b) for b in barge_in_samples],
    }

    spec_path = Path(__file__).resolve().parent / "tts-adoption-spec.json"
    gate_eval: dict[str, Any] | None = None
    if spec_path.is_file() and concurrency_results:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        targets = spec["cekura_tts_bench_targets"]["public_realtime_voice_gate"]
        gate_eval = evaluate_cekura_gate(
            concurrency_results[0],
            barge_in_summary["cancel_close_ms_p95"],
            targets,
        )

    return {
        "schema_version": "tts_bench_receipt_v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "honesty_status": honesty_status,
        "gpu_label": gpu_label,
        "target": {
            "base_url": base_url,
            "model": model,
            "voice": voice,
            "language_filter": language,
            "response_format": response_format,
            "speed": speed,
        },
        "readiness": readiness,
        "license_scope": (readiness.get("health") or {}).get("license_scope"),
        "commercial_allowed": (readiness.get("health") or {}).get("commercial_allowed"),
        "concurrency_results": concurrency_results,
        "barge_in": barge_in_summary,
        "cekura_gate": gate_eval,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible TTS server base URL (e.g. http://127.0.0.1:8100)")
    ap.add_argument("--model", required=True, help="Model ID (e.g. alex-tts-qwen3, alex-tts-spero1, alex-tts-fish-demo)")
    ap.add_argument("--voice", default="alex-ptbr-default")
    ap.add_argument("--language", default="all", choices=["all", "pt-BR", "en"])
    ap.add_argument("--response-format", default="pcm", choices=["pcm", "wav", "opus", "mp3"])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--concurrency", default="1", help="Comma-separated concurrency levels, e.g. 1,2,4")
    ap.add_argument("--barge-in-runs", type=int, default=3)
    ap.add_argument("--gpu-label", default="unspecified")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--out", type=Path, default=None, help="Optional output path for JSON receipt")
    args = ap.parse_args(argv)

    levels = [max(1, int(tok.strip())) for tok in args.concurrency.split(",") if tok.strip()]
    receipt = run_benchmark(
        base_url=args.base_url,
        model=args.model,
        voice=args.voice,
        language=args.language,
        response_format=args.response_format,
        speed=args.speed,
        concurrencies=levels,
        barge_in_runs=args.barge_in_runs,
        gpu_label=args.gpu_label,
        api_key=args.api_key,
    )
    rendered = json.dumps(receipt, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    any_failures = any(r["requests_failed"] > 0 for r in receipt["concurrency_results"])
    return 1 if (not receipt["readiness"]["ready"] or any_failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
