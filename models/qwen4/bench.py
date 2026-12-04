#!/usr/bin/env python3
"""Combined output throughput, admission, and per-card power benchmark for Qwen4.

Sends N simultaneous OpenAI-compatible streaming chat-completion requests with
distinct realistic coding prompts (short ~4,000 tokens and long ~95,000 tokens),
samples `nvidia-smi` at <= 200 ms per card, scrapes Prometheus speculative-decoding
and preemption/retraction counters from SGLang or vLLM when exposed, and inspects
the engine log delta.

Stdlib-only so it runs identically on any Linux/macOS host or inside any engine venv.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import secrets
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DEFAULT_MODEL = "Qwen/Qwen4-35B-A3B"

THROTTLE_BITS = (
    (0x0000000000000001, "gpu_idle"),
    (0x0000000000000002, "applications_clocks_setting"),
    (0x0000000000000004, "sw_power_cap"),
    (0x0000000000000008, "hw_slowdown"),
    (0x0000000000000010, "sync_boost"),
    (0x0000000000000020, "sw_thermal_slowdown"),
    (0x0000000000000040, "hw_thermal_slowdown"),
    (0x0000000000000080, "hw_power_brake_slowdown"),
    (0x0000000000000100, "display_clock_setting"),
)

OOM_MARKERS = (
    "out of memory",
    "OutOfMemoryError",
    "CUDA error",
    "cudaErrorMemoryAllocation",
)

VLLM_STATUS_RE = re.compile(
    r"Running:\s*(\d+)\s*reqs,\s*Waiting:\s*(\d+)\s*reqs,\s*GPU KV cache usage:\s*([\d.]+)%"
)

SGLANG_STATUS_RE = re.compile(
    r"#running-req:\s*(\d+).*?#token:\s*(\d+).*?token usage:\s*([\d.]+).*?#queue-req:\s*(\d+)"
)

SGLANG_ACCEPT_RE = re.compile(r"accept length:\s*([\d.]+)")

CODING_INSTRUCTIONS = [
    "Review the code above thoroughly. Identify edge cases, potential race conditions or error-handling gaps, and write a clean refactored implementation with unit tests covering each case.",
    "Explain the architecture and data flow of the code above, then implement a standalone Python module that validates all invariants, parses the same record format, and includes a self-test suite.",
    "Write a detailed code audit of the source excerpt above, then provide a complete helper package that adds structured diagnostics, strict input validation, and deterministic serialization.",
    "Design and write a complete CLI subcommand and test harness for the subsystem shown above. Include error recovery, timeout handling, JSON output formatting, and edge-case tests.",
    "Refactor the logic in the excerpt above into modular, testable components. Write the complete refactored code with docstrings, type annotations, and comprehensive unit tests.",
    "Trace every failure path in the code above and write a defensive wrapper library plus table-driven tests verifying both normal execution and partial-failure recovery.",
    "Implement a streaming parser and verifier compatible with the code above. Provide full working code, complexity analysis, and tests for malformed or truncated inputs.",
    "Analyze performance bottlenecks and memory allocations in the code above, then write an optimized drop-in replacement along with benchmark and correctness tests.",
]


def decode_throttle_mask(raw: str) -> list[str]:
    text = raw.strip()
    if not text or text.lower() in ("n/a", "[not supported]", "0x0", "0"):
        return []
    try:
        mask = int(text, 16) if text.lower().startswith("0x") else int(text)
    except ValueError:
        return [text]
    if mask == 0:
        return []
    names = [name for bit, name in THROTTLE_BITS if mask & bit]
    known = sum(bit for bit, _ in THROTTLE_BITS)
    unknown = mask & ~known
    if unknown:
        names.append(f"unknown_0x{unknown:x}")
    return names


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def _collect_source_corpus(repo_root: Path) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix not in (".py", ".sh", ".md", ".go", ".rs", ".c", ".h", ".cu"):
            continue
        if any(p in path.parts for p in ("__pycache__", ".git", ".venv", "node_modules", ".herdr")):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(text) < 200:
            continue
        entries.append((str(path.relative_to(repo_root)), text))
    return entries


def _slice_corpus(
    corpus: list[tuple[str, str]],
    start_char_offset: int,
    target_chars: int,
) -> tuple[str, int]:
    if not corpus:
        raise ValueError("source corpus is empty; pass --repo-root pointing to a directory with source files")
    blocks = [f"\n// === FILE: {rel} ===\n{text}\n" for rel, text in corpus]
    joined = "".join(blocks)
    total = len(joined)
    if total == 0:
        raise ValueError("source corpus has zero bytes")
    pos = start_char_offset % total
    out: list[str] = []
    remaining = target_chars
    cycle = 0
    while remaining > 0:
        chunk = joined[pos : pos + remaining]
        if cycle > 0:
            header = f"\n// === SNAPSHOT_VARIANT_{cycle}_{start_char_offset} ===\n"
            out.append(header)
            remaining -= len(header)
            if remaining <= 0:
                break
            chunk = joined[pos : pos + remaining]
        out.append(chunk)
        remaining -= len(chunk)
        pos = (pos + len(chunk)) % total
        if pos == 0:
            cycle += 1
    return "".join(out), (start_char_offset + target_chars)


def _trim_to_tokens(text: str, tokenizer, target_tokens: int, suffix: str) -> tuple[str, int]:
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    budget = max(64, target_tokens - len(suffix_ids))
    ctx_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ctx_ids) > budget:
        ctx_ids = ctx_ids[:budget]
    trimmed = tokenizer.decode(ctx_ids, skip_special_tokens=True)
    full = trimmed + suffix
    final_count = len(tokenizer.encode(full, add_special_tokens=False))
    return full, final_count


def build_prompt_bundle(
    repo_root: Path = REPO_ROOT,
    short_count: int = 16,
    short_target_tokens: int = 4000,
    long_count: int = 2,
    long_target_tokens: int = 95000,
    tokenizer_dir: Path | None = None,
) -> dict:
    corpus = _collect_source_corpus(repo_root)
    tokenizer = None
    if tokenizer_dir is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)

    chars_per_tok = 4.9 if tokenizer is not None else 3.65

    short_prompts: list[dict] = []
    offset = 0
    for i in range(short_count):
        ctx, offset = _slice_corpus(corpus, offset, int(short_target_tokens * chars_per_tok))
        instr = CODING_INSTRUCTIONS[i % len(CODING_INSTRUCTIONS)]
        suffix = f"\n\n---\nTask #{i + 1}:\n{instr}\n"
        label = f"short-{i:02d}-review"
        header = f"/* Stream prompt {label} (distinct context slice #{i}) */\n"
        if tokenizer is not None:
            prompt_text, tok_count = _trim_to_tokens(header + ctx, tokenizer, short_target_tokens, suffix)
        else:
            prompt_text = header + ctx + suffix
            tok_count = None
        short_prompts.append(
            {
                "id": label,
                "prompt": prompt_text,
                "chars": len(prompt_text),
                "approx_tokens": tok_count,
                "sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            }
        )

    long_prompts: list[dict] = []
    for i in range(long_count):
        ctx, offset = _slice_corpus(corpus, offset + 50000 * (i + 1), int(long_target_tokens * chars_per_tok))
        instr = CODING_INSTRUCTIONS[i % len(CODING_INSTRUCTIONS)]
        suffix = (
            f"\n\n---\nLong-context coding task #{i + 1}:\n{instr}\n"
            "Provide concrete code with complete functions and tests.\n"
        )
        header = f"/* Long-context stream prompt long-{i:02d} (offset {offset}) */\n"
        if tokenizer is not None:
            prompt_text, tok_count = _trim_to_tokens(header + ctx, tokenizer, long_target_tokens, suffix)
        else:
            prompt_text = header + ctx + suffix
            tok_count = None
        long_prompts.append(
            {
                "id": f"long-{i:02d}",
                "prompt": prompt_text,
                "chars": len(prompt_text),
                "approx_tokens": tok_count,
                "sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            }
        )

    return {
        "schema": "qwen4-prompt-bundle/1",
        "short_target_tokens": short_target_tokens,
        "long_target_tokens": long_target_tokens,
        "short": short_prompts,
        "long": long_prompts,
    }


def parse_nvidia_smi_line(line: str, t_mono: float) -> dict | None:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 9:
        return None
    try:
        return {
            "t": t_mono,
            "index": parts[0],
            "power_w": float(parts[1]),
            "power_limit_w": float(parts[2]),
            "sm_clock_mhz": float(parts[3]),
            "mem_clock_mhz": float(parts[4]),
            "gpu_util_pct": float(parts[5]),
            "temp_c": float(parts[6]),
            "mem_used_mib": float(parts[7]),
            "throttle_mask": parts[8],
            "throttle_reasons": decode_throttle_mask(parts[8]),
        }
    except ValueError:
        return None


def summarize_gpu_samples(
    samples: list[dict],
    t_start: float | None = None,
    t_end: float | None = None,
) -> dict:
    filtered = [
        s
        for s in samples
        if (t_start is None or s["t"] >= t_start) and (t_end is None or s["t"] <= t_end)
    ]
    by_card: dict[str, list[dict]] = {}
    for s in filtered:
        by_card.setdefault(s["index"], []).append(s)

    cards: dict[str, dict] = {}
    for idx, rows in sorted(by_card.items()):
        powers = [r["power_w"] for r in rows]
        limits = [r["power_limit_w"] for r in rows]
        sm_clks = [r["sm_clock_mhz"] for r in rows]
        mem_clks = [r["mem_clock_mhz"] for r in rows]
        utils = [r["gpu_util_pct"] for r in rows]
        temps = [r["temp_c"] for r in rows]
        mems = [r["mem_used_mib"] for r in rows]
        reasons: dict[str, int] = {}
        for r in rows:
            for name in r["throttle_reasons"]:
                reasons[name] = reasons.get(name, 0) + 1
        cards[idx] = {
            "samples": len(rows),
            "power_w_mean": round(statistics.fmean(powers), 2),
            "power_w_p95": round(percentile(powers, 95) or 0.0, 2),
            "power_w_max": round(max(powers), 2),
            "power_limit_w": round(limits[-1], 2),
            "power_pct_of_limit_mean": round(100.0 * statistics.fmean(powers) / limits[-1], 1) if limits[-1] > 0 else None,
            "sm_clock_mhz_mean": round(statistics.fmean(sm_clks), 1),
            "sm_clock_mhz_p95": round(percentile(sm_clks, 95) or 0.0, 1),
            "sm_clock_mhz_max": round(max(sm_clks), 1),
            "mem_clock_mhz_mean": round(statistics.fmean(mem_clks), 1),
            "mem_clock_mhz_p95": round(percentile(mem_clks, 95) or 0.0, 1),
            "gpu_util_pct_mean": round(statistics.fmean(utils), 1),
            "gpu_util_pct_p95": round(percentile(utils, 95) or 0.0, 1),
            "gpu_util_pct_max": round(max(utils), 1),
            "temp_c_mean": round(statistics.fmean(temps), 1),
            "temp_c_max": round(max(temps), 1),
            "mem_used_mib_max": round(max(mems), 1),
            "throttle_reason_counts": dict(sorted(reasons.items())),
        }
    total_power_mean = round(sum(c["power_w_mean"] for c in cards.values()), 2) if cards else None
    total_power_p95 = round(sum(c["power_w_p95"] for c in cards.values()), 2) if cards else None
    return {
        "cards": cards,
        "total_power_w_mean": total_power_mean,
        "total_power_w_p95": total_power_p95,
    }


class GpuSampler:
    QUERY = (
        "index,power.draw,power.limit,clocks.current.sm,clocks.current.memory,"
        "utilization.gpu,temperature.gpu,memory.used,clocks_event_reasons.active"
    )

    def __init__(self, interval_ms: int = 200, enabled: bool = True):
        self.interval_ms = interval_ms
        self.enabled = enabled
        self.samples: list[dict] = []
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled:
            return
        self._proc = subprocess.Popen(
            (
                "nvidia-smi",
                f"--query-gpu={self.QUERY}",
                "--format=csv,noheader,nounits",
                f"--loop-ms={self.interval_ms}",
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            row = parse_nvidia_smi_line(line, time.monotonic())
            if row is not None:
                with self._lock:
                    self.samples.append(row)

    def snapshot(self) -> list[dict]:
        with self._lock:
            return list(self.samples)

    def stop(self) -> list[dict]:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
        if self._thread is not None:
            self._thread.join(timeout=10)
        return self.snapshot()

    def __enter__(self) -> "GpuSampler":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()


def parse_prometheus_counter(text: str, name: str) -> float | None:
    found = re.findall(rf"^{re.escape(name)}(?:_total)?(?:\{{[^}}]*\}})?\s+([\d.eE+-]+)$", text, re.M)
    return sum(map(float, found)) if found else None


def scrape_metrics(base_url: str, timeout: float = 5.0) -> dict[str, float | None] | None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base_url.rstrip('/')}/metrics", timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    names = (
        "vllm:spec_decode_num_drafts",
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens",
        "vllm:num_preemptions",
        "vllm:num_requests_running",
        "vllm:num_requests_waiting",
        "sglang:spec_accept_length",
        "sglang:spec_accept_rate",
        "sglang:num_retracted_reqs",
        "sglang:num_running_reqs",
        "sglang:num_queue_reqs",
    )
    return {name: parse_prometheus_counter(text, name) for name in names}


def diff_spec_metrics(before: dict[str, float | None] | None, after: dict[str, float | None] | None) -> dict | None:
    if not before or not after:
        return None
    out: dict[str, float | None] = {}
    for key in (
        "vllm:spec_decode_num_drafts",
        "vllm:spec_decode_num_draft_tokens",
        "vllm:spec_decode_num_accepted_tokens",
        "vllm:num_preemptions",
        "sglang:num_retracted_reqs",
    ):
        b, a = before.get(key), after.get(key)
        out[key.split(":", 1)[1]] = (a - b) if (b is not None and a is not None) else None

    if out.get("num_preemptions") is None and out.get("num_retracted_reqs") is not None:
        out["num_preemptions"] = out["num_retracted_reqs"]

    draft_toks = out.get("spec_decode_num_draft_tokens")
    acc_toks = out.get("spec_decode_num_accepted_tokens")
    drafts = out.get("spec_decode_num_drafts")
    if draft_toks and draft_toks > 0 and acc_toks is not None:
        out["acceptance_rate"] = round(acc_toks / draft_toks, 4)
    elif after.get("sglang:spec_accept_rate") is not None:
        out["acceptance_rate"] = round(float(after["sglang:spec_accept_rate"]), 4)
    else:
        out["acceptance_rate"] = None

    if drafts and drafts > 0 and acc_toks is not None:
        out["mean_tokens_per_step"] = round(1.0 + acc_toks / drafts, 3)
    elif after.get("sglang:spec_accept_length") is not None:
        out["mean_tokens_per_step"] = round(float(after["sglang:spec_accept_length"]), 3)
    else:
        out["mean_tokens_per_step"] = None
    return out


def parse_engine_log_delta(text: str) -> dict:
    oom_lines = [
        line.strip()[:400]
        for line in text.splitlines()
        if any(marker in line for marker in OOM_MARKERS)
    ]
    preempt_lines = [
        line.strip()[:300]
        for line in text.splitlines()
        if ("preempt" in line.lower() or "retract" in line.lower())
    ]
    peak_running = 0
    peak_waiting = 0
    peak_kv_pct = 0.0
    status_samples = 0
    for match in VLLM_STATUS_RE.finditer(text):
        status_samples += 1
        peak_running = max(peak_running, int(match.group(1)))
        peak_waiting = max(peak_waiting, int(match.group(2)))
        peak_kv_pct = max(peak_kv_pct, float(match.group(3)))
    for match in SGLANG_STATUS_RE.finditer(text):
        status_samples += 1
        peak_running = max(peak_running, int(match.group(1)))
        peak_waiting = max(peak_waiting, int(match.group(4)))
        peak_kv_pct = max(peak_kv_pct, float(match.group(3)) * 100.0)
    accept_lengths = [float(m.group(1)) for m in SGLANG_ACCEPT_RE.finditer(text)]
    return {
        "oom_count": len(oom_lines),
        "oom_lines": oom_lines[:10],
        "preemption_log_lines": len(preempt_lines),
        "status_samples": status_samples,
        "peak_running": peak_running if status_samples else None,
        "peak_waiting": peak_waiting if status_samples else None,
        "peak_kv_pct": round(peak_kv_pct, 2) if status_samples else None,
        "sglang_accept_length_median": round(statistics.median(accept_lengths), 3) if accept_lengths else None,
    }


@dataclass
class StreamResult:
    stream_idx: int
    prompt_id: str
    ok: bool
    error: str | None
    t_send: float
    t_first_token: float | None
    t_end: float
    prompt_tokens: int | None
    completion_tokens: int
    finish_reason: str | None
    chunk_times: list[float]

    @property
    def ttft_s(self) -> float | None:
        if self.t_first_token is None:
            return None
        return self.t_first_token - self.t_send

    @property
    def decode_s(self) -> float | None:
        if self.t_first_token is None:
            return None
        return max(0.0, self.t_end - self.t_first_token)

    @property
    def decode_tps(self) -> float | None:
        if self.t_first_token is None or self.completion_tokens <= 1:
            return None
        dt = self.t_end - self.t_first_token
        if dt <= 0:
            return None
        return (self.completion_tokens - 1) / dt


def run_one_stream(
    base_url: str,
    model: str,
    stream_idx: int,
    prompt_item: dict,
    max_tokens: int,
    temperature: float,
    top_p: float | None,
    reasoning_effort: str | None,
    bust_prefix_cache: bool,
    use_vllm_cache_salt: bool,
    salt_prefix: str,
    timeout_s: float = 1800.0,
) -> StreamResult:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path_prefix = parsed.path.rstrip("/")
    path = f"{path_prefix}/v1/chat/completions"

    salt = f"{salt_prefix}-s{stream_idx}-{secrets.token_hex(6)}"
    prompt_content = prompt_item["prompt"]
    if bust_prefix_cache:
        prompt_content = f"/* bench-nonce: {salt} */\n" + prompt_content

    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if use_vllm_cache_salt:
        payload["cache_salt"] = salt

    body = json.dumps(payload).encode("utf-8")
    t_send = time.monotonic()
    t_first: float | None = None
    chunk_times: list[float] = []
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(2048).decode("utf-8", errors="replace")
            return StreamResult(
                stream_idx=stream_idx,
                prompt_id=prompt_item["id"],
                ok=False,
                error=f"HTTP {resp.status}: {err_body}",
                t_send=t_send,
                t_first_token=None,
                t_end=time.monotonic(),
                prompt_tokens=None,
                completion_tokens=0,
                finish_reason=None,
                chunk_times=[],
            )
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            now = time.monotonic()
            usage = event.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
            choices = event.get("choices") or []
            if choices:
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                has_token = bool(
                    delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                )
                if has_token:
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
        t_end = time.monotonic()
        final_comp = completion_tokens if completion_tokens is not None else len(chunk_times)
        return StreamResult(
            stream_idx=stream_idx,
            prompt_id=prompt_item["id"],
            ok=True,
            error=None,
            t_send=t_send,
            t_first_token=t_first,
            t_end=t_end,
            prompt_tokens=prompt_tokens,
            completion_tokens=final_comp,
            finish_reason=finish_reason,
            chunk_times=chunk_times,
        )
    except Exception as exc:
        return StreamResult(
            stream_idx=stream_idx,
            prompt_id=prompt_item["id"],
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            t_send=t_send,
            t_first_token=t_first,
            t_end=time.monotonic(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens or len(chunk_times),
            finish_reason=finish_reason,
            chunk_times=chunk_times,
        )
    finally:
        conn.close()


def compute_steady_window(results: list[StreamResult]) -> tuple[float | None, float | None, float | None]:
    good = [r for r in results if r.ok and r.t_first_token is not None and r.chunk_times]
    if len(good) != len(results) or not good:
        return None, None, None
    steady_start = max(r.t_first_token for r in good if r.t_first_token is not None)
    steady_end = min(r.t_end for r in good)
    duration = steady_end - steady_start
    if duration <= 0.1:
        return steady_start, steady_end, None
    steady_tokens = 0.0
    for r in good:
        toks_per_chunk = r.completion_tokens / len(r.chunk_times)
        in_window = sum(1 for t in r.chunk_times if steady_start <= t <= steady_end)
        steady_tokens += in_window * toks_per_chunk
    return steady_start, steady_end, steady_tokens / duration


def run_batch(
    base_url: str,
    model: str,
    prompts: list[dict],
    concurrency: int,
    max_tokens: int,
    temperature: float,
    top_p: float | None,
    reasoning_effort: str | None,
    bust_prefix_cache: bool,
    use_vllm_cache_salt: bool,
    salt_prefix: str,
    engine_log: Path | None,
    sample_gpu: bool,
    sample_interval_ms: int,
    timeout_s: float = 1800.0,
) -> dict:
    if len(prompts) < concurrency:
        raise ValueError(f"need at least {concurrency} distinct prompts, have {len(prompts)}")
    chosen = prompts[:concurrency]
    metrics_before = scrape_metrics(base_url)
    log_offset = engine_log.stat().st_size if (engine_log and engine_log.exists()) else None

    with GpuSampler(interval_ms=sample_interval_ms, enabled=sample_gpu) as sampler:
        t_batch_start = time.monotonic()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(
                    run_one_stream,
                    base_url,
                    model,
                    idx,
                    chosen[idx],
                    max_tokens,
                    temperature,
                    top_p,
                    reasoning_effort,
                    bust_prefix_cache,
                    use_vllm_cache_salt,
                    salt_prefix,
                    timeout_s,
                )
                for idx in range(concurrency)
            ]
            results = [f.result() for f in futs]
        t_batch_end = time.monotonic()
        gpu_samples = sampler.snapshot()

    metrics_after = scrape_metrics(base_url)
    spec_diff = diff_spec_metrics(metrics_before, metrics_after)

    log_info = None
    if engine_log and log_offset is not None and engine_log.exists():
        with engine_log.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(log_offset)
            log_info = parse_engine_log_delta(fh.read())

    if spec_diff is None and log_info and log_info.get("sglang_accept_length_median") is not None:
        spec_diff = {
            "mean_tokens_per_step": log_info["sglang_accept_length_median"],
            "acceptance_rate": None,
            "num_preemptions": log_info.get("preemption_log_lines", 0),
        }
    elif spec_diff is not None and spec_diff.get("mean_tokens_per_step") is None and log_info and log_info.get("sglang_accept_length_median") is not None:
        spec_diff["mean_tokens_per_step"] = log_info["sglang_accept_length_median"]

    ok_results = [r for r in results if r.ok]
    errors = [r.error for r in results if not r.ok]
    batch_wall_s = max(1e-6, t_batch_end - t_batch_start)
    total_out = sum(r.completion_tokens for r in ok_results)
    batch_total_tps = total_out / batch_wall_s

    ttfts = [r.ttft_s for r in ok_results if r.ttft_s is not None]
    per_stream_tps = [r.decode_tps for r in ok_results if r.decode_tps is not None]
    prompt_toks = [r.prompt_tokens for r in ok_results if r.prompt_tokens is not None]

    steady_start, steady_end, steady_decode_tps = compute_steady_window(results)
    gpu_batch = summarize_gpu_samples(gpu_samples, t_batch_start, t_batch_end) if sample_gpu else None
    if sample_gpu and steady_start is not None and steady_end is not None and steady_end > steady_start + 0.1:
        gpu_steady = summarize_gpu_samples(gpu_samples, steady_start, steady_end)
    else:
        gpu_steady = gpu_batch

    return {
        "concurrency": concurrency,
        "ok_streams": len(ok_results),
        "failed_streams": len(errors),
        "errors": errors[:5],
        "batch_wall_s": round(batch_wall_s, 3),
        "total_output_tokens": total_out,
        "prompt_tokens_mean": round(statistics.fmean(prompt_toks), 1) if prompt_toks else None,
        "batch_total_tps": round(batch_total_tps, 2),
        "steady_window_s": round(steady_end - steady_start, 3)
        if (steady_start is not None and steady_end is not None and steady_end > steady_start)
        else 0.0,
        "steady_decode_tps": round(steady_decode_tps, 2) if steady_decode_tps is not None else None,
        "per_stream_decode_tps_median": round(statistics.median(per_stream_tps), 2) if per_stream_tps else None,
        "per_stream_decode_tps_mean": round(statistics.fmean(per_stream_tps), 2) if per_stream_tps else None,
        "ttft_p50_s": round(percentile(ttfts, 50) or 0.0, 3) if ttfts else None,
        "ttft_p95_s": round(percentile(ttfts, 95) or 0.0, 3) if ttfts else None,
        "ttft_max_s": round(max(ttfts), 3) if ttfts else None,
        "spec_decode": spec_diff,
        "gpu_steady": gpu_steady,
        "gpu_batch": gpu_batch,
        "engine_log": log_info,
        "streams": [
            {
                "idx": r.stream_idx,
                "prompt_id": r.prompt_id,
                "ok": r.ok,
                "error": r.error,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "finish_reason": r.finish_reason,
                "ttft_s": round(r.ttft_s, 3) if r.ttft_s is not None else None,
                "decode_tps": round(r.decode_tps, 2) if r.decode_tps is not None else None,
            }
            for r in results
        ],
    }


def aggregate_repeats(runs: list[dict]) -> dict:
    def med(key: str) -> float | None:
        vals = [r[key] for r in runs if r.get(key) is not None]
        return round(statistics.median(vals), 2) if vals else None

    def med_nested(path: tuple[str, ...]) -> float | None:
        vals = []
        for r in runs:
            cur = r
            for part in path:
                if not isinstance(cur, dict) or part not in cur:
                    cur = None
                    break
                cur = cur[part]
            if isinstance(cur, (int, float)):
                vals.append(float(cur))
        return round(statistics.median(vals), 2) if vals else None

    card_ids = sorted(
        {
            cid
            for r in runs
            if isinstance(r.get("gpu_steady"), dict)
            for cid in r["gpu_steady"].get("cards", {})
        }
    )
    cards_summary = {}
    for cid in card_ids:
        cards_summary[cid] = {
            "power_w_mean": med_nested(("gpu_steady", "cards", cid, "power_w_mean")),
            "power_w_p95": med_nested(("gpu_steady", "cards", cid, "power_w_p95")),
            "power_w_max": med_nested(("gpu_steady", "cards", cid, "power_w_max")),
            "sm_clock_mhz_mean": med_nested(("gpu_steady", "cards", cid, "sm_clock_mhz_mean")),
            "gpu_util_pct_mean": med_nested(("gpu_steady", "cards", cid, "gpu_util_pct_mean")),
            "temp_c_max": med_nested(("gpu_steady", "cards", cid, "temp_c_max")),
            "mem_used_mib_max": med_nested(("gpu_steady", "cards", cid, "mem_used_mib_max")),
        }

    return {
        "repeats": len(runs),
        "failed_streams_total": sum(r.get("failed_streams", 0) for r in runs),
        "prompt_tokens_mean": med("prompt_tokens_mean"),
        "batch_total_tps_median": med("batch_total_tps"),
        "steady_decode_tps_median": med("steady_decode_tps"),
        "per_stream_decode_tps_median": med("per_stream_decode_tps_median"),
        "ttft_p50_s_median": med("ttft_p50_s"),
        "ttft_p95_s_median": med("ttft_p95_s"),
        "acceptance_rate_median": med_nested(("spec_decode", "acceptance_rate")),
        "mean_tokens_per_step_median": med_nested(("spec_decode", "mean_tokens_per_step")),
        "preemptions_total": sum(
            int(r["spec_decode"]["num_preemptions"] or 0)
            for r in runs
            if isinstance(r.get("spec_decode"), dict) and r["spec_decode"].get("num_preemptions") is not None
        ),
        "oom_total": sum(
            int(r["engine_log"]["oom_count"])
            for r in runs
            if isinstance(r.get("engine_log"), dict)
        ),
        "gpu_steady_cards": cards_summary,
        "gpu_total_power_w_mean_median": med_nested(("gpu_steady", "total_power_w_mean")),
        "gpu_total_power_w_p95_median": med_nested(("gpu_steady", "total_power_w_p95")),
    }


def format_markdown_table(report: dict) -> str:
    lines = [
        f"### Arm `{report['arm']}` (`{report['model']}`)",
        "",
        "| Workload | Streams | Batch tok/s | Steady decode tok/s | Per-stream tok/s | TTFT p50 / p95 (s) | Accept Len | GPU0 W (mean/p95) | GPU1 W (mean/p95) | Preempt/OOM |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["matrix"]:
        agg = row["summary"]
        c0 = agg["gpu_steady_cards"].get("0", {})
        c1 = agg["gpu_steady_cards"].get("1", {})
        al = f"{agg['mean_tokens_per_step_median']:.2f}" if agg.get("mean_tokens_per_step_median") is not None else "-"
        g0 = f"{c0.get('power_w_mean', '-')}/{c0.get('power_w_p95', '-')}" if c0 else "-"
        g1 = f"{c1.get('power_w_mean', '-')}/{c1.get('power_w_p95', '-')}" if c1 else "-"
        ttft = f"{agg.get('ttft_p50_s_median', '-')} / {agg.get('ttft_p95_s_median', '-')}"
        steady = agg.get("steady_decode_tps_median")
        steady_s = f"{steady:.2f}" if isinstance(steady, (int, float)) else "-"
        lines.append(
            f"| {row['workload']} | {row['level']} | {agg.get('batch_total_tps_median', '-')} | "
            f"{steady_s} | {agg.get('per_stream_decode_tps_median', '-')} | {ttft} | "
            f"{al} | {g0} | {g1} | {agg['preemptions_total']}/{agg['oom_total']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, help="Arm identifier")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--short-levels", default="1,2,4,8,16", help="Comma-separated short concurrency levels (or 'none')")
    parser.add_argument("--long-levels", default="1", help="Comma-separated long concurrency levels (or 'none')")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--reasoning-effort", default="high", help="reasoning_effort value, or 'none' to omit")
    parser.add_argument("--no-bust-prefix-cache", action="store_true", help="Do not prepend unique nonce to bust prefix/radix cache")
    parser.add_argument("--vllm-cache-salt", action="store_true", help="Also send vLLM cache_salt field")
    parser.add_argument("--prompt-bundle", type=Path, help="Load or save deterministic prompt bundle JSON")
    parser.add_argument("--tokenizer", type=Path, help="Model dir for exact token trimming")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--engine-log", type=Path, help="Engine log file for OOM/preemption/status delta")
    parser.add_argument("--no-gpu-sampler", action="store_true", help="Disable nvidia-smi polling")
    parser.add_argument("--sample-ms", type=int, default=200)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    args = parser.parse_args(argv)

    def parse_levels(spec: str) -> list[int]:
        if not spec or spec.strip().lower() == "none":
            return []
        return [int(x.strip()) for x in spec.split(",") if x.strip()]

    short_levels = parse_levels(args.short_levels)
    long_levels = parse_levels(args.long_levels)
    max_short = max(short_levels) if short_levels else 0
    max_long = max(long_levels) if long_levels else 0

    if args.prompt_bundle and args.prompt_bundle.exists():
        bundle = json.loads(args.prompt_bundle.read_text())
    else:
        bundle = build_prompt_bundle(
            repo_root=args.repo_root,
            short_count=max(16, max_short),
            long_count=max(2, max_long),
            tokenizer_dir=args.tokenizer,
        )
        if args.prompt_bundle:
            args.prompt_bundle.parent.mkdir(parents=True, exist_ok=True)
            args.prompt_bundle.write_text(json.dumps(bundle, indent=2))

    effort = None if args.reasoning_effort.lower() == "none" else args.reasoning_effort
    matrix: list[dict] = []

    workloads = [("short", short_levels, bundle["short"]), ("long", long_levels, bundle["long"])]
    for wname, levels, prompts in workloads:
        for level in levels:
            runs = []
            for rep in range(1, args.repeats + 1):
                salt_prefix = f"q4-{args.arm}-{wname}-c{level}-r{rep}"
                print(
                    f"[{args.arm}] workload={wname} streams={level} repeat={rep}/{args.repeats} ...",
                    file=sys.stderr,
                    flush=True,
                )
                res = run_batch(
                    base_url=args.base_url,
                    model=args.model,
                    prompts=prompts,
                    concurrency=level,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    reasoning_effort=effort,
                    bust_prefix_cache=not args.no_bust_prefix_cache,
                    use_vllm_cache_salt=args.vllm_cache_salt,
                    salt_prefix=salt_prefix,
                    engine_log=args.engine_log,
                    sample_gpu=not args.no_gpu_sampler,
                    sample_interval_ms=args.sample_ms,
                    timeout_s=args.timeout_s,
                )
                res["repeat"] = rep
                runs.append(res)
                print(
                    f"  -> batch={res['batch_total_tps']} tok/s, steady={res['steady_decode_tps']} tok/s, "
                    f"per_stream={res['per_stream_decode_tps_median']} tok/s, ttft_p50={res['ttft_p50_s']}s, "
                    f"ok={res['ok_streams']}/{level}",
                    file=sys.stderr,
                    flush=True,
                )
            matrix.append(
                {
                    "workload": wname,
                    "level": level,
                    "summary": aggregate_repeats(runs),
                    "runs": runs,
                }
            )

    report = {
        "schema": "inference-recipes-throughput/1",
        "arm": args.arm,
        "base_url": args.base_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "reasoning_effort": effort,
        "repeats": args.repeats,
        "matrix": matrix,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(format_markdown_table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
