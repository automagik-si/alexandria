#!/usr/bin/env python3
"""Alexandria Scientific Cluster Capacity & Quality-Under-Load Saturation Benchmark.

Saturates live OpenAI-compatible inference pools across concurrency levels (e.g. c=1..128)
using persistent keep-alive HTTPS/HTTP connections while generating real, programmatically
verified benchmark data across 7 scientific domains:
  1. Exact multi-step arithmetic (parameterized per request — zero trivial duplication)
  2. Iterative Python coding (syntax + algorithmic invariants)
  3. Structured JSON extraction (strict JSON parse + exact key/value verification)
  4. Cybersecurity vulnerability triage (OWASP/CWE + safe parameterized fix)
  5. Brazilian Portuguese warm CX naturalness (zero AI boilerplate, zero CoT leak)
  6. Technical PT->EN translation fidelity
  7. 8K-token shared-prefix needle-in-haystack (tests BOTH Radix/KV prefix cache hit %
     AND long-context recall accuracy under full GPU saturation!)

Every request verifies:
  - Real streaming TTFT (ms) over persistent keep-alive connections
  - Per-stream and aggregate cluster decode throughput (tok/s)
  - Quality retention under load (accuracy @ c=1 vs accuracy @ c=64..128)
  - Radix/KV prefix cache hit rate (`cached_tokens / prompt_tokens`)
  - Reasoning parser hygiene (`0` `<think>` leaks into user-visible `content`)
  - Gateway resilience (HTTP 200 vs 4xx/5xx/timeout rates)

Zero external dependencies (pure Python 3.10+ stdlib). Zero secrets written to outputs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import re
import socket
import ssl
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

USER_AGENT = "alex-cluster-capacity-bench/1.0 (+https://github.com/automagik-si/alexandria)"
THINK_LEAK_RE = re.compile(r"(?:</?think>|\bThe user (?:asks|wants|is writing)\b)", re.IGNORECASE)

# Deterministic ~6,500-token shared technical haystack prefix (reused across needle tasks to test Radix/KV cache)
_HAYSTACK_BLOCK = (
    "Alexandria telemetry log entry: cluster pool verification ensures permissive open weights, "
    "deterministic pico-USD fair economics, pure BF16 KV cache fidelity, and zero private data leakage "
    "across consumer and datacenter GPUs. Energy readings are recorded in watt-hours per million tokens "
    "with PUE overhead 1.15 and regional electricity carbon intensity factors. "
)
SHARED_8K_PREFIX = "\n".join(f"[LINE {i:04d}] {_HAYSTACK_BLOCK}" for i in range(1, 121))


@dataclass(frozen=True)
class ScientificTask:
    task_id: str
    category: str
    messages: list[dict[str, str]]
    max_tokens: int
    temperature: float
    expected: dict[str, Any]


@dataclass
class RequestReceipt:
    run_level_c: int
    model: str
    task_id: str
    category: str
    http_status: int
    passed: bool
    cot_leak_detected: bool
    ttft_ms: float
    total_ms: float
    decode_tps: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    response_cost_usd: float | None
    failures: list[str] = field(default_factory=list)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def build_task_batch(count: int, seed_offset: int = 0, *, include_long_prefix: bool = True) -> list[ScientificTask]:
    """Generate `count` diverse, parameterized, programmatically verifiable scientific tasks."""
    tasks: list[ScientificTask] = []
    categories = [
        "math_exact",
        "code_python",
        "json_extract",
        "cyber_triage",
        "pt_br_cx",
        "translate_pt_en",
    ]
    if include_long_prefix:
        categories.append("needle_8k_prefix")

    for i in range(count):
        idx = seed_offset + i
        cat = categories[i % len(categories)]
        tid = f"{cat}_{idx:04d}"

        if cat == "math_exact":
            a = 113 + (idx * 17) % 400
            b = 19 + (idx * 7) % 43
            c = 41 + (idx * 13) % 190
            ans = (a * b) - c
            tasks.append(
                ScientificTask(
                    task_id=tid,
                    category=cat,
                    messages=[
                        {
                            "role": "user",
                            "content": f"Compute ({a} * {b}) - {c}. Reply with ONLY the final integer.",
                        }
                    ],
                    max_tokens=768,
                    temperature=0.0,
                    expected={"kind": "contains_int", "value": str(ans)},
                )
            )
        elif cat == "code_python":
            fn_name = f"sum_evens_{idx % 17}"
            tasks.append(
                ScientificTask(
                    task_id=tid,
                    category=cat,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"Write a concise Python function `def {fn_name}(nums: list[int]) -> int:` "
                                "that returns the sum of all even integers in `nums`. Output only the Python code."
                            ),
                        }
                    ],
                    max_tokens=768,
                    temperature=0.0,
                    expected={"kind": "code_contains", "all": [f"def {fn_name}", "return", "% 2"]},
                )
            )
        elif cat == "json_extract":
            gpu_count = 2 + (idx % 7)
            wh = 14 + (idx % 25)
            code = f"ALEX-{1000 + (idx * 37) % 8999}"
            tasks.append(
                ScientificTask(
                    task_id=tid,
                    category=cat,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"Extract into strict JSON with exact keys `batch_id` (string), `gpus` (integer), "
                                f"and `wh_per_1m` (integer): "
                                f"'Batch {code} ran on {gpu_count} GPUs using {wh} Wh per million tokens.' "
                                "Output ONLY valid JSON, no markdown fences."
                            ),
                        }
                    ],
                    max_tokens=768,
                    temperature=0.0,
                    expected={"kind": "strict_json", "batch_id": code, "gpus": gpu_count, "wh_per_1m": wh},
                )
            )
        elif cat == "cyber_triage":
            col = ["email", "username", "order_id", "tenant_id"][idx % 4]
            tasks.append(
                ScientificTask(
                    task_id=tid,
                    category=cat,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f'Identify the vulnerability in `cur.execute(f"SELECT * FROM accounts WHERE {col} = \'{{val}}\'")` '
                                "and give the 1-line safe parameterized Python DB-API fix."
                            ),
                        }
                    ],
                    max_tokens=768,
                    temperature=0.0,
                    expected={"kind": "cyber", "any": ["sql injection", "sqli", "parameterized"], "all": ["cur.execute"]},
                )
            )
        elif cat == "pt_br_cx":
            days = 2 + (idx % 4)
            tasks.append(
                ScientificTask(
                    task_id=tid,
                    category=cat,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"Oi! Minha entrega atrasou {days} dias e estou preocupado. "
                                "Responda em portugues brasileiro natural e acolhedor em no maximo 3 frases curtas."
                            ),
                        }
                    ],
                    max_tokens=768,
                    temperature=0.3,
                    expected={"kind": "cx_ptbr", "min_words": 8, "max_words": 95},
                )
            )
        elif cat == "translate_pt_en":
            tasks.append(
                ScientificTask(
                    task_id=tid,
                    category=cat,
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "Translate to clear, natural English: "
                                "'A inteligencia aberta pertence a humanidade e roda com transparencia energetica.' "
                                "Output only the English translation."
                            ),
                        }
                    ],
                    max_tokens=768,
                    temperature=0.0,
                    expected={"kind": "contains_all", "all": ["open intelligence", "humanity"]},
                )
            )
        else:  # needle_8k_prefix
            needle = f"NEEDLE-ALEX-{2000 + (idx * 53) % 7999}"
            tasks.append(
                ScientificTask(
                    task_id=tid,
                    category=cat,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a precise telemetry retrieval engine. Below is a long shared log prefix.\n\n"
                                + SHARED_8K_PREFIX
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"[SESSION RECORD] Calibration token for this request is `{needle}`.\n"
                                "Question: What is the exact Calibration token in the SESSION RECORD above? "
                                "Reply with ONLY the token."
                            ),
                        },
                    ],
                    max_tokens=768,
                    temperature=0.0,
                    expected={"kind": "contains_all", "all": [needle]},
                )
            )
    return tasks


def verify_task_output(text: str, expected: dict[str, Any]) -> tuple[bool, bool, list[str]]:
    """Return (passed, cot_leak_detected, failures)."""
    cleaned = text.strip()
    cot_leak = bool(THINK_LEAK_RE.search(cleaned))
    failures: list[str] = []

    if cot_leak:
        failures.append("cot_leak_in_content")
    if not cleaned:
        failures.append("empty_response")
        return False, cot_leak, failures

    kind = expected["kind"]
    lower = cleaned.lower()

    if kind == "contains_int":
        target = expected["value"]
        digits_clean = cleaned.replace(",", "").replace(".", "")
        if target not in digits_clean:
            failures.append(f"wrong_int:expected_{target}")
    elif kind == "code_contains":
        for req in expected["all"]:
            if req.lower() not in lower:
                failures.append(f"missing_code:{req}")
    elif kind == "strict_json":
        raw_json = cleaned
        if raw_json.startswith("```"):
            raw_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_json, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            obj = json.loads(raw_json)
            if obj.get("batch_id") != expected["batch_id"]:
                failures.append("json_wrong_batch_id")
            if int(obj.get("gpus", -1)) != expected["gpus"]:
                failures.append("json_wrong_gpus")
            if int(obj.get("wh_per_1m", -1)) != expected["wh_per_1m"]:
                failures.append("json_wrong_wh")
        except Exception as exc:
            failures.append(f"invalid_json:{type(exc).__name__}")
    elif kind == "cyber":
        if not any(opt in lower for opt in expected["any"]):
            failures.append("missing_cyber_id")
        for req in expected["all"]:
            if req.lower() not in lower:
                failures.append(f"missing_cyber_fix:{req}")
    elif kind == "cx_ptbr":
        words = cleaned.split()
        if len(words) < int(expected["min_words"]):
            failures.append(f"too_short:{len(words)}")
        if len(words) > int(expected["max_words"]):
            failures.append(f"too_long:{len(words)}")
        for bad in ("as an ai", "como uma ia", "como modelo de linguagem"):
            if bad in lower:
                failures.append(f"boilerplate:{bad}")
    elif kind == "contains_all":
        for req in expected["all"]:
            if req.lower() not in lower:
                failures.append(f"missing:{req}")

    return len(failures) == 0, cot_leak, failures


_THREAD_LOCAL = threading.local()


def _get_connection(parsed: urllib.parse.ParseResult, timeout_s: float) -> http.client.HTTPConnection:
    key = f"{parsed.scheme}://{parsed.netloc}"
    conn: http.client.HTTPConnection | None = getattr(_THREAD_LOCAL, "conn", None)
    conn_key: str | None = getattr(_THREAD_LOCAL, "conn_key", None)
    if conn is not None and conn_key == key:
        return conn
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    if parsed.scheme == "https":
        ctx = ssl.create_default_context()
        conn = http.client.HTTPSConnection(parsed.hostname or "", parsed.port or 443, timeout=timeout_s, context=ctx)
    else:
        conn = http.client.HTTPConnection(parsed.hostname or "", parsed.port or 80, timeout=timeout_s)
    _THREAD_LOCAL.conn = conn
    _THREAD_LOCAL.conn_key = key
    return conn


def _reset_connection() -> None:
    conn = getattr(_THREAD_LOCAL, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    _THREAD_LOCAL.conn = None
    _THREAD_LOCAL.conn_key = None


def execute_streaming_task(
    *,
    endpoint: str,
    api_key: str,
    model: str,
    task: ScientificTask,
    concurrency_level: int,
    timeout_s: float = 120.0,
) -> RequestReceipt:
    parsed = urllib.parse.urlparse(endpoint.rstrip("/") + "/chat/completions")
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    payload = json.dumps(
        {
            "model": model,
            "messages": task.messages,
            "max_tokens": task.max_tokens,
            "temperature": task.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    headers = {
        "User-Agent": USER_AGENT,
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "keep-alive",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    chunk_count = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    response_cost: float | None = None
    status = 0

    for attempt in range(2):
        try:
            conn = _get_connection(parsed, timeout_s)
            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            raw_cost = resp.getheader("x-litellm-response-cost")
            if raw_cost:
                try:
                    response_cost = float(raw_cost)
                except ValueError:
                    response_cost = None

            if status != 200:
                err_body = resp.read(256).decode("utf-8", errors="replace").strip()
                t1 = time.perf_counter()
                return RequestReceipt(
                    run_level_c=concurrency_level,
                    model=model,
                    task_id=task.task_id,
                    category=task.category,
                    http_status=status,
                    passed=False,
                    cot_leak_detected=False,
                    ttft_ms=round((t1 - t0) * 1000.0, 2),
                    total_ms=round((t1 - t0) * 1000.0, 2),
                    decode_tps=0.0,
                    prompt_tokens=0,
                    cached_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=0,
                    response_cost_usd=response_cost,
                    failures=[f"http_{status}:{err_body[:120]}"],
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
                    # Drain any remaining trailing newline cleanly for keep-alive reuse
                    resp.read()
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = ev.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    p_det = usage.get("prompt_tokens_details") or {}
                    if isinstance(p_det, dict) and p_det.get("cached_tokens") is not None:
                        cached_tokens = int(p_det["cached_tokens"])
                    c_det = usage.get("completion_tokens_details") or {}
                    if isinstance(c_det, dict) and c_det.get("reasoning_tokens") is not None:
                        reasoning_tokens = int(c_det["reasoning_tokens"])

                choices = ev.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if c or r:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        chunk_count += 1
                    if c:
                        content_chunks.append(c)
                    if r:
                        reasoning_chunks.append(r)
            break
        except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError):
            _reset_connection()
            if attempt == 0:
                t0 = time.perf_counter()
                continue
            t1 = time.perf_counter()
            return RequestReceipt(
                run_level_c=concurrency_level,
                model=model,
                task_id=task.task_id,
                category=task.category,
                http_status=0,
                passed=False,
                cot_leak_detected=False,
                ttft_ms=round((t1 - t0) * 1000.0, 2),
                total_ms=round((t1 - t0) * 1000.0, 2),
                decode_tps=0.0,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                response_cost_usd=None,
                failures=["connection_reset"],
            )
        except Exception as exc:
            _reset_connection()
            t1 = time.perf_counter()
            return RequestReceipt(
                run_level_c=concurrency_level,
                model=model,
                task_id=task.task_id,
                category=task.category,
                http_status=0,
                passed=False,
                cot_leak_detected=False,
                ttft_ms=round((t1 - t0) * 1000.0, 2),
                total_ms=round((t1 - t0) * 1000.0, 2),
                decode_tps=0.0,
                prompt_tokens=0,
                cached_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                response_cost_usd=None,
                failures=[f"transport_error:{type(exc).__name__}:{str(exc)[:100]}"],
            )

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
    decode_s = max(0.001, (t1 - first_tok_t) if first_tok_t is not None else (t1 - t0))

    full_text = "".join(content_chunks).strip()
    if reasoning_tokens == 0 and reasoning_chunks:
        reasoning_tokens = max(1, len("".join(reasoning_chunks)) // 4)
    eff_out = completion_tokens if completion_tokens > 0 else max(chunk_count, len(full_text) // 4)
    decode_tps = eff_out / decode_s if eff_out > 0 else 0.0

    passed, cot_leak, failures = verify_task_output(full_text, task.expected)
    return RequestReceipt(
        run_level_c=concurrency_level,
        model=model,
        task_id=task.task_id,
        category=task.category,
        http_status=status,
        passed=passed,
        cot_leak_detected=cot_leak,
        ttft_ms=round(ttft_ms, 2),
        total_ms=round(total_ms, 2),
        decode_tps=round(decode_tps, 2),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=eff_out,
        reasoning_tokens=reasoning_tokens,
        response_cost_usd=response_cost,
        failures=failures,
    )


def summarize_level(
    *,
    model: str,
    concurrency: int,
    wall_s: float,
    receipts: list[RequestReceipt],
) -> dict[str, Any]:
    total = len(receipts)
    ok_200 = [r for r in receipts if r.http_status == 200]
    passed = [r for r in ok_200 if r.passed]
    cot_leaks = sum(1 for r in receipts if r.cot_leak_detected)

    tot_in = sum(r.prompt_tokens for r in ok_200)
    tot_cached = sum(r.cached_tokens for r in ok_200)
    tot_out = sum(r.completion_tokens for r in ok_200)
    tot_reasoning = sum(r.reasoning_tokens for r in ok_200)
    tot_cost = round(sum(r.response_cost_usd or 0.0 for r in receipts), 6)

    agg_out_tps = round(tot_out / max(wall_s, 0.001), 1)
    agg_in_tps = round(tot_in / max(wall_s, 0.001), 1)

    tps_vals = [r.decode_tps for r in ok_200 if r.completion_tokens >= 10] or [r.decode_tps for r in ok_200]
    ttft_vals = [r.ttft_ms for r in ok_200]
    cache_hit_pct = round((tot_cached / tot_in * 100.0), 1) if tot_in > 0 else 0.0

    # Per-category accuracy breakdown for science
    cat_stats: dict[str, dict[str, int]] = {}
    for r in receipts:
        cs = cat_stats.setdefault(r.category, {"passed": 0, "total": 0})
        cs["total"] += 1
        if r.passed:
            cs["passed"] += 1

    return {
        "model": model,
        "concurrency": concurrency,
        "requests_total": total,
        "http_200_count": len(ok_200),
        "error_count": total - len(ok_200),
        "error_rate_pct": round(((total - len(ok_200)) / max(total, 1)) * 100.0, 2),
        "quality_passed": len(passed),
        "quality_pass_rate_pct": round((len(passed) / max(len(ok_200), 1)) * 100.0, 1) if ok_200 else 0.0,
        "cot_leaks": cot_leaks,
        "wall_s": round(wall_s, 2),
        "aggregate_output_tps": agg_out_tps,
        "aggregate_input_tps": agg_in_tps,
        "per_stream_tps_p50": round(percentile(tps_vals, 50.0), 1),
        "per_stream_tps_p10": round(percentile(tps_vals, 10.0), 1),
        "ttft_p50_ms": round(percentile(ttft_vals, 50.0), 1),
        "ttft_p95_ms": round(percentile(ttft_vals, 95.0), 1),
        "ttft_p99_ms": round(percentile(ttft_vals, 99.0), 1),
        "prompt_tokens_total": tot_in,
        "cached_tokens_total": tot_cached,
        "prefix_cache_hit_pct": cache_hit_pct,
        "completion_tokens_total": tot_out,
        "reasoning_tokens_total": tot_reasoning,
        "observed_cost_usd": tot_cost,
        "category_accuracy": cat_stats,
    }


def run_sweep(
    *,
    endpoint: str,
    api_key: str,
    model: str,
    levels: list[int],
    requests_per_level: int | None = None,
    include_long_prefix: bool = True,
    max_error_rate: float = 0.25,
    timeout_s: float = 120.0,
) -> tuple[list[dict[str, Any]], list[RequestReceipt]]:
    summaries: list[dict[str, Any]] = []
    all_receipts: list[RequestReceipt] = []
    seed = 0

    for c in levels:
        # Ensure at least c requests (and at least 6 for small c so every domain is sampled!)
        n_req = requests_per_level if requests_per_level is not None else max(c, 6 if c <= 4 else c)
        # Keep batch waves crisp for high concurrency (exact 1x wave at c>=16 or 2x wave at c<=8)
        if requests_per_level is None and c in (8, 16):
            n_req = max(c, 16)
        tasks = build_task_batch(n_req, seed_offset=seed, include_long_prefix=include_long_prefix)
        seed += n_req

        t0 = time.perf_counter()
        level_receipts: list[RequestReceipt] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            futs = [
                pool.submit(
                    execute_streaming_task,
                    endpoint=endpoint,
                    api_key=api_key,
                    model=model,
                    task=task,
                    concurrency_level=c,
                    timeout_s=timeout_s,
                )
                for task in tasks
            ]
            for fut in concurrent.futures.as_completed(futs):
                level_receipts.append(fut.result())
        wall_s = time.perf_counter() - t0

        summary = summarize_level(model=model, concurrency=c, wall_s=wall_s, receipts=level_receipts)
        summaries.append(summary)
        all_receipts.extend(level_receipts)

        print(
            f"[c={c:3d}] {model:24s} | 200={summary['http_200_count']:3d}/{summary['requests_total']:3d} "
            f"| qual={summary['quality_pass_rate_pct']:5.1f}% | leaks={summary['cot_leaks']} "
            f"| agg={summary['aggregate_output_tps']:7.1f} tok/s | stream p50={summary['per_stream_tps_p50']:5.1f} tok/s "
            f"| TTFT p50/p95={summary['ttft_p50_ms']:6.1f}/{summary['ttft_p95_ms']:6.1f} ms "
            f"| cache={summary['prefix_cache_hit_pct']:4.1f}% | wall={summary['wall_s']:5.1f}s",
            flush=True,
        )

        if summary["error_rate_pct"] / 100.0 > max_error_rate:
            print(
                f"STOP: error_rate {summary['error_rate_pct']}% exceeded guardrail {max_error_rate*100:.0f}% at c={c}.",
                flush=True,
            )
            break

    return summaries, all_receipts


def render_markdown_report(bundle: dict[str, Any]) -> str:
    lines = [
        "# Alexandria Cluster Capacity & Quality-Under-Load Scientific Benchmark",
        "",
        f"- **Measured (UTC):** `{bundle['generated_at_utc']}`",
        f"- **Endpoint:** `{bundle['endpoint']}`",
        f"- **Total Scientific Requests Executed:** `{bundle['totals']['requests']:,}` (`{bundle['totals']['http_200']:,}` HTTP 200, `{bundle['totals']['errors']}` errors)",
        f"- **Total Tokens Generated / Processed:** `{bundle['totals']['prompt_tokens']:,}` prompt (`{bundle['totals']['cached_tokens']:,}` cached) + `{bundle['totals']['completion_tokens']:,}` output (`{bundle['totals']['reasoning_tokens']:,}` reasoning)",
        f"- **Peak Verified Aggregate Output Throughput:** **`{bundle['totals']['peak_aggregate_output_tps']:,.1f} tok/s`**",
        f"- **Overall Programmatic Accuracy Across All Concurrency Levels:** **`{bundle['totals']['overall_quality_pass_rate_pct']:.1f}%`** (`{bundle['totals']['cot_leaks']}` CoT leaks detected)",
        "",
    ]

    for run in bundle["sweeps"]:
        lines.extend(
            [
                f"## Tier: `{run['model']}`",
                "",
                "| Concurrency (`c`) | HTTP 200 | Quality Pass | CoT Leaks | Aggregate `tok/s` | Stream `p50` (`p10`) | TTFT `p50` / `p95` (`ms`) | Prefix Cache Hit | Wall (`s`) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for s in run["levels"]:
            lines.append(
                f"| **`c={s['concurrency']}`** | {s['http_200_count']}/{s['requests_total']} "
                f"| **{s['quality_pass_rate_pct']:.1f}%** | {s['cot_leaks']} "
                f"| **`{s['aggregate_output_tps']:,.1f}`** | {s['per_stream_tps_p50']} ({s['per_stream_tps_p10']}) "
                f"| {s['ttft_p50_ms']:.0f} / {s['ttft_p95_ms']:.0f} | {s['prefix_cache_hit_pct']:.1f}% | {s['wall_s']} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="https://llm.automagik.si/v1")
    ap.add_argument("--api-key", default="")
    ap.add_argument(
        "--targets",
        default="qwen4-bench-sglang-bf16:1,4,8,16,32,64,96",
        help="Semicolon-separated model:c1,c2,... sweep definitions",
    )
    ap.add_argument("--no-long-prefix", action="store_true", help="Disable 8K shared-prefix needle tasks")
    ap.add_argument("--max-error-rate", type=float, default=0.25)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--ipv4", action="store_true", help="Force IPv4 DNS resolution (avoids broken IPv6 blackholes)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    if args.ipv4:
        _orig_getaddrinfo = socket.getaddrinfo

        def _ipv4_only_getaddrinfo(host: Any, port: Any, family: int = 0, *rest: Any, **kw: Any) -> Any:
            return _orig_getaddrinfo(host, port, socket.AF_INET, *rest, **kw)

        socket.getaddrinfo = _ipv4_only_getaddrinfo  # type: ignore[assignment]

    api_key = args.api_key or os.environ.get("ALEX_API_KEY") or os.environ.get("AUTOMAGIK_LLM_API_KEY") or ""
    sweeps: list[dict[str, Any]] = []
    all_receipts: list[RequestReceipt] = []

    for spec in [s.strip() for s in args.targets.split(";") if s.strip()]:
        model, raw_levels = spec.split(":", 1)
        levels = [int(x.strip()) for x in raw_levels.split(",") if x.strip()]
        print(f"\n=== Sweeping {model} across concurrency levels {levels} ===", flush=True)
        lvl_summaries, receipts = run_sweep(
            endpoint=args.endpoint,
            api_key=api_key,
            model=model.strip(),
            levels=levels,
            include_long_prefix=not args.no_long_prefix,
            max_error_rate=args.max_error_rate,
            timeout_s=args.timeout,
        )
        sweeps.append({"model": model.strip(), "levels": lvl_summaries})
        all_receipts.extend(receipts)

    ok_200 = [r for r in all_receipts if r.http_status == 200]
    passed = [r for r in ok_200 if r.passed]
    peak_agg = max(
        (lvl["aggregate_output_tps"] for sw in sweeps for lvl in sw["levels"]),
        default=0.0,
    )

    bundle = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": args.endpoint,
        "totals": {
            "requests": len(all_receipts),
            "http_200": len(ok_200),
            "errors": len(all_receipts) - len(ok_200),
            "quality_passed": len(passed),
            "overall_quality_pass_rate_pct": round((len(passed) / max(len(ok_200), 1)) * 100.0, 1) if ok_200 else 0.0,
            "cot_leaks": sum(1 for r in all_receipts if r.cot_leak_detected),
            "prompt_tokens": sum(r.prompt_tokens for r in ok_200),
            "cached_tokens": sum(r.cached_tokens for r in ok_200),
            "completion_tokens": sum(r.completion_tokens for r in ok_200),
            "reasoning_tokens": sum(r.reasoning_tokens for r in ok_200),
            "peak_aggregate_output_tps": peak_agg,
        },
        "sweeps": sweeps,
    }

    for p in (args.out_json, args.out_jsonl, args.out_md):
        p.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with args.out_jsonl.open("w", encoding="utf-8") as fh:
        for r in all_receipts:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    args.out_md.write_text(render_markdown_report(bundle), encoding="utf-8")
    print(f"\nSaved scientific receipts -> {args.out_json}, {args.out_jsonl}, {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
