#!/usr/bin/env python3
"""Alexandria Speed-SLA & Held-Out Intelligence Promotion Gate.

Evaluates any OpenAI-compatible model endpoint (live https://llm.automagik.si/v1 or local GPU
worker) against a role's mandatory `speed_sla`, `license_policy`, and held-out prompts in
`intelligence-score/heldout_prompts.json`, emitting an auditable JSON promotion receipt.

A model that cannot run fast on the hardware we serve from is not promoted.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "alex-eval-gate/0.1 (+https://github.com/automagik-si/alexandria)"


@dataclass
class PromptResult:
    prompt_id: str
    category: str
    passed: bool
    http_status: int
    ttft_ms: float
    total_ms: float
    decode_tps: float
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    response_cost_usd: float | None
    failures: list[str] = field(default_factory=list)
    preview: str = ""


@dataclass
class GateVerdict:
    role: str
    candidate_model: str
    candidate_license: str
    endpoint: str
    timestamp_utc: str
    verdict: str  # PASS | REJECT
    quality_pass_rate: float
    prompts_passed: int
    prompts_total: int
    median_decode_tps: float
    p95_ttft_ms: float
    total_cost_usd: float
    speed_sla: dict[str, Any]
    gate_failures: list[str]
    results: list[dict[str, Any]]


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


def evaluate_checks(
    text: str,
    checks: dict[str, Any],
    *,
    reasoning_tokens: int = 0,
) -> list[str]:
    failures: list[str] = []
    cleaned = text.strip()
    if not cleaned:
        failures.append("empty_response")
        return failures

    lower = cleaned.lower()
    words = cleaned.split()

    if "must_contain_any" in checks:
        opts = [str(x) for x in checks["must_contain_any"]]
        if not any(o.lower() in lower for o in opts):
            failures.append(f"missing_any:{opts}")

    if "must_contain_all" in checks:
        for req in checks["must_contain_all"]:
            if str(req).lower() not in lower:
                failures.append(f"missing_required:{req}")

    if "must_not_contain" in checks:
        for bad in checks["must_not_contain"]:
            if str(bad).lower() in lower:
                failures.append(f"contains_forbidden:{bad}")

    if "min_words" in checks and len(words) < int(checks["min_words"]):
        failures.append(f"too_short:{len(words)}<{checks['min_words']}")

    if "max_words" in checks and len(words) > int(checks["max_words"]):
        failures.append(f"too_long:{len(words)}>{checks['max_words']}")

    if checks.get("require_zero_reasoning_tokens") and reasoning_tokens > 0:
        failures.append(f"reasoning_tokens_nonzero:{reasoning_tokens}")

    return failures


def run_streaming_prompt(
    *,
    endpoint: str,
    api_key: str,
    model: str,
    prompt_spec: dict[str, Any],
    timeout_s: float = 90.0,
) -> PromptResult:
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": prompt_spec["messages"],
        "max_tokens": int(prompt_spec.get("max_tokens", 256)),
        "temperature": float(prompt_spec.get("temperature", 0.0)),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {
        "User-Agent": USER_AGENT,
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    chunk_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    response_cost: float | None = None
    status = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = resp.status
            raw_cost = resp.headers.get("x-litellm-response-cost")
            if raw_cost:
                try:
                    response_cost = float(raw_cost)
                except ValueError:
                    response_cost = None

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = ev.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                    details = usage.get("completion_tokens_details") or {}
                    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
                        reasoning_tokens = int(details["reasoning_tokens"])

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
    except urllib.error.HTTPError as err:
        t1 = time.perf_counter()
        err_body = err.read().decode("utf-8", errors="replace")[:200]
        return PromptResult(
            prompt_id=prompt_spec["id"],
            category=prompt_spec["category"],
            passed=False,
            http_status=err.code,
            ttft_ms=round((t1 - t0) * 1000.0, 2),
            total_ms=round((t1 - t0) * 1000.0, 2),
            decode_tps=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            response_cost_usd=None,
            failures=[f"http_error:{err.code}:{err_body}"],
        )
    except Exception as exc:
        t1 = time.perf_counter()
        return PromptResult(
            prompt_id=prompt_spec["id"],
            category=prompt_spec["category"],
            passed=False,
            http_status=0,
            ttft_ms=round((t1 - t0) * 1000.0, 2),
            total_ms=round((t1 - t0) * 1000.0, 2),
            decode_tps=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            response_cost_usd=None,
            failures=[f"transport_error:{exc}"],
        )

    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else total_ms
    decode_s = max(0.001, (t1 - first_tok_t) if first_tok_t is not None else (t1 - t0))

    full_text = "".join(content_chunks).strip()
    if reasoning_tokens == 0 and reasoning_chunks:
        reasoning_tokens = max(1, len("".join(reasoning_chunks)) // 4)
    eff_out_tokens = completion_tokens if completion_tokens > 0 else max(chunk_count, len(full_text) // 4)
    decode_tps = eff_out_tokens / decode_s if eff_out_tokens > 0 else 0.0

    failures = evaluate_checks(
        full_text,
        prompt_spec.get("checks", {}),
        reasoning_tokens=reasoning_tokens,
    )
    return PromptResult(
        prompt_id=prompt_spec["id"],
        category=prompt_spec["category"],
        passed=(len(failures) == 0),
        http_status=status,
        ttft_ms=round(ttft_ms, 2),
        total_ms=round(total_ms, 2),
        decode_tps=round(decode_tps, 2),
        prompt_tokens=prompt_tokens,
        completion_tokens=eff_out_tokens,
        reasoning_tokens=reasoning_tokens,
        response_cost_usd=response_cost,
        failures=failures,
        preview=full_text[:120].replace("\n", " "),
    )


def evaluate_promotion_gate(
    *,
    role: str,
    candidate_model: str,
    candidate_license: str,
    endpoint: str,
    catalog: dict[str, Any],
    results: list[PromptResult],
    min_quality_pass_rate: float = 0.80,
) -> GateVerdict:
    allowlist = {lic.lower() for lic in catalog["license_policy"]["public_billing_allowlist"]}
    role_entry = next((m for m in catalog["public_roster"] if m["model_id"] == role), None)
    if role_entry is None:
        raise ValueError(f"Unknown public role '{role}' in alex-catalog.json")

    sla = dict(role_entry.get("speed_sla") or {})
    gate_failures: list[str] = []

    if candidate_license.lower() not in allowlist:
        gate_failures.append(f"license_rejected:{candidate_license}")

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    pass_rate = (passed_cnt / total) if total > 0 else 0.0
    if pass_rate < min_quality_pass_rate:
        gate_failures.append(f"quality_below_gate:{pass_rate:.2f}<{min_quality_pass_rate:.2f}")

    # Measure steady decode_tps over prompts with >= 10 output tokens (short 1-token answers aren't decode-bound)
    steady_tps = [r.decode_tps for r in results if r.http_status == 200 and r.completion_tokens >= 10]
    if not steady_tps:
        steady_tps = [r.decode_tps for r in results if r.http_status == 200]
    median_tps = round(percentile(steady_tps, 50.0), 2) if steady_tps else 0.0

    ttfts = [r.ttft_ms for r in results if r.http_status == 200]
    p95_ttft = round(percentile(ttfts, 95.0), 2) if ttfts else 999999.0

    min_tps = sla.get("min_per_stream_tps")
    if min_tps is not None and median_tps < float(min_tps):
        gate_failures.append(f"speed_sla_tps_failed:{median_tps:.1f}<{float(min_tps):.1f}")

    max_ttft = sla.get("max_ttft_p95_ms")
    if max_ttft is not None and p95_ttft > float(max_ttft):
        gate_failures.append(f"speed_sla_ttft_failed:{p95_ttft:.1f}ms>{float(max_ttft):.1f}ms")

    if role == "alex-voice" and any(r.reasoning_tokens > 0 for r in results):
        gate_failures.append("voice_reasoning_tokens_nonzero")

    total_cost = round(sum(r.response_cost_usd or 0.0 for r in results), 8)

    return GateVerdict(
        role=role,
        candidate_model=candidate_model,
        candidate_license=candidate_license,
        endpoint=endpoint,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        verdict="PASS" if not gate_failures else "REJECT",
        quality_pass_rate=round(pass_rate, 4),
        prompts_passed=passed_cnt,
        prompts_total=total,
        median_decode_tps=median_tps,
        p95_ttft_ms=p95_ttft,
        total_cost_usd=total_cost,
        speed_sla=sla,
        gate_failures=gate_failures,
        results=[asdict(r) for r in results],
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="https://llm.automagik.si/v1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--roles", default="alex,alex-free,alex-eco,alex-fast,alex-voice,alex-cx", help="Comma-separated alex-* roles to evaluate")
    ap.add_argument("--candidate-model", default="", help="Override API model ID (default: role name)")
    ap.add_argument("--candidate-license", default="apache-2.0")
    ap.add_argument("--catalog", type=Path, default=REPO_ROOT / "alex-catalog.json")
    ap.add_argument("--prompts", type=Path, default=REPO_ROOT / "intelligence-score" / "heldout_prompts.json")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output file")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("ALEX_API_KEY") or os.environ.get("AUTOMAGIK_LLM_API_KEY") or ""
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    prompts_doc = json.loads(args.prompts.read_text(encoding="utf-8"))
    all_prompts = prompts_doc["prompts"]

    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    verdicts: list[dict[str, Any]] = []
    any_failed = False

    for role in roles:
        role_prompts = [p for p in all_prompts if role in p.get("roles", [])]
        if not role_prompts:
            role_prompts = all_prompts[:3]
        target_model = args.candidate_model or role
        results = [
            run_streaming_prompt(
                endpoint=args.endpoint,
                api_key=api_key,
                model=target_model,
                prompt_spec=ps,
            )
            for ps in role_prompts
        ]
        v = evaluate_promotion_gate(
            role=role,
            candidate_model=target_model,
            candidate_license=args.candidate_license,
            endpoint=args.endpoint,
            catalog=catalog,
            results=results,
        )
        verdicts.append(asdict(v))
        if v.verdict != "PASS":
            any_failed = True
        print(
            f"[{v.verdict:6s}] {role:16s} | quality={v.prompts_passed}/{v.prompts_total} ({v.quality_pass_rate*100:.0f}%) "
            f"| decode={v.median_decode_tps:6.1f} tok/s | TTFT p95={v.p95_ttft_ms:6.1f} ms "
            f"| cost=${v.total_cost_usd:.6f} | failures={v.gate_failures}"
        )

    bundle = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": args.endpoint,
        "verdicts": verdicts,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote promotion receipt to {args.out}")

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
