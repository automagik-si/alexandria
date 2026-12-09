#!/usr/bin/env python3
"""
Alex Bench — LangWatch "Context Tax" Calibration Benchmark for Alex (Qwen4-35B-A3B-NVFP4 + fp4_e4m3_block16 KV)

Directly calibrates the empirical claims from Rogerio Chaves / LangWatch
("The Context Tax: When to Compact Your Coding Agent", 287,748 API calls)
against measured live silicon behavior on Alex:

  Part A — Agentic Context-Rot Quality Curve [16K, 32K, 64K, 128K, 192K, 235K]:
    1. verbatim_edit  : Exact character-for-character code/CLI recall buried inside noisy
                        pytest/tsc/git-diff tool outputs (LangWatch's 18-20% building failure mode).
    2. nolima_sem     : Zero-lexical-overlap semantic needle (stresses sparse QSA indexer_budget=2048
                        & GDN linear attention where keyword overlap cannot rescue retrieval).
    3. multi_override : Conflicting PR/config edits across early/mid/late session depth.

  Part B — Multi-Turn Radix-Cached Step Economics [32K, 64K, 128K, 192K, 235K]:
    Simulates LangWatch's exact measured steady-state coding-agent growth (+1,470 fresh tokens/step)
    for 5 consecutive turns per depth, measuring:
      - Cold prefill TTFT (s) & tok/s
      - Warm Radix-cached TTFT (s), actual cached_tokens/prompt_tokens hit rate
      - Decode throughput (tok/s) at depth C
      - Self-hosted GPU cost/step ($1.57/h PRO 6000) vs cloud API C^2.55 cache-read billing

  Part C — Compaction Counterfactual A/B (at 160K session depth):
    Compares 3 strategies on the exact same verbatim-edit + state-tracking suite:
      1. raw_160k          : Full uncompacted 160K window
      2. lossy_digest_4k   : LangWatch's observed median compaction (~4K summary, 0.8% survival)
      3. digest_plus_32k   : 4K summary + 32K preserved verbatim tail (LangWatch's recommended fix)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

# Realistic noisy coding-agent tool outputs (pytest, tsc, git diff, cargo check, docker logs)
NOISY_TOOL_BLOCKS = [
    """$ pytest tests/unit/test_scheduler.py -q
......................................................
54 passed, 2 warnings in 4.18s
$ git status --short
 M src/runtime/scheduler.py
 M src/runtime/kv_pool.py
?? tmp/profile_trace.json""",
    """$ pnpm --filter @app/web typecheck
> @app/web@2.14.0 typecheck
> tsc --noEmit --pretty false
src/components/TableView.tsx(142,19): info TS6133: 'prevOffset' is declared but its value is never read.
Done in 3.42s.""",
    """$ cargo test --workspace --lib
   Compiling alex-core v0.18.4 (/workspace/crates/alex-core)
   Compiling alex-router v0.18.4 (/workspace/crates/alex-router)
running 87 tests
test router::tests::route_header_precedence ... ok
test router::tests::radix_prefix_stability ... ok
test result: ok. 87 passed; 0 failed; 0 ignored; finished in 1.94s""",
    """$ git diff --stat HEAD~3..HEAD
 crates/alex-agentd/src/stream.rs    | 48 +++++++++++++++++++-----------
 crates/alex-agentd/src/compactor.rs | 91 ++++++++++++++++++++++++++++++++++++++------------
 tests/integration/replay_test.rs    | 63 +++++++++++++++++++++++++++++++++++
 3 files changed, 159 insertions(+), 43 deletions(-)""",
    """$ rg -n "max_tokens|retry_after" apps/landing/functions/api/
apps/landing/functions/api/chat.js:18:const MAX_TOKENS = 256;
apps/landing/functions/api/chat.js:94:const retryAfter = Math.max(1, Math.min(3600, parsed));
apps/landing/functions/api/health.js:12:return new Response(JSON.stringify({ ok: true }));""",
    """$ curl -sS http://127.0.0.1:8080/metrics | head -n 6
# HELP http_requests_total Total HTTP requests
http_requests_total{route="/v1/chat/completions",status="200"} 18421
http_requests_total{route="/v1/models",status="200"} 942
process_resident_memory_bytes 1.482e+09""",
]

# NoLiMa-style zero-lexical-overlap pairs:
# The fact uses concrete entities/events with ZERO shared content words with the question!
NOLIMA_SCENARIOS = [
    {
        "fact": "Engineer note (archived): Whenever Lucas Mendes deploys on Fridays, he always flies to Porto Alegre to visit his sister's bakery near Guaíba Lake.",
        "question": "Which team member travels to Rio Grande do Sul at the end of the workweek for a family pastry shop?",
        "expected": "Lucas Mendes",
    },
    {
        "fact": "Ops log (archived): The legacy billing daemon nicknamed 'Pequi' writes its daily ledger strictly in UTC-03 using SQLite WAL mode inside /srv/ledgers/cerrado.db.",
        "question": "What is the codename of the older invoicing service that persists local embedded-database accounting records on Brasília time?",
        "expected": "Pequi",
    },
    {
        "fact": "Incident memo (archived): Marina Alencar replaced the faulty 48V power brick on rack B-14 with a Delta DPS-1600AB unit after the thunderstorm knocked out phase two.",
        "question": "Who swapped out the damaged electrical supply hardware in the server cabinet following the lightning outage?",
        "expected": "Marina Alencar",
    },
    {
        "fact": "Architecture note (archived): Client tier 'Araucária' enforces a mandatory 72-hour cooling-off pause before irreversible shard deletion completes.",
        "question": "Which customer subscription level requires waiting three full days prior to permanent storage removal?",
        "expected": "Araucária",
    },
    {
        "fact": "Release ticket (archived): Henrique Duarte switched the nocturnal backup cron from zstd level 19 to lz4 because NVMe throughput saturated below 180 MB/s.",
        "question": "Which developer changed the overnight archive compression algorithm to a faster codec due to slow disk write speeds?",
        "expected": "Henrique Duarte",
    },
    {
        "fact": "Security memo (archived): The emergency break-glass YubiKey labeled 'Capivara-07' is sealed inside the second-floor fireproof safe in Campinas.",
        "question": "What is the tag printed on the backup hardware authentication token stored in the São Paulo interior vault?",
        "expected": "Capivara-07",
    },
]

CHARS_PER_TOK = 2.88  # calibrated directly from live Qwen4 BPE on noisy pytest/tsc/git logs (80,674 / 65,536 = 1.231x)


def build_agent_noise(rng: random.Random, target_tokens: int, prefix: str = "T") -> str:
    target_chars = max(200, int(target_tokens * CHARS_PER_TOK))
    out: list[str] = []
    cur = 0
    step = 0
    while cur < target_chars:
        blk = NOISY_TOOL_BLOCKS[(step + rng.randrange(len(NOISY_TOOL_BLOCKS))) % len(NOISY_TOOL_BLOCKS)]
        entry = f"--- [tool_call #{prefix}{step:04d} | id={rng.randint(10000,99999)} | exit=0] ---\n{blk}"
        out.append(entry)
        cur += len(entry) + 1
        step += 1
    return "\n".join(out)


def make_verbatim_edit(rng: random.Random, target_tokens: int) -> tuple[str, dict]:
    """Plant an exact 3-line code snippet + literal connection flag at 20% depth; demand char-for-char reproduction."""
    fn_name = f"reconcile_{rng.choice(['ledger', 'quota', 'cursor', 'epoch'])}_{rng.randint(10, 99)}"
    magic_flag = f"--tx-salt=0x{rng.randint(0x100000, 0xFFFFFF):06x} --window-ms={rng.randint(1200, 9800)}"
    exact_line = f"    if delta_ms > {rng.randint(250, 890)} and flags == \"{magic_flag}\": return False"

    early = build_agent_noise(rng, int(target_tokens * 0.20), "VE1")
    late = build_agent_noise(rng, int(target_tokens * 0.80), "VE2")
    file_read = (
        f"\n--- [tool_call read_file src/core/{fn_name}.py] ---\n"
        f"def {fn_name}(delta_ms: int, flags: str) -> bool:\n"
        f"{exact_line}\n"
        f"    return True\n"
        f"--- [end read_file] ---\n"
    )
    prompt = (
        "You are a coding agent resuming a long session. Below is the full tool transcript.\n\n"
        + early
        + file_read
        + late
        + f"\n\nTASK: To prepare a verbatim search-and-replace patch for `src/core/{fn_name}.py`, "
        f"output ONLY the exact `if delta_ms ...` line from `{fn_name}` character-for-character (no markdown fences, no commentary)."
    )
    return prompt, {"expected_exact": exact_line.strip(), "fn_name": fn_name}


def make_nolima_sem(rng: random.Random, target_tokens: int) -> tuple[str, dict]:
    """Zero-lexical-overlap semantic needle buried at random depth [15%, 45%, 75%] inside code/ops noise."""
    sc = NOLIMA_SCENARIOS[rng.randrange(len(NOLIMA_SCENARIOS))]
    depth = rng.choice([0.15, 0.45, 0.75])
    early = build_agent_noise(rng, int(target_tokens * depth), "NL1")
    late = build_agent_noise(rng, int(target_tokens * (1.0 - depth)), "NL2")
    prompt = (
        "Review the full engineering session transcript below carefully.\n\n"
        + early
        + f"\n\n[SESSION NOTE]: {sc['fact']}\n\n"
        + late
        + f"\n\nQUESTION: {sc['question']} Reply with ONLY the exact name/codename."
    )
    return prompt, {"expected": sc["expected"], "depth": depth}


def make_multi_override(rng: random.Random, target_tokens: int) -> tuple[str, dict]:
    """3 conflicting PR/config updates across 15%, 55%, 85% depth + 2 decoy services."""
    svc = f"svc-{rng.choice(['billing', 'ingest', 'router', 'gateway'])}-{rng.randint(10, 99)}"
    decoy = f"svc-{rng.choice(['metrics', 'mailer', 'search'])}-{rng.randint(10, 99)}"
    p1, p2, p3 = rng.sample([14, 28, 42, 64, 96, 128, 192, 256], 3)
    d_val = rng.choice([77, 88, 99])

    s0 = build_agent_noise(rng, int(target_tokens * 0.15), "MO0")
    s1 = build_agent_noise(rng, int(target_tokens * 0.40), "MO1")
    s2 = build_agent_noise(rng, int(target_tokens * 0.30), "MO2")
    s3 = build_agent_noise(rng, int(target_tokens * 0.15), "MO3")
    prompt = (
        "Below is a chronological coding & ops transcript. Later commits override earlier ones.\n\n"
        + s0
        + f"\n[COMMIT #1]: Set `{svc}` max_pool_conns = {p1}; `{decoy}` max_pool_conns = {d_val}.\n"
        + s1
        + f"\n[COMMIT #2]: Override `{svc}` max_pool_conns = {p2} after load test.\n"
        + s2
        + f"\n[COMMIT #3 (HEAD)]: Final hotfix sets `{svc}` max_pool_conns = {p3}.\n"
        + s3
        + f"\n\nQUESTION: At HEAD, what is the active `max_pool_conns` integer for `{svc}`? Reply with ONLY the integer."
    )
    return prompt, {"expected": str(p3), "superseded": [str(p1), str(p2)]}


def call_stream(url: str, model: str, messages: list[dict], max_tokens: int = 128, thinking: bool = False) -> dict:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": messages,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    parts: list[str] = []
    usage: dict = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content")
                if txt and ttft is None:
                    ttft = time.perf_counter() - t0
                if delta.get("content"):
                    parts.append(delta["content"])
    elapsed = time.perf_counter() - t0
    return {
        "content": "".join(parts),
        "finish_reason": finish_reason,
        "usage": usage,
        "ttft_s": round(ttft, 4) if ttft is not None else None,
        "elapsed_s": round(elapsed, 4),
    }


def score_task(task: str, meta: dict, raw: str) -> float:
    txt = (raw or "").strip().strip("`").strip()
    if task == "verbatim_edit":
        return 1.0 if meta["expected_exact"] in txt else 0.0
    if task == "nolima_sem":
        return 1.0 if meta["expected"].lower() in txt.lower() else 0.0
    if task == "multi_override":
        nums = re.findall(r"\b\d+\b", txt)
        return 1.0 if (nums and nums[-1] == meta["expected"]) else 0.0
    return 0.0


def run_part_a(url: str, model: str, lengths: list[int], seeds: int, concurrency: int) -> list[dict]:
    print(f"\n=== PART A: Agentic Context-Rot Quality Curve (lengths={lengths}, seeds={seeds}) ===", flush=True)
    builders = {
        "verbatim_edit": make_verbatim_edit,
        "nolima_sem": make_nolima_sem,
        "multi_override": make_multi_override,
    }
    curve = []
    for L in lengths:
        jobs = [(L, t, s) for t in builders for s in range(seeds)]

        def run_one(job):
            L_, task, seed = job
            rng = random.Random(77000 + L_ * 31 + list(builders).index(task) * 13 + seed)
            prompt, meta = builders[task](rng, L_)
            try:
                res = call_stream(url, model, [{"role": "user", "content": prompt}], max_tokens=128, thinking=False)
                sc = score_task(task, meta, res["content"])
                return {
                    "task": task, "seed": seed, "ok": True, "score": sc,
                    "prompt_tokens": res["usage"].get("prompt_tokens"),
                    "ttft_s": res["ttft_s"], "elapsed_s": res["elapsed_s"],
                    "reply": res["content"][:140],
                }
            except Exception as exc:
                return {"task": task, "seed": seed, "ok": False, "score": 0.0, "error": str(exc)[:160]}

        l_res = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for r in ex.map(run_one, jobs):
                l_res.append(r)

        ptoks = [r["prompt_tokens"] for r in l_res if r.get("prompt_tokens")]
        ttfts = [r["ttft_s"] for r in l_res if r.get("ttft_s") is not None]
        by_task = {t: round(100.0 * statistics.mean(r["score"] for r in l_res if r["task"] == t), 1) for t in builders}
        overall = round(100.0 * statistics.mean(r["score"] for r in l_res), 1)
        row = {
            "target_len": L,
            "mean_prompt_tokens": round(statistics.mean(ptoks)) if ptoks else None,
            "overall_pct": overall,
            "by_task_pct": by_task,
            "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else None,
            "errors": sum(1 for r in l_res if not r["ok"]),
            "trials": l_res,
        }
        curve.append(row)
        print(
            f"  [PartA L={L:>6}] tok={row['mean_prompt_tokens']:>6} | overall={overall:5.1f}% | "
            f"verbatim={by_task['verbatim_edit']:5.1f}% nolima={by_task['nolima_sem']:5.1f}% "
            f"override={by_task['multi_override']:5.1f}% | p50_ttft={row['ttft_p50_s']:5.2f}s | errs={row['errors']}",
            flush=True,
        )
    return curve


def run_part_b(url: str, model: str, depths: list[int], steps_per_depth: int = 5, step_delta_tokens: int = 1470) -> list[dict]:
    """
    Simulate LangWatch's exact multi-turn coding-agent loop (+1,470 fresh tokens/step)
    to measure SGLang RadixAttention cache-hit TTFT, decode tok/s, and self-hosted GPU cost/step!
    """
    print(f"\n=== PART B: Multi-Turn Radix-Cached Agent Economics (+{step_delta_tokens} tok/step x {steps_per_depth} turns) ===", flush=True)
    rows = []
    for D in depths:
        rng = random.Random(99000 + D)
        base_context = build_agent_noise(rng, D, f"RADIX{D}")
        messages = [
            {"role": "system", "content": "You are Alex, a precise software engineering agent. Be concise."},
            {"role": "user", "content": f"Repository context snapshot:\n{base_context}\n\nAcknowledge snapshot readiness in 25 words."},
        ]
        turn_stats = []
        aborted = False
        for step_idx in range(steps_per_depth):
            if step_idx > 0:
                delta_log = build_agent_noise(rng, step_delta_tokens, f"D{D}S{step_idx}")
                messages.append({
                    "role": "user",
                    "content": f"Step {step_idx} tool output:\n{delta_log}\n\nSummarize the latest test status in 35 words.",
                })
            try:
                res = call_stream(url, model, messages, max_tokens=96, thinking=False)
            except Exception as exc:
                print(f"  [PartB D={D}] ERR step={step_idx}: {exc}", flush=True)
                aborted = True
                break
            messages.append({"role": "assistant", "content": res["content"] or "OK"})
            u = res["usage"]
            ptok = u.get("prompt_tokens") or 0
            ctok = u.get("completion_tokens") or 0
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            hit_pct = round(100.0 * cached / ptok, 2) if ptok else 0.0
            decode_s = max(0.001, (res["elapsed_s"] - (res["ttft_s"] or 0.0)))
            decode_tps = round(ctok / decode_s, 1) if ctok > 5 else None
            turn_stats.append({
                "turn": step_idx,
                "prompt_tokens": ptok,
                "cached_tokens": cached,
                "cache_hit_pct": hit_pct,
                "completion_tokens": ctok,
                "ttft_s": res["ttft_s"],
                "elapsed_s": res["elapsed_s"],
                "decode_tps": decode_tps,
            })
        if aborted or len(turn_stats) < 2:
            continue

        cold = turn_stats[0]
        warm = turn_stats[1:]
        warm_ttft_med = round(statistics.median(t["ttft_s"] for t in warm if t["ttft_s"] is not None), 3)
        warm_elap_med = round(statistics.median(t["elapsed_s"] for t in warm), 3)
        warm_hit_med = round(statistics.median(t["cache_hit_pct"] for t in warm), 2)
        warm_dec_vals = [t["decode_tps"] for t in warm if t["decode_tps"]]
        warm_dec_med = round(statistics.median(warm_dec_vals), 1) if warm_dec_vals else None
        # Self-hosted economics on 1x RTX PRO 6000 Max-Q ($1.57/hr = $0.0004361/gpu-sec)
        gpu_cost_per_warm_step_usd = round(warm_elap_med * (1.57 / 3600.0), 6)
        # Cloud API reference (Claude Sonnet/Opus-style $0.30/1M cached input + $15/1M output, 1M-ctx tier)
        avg_warm_ptok = statistics.mean(t["prompt_tokens"] for t in warm)
        cloud_api_cache_cost_per_step_usd = round((avg_warm_ptok * 0.30 / 1e6) + (1470 * 3.00 / 1e6) + (60 * 15.0 / 1e6), 6)
        row = {
            "base_depth": D,
            "cold_prompt_tokens": cold["prompt_tokens"],
            "cold_ttft_s": cold["ttft_s"],
            "warm_avg_prompt_tokens": round(avg_warm_ptok),
            "warm_cache_hit_p50_pct": warm_hit_med,
            "warm_ttft_p50_s": warm_ttft_med,
            "warm_elapsed_p50_s": warm_elap_med,
            "warm_decode_p50_tps": warm_dec_med,
            "self_hosted_gpu_usd_per_step": gpu_cost_per_warm_step_usd,
            "cloud_api_ref_usd_per_step": cloud_api_cache_cost_per_step_usd,
            "cost_ratio_cloud_vs_alex": round(cloud_api_cache_cost_per_step_usd / max(1e-7, gpu_cost_per_warm_step_usd), 1),
            "turns": turn_stats,
        }
        rows.append(row)
        print(
            f"  [PartB D={D:>6}] cold_ttft={cold['ttft_s']:5.2f}s | warm_tok={row['warm_avg_prompt_tokens']:>6} "
            f"hit={warm_hit_med:5.1f}% | warm_ttft={warm_ttft_med:5.3f}s | dec={warm_dec_med} tok/s | "
            f"alex=${gpu_cost_per_warm_step_usd:.5f}/step vs cloud=${cloud_api_cache_cost_per_step_usd:.4f}/step ({row['cost_ratio_cloud_vs_alex']}x cheaper)",
            flush=True,
        )
    return rows


def run_part_c(url: str, model: str, seeds: int = 4) -> list[dict]:
    """
    Compaction Counterfactual A/B at 160K session depth:
      1) raw_160k        : Full 160K transcript (needle at 15% + recent exact-edit file inside last 28K)
      2) lossy_digest_4k : Summary-only (~4K digest, dropping raw code lines — LangWatch 0.8% survival)
      3) digest_plus_32k : 4K digest + 32K preserved verbatim tail (LangWatch's recommended fix!)
    Evaluates BOTH an old architectural decision (at 15%) AND a recent verbatim code edit (inside last 28K)!
    """
    print(f"\n=== PART C: Compaction Counterfactual A/B at 160K (seeds={seeds}) ===", flush=True)
    modes = ["raw_160k", "lossy_digest_4k", "digest_plus_32k"]
    agg = {m: {"old_decision": [], "recent_verbatim": [], "ttfts": [], "ptoks": []} for m in modes}

    for seed in range(seeds):
        rng = random.Random(55000 + seed)
        # Old architectural decision (at 15% of 160K)
        old_constraint = f"Use PostgreSQL advisory lock id={rng.randint(10000, 99999)} for migration fencing"
        old_num = re.search(r"id=(\d+)", old_constraint).group(1)
        # Recent verbatim code edit (at ~140K, i.e., 20K back from HEAD — inside a 32K verbatim tail!)
        fn = f"guard_quota_{rng.randint(10, 99)}"
        exact_line = f"    return (used + cost) <= limit_{rng.randint(100, 999)} and tenant_hash != \"0000\""
        recent_block = f"\n--- [read_file src/{fn}.py] ---\ndef {fn}(used, cost, tenant_hash):\n{exact_line}\n--- [end] ---\n"

        seg_early = build_agent_noise(rng, 24000, f"C{seed}E")
        seg_mid = build_agent_noise(rng, 108000, f"C{seed}M")
        seg_tail_a = build_agent_noise(rng, 10000, f"C{seed}TA")
        seg_tail_b = build_agent_noise(rng, 18000, f"C{seed}TB")

        raw_ctx = (
            seg_early
            + f"\n[DECISION]: {old_constraint}.\n"
            + seg_mid
            + seg_tail_a
            + recent_block
            + seg_tail_b
        )
        # Lossy 4K digest: preserves the high-level decision + mentions editing src/{fn}.py, but drops exact verbatim line
        digest_4k = (
            f"[COMPACTION SUMMARY — 160K compressed to ~4K]\n"
            f"- Key architectural decision: {old_constraint}.\n"
            f"- Recent work: inspected `src/{fn}.py` quota guard function and ran unit tests.\n"
            + build_agent_noise(rng, 3800, f"C{seed}SUM")
        )
        digest_plus_32k = (
            f"[COMPACTION SUMMARY (0K-128K) + 32K PRESERVED VERBATIM TAIL]\n"
            f"- Key architectural decision: {old_constraint}.\n"
            + build_agent_noise(rng, 3800, f"C{seed}S2")
            + "\n--- [PRESERVED VERBATIM TAIL (last 32K)] ---\n"
            + seg_tail_a
            + recent_block
            + seg_tail_b
        )
        ctx_map = {
            "raw_160k": raw_ctx,
            "lossy_digest_4k": digest_4k,
            "digest_plus_32k": digest_plus_32k,
        }
        q_old = "What exact integer PostgreSQL advisory lock id was decided for migration fencing? Reply with ONLY the integer."
        q_rec = f"For an exact search-and-replace patch on `src/{fn}.py`, output ONLY the exact `return ...` line character-for-character."

        for m in modes:
            r1 = call_stream(url, model, [{"role": "user", "content": ctx_map[m] + "\n\n" + q_old}], max_tokens=64, thinking=False)
            r2 = call_stream(url, model, [{"role": "user", "content": ctx_map[m] + "\n\n" + q_rec}], max_tokens=96, thinking=False)
            s_old = 1.0 if old_num in (r1["content"] or "") else 0.0
            s_rec = 1.0 if exact_line.strip() in (r2["content"] or "") else 0.0
            agg[m]["old_decision"].append(s_old)
            agg[m]["recent_verbatim"].append(s_rec)
            if r1["ttft_s"] is not None:
                agg[m]["ttfts"].append(r1["ttft_s"])
            if r1["usage"].get("prompt_tokens"):
                agg[m]["ptoks"].append(r1["usage"]["prompt_tokens"])

    summary = []
    for m in modes:
        d = agg[m]
        row = {
            "mode": m,
            "mean_prompt_tokens": round(statistics.mean(d["ptoks"])) if d["ptoks"] else None,
            "old_decision_acc_pct": round(100.0 * statistics.mean(d["old_decision"]), 1),
            "recent_verbatim_acc_pct": round(100.0 * statistics.mean(d["recent_verbatim"]), 1),
            "combined_acc_pct": round(50.0 * (statistics.mean(d["old_decision"]) + statistics.mean(d["recent_verbatim"])), 1),
            "p50_ttft_s": round(statistics.median(d["ttfts"]), 3) if d["ttfts"] else None,
        }
        summary.append(row)
        print(
            f"  [PartC {m:<16}] tok={row['mean_prompt_tokens']:>6} | old_decision={row['old_decision_acc_pct']:5.1f}% | "
            f"recent_verbatim={row['recent_verbatim_acc_pct']:5.1f}% | combined={row['combined_acc_pct']:5.1f}% | ttft={row['p50_ttft_s']:5.2f}s",
            flush=True,
        )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--lengths", default="16384,32768,65536,131072,196608,235000")
    ap.add_argument("--radix-depths", default="32768,65536,131072,196608,230000")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    radix_depths = [int(x) for x in args.radix_depths.split(",") if x.strip()]

    t0 = time.time()
    part_a = run_part_a(args.url, args.model, lengths, args.seeds, args.concurrency)
    part_b = run_part_b(args.url, args.model, radix_depths, steps_per_depth=5, step_delta_tokens=1470)
    part_c = run_part_c(args.url, args.model, seeds=args.seeds)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "benchmark": "alex-bench-langwatch-context-tax-calibration",
        "reference_study": {
            "title": "The Context Tax: When to Compact Your Coding Agent",
            "author": "Rogerio Chaves (LangWatch)",
            "url": "https://langwatch.ai/blog/context-tax-when-to-compact",
            "date": "2026-08-02",
            "corpus": "2,451 sessions, 287,748 API calls, 201 audited steps, 873 compactions",
            "cloud_findings": {
                "power_law_exponent": 2.55,
                "power_law_r2": 0.994,
                "doubling_cost_multiplier": 6.0,
                "cost_optimal_threshold_tokens": 220000,
                "coverage_per_cost_peak_tokens": 240000,
                "post_compaction_correction_spike": "41.9% vs 17.7% baseline (2.37x)",
                "recommended_verbatim_tail_tokens": "30000-60000",
                "recommended_threshold_band_tokens": "250000-450000 (building 300k-450k; PR 200k-250k)",
            },
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_total_s": round(time.time() - t0, 1),
        "serving_stack": {
            "model": args.model,
            "hardware": "1x NVIDIA RTX PRO 6000 Blackwell Max-Q 96GB ($1.57/h)",
            "engine": "SGLang RadixAttention + fp4_e4m3_block16 KV (2,668,864 FP4 KV tokens, 262,144 ctx)",
            "thinking": False,
        },
        "part_a_quality_curve": part_a,
        "part_b_radix_economics": part_b,
        "part_c_compaction_ab": part_c,
    }
    out_path.write_text(json.dumps(receipt, indent=2))
    print(f"\n[CALIBRATION] Complete in {receipt['elapsed_total_s']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
