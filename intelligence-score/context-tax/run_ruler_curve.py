#!/usr/bin/env python3
"""
Alex Bench — Standardized Context-Window Degradation Curve (RULER-4 Flavor)

Measures accuracy, TTFT, prefill throughput, and decode speed across context lengths
[4K, 16K, 32K, 64K, 128K, 192K, 240K] using 4 deterministic RULER-style tasks that
expose real long-context degradation (including hybrid linear-attention / sparse-indexer cliffs):
  1. mk_niah    : Multi-Key Needle-in-a-Haystack (4 UUID keys buried at 10/35/65/90% depth)
  2. var_track  : Multi-Hop Variable Tracking (4-hop assignment chain scattered across haystack)
  3. agg_freq   : Common/Frequent Word Aggregation (top-3 most frequent planted codewords)
  4. policy_qa  : Multi-Turn Temporal Fact Override (initial rule -> amendment -> final override)

100% deterministic scoring (no LLM judge), reproducible seeds, full raw receipt JSON output.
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
import urllib.error
import urllib.request
from pathlib import Path

# Realistic varied prose filler (avoiding trivial single-sentence repetition that collapses KV entropy)
FILLER_PARAGRAPHS = [
    "Quarterly infrastructure telemetry recorded steady thermal margins across distributed rack clusters during peak weekday scheduling windows, with routine firmware audits completing ahead of maintenance cutoffs.",
    "Regional logistics coordinators updated port dispatch schedules following seasonal tide forecasts, balancing containerized freight throughput between coastal terminals and inland rail hubs.",
    "Hydroelectric reservoir operators reviewed multi-month rainfall projections across southern river basins to calibrate turbine dispatch curves and preserve dry-season storage buffers.",
    "Municipal transit engineers published revised signaling intervals for commuter rail corridors after analyzing boarding density patterns across central interchange stations.",
    "Agricultural cooperatives compiled soil moisture readings from automated field sensors, adjusting drip irrigation cycles across highland coffee and citrus orchards.",
    "Materials researchers evaluated thermal expansion coefficients in ceramic-matrix heat shields subjected to repeated rapid-cycling furnace trials in atmospheric chambers.",
    "Telecommunications planners audited fiber backbone redundancy along coastal submarine landing points, verifying automatic optical failover latency under simulated link cuts.",
    "Public archive curators cataloged nineteenth-century cartographic plates using multispectral imaging rigs to recover faded ink annotations without physical contact.",
    "Marine biologists logged acoustic buoy detections along continental shelf migration routes, correlating seasonal currents with plankton bloom density measurements.",
    "Grid reliability analysts modeled battery inverter frequency response during rapid cloud-cover transients over utility-scale photovoltaic installations.",
    "Civil structural inspectors documented ultrasonic weld measurements across suspension bridge deck segments following scheduled night-shift resurfacing operations.",
    "Atmospheric observatories cross-calibrated lidar aerosol profiles against balloon radiosonde ascents to refine boundary-layer dispersion estimates.",
    "Industrial metrology labs verified laser interferometer alignment tolerances on five-axis milling gantries prior to aerospace turbine blade finishing runs.",
    "Urban watershed planners mapped permeable pavement retrofits across dense commercial districts to attenuate peak stormwater runoff during summer squalls.",
    "Semiconductor packaging teams benchmarked vapor-chamber thermal interface compounds under sustained high-flux workloads across multi-die substrates.",
    "Seismological networks synchronized borehole accelerometer timestamps via redundant GNSS disciplined oscillators to sharpen regional epicenter triangulation.",
]

TOKENS_PER_CHAR_EST = 0.255  # empirical Qwen4 BPE ratio on English prose (~3.92 chars/tok)


def build_haystack_chunks(rng: random.Random, target_tokens: int, n_slots: int) -> list[str]:
    """Generate n_slots+1 distinct filler segments summing to ~target_tokens."""
    total_chars = max(400, int(target_tokens / TOKENS_PER_CHAR_EST))
    per_seg_chars = max(80, total_chars // (n_slots + 1))
    segs: list[str] = []
    para_idx = rng.randrange(len(FILLER_PARAGRAPHS))
    for s in range(n_slots + 1):
        buf: list[str] = []
        cur = 0
        seq = 0
        while cur < per_seg_chars:
            base = FILLER_PARAGRAPHS[(para_idx + seq) % len(FILLER_PARAGRAPHS)]
            # Vary log IDs slightly per paragraph so chunks remain distinct under Radix/sparse indexers
            line = f"[Record {s:02d}-{seq:04d}-{rng.randint(100, 999)}] {base}"
            buf.append(line)
            cur += len(line) + 1
            seq += 1
        para_idx = (para_idx + seq + 3) % len(FILLER_PARAGRAPHS)
        segs.append("\n".join(buf))
    return segs


def make_mk_niah(rng: random.Random, target_tokens: int) -> tuple[str, dict]:
    """4 distinct key->6-digit-code needles buried at 10%, 35%, 65%, 90% depth; ask for one."""
    keys = [f"VAULT-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(100, 999)}" for _ in range(4)]
    vals = [f"{rng.randint(100000, 999999)}" for _ in range(4)]
    target_idx = rng.randrange(4)
    # Place needles at ~10%, 35%, 65%, 90% using weighted segment budgets
    weights = [0.10, 0.25, 0.30, 0.25, 0.10]
    segs = [build_haystack_chunks(rng, max(60, int(target_tokens * w)), 0)[0] for w in weights]
    parts = [segs[0]]
    for i in range(4):
        parts.append(f"\n>>> CRITICAL ACCESS ENTRY: The secret verification code for {keys[i]} is {vals[i]}. <<<\n")
        parts.append(segs[i + 1])
    prompt = (
        "Read the full log carefully and answer the final question accurately.\n\n"
        + "\n".join(parts)
        + f"\n\nQUESTION: What is the exact 6-digit secret verification code for {keys[target_idx]}? "
        "Reply with ONLY the 6-digit number, nothing else."
    )
    return prompt, {"expected": vals[target_idx], "depth_bucket": ["10%", "35%", "65%", "90%"][target_idx]}


def make_var_track(rng: random.Random, target_tokens: int) -> tuple[str, dict]:
    """4-hop variable assignment chain scattered across haystack + 3 distractor chains."""
    val_main = str(rng.randint(10000, 99999))
    val_dist = str(rng.randint(10000, 99999))
    while val_dist == val_main:
        val_dist = str(rng.randint(10000, 99999))
    prefixes = rng.sample(["ALPHA", "BRAVO", "DELTA", "GAMMA", "OMEGA", "SIGMA", "ZETA", "KAPPA", "THETA", "NOVA"], 9)
    main_vars = [f"{p}_{rng.randint(10, 99)}" for p in prefixes[:5]]
    dist_vars = [f"{p}_{rng.randint(10, 99)}" for p in prefixes[5:9]]

    statements = [
        f"ASSIGNMENT: VAR {main_vars[0]} = {val_main}.",
        f"ASSIGNMENT: VAR {dist_vars[0]} = {val_dist}.",
        f"ASSIGNMENT: VAR {main_vars[1]} = VAR {main_vars[0]}.",
        f"ASSIGNMENT: VAR {dist_vars[1]} = VAR {dist_vars[0]}.",
        f"ASSIGNMENT: VAR {main_vars[2]} = VAR {main_vars[1]}.",
        f"ASSIGNMENT: VAR {dist_vars[2]} = VAR {dist_vars[1]}.",
        f"ASSIGNMENT: VAR {main_vars[3]} = VAR {main_vars[2]}.",
        f"ASSIGNMENT: VAR {dist_vars[3]} = VAR {dist_vars[2]}.",
        f"ASSIGNMENT: VAR {main_vars[4]} = VAR {main_vars[3]}.",
    ]
    segs = build_haystack_chunks(rng, target_tokens, len(statements))
    parts = [segs[0]]
    for i, st in enumerate(statements):
        parts.append(f"\n>>> {st} <<<\n")
        parts.append(segs[i + 1])
    prompt = (
        "Track every variable assignment in the document below.\n\n"
        + "\n".join(parts)
        + f"\n\nQUESTION: List ALL 5 variable names that resolve to the value {val_main}, separated by commas, "
        "with no extra commentary."
    )
    return prompt, {"expected_set": main_vars, "value": val_main}


def make_agg_freq(rng: random.Random, target_tokens: int) -> tuple[str, dict]:
    """Plant 3 high-frequency codewords (8x each) and 6 low-frequency codewords (2x each) across full length."""
    pool = rng.sample(
        [
            "KESTREL", "OBSIDIAN", "SOLSTICE", "MERIDIAN", "COBALT", "ZEPHYR",
            "LANTERN", "QUARTZ", "VERDANT", "COMPASS", "AURORA", "BASALT",
            "CORAL", "FJORD", "GLACIER", "HARBOR", "INDIGO", "JASPER",
        ],
        9,
    )
    top3 = pool[:3]
    low6 = pool[3:]
    markers: list[str] = []
    for w in top3:
        markers.extend([f"BEACON_TAG={w}"] * 8)
    for w in low6:
        markers.extend([f"BEACON_TAG={w}"] * 2)
    rng.shuffle(markers)  # 36 markers spread uniformly across full context

    segs = build_haystack_chunks(rng, target_tokens, len(markers))
    parts = [segs[0]]
    for i, m in enumerate(markers):
        parts.append(f"\n[{m}]\n")
        parts.append(segs[i + 1])
    prompt = (
        "Count the occurrences of every `BEACON_TAG=<WORD>` marker across the ENTIRE document below.\n\n"
        + "\n".join(parts)
        + "\n\nQUESTION: Which 3 BEACON_TAG words appear MOST frequently across the document? "
        "Reply with ONLY those 3 words separated by commas."
    )
    return prompt, {"expected_set": top3}


def make_policy_qa(rng: random.Random, target_tokens: int) -> tuple[str, dict]:
    """3-stage temporal override (initial rule at 15% -> amendment at 55% -> final exception at 85%)."""
    tier = rng.choice(["Platinum", "Enterprise", "Emerald", "Sovereign"])
    v1 = rng.randint(15, 29)
    v2 = rng.randint(35, 59)
    v3 = rng.randint(65, 95)
    weights = [0.15, 0.40, 0.30, 0.15]
    segs = [build_haystack_chunks(rng, max(60, int(target_tokens * w)), 0)[0] for w in weights]
    prompt = (
        "Read the full policy log chronologically. Later circulars supersede earlier ones.\n\n"
        + segs[0]
        + f"\n>>> CIRCULAR v1 (Jan 2026): Standard refund window for {tier} accounts is {v1} calendar days. <<<\n"
        + segs[1]
        + f"\n>>> CIRCULAR v2 (Jun 2026): Superseding v1, the refund window for {tier} accounts is updated to {v2} calendar days. <<<\n"
        + segs[2]
        + f"\n>>> CIRCULAR v3 (Dec 2026, FINAL EFFECTIVE RULE): Superseding all prior circulars, the binding refund window for {tier} accounts is {v3} calendar days. <<<\n"
        + segs[3]
        + f"\n\nQUESTION: Under the latest binding circular, what is the current refund window in calendar days for {tier} accounts? "
        "Reply with ONLY the integer number of days."
    )
    return prompt, {"expected": str(v3), "superseded": [str(v1), str(v2)]}


TASK_BUILDERS = {
    "mk_niah": make_mk_niah,
    "var_track": make_var_track,
    "agg_freq": make_agg_freq,
    "policy_qa": make_policy_qa,
}


def score_response(task: str, meta: dict, raw_text: str) -> float:
    text = (raw_text or "").strip()
    if task in ("mk_niah", "policy_qa"):
        exp = meta["expected"]
        nums = re.findall(r"\b\d+\b", text)
        return 1.0 if (nums and nums[-1] == exp) or exp in text else 0.0
    if task in ("var_track", "agg_freq"):
        exp_set = {x.upper() for x in meta["expected_set"]}
        up = text.upper()
        found = {x for x in exp_set if re.search(rf"\b{re.escape(x)}\b", up)}
        # F1-like recall (penalize flooding >2x expected tokens)
        if len(up) > 300:
            return 0.0
        return len(found) / len(exp_set)
    return 0.0


def call_model(url: str, api_key: str | None, model: str, prompt: str, enable_thinking: bool, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    usage = None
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
                    content_parts.append(delta["content"])
    elapsed = time.perf_counter() - t0
    return {
        "content": "".join(content_parts),
        "finish_reason": finish_reason,
        "usage": usage or {},
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "elapsed_s": round(elapsed, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY"))
    ap.add_argument("--lengths", default="4096,16384,32768,65536,131072,196608,240000")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--thinking", action="store_true", help="Enable model thinking mode (default: False for pure retrieval curve)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    jobs = []
    for L in lengths:
        for task in TASK_BUILDERS:
            for seed in range(args.seeds):
                jobs.append((L, task, seed))

    print(f"[RULER-4] Starting {len(jobs)} trials across lengths={lengths} (c={args.concurrency}, thinking={args.thinking})", flush=True)
    results = []

    def run_one(job: tuple[int, str, int]) -> dict:
        L, task, seed = job
        rng = random.Random(L * 1000 + list(TASK_BUILDERS).index(task) * 100 + seed)
        prompt, meta = TASK_BUILDERS[task](rng, L)
        try:
            res = call_model(args.url, args.api_key, args.model, prompt, args.thinking, args.max_tokens)
            score = score_response(task, meta, res["content"])
            ptok = res["usage"].get("prompt_tokens")
            ctok = res["usage"].get("completion_tokens")
            prefill_tps = round(ptok / res["ttft_s"], 1) if ptok and res["ttft_s"] and res["ttft_s"] > 0 else None
            decode_s = (res["elapsed_s"] - res["ttft_s"]) if res["ttft_s"] is not None else None
            decode_tps = round(ctok / decode_s, 1) if ctok and decode_s and decode_s > 0.02 else None
            return {
                "target_len": L,
                "task": task,
                "seed": seed,
                "ok": True,
                "score": round(score, 4),
                "prompt_tokens": ptok,
                "completion_tokens": ctok,
                "finish_reason": res["finish_reason"],
                "ttft_s": res["ttft_s"],
                "elapsed_s": res["elapsed_s"],
                "prefill_tps": prefill_tps,
                "decode_tps": decode_tps,
                "meta": meta,
                "reply_preview": res["content"][:120],
            }
        except Exception as exc:
            return {
                "target_len": L,
                "task": task,
                "seed": seed,
                "ok": False,
                "score": 0.0,
                "error": str(exc)[:200],
            }

    # Execute length-by-length so partial progress prints cleanly
    for L in lengths:
        l_jobs = [j for j in jobs if j[0] == L]
        l_res = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for r in ex.map(run_one, l_jobs):
                l_res.append(r)
                results.append(r)
        mean_acc = 100.0 * statistics.mean(r["score"] for r in l_res)
        by_task = {
            t: round(100.0 * statistics.mean(r["score"] for r in l_res if r["task"] == t), 1)
            for t in TASK_BUILDERS
        }
        ptoks = [r["prompt_tokens"] for r in l_res if r.get("prompt_tokens")]
        ttfts = [r["ttft_s"] for r in l_res if r.get("ttft_s") is not None]
        ptps = [r["prefill_tps"] for r in l_res if r.get("prefill_tps")]
        errs = sum(1 for r in l_res if not r["ok"])
        print(
            f"  [L={L:>6}] actual_tok={int(statistics.mean(ptoks)) if ptoks else 0:>6} | "
            f"overall={mean_acc:5.1f}% | {by_task} | "
            f"p50_ttft={statistics.median(ttfts) if ttfts else 0:5.2f}s | "
            f"prefill={statistics.median(ptps) if ptps else 0:7.1f} tok/s | errs={errs}",
            flush=True,
        )

    # Aggregate summary per length for direct Alex Bench charting
    curve = []
    for L in lengths:
        l_res = [r for r in results if r["target_len"] == L]
        ptoks = [r["prompt_tokens"] for r in l_res if r.get("prompt_tokens")]
        ttfts = [r["ttft_s"] for r in l_res if r.get("ttft_s") is not None]
        ptps = [r["prefill_tps"] for r in l_res if r.get("prefill_tps")]
        curve.append({
            "target_len": L,
            "mean_prompt_tokens": round(statistics.mean(ptoks)) if ptoks else None,
            "n_trials": len(l_res),
            "errors": sum(1 for r in l_res if not r["ok"]),
            "overall_acc_pct": round(100.0 * statistics.mean(r["score"] for r in l_res), 2),
            "by_task_pct": {
                t: round(100.0 * statistics.mean(r["score"] for r in l_res if r["task"] == t), 2)
                for t in TASK_BUILDERS
            },
            "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else None,
            "prefill_p50_tps": round(statistics.median(ptps), 1) if ptps else None,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "benchmark": "alex-bench-context-degradation-ruler4",
        "version": "1.0",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "endpoint": args.url,
        "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "seeds_per_task": args.seeds,
        "tasks": list(TASK_BUILDERS.keys()),
        "curve": curve,
        "trials": results,
    }
    out_path.write_text(json.dumps(receipt, indent=2))
    print(f"\n[RULER-4] Saved full receipt -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
