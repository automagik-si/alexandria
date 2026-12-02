"""Human-friendly operator glossary & live diagnostic advisor for vLLM metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True, slots=True)
class MetricGuide:
    category: str
    title: str
    plain: str
    watch: str


GLOSSARY: Dict[str, MetricGuide] = {
    "vllm:num_requests_running": MetricGuide(
        "Streams",
        "Running Requests",
        "Active requests currently executing inside GPU batches right now.",
        "Higher concurrency boosts total tok/s until KV cache or compute saturates.",
    ),
    "vllm:num_requests_waiting": MetricGuide(
        "Streams",
        "Waiting Requests",
        "Requests queued in the scheduler waiting to enter a GPU batch.",
        "Non-zero is normal during traffic bursts; persistent queues mean you hit max_num_seqs or KV capacity.",
    ),
    "vllm:num_requests_waiting_by_reason": MetricGuide(
        "Streams",
        "Waiting Breakdown",
        "Splits queued requests into 'capacity' (KV/slot limit) vs 'deferred' (LoRA/KV-transfer/transient blocks).",
        "'capacity' means add KV headroom or raise max_num_seqs; 'deferred' points to external bottlenecks.",
    ),
    "vllm:kv_cache_usage_perc": MetricGuide(
        "KV & Cache",
        "KV Cache Usage",
        "Fraction of allocated GPU KV-cache memory blocks currently holding active sequences (0–100%).",
        "Above ~85–90% triggers queuing or preemptions. Watch closely on 100k–262k long contexts.",
    ),
    "vllm:num_preemptions_total": MetricGuide(
        "KV & Cache",
        "Preemptions",
        "Times vLLM had to pause/evict a running request because KV cache ran completely full.",
        "Ideal is 0. Rising preemptions cause sudden latency spikes and wasted recomputation.",
    ),
    "vllm:prefix_cache_hits_total": MetricGuide(
        "KV & Cache",
        "Prefix Cache Hits",
        "Prompt tokens served directly from cached KV blocks instead of being recomputed.",
        "Higher hit rate slashes TTFT and prefill load — huge win for multi-turn coding agents.",
    ),
    "vllm:prefix_cache_queries_total": MetricGuide(
        "KV & Cache",
        "Prefix Cache Queries",
        "Total prompt tokens checked against the automatic prefix cache.",
        "Compare against hits_total to compute exact prefix cache hit ratio.",
    ),
    "vllm:generation_tokens_total": MetricGuide(
        "Throughput",
        "Generated Tokens",
        "Cumulative output tokens produced across all streams since server boot.",
        "Delta per second is your live decode throughput (tok/s).",
    ),
    "vllm:prompt_tokens_total": MetricGuide(
        "Throughput",
        "Prompt (Prefill) Tokens",
        "Cumulative input prompt tokens processed since server boot.",
        "Delta per second is your live prefill throughput (tok/s).",
    ),
    "vllm:spec_decode_num_drafts_total": MetricGuide(
        "Spec Decode",
        "Speculative Draft Rounds",
        "Number of speculative decoding verification steps executed.",
        "Mean tokens/step = 1 + accepted_tokens / drafts. Above 2.0 means big speedups.",
    ),
    "vllm:spec_decode_num_draft_tokens_total": MetricGuide(
        "Spec Decode",
        "Draft Tokens Proposed",
        "Total candidate tokens proposed by the draft model/head before target verification.",
        "Compare with accepted_tokens_total to measure acceptance rate.",
    ),
    "vllm:spec_decode_num_accepted_tokens_total": MetricGuide(
        "Spec Decode",
        "Draft Tokens Accepted",
        "Draft tokens verified as exact matches by the target model (zero quality loss).",
        "Higher acceptance rate directly accelerates single-stream and low-batch decode tok/s.",
    ),
    "vllm:spec_decode_num_accepted_tokens_per_pos_total": MetricGuide(
        "Spec Decode",
        "Acceptance per Draft Position",
        "Accepted tokens broken down by draft slot index (pos 0, 1, 2, ...).",
        "Shows the decay curve: if tail positions drop below ~20%, trimming draft depth saves compute.",
    ),
    "vllm:estimated_flops_per_gpu_total": MetricGuide(
        "Hardware",
        "Estimated GPU FLOPs",
        "Model floating-point operations estimated per GPU (for MFU analysis).",
        "Delta/s gives live TFLOP/s per GPU; spikes during prefill, lower during memory-bound decode.",
    ),
    "vllm:estimated_read_bytes_per_gpu_total": MetricGuide(
        "Hardware",
        "Estimated VRAM Read Bytes",
        "Estimated GPU memory bytes read during model forward passes.",
        "Delta/s gives effective VRAM bandwidth (GB/s) — decode speed is usually memory-bandwidth bound.",
    ),
    "vllm:time_to_first_token_seconds": MetricGuide(
        "Latency",
        "TTFT (Time To First Token)",
        "End-to-end wait from request arrival until the first output token streams back.",
        "Dominated by queue time + uncached prefill. Prefix caching keeps TTFT snappy on long chats.",
    ),
    "vllm:inter_token_latency_seconds": MetricGuide(
        "Latency",
        "ITL (Inter-Token Latency)",
        "Time gap between consecutive streamed output tokens.",
        "1000 / ITL(ms) ≈ per-user reading speed (tok/s). E.g. 12 ms ITL ≈ 83 tok/s per stream.",
    ),
    "vllm:request_time_per_output_token_seconds": MetricGuide(
        "Latency",
        "TPOT (Time Per Output Token)",
        "Average decode time per generated token for completed requests.",
        "Tracks steady per-stream smoothness over full completions.",
    ),
    "vllm:e2e_request_latency_seconds": MetricGuide(
        "Latency",
        "E2E Request Latency",
        "Full wall-clock duration from request receipt to final token.",
        "Depends heavily on output length; check TTFT + ITL separately for engine health.",
    ),
    "vllm:request_queue_time_seconds": MetricGuide(
        "Latency",
        "Queue Wait Time",
        "Time requests waited in the scheduler queue before prefill began.",
        "Near 0s when under capacity; climbs rapidly when running hits max_num_seqs or KV saturates.",
    ),
    "vllm:request_prefill_time_seconds": MetricGuide(
        "Latency",
        "Prefill Duration",
        "Time spent computing prompt KV states before decode starts.",
        "Drops dramatically when prefix cache hits are high.",
    ),
    "vllm:request_decode_time_seconds": MetricGuide(
        "Latency",
        "Decode Duration",
        "Total time spent generating output tokens after prefill finishes.",
        "Compare with generation token length to track decode efficiency.",
    ),
    "vllm:request_success_total": MetricGuide(
        "Reliability",
        "Finished Requests",
        "Completed requests grouped by finish_reason (stop, length, abort).",
        "Many 'length' finishes mean requests hit max_tokens; 'abort' means clients disconnected.",
    ),
    "vllm:cache_config_info": MetricGuide(
        "KV & Cache",
        "KV Cache Config",
        "Static engine KV configuration exposed as labels (block_size, num_gpu_blocks, prefix caching, dtype).",
        "Total KV token capacity = block_size × num_gpu_blocks.",
    ),
    "vllm:engine_sleep_state": MetricGuide(
        "Engine",
        "Engine Sleep State",
        "Whether the vLLM engine is awake (1) or in sleep/offload mode.",
        "Awake = 1 means ready to serve immediately.",
    ),
    "vllm:tool_call_parser_invocations_total": MetricGuide(
        "Agents",
        "Tool Call Parser Calls",
        "Count of structured tool-call parses executed for agentic requests.",
        "Useful for seeing how active tool-using coding agents are on this server.",
    ),
}


def guide_for(metric_name: str, fallback_help: str = "") -> MetricGuide:
    if metric_name in GLOSSARY:
        return GLOSSARY[metric_name]
    for suffix in ("_created", "_bucket", "_sum", "_count"):
        if metric_name.endswith(suffix):
            base = metric_name[: -len(suffix)]
            if base in GLOSSARY:
                return GLOSSARY[base]
    cat = "Other"
    if "spec_decode" in metric_name:
        cat = "Spec Decode"
    elif "cache" in metric_name or "preemption" in metric_name:
        cat = "KV & Cache"
    elif "latency" in metric_name or "time_" in metric_name or "duration" in metric_name:
        cat = "Latency"
    elif "token" in metric_name:
        cat = "Throughput"
    elif "request" in metric_name:
        cat = "Streams"
    elif "estimated_" in metric_name:
        cat = "Hardware"
    return MetricGuide(
        category=cat,
        title=metric_name.removeprefix("vllm:"),
        plain=fallback_help or "Raw metric exposed by vLLM.",
        watch="Watch its trend over time or filter by label in the Metrics Explorer.",
    )


def build_diagnostics(
    *,
    running: int,
    waiting: int,
    waiting_capacity: int,
    waiting_deferred: int,
    kv_pct: float,
    preemptions_total: int,
    preemptions_recent: int,
    decode_tps: float,
    prefill_tps: float,
    est_chunk_prefill_tps: float,
    prefix_hit_pct: float,
    recent_prefix_hit_pct: Optional[float],
    recent_prefix_queries: float,
    prefix_queries: float,
    spec_acc_pct: Optional[float],
    mean_accept_len: Optional[float],
) -> List[Tuple[str, str]]:
    """Return [(severity, message)] operator diagnostics ('ok' | 'info' | 'warn' | 'crit')."""
    notes: List[Tuple[str, str]] = []

    if preemptions_recent > 0:
        notes.append((
            "crit",
            f"KV cache thrashing: {preemptions_recent} preemption(s) in the last 60s (KV at {kv_pct:.1f}%). Lower concurrency or context length.",
        ))
    elif running > 0 and est_chunk_prefill_tps >= 150.0 and decode_tps < 20.0:
        notes.append((
            "warn",
            f"Active chunked prefill (~{est_chunk_prefill_tps:,.0f} tok/s via KV growth) — vLLM V1 holds prompt_tokens_total until prefill ends; decode streams stall until prefill completes.",
        ))
    elif kv_pct >= 90.0:
        notes.append((
            "warn",
            f"KV cache nearly full ({kv_pct:.1f}%). New long-context requests will queue or risk preemption.",
        ))
    elif waiting > 0:
        if waiting_capacity > 0:
            notes.append((
                "info",
                f"{waiting} request(s) queued by capacity ({waiting_capacity} capacity, {waiting_deferred} deferred) while KV is {kv_pct:.1f}% — scheduler is protecting active streams (preemptions={preemptions_total}).",
            ))
        else:
            notes.append((
                "info",
                f"{waiting} request(s) waiting ({waiting_deferred} deferred by transient constraints).",
            ))
    elif running == 0 and decode_tps < 0.5 and prefill_tps < 0.5:
        notes.append((
            "ok",
            f"Server idle and healthy (KV {kv_pct:.1f}%, {preemptions_total} total preemptions). Ready for requests.",
        ))
    else:
        per_stream = decode_tps / running if running > 0 else decode_tps
        notes.append((
            "ok",
            f"Serving {running} active stream(s) smoothly at {decode_tps:.1f} tok/s total (~{per_stream:.1f} tok/s/stream) · KV {kv_pct:.1f}% · 0 recent preemptions.",
        ))

    if recent_prefix_hit_pct is not None and recent_prefix_queries >= 20000 and recent_prefix_hit_pct < 25.0 and waiting > 0:
        notes.append((
            "crit",
            f"Prefix cache eviction thrashing (60s hit {recent_prefix_hit_pct:.1f}% on {recent_prefix_queries/1e3:.0f}k prompt tok while {waiting} waiting) — concurrent long contexts exceed KV capacity, forcing cold prefills every turn. Lower concurrent agents or enable CPU KV offloading.",
        ))
    elif prefix_queries >= 1000:
        if prefix_hit_pct >= 60.0:
            notes.append((
                "ok",
                f"Prefix cache strong at {prefix_hit_pct:.1f}% hit rate — multi-turn prompts are skipping most prefill recomputation.",
            ))
        elif prefix_hit_pct >= 25.0:
            notes.append((
                "info",
                f"Prefix cache moderate ({prefix_hit_pct:.1f}% hit rate) — partial prompt reuse across turns.",
            ))
        else:
            notes.append((
                "warn",
                f"Prefix cache low ({prefix_hit_pct:.1f}% hit rate) — requests have mostly unique prefixes or KV eviction is churning cached blocks.",
            ))

    if spec_acc_pct is not None and mean_accept_len is not None:
        if mean_accept_len >= 2.2:
            notes.append((
                "ok",
                f"Speculative decoding accelerating well: {spec_acc_pct:.1f}% draft acceptance ({mean_accept_len:.2f} tokens/step).",
            ))
        elif mean_accept_len >= 1.5:
            notes.append((
                "info",
                f"Speculative decoding healthy: {spec_acc_pct:.1f}% acceptance ({mean_accept_len:.2f} tokens/step).",
            ))
        else:
            notes.append((
                "warn",
                f"Speculative decoding acceptance low ({spec_acc_pct:.1f}%, {mean_accept_len:.2f} tok/step) — check per-position decay in tab [3].",
            ))

    return notes
