#!/usr/bin/env python3
"""Standalone BF16 KV-page and CUDA-graph VRAM calculator for Inkling-2-Mini (vLLM).

Usage:
  python3 capacity.py --length 200000 --dspark --conv-tail --conv-tail-fix --max-seqs 16
  python3 capacity.py --length 262144 --dspark --conv-tail --conv-tail-fix --max-seqs 4
"""
from __future__ import annotations

import argparse
import json
import sys

PAGE_BYTES = 1048576
PAGE_LAYERS = 8
DRAFTS = 7
BOUNDARY_TOKENS = 64
CONV_BLOCK = 8
CARD_MIB = 16380
RESERVED_MIB = 381
HEADROOM_MIB = 150
DSPARK_READY_MIB = 12990
DSPARK_READY_KV_BYTES = 2000000000
DSPARK_GRAPH_MIB = 1003
SMALL_GRAPH_MIB = 184
ADMISSION_MIB = 204
LOAD_MIB = {False: 82, True: 123}


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def page_bytes(dspark: bool = False) -> int:
    return PAGE_BYTES * (PAGE_LAYERS + 1 if dspark else PAGE_LAYERS) // PAGE_LAYERS


def tail_pages(window: int, block: int, drafts: int, lookahead: int, steps: int = 1) -> int:
    return (steps + 1) * (cdiv(window + drafts * steps + lookahead, block) + 1)


def boundary_pages(window: int) -> int:
    return cdiv(window, BOUNDARY_TOKENS // CONV_BLOCK)


def pages(
    length: int,
    flight: int,
    dspark: bool = False,
    conv_tail: bool = False,
    conv_tail_fix: bool = False,
) -> int:
    if conv_tail_fix and not conv_tail:
        raise ValueError("--conv-tail-fix requires --conv-tail")
    drafts = DRAFTS if dspark else 0
    conv = cdiv(7 + flight, 8) + 1
    if conv_tail:
        window = cdiv(7 + flight + drafts, 8) + 1
        conv = min(window, tail_pages(8, 8, drafts, drafts))
        if conv_tail_fix:
            conv = min(window, conv + boundary_pages(window))
    total = cdiv(length, 64) + 5 * (cdiv(1023 + flight, 64) + 1) + 6 * conv
    if dspark:
        total += min(cdiv(1023 + flight + drafts, 64) + 1, tail_pages(1024, 64, drafts, drafts))
    return total


def dspark_graphs(max_seqs: int) -> dict:
    width = DRAFTS + 1
    limit = min(max_seqs * width * 2, 512, 1024)
    sizes = (
        {n for n in (1, 2, 4) if n <= limit}
        | set(range(8, min(limit + 1, 256), 8))
        | set(range(256, limit + 1, 16))
    )
    counts = (
        {n for n in (1, 2, 4) if n <= max_seqs}
        | set(range(8, min(max_seqs + 1, 256), 8))
        | {max_seqs}
    )
    sizes |= {n * width for n in counts if n * width <= limit}
    requests = max_seqs * (max_seqs + 1) // 2
    return {
        "piecewise": len(sizes),
        "full": max_seqs,
        "drafter": max_seqs,
        "count": len(sizes) + 2 * max_seqs,
        "tokens": sum(sizes) + width * requests + requests,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=200000, help="MAX_LEN in tokens")
    parser.add_argument("--batch", type=int, default=1024, help="--max-num-batched-tokens")
    parser.add_argument("--async-scheduling", action="store_true")
    parser.add_argument("--dspark", action="store_true")
    parser.add_argument("--conv-tail", action="store_true")
    parser.add_argument("--conv-tail-fix", action="store_true")
    parser.add_argument("--max-seqs", type=int, default=16)
    parser.add_argument("--safety-pages", type=int, default=10)
    parser.add_argument("--vram-mib", type=int, default=CARD_MIB, help="Total VRAM per card in MiB")
    args = parser.parse_args()

    flight = (2 if args.async_scheduling else 1) * args.batch
    pbytes = page_bytes(args.dspark)
    need = pages(args.length, flight, args.dspark, args.conv_tail, args.conv_tail_fix)
    recommended_kv_bytes = (need + args.safety_pages) * pbytes
    out = {
        "max_len": args.length,
        "in_flight_tokens": flight,
        "page_bytes": pbytes,
        "pages_needed": need,
        "recommended_kv_bytes": recommended_kv_bytes,
        "predicted_kv_tokens": int((need + args.safety_pages) / need * args.length),
    }
    if args.dspark:
        small, large, graphs = dspark_graphs(1), dspark_graphs(16), dspark_graphs(args.max_seqs)
        graph_mib = SMALL_GRAPH_MIB + (DSPARK_GRAPH_MIB - SMALL_GRAPH_MIB) * (
            graphs["count"] - small["count"]
        ) / (large["count"] - small["count"])
        startup = round(
            DSPARK_READY_MIB
            - DSPARK_GRAPH_MIB
            + (recommended_kv_bytes - DSPARK_READY_KV_BYTES) / PAGE_BYTES
            + LOAD_MIB[args.conv_tail]
            + graph_mib
        )
        usable = args.vram_mib - RESERVED_MIB
        peak = startup + ADMISSION_MIB
        out["memory_estimate_mib"] = {
            "startup": startup,
            "peak_admission": peak,
            "usable": usable,
            "headroom": usable - peak,
            "fits_with_150mib_bar": (usable - peak) >= HEADROOM_MIB,
        }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
