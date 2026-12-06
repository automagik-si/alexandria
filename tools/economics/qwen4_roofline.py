#!/usr/bin/env python3
"""Live-Calibrated Dual-Workload Roofline Projector (v2.0) for Qwen/Qwen4-35B-A3B.

Calibrated across 23 live_verified silicon measurements on 6 GPUs (2026-12-05/06,
8.56% batch E2E RMSPE; peak receipts matched within -1.6% to +2.3%):
  - Workload A (Uncached Standard API: 1,302 in / 384 out, 0% prefix cache, tot/out=4.39x):
      * 1x NVIDIA B200 180GB (NVFP4 + FP8 KV,  c=256): 10,814.2 out / 47,499.4 tot (-1.0% fit)
      * 1x NVIDIA B200 180GB (NVFP4 + BF16 KV, c=256): 10,151.6 out / 44,707.1 tot (-0.3% fit)
      * 1x NVIDIA B200 180GB (FP8 + BF16 KV,   c=256):  8,767.0 out / 38,507.7 tot (+2.3% fit)
      * 1x NVIDIA A100-SXM4-80GB (SM80 BF16,   c=141):  2,210.0 out /  9,706.6 tot (+1.6% fit)
  - Workload B (Cached / Short-Prompt Decode: 50 in / 512 out):
      * 1x RTX PRO 6000 Max-Q 96GB (c=128): 5,306.7 out (-0.7% fit)
      * 1x CMP 170HX 64GB          (c=64):  2,669.1 out (-1.6% fit)
      * 1x RTX PRO 5000 48GB       (c=32):  2,245.3 out
      * 1x RTX 5090 32GB           (c=11):  1,241.4 out

Honesty invariant:
  - `LIVE_DATACENTER_RECEIPTS` (`--receipts`) carries `"evidence_state": "live_verified"`.
  - Every model projection from `project()` (`--table`) carries `"evidence_state": "projected_unmeasured"`
    — projections select which GPUs merit a bounded live silicon sweep, NEVER replace hardware receipts.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

# Physical constants recovered from 23 live silicon measurements across 6 GPUs (v2.0)
KV_GB_PER_1K_BF16 = 0.041  # Verified on B200 (3.55M BF16 KV tokens in ~145 GiB)
KV_GB_PER_1K_FP8 = 0.021   # Verified on B200 (6.89M FP8 KV tokens in ~145 GiB)
MAMBA_RW_GB = 0.080        # 30-layer Gated-DeltaNet recurrent state R+W + MoE activations/stream/step
PREFILL_BW_GB = 0.065      # Interleaved chunked-prefill HBM traffic per uncached prefill token
BW_EFF_BASE = 0.88         # Effective HBM streaming efficiency
PREFILL_E2E_K = 0.092      # Wave-start TTFT + tail drain tax coefficient

# Architecture profiles: (arch_bw_mult, base_step_ms, sched_us_per_seq)
ARCH_PROFILES: dict[str, tuple[float, float, float]] = {
    "sm100": (1.00, 2.9, 10.0),  # B200 / B300 (FlashInfer TRT-LLM SM100, live-calibrated)
    "sm120": (1.00, 4.6, 11.5),  # RTX PRO 6000 / PRO 5000 / 5090 (SM120 NVFP4, live-calibrated)
    "sm90": (0.96, 3.8, 11.5),   # H100 / H200 (Hopper FP8)
    "sm80": (0.92, 7.8, 16.0),   # A100 / CMP 170HX (SM80 Marlin W4A16, live-calibrated)
    "cdna4": (0.90, 3.5, 11.5),  # AMD MI355X (ROCm SGLang + AITER MXFP4, projected)
    "cdna3": (0.88, 4.8, 13.0),  # AMD MI300X / MI325X (ROCm SGLang + AITER FP8, projected)
    "tpu": (0.85, 4.2, 12.0),    # Google TPU v6e / v7 Ironwood (XLA FP8, projected)
}

# Reference COGS anchors ($/1M output tokens at 100% saturation)
REF_A100_API_COGS_PEAK = 0.0610  # Live A100-SXM4-80GB c=141 (2,210.0 out/s @ $0.485/h spot)
REF_PRO6000_API_COGS = 0.1263    # Projected PRO 6000 on 1302/384 uncached API @ $0.89/h
REF_PRO6000_DEC_COGS = 0.0466    # Live PRO 6000 c=128 (5,306.7 out/s @ $0.89/h)
REF_CMP170_DEC_COGS = 0.0388     # Live CMP 170HX c=64 (2,669.1 out/s @ $0.373/h)

LIVE_DATACENTER_RECEIPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "a100-sxm4-80gb-nvfp4-bf16kv",
        "name": "1x NVIDIA A100-SXM4-80GB (NVFP4 SM80 W4A16 + Pure BF16 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T13:51:43Z",
        "workload": "mixed_1302in_384out_unique_prompts_temp1_200ms_watts",
        "precision": "w4a16",
        "kv_dtype": "bf16",
        "dph_spot_usd": 0.485,
        "dph_all_in_usd": 0.594,
        "c1_per_user_decode_tok_s": 104.5,
        "c1_ttft_p50_ms": 159.8,
        "peak_concurrency": 141,
        "ok_ratio": "141/141",
        "peak_kv_usage_pct": 60.0,
        "agg_output_tok_s": 2210.0,
        "agg_total_tok_s": 9706.6,
        "per_user_decode_tok_s_p50": 20.5,
        "avg_power_w": 375.01,
        "wh_per_1m_output": 47.14,
        "wh_per_1m_total": 10.73,
        "usd_per_1m_output_spot": 0.0610,
        "usd_per_1m_total_spot": 0.0139,
        "usd_per_1m_output_all_in": 0.0747,
        "notes": "Lowest-cost live-verified GPU on uncached API traffic; 1.23M KV tokens across 141 slots.",
    },
    {
        "id": "pro6000-server-96gb-fp8-bf16kv",
        "name": "1x NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB (FP8 SM120 + Pure BF16 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T15:16:16Z",
        "workload": "mixed_1302in_384out_unique_prompts_temp1_200ms_watts",
        "precision": "fp8",
        "kv_dtype": "bf16",
        "dph_spot_usd": 1.354,
        "c1_per_user_decode_tok_s": 159.3,
        "c1_ttft_p50_ms": 80.8,
        "peak_concurrency": 128,
        "ok_ratio": "128/128",
        "peak_kv_usage_pct": 54.0,
        "agg_output_tok_s": 2477.4,
        "agg_total_tok_s": 10881.8,
        "per_user_decode_tok_s_p50": 23.5,
        "avg_power_w": 395.09,
        "wh_per_1m_output": 44.30,
        "wh_per_1m_total": 10.09,
        "usd_per_1m_output_spot": 0.1518,
        "usd_per_1m_total_spot": 0.0346,
        "notes": "600W Server Edition on SGLang 1.0.0 SM120 ($1.354/h on-demand); 1.24M KV tokens (142 slots).",
    },
    {
        "id": "pro6000-server-96gb-nvfp4-bf16kv",
        "name": "1x NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB (NVFP4 SM120 + Pure BF16 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T15:10:21Z",
        "workload": "mixed_1302in_384out_unique_prompts_temp1_200ms_watts",
        "precision": "nvfp4",
        "kv_dtype": "bf16",
        "dph_spot_usd": 1.354,
        "c1_per_user_decode_tok_s": 168.3,
        "c1_ttft_p50_ms": 83.5,
        "peak_concurrency": 160,
        "ok_ratio": "160/160",
        "peak_kv_usage_pct": 52.0,
        "agg_output_tok_s": 2870.3,
        "agg_total_tok_s": 12607.3,
        "per_user_decode_tok_s_p50": 22.7,
        "avg_power_w": 427.51,
        "wh_per_1m_output": 41.37,
        "wh_per_1m_total": 9.42,
        "usd_per_1m_output_spot": 0.1310,
        "usd_per_1m_total_spot": 0.0298,
        "notes": "+30% faster than 1x A100-SXM4-80GB and only -2.3% vs FP8 KV for pure BF16 KV fidelity; 1.59M KV tokens (183 slots).",
    },
    {
        "id": "pro6000-server-96gb-nvfp4-fp8kv",
        "name": "1x NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB (NVFP4 SM120 + FP8 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T15:13:29Z",
        "workload": "mixed_1302in_384out_unique_prompts_temp1_200ms_watts",
        "precision": "nvfp4",
        "kv_dtype": "fp8",
        "dph_spot_usd": 1.354,
        "c1_per_user_decode_tok_s": 167.6,
        "c1_ttft_p50_ms": 72.5,
        "peak_concurrency": 160,
        "ok_ratio": "160/160",
        "peak_kv_usage_pct": 52.0,
        "agg_output_tok_s": 2938.9,
        "agg_total_tok_s": 12908.4,
        "per_user_decode_tok_s_p50": 23.6,
        "avg_power_w": 430.00,
        "wh_per_1m_output": 40.64,
        "wh_per_1m_total": 9.25,
        "usd_per_1m_output_spot": 0.1280,
        "usd_per_1m_total_spot": 0.0291,
        "notes": "Edges B200 spot ($0.1286/1M out) even at $1.354/h OD (~$0.0841/1M out at $0.89/h); 3.18M KV tokens.",
    },
    {
        "id": "b200-180gb-fp8-bf16kv",
        "name": "1x NVIDIA B200 180GB (FP8 Native SM100 + Pure BF16 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T13:54:40Z",
        "workload": "mixed_1302in_384out_unique_prompts_temp1_200ms_watts",
        "precision": "fp8",
        "kv_dtype": "bf16",
        "dph_spot_usd": 5.005,
        "c1_per_user_decode_tok_s": 314.6,
        "c1_ttft_p50_ms": 37.1,
        "peak_concurrency": 256,
        "ok_ratio": "256/256",
        "peak_kv_usage_pct": 42.0,
        "agg_output_tok_s": 8767.0,
        "agg_total_tok_s": 38507.7,
        "per_user_decode_tok_s_p50": 45.1,
        "avg_power_w": 954.11,
        "wh_per_1m_output": 30.23,
        "wh_per_1m_total": 6.88,
        "usd_per_1m_output_spot": 0.1586,
        "usd_per_1m_total_spot": 0.0361,
        "notes": "SGLang 1.0.0 + FlashInfer TRT-LLM SM100; 3.20M KV tokens (368 slots).",
    },
    {
        "id": "b200-180gb-nvfp4-bf16kv",
        "name": "1x NVIDIA B200 180GB (NVFP4 Native SM100 + Pure BF16 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T13:59:54Z",
        "workload": "mixed_1302in_384out_unique_prompts_temp1_200ms_watts",
        "precision": "nvfp4",
        "kv_dtype": "bf16",
        "dph_spot_usd": 5.005,
        "c1_per_user_decode_tok_s": 330.8,
        "c1_ttft_p50_ms": 33.1,
        "peak_concurrency": 256,
        "ok_ratio": "256/256",
        "peak_kv_usage_pct": 38.0,
        "agg_output_tok_s": 10151.6,
        "agg_total_tok_s": 44707.1,
        "per_user_decode_tok_s_p50": 51.9,
        "avg_power_w": 942.78,
        "wh_per_1m_output": 25.80,
        "wh_per_1m_total": 5.86,
        "usd_per_1m_output_spot": 0.1370,
        "usd_per_1m_total_spot": 0.0311,
        "notes": "Only -6.1% throughput vs FP8 KV for pure BF16 KV fidelity; 3.55M KV tokens (409 slots).",
    },
    {
        "id": "b200-180gb-nvfp4-fp8kv",
        "name": "1x NVIDIA B200 180GB (NVFP4 Native SM100 + FP8 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T14:01:54Z",
        "workload": "mixed_1302in_384out_unique_prompts_temp1_200ms_watts",
        "precision": "nvfp4",
        "kv_dtype": "fp8",
        "dph_spot_usd": 5.005,
        "c1_per_user_decode_tok_s": 322.8,
        "c1_ttft_p50_ms": 31.5,
        "peak_concurrency": 256,
        "ok_ratio": "256/256",
        "peak_kv_usage_pct": 38.0,
        "agg_output_tok_s": 10814.2,
        "agg_total_tok_s": 47499.4,
        "per_user_decode_tok_s_p50": 56.0,
        "avg_power_w": 925.08,
        "wh_per_1m_output": 23.76,
        "wh_per_1m_total": 5.41,
        "usd_per_1m_output_spot": 0.1286,
        "usd_per_1m_total_spot": 0.0293,
        "notes": "47.5k total tok/s and 5.41 Wh/1M total tokens on a single GPU; 6.89M KV tokens (409 slots).",
    },
)

# All 23 live_verified measurements across 6 GPUs:
# (label, arch, precision, kv_dtype, bw_tbs, concurrency, actual_e2e_out_tps, actual_decode_per_user, in_tok, out_tok)
LIVE_BACKTEST: tuple[tuple[Any, ...], ...] = (
    ("PRO6000", "sm120", "nvfp4", "fp8", 1.792, 1, 175.4, 175.4, 50, 512),
    ("PRO6000", "sm120", "nvfp4", "fp8", 1.792, 16, 1601.8, 110.1, 50, 512),
    ("PRO6000", "sm120", "nvfp4", "fp8", 1.792, 32, 2673.7, 86.6, 50, 512),
    ("PRO6000", "sm120", "nvfp4", "fp8", 1.792, 64, 3985.5, 65.6, 50, 512),
    ("PRO6000", "sm120", "nvfp4", "fp8", 1.792, 128, 5306.7, 43.1, 50, 512),
    ("PRO5000", "sm120", "nvfp4", "fp8", 1.344, 32, 2245.3, 75.5, 50, 512),
    ("RTX5090", "sm120", "nvfp4", "fp8", 1.792, 11, 1241.4, 136.8, 50, 512),
    ("CMP170", "sm80", "w4a16", "bf16", 1.525, 1, 111.9, 111.9, 50, 512),
    ("CMP170", "sm80", "w4a16", "bf16", 1.525, 16, 1062.3, 73.6, 50, 512),
    ("CMP170", "sm80", "w4a16", "bf16", 1.525, 32, 1782.4, 58.5, 50, 512),
    ("CMP170", "sm80", "w4a16", "bf16", 1.525, 64, 2669.1, 44.1, 50, 512),
    ("A100_80G", "sm80", "w4a16", "bf16", 2.039, 1, 104.5, 104.5, 1302, 384),
    ("A100_80G", "sm80", "w4a16", "bf16", 2.039, 32, 1285.7, 53.3, 1302, 384),
    ("A100_80G", "sm80", "w4a16", "bf16", 2.039, 96, 2030.8, 27.3, 1302, 384),
    ("A100_80G", "sm80", "w4a16", "bf16", 2.039, 141, 2210.0, 20.5, 1302, 384),
    ("B200_F8B", "sm100", "fp8", "bf16", 8.000, 1, 314.6, 314.6, 1302, 384),
    ("B200_F8B", "sm100", "fp8", "bf16", 8.000, 256, 8767.0, 45.1, 1302, 384),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 1, 330.8, 330.8, 1302, 384),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 64, 6227.1, 120.6, 1302, 384),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 256, 10151.6, 51.9, 1302, 384),
    ("B200_N4F", "sm100", "nvfp4", "fp8", 8.000, 1, 322.8, 322.8, 1302, 384),
    ("B200_N4F", "sm100", "nvfp4", "fp8", 8.000, 128, 8721.4, 88.9, 1302, 384),
    ("B200_N4F", "sm100", "nvfp4", "fp8", 8.000, 256, 10814.2, 56.0, 1302, 384),
)

# Catalog: (name, arch, precision, kv_dtype, vram_gb, bw_tbs, tdp_w, dph_spot, dph_od, tp, attn_bonus, max_c)
CANDIDATE_CATALOG: tuple[tuple[Any, ...], ...] = (
    ("1x NVIDIA A100-SXM4-80GB (SM80 BF16KV)", "sm80", "w4a16", "bf16", 80, 2.039, 400, 0.485, 0.594, 1, 1.0, 141),
    ("1x NVIDIA CMP 170HX 64GB (SM80 BF16KV)", "sm80", "w4a16", "bf16", 64, 1.525, 250, 0.373, 0.431, 1, 1.0, 98),
    ("1x NVIDIA RTX PRO 6000 96GB (NVFP4+FP8)", "sm120", "nvfp4", "fp8", 96, 1.792, 280, 0.890, 1.221, 1, 1.0, 128),
    ("1x NVIDIA RTX PRO 5000 48GB (NVFP4+FP8)", "sm120", "nvfp4", "fp8", 48, 1.344, 300, 0.607, 0.609, 1, 1.0, 64),
    ("1x NVIDIA B200 180GB (NVFP4+FP8)", "sm100", "nvfp4", "fp8", 180, 8.000, 1000, 4.110, 5.005, 1, 1.0, 512),
    ("1x NVIDIA B200 180GB (NVFP4+BF16)", "sm100", "nvfp4", "bf16", 180, 8.000, 1000, 4.110, 5.005, 1, 1.0, 512),
    ("1x NVIDIA B200 180GB (FP8+BF16)", "sm100", "fp8", "bf16", 180, 8.000, 1000, 4.110, 5.005, 1, 1.0, 512),
    ("1x NVIDIA B300 288GB (NVFP4+FP8)", "sm100", "nvfp4", "fp8", 270, 8.000, 1200, 4.000, 7.800, 1, 2.0, 512),
    ("1x NVIDIA B300 288GB (NVFP4+BF16)", "sm100", "nvfp4", "bf16", 270, 8.000, 1200, 4.000, 7.800, 1, 2.0, 512),
    ("1x AMD MI355X 288GB (MXFP4+FP8)", "cdna4", "mxfp4", "fp8", 288, 8.000, 1400, 2.450, 5.000, 1, 1.0, 512),
    ("1x AMD MI355X 288GB (MXFP4+BF16)", "cdna4", "mxfp4", "bf16", 288, 8.000, 1400, 2.450, 5.000, 1, 1.0, 512),
    ("1x AMD MI300X 192GB (FP8+BF16)", "cdna3", "fp8", "bf16", 192, 5.300, 750, 1.850, 2.390, 1, 1.0, 512),
    ("1x AMD MI325X 256GB (FP8+BF16)", "cdna3", "fp8", "bf16", 256, 6.000, 1000, 2.500, 3.800, 1, 1.0, 512),
    ("1x NVIDIA H200 141GB (FP8+BF16)", "sm90", "fp8", "bf16", 141, 4.800, 700, 2.200, 3.990, 1, 1.0, 384),
    ("1x NVIDIA H100 80GB (FP8+BF16)", "sm90", "fp8", "bf16", 80, 3.350, 700, 1.800, 2.690, 1, 1.0, 141),
    ("1x Google TPU v7 Ironwood 192GB", "tpu", "fp8", "bf16", 192, 7.380, 900, 6.000, 12.000, 1, 1.0, 512),
    ("Google TPU v6e-4 (4x32GB FP8)", "tpu", "fp8", "fp8", 32, 1.600, 250, 5.400, 10.800, 4, 1.0, 512),
)


def predict_point(
    arch: str,
    precision: str,
    kv_dtype: str,
    bw_tbs: float,
    concurrency: int,
    in_tok: int,
    out_tok: int,
    tp: int = 1,
    attn_bonus: float = 1.0,
    band: str = "base",
    ple_in_hbm: bool = False,
) -> tuple[float, float, float]:
    """Return `(per_user_decode_tok_s, agg_output_tok_s, agg_total_tok_s)` at a fixed concurrency."""
    if arch not in ARCH_PROFILES:
        raise ValueError(f"Unsupported arch: {arch!r}")
    if precision not in ("nvfp4", "mxfp4", "w4a16", "fp8"):
        raise ValueError(f"Unsupported precision: {precision!r}")
    if kv_dtype not in ("bf16", "fp8"):
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype!r}")
    if bw_tbs <= 0 or concurrency < 1 or in_tok < 0 or out_tok < 1 or tp < 1:
        raise ValueError("Bandwidth, concurrency, output tokens, and TP must be positive")

    w_tot = 41.0 if precision == "fp8" else 23.4
    w_sh = 3.0 if precision == "fp8" else 1.6
    arch_bw, base_ms, sched_us = ARCH_PROFILES[arch]

    is_live_arch = arch in ("sm100", "sm120", "sm80")
    if band == "cons":
        bw_scale = 0.92 if is_live_arch else 0.85
        ovh_scale = 1.15 if is_live_arch else 1.25
    elif band == "ceil":
        bw_scale = 1.06 if is_live_arch else 1.12
        ovh_scale = 0.88 if is_live_arch else 0.80
    else:
        bw_scale = 1.00
        ovh_scale = 1.00

    tp_eff = 1.0 if tp == 1 else (0.92 if tp == 2 else 0.85)
    ple_bw = 1.05 if ple_in_hbm else 1.0
    if ple_in_hbm:
        base_ms = max(1.4, base_ms - 1.0)

    eff_bw = bw_tbs * tp * 1000.0 * BW_EFF_BASE * arch_bw * tp_eff * ple_bw * bw_scale
    frac = 1.0 - (248.0 / 256.0) ** concurrency
    avg_ctx_k = (in_tok + out_tok / 2.0) / 1000.0
    kv_1k = KV_GB_PER_1K_BF16 if kv_dtype == "bf16" else KV_GB_PER_1K_FP8
    prefill_toks_per_step = concurrency * (in_tok / out_tok) if concurrency > 1 else 0.0

    step_gb = (
        w_sh
        + (w_tot - w_sh) * frac
        + concurrency * (MAMBA_RW_GB + kv_1k * avg_ctx_k)
        + prefill_toks_per_step * PREFILL_BW_GB
    )
    t_bw_ms = 1000.0 * step_gb / eff_bw
    if attn_bonus > 1.0:
        t_bw_ms *= 1.0 / (1.0 + 0.06 * (attn_bonus - 1.0))

    t_step_ms = math.hypot(t_bw_ms, base_ms * ovh_scale) + concurrency * ((sched_us * ovh_scale) / 1000.0)
    pred_dec = 1000.0 / t_step_ms
    pred_e2e = pred_dec if concurrency == 1 else (concurrency * pred_dec) / (1.0 + PREFILL_E2E_K * (in_tok / out_tok))
    pred_tot = pred_e2e * (1.0 + in_tok / out_tok)
    return pred_dec, pred_e2e, pred_tot


def project(
    name: str,
    arch: str,
    precision: str,
    kv_dtype: str,
    vram_gb: float,
    bw_tbs: float,
    tdp_w: float,
    dph_spot: float,
    dph_od: float,
    tp: int = 1,
    attn_bonus: float = 1.0,
    in_tok: int = 1302,
    out_tok: int = 384,
    min_ps: float = 30.0,
    max_c_override: int | None = None,
    ple_in_hbm: bool = False,
) -> dict[str, Any]:
    """Project conservative/base/ceiling throughput, energy, and COGS for a GPU & workload."""
    if vram_gb <= 0 or bw_tbs <= 0 or tdp_w <= 0 or dph_spot <= 0 or dph_od <= 0 or tp < 1:
        raise ValueError("Hardware specs and hourly rates must be positive")
    if arch not in ARCH_PROFILES:
        raise ValueError(f"Unsupported arch: {arch!r}")
    if precision not in ("nvfp4", "mxfp4", "w4a16", "fp8"):
        raise ValueError(f"Unsupported precision: {precision!r}")
    if kv_dtype not in ("bf16", "fp8"):
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype!r}")

    w_tot = 41.0 if precision == "fp8" else 23.4
    ple_gb = 21.0 if ple_in_hbm else 0.0
    free_vram = max(0.0, vram_gb * tp - w_tot - ple_gb - 4.2 * tp)
    slot_gb = 0.37 if kv_dtype == "bf16" else 0.30
    c_vram = max(1, int(free_vram / slot_gb))
    c_cap = min(c_vram, max_c_override if max_c_override else (512 * tp))

    def sweep(band: str) -> tuple[float, int, float, float]:
        best = (0.0, 1, 0.0, 0.0)
        for c in range(1, c_cap + 1):
            pdec, pe2e, ptot = predict_point(
                arch,
                precision,
                kv_dtype,
                bw_tbs,
                c,
                in_tok,
                out_tok,
                tp=tp,
                attn_bonus=attn_bonus,
                band=band,
                ple_in_hbm=ple_in_hbm,
            )
            if pdec >= min_ps and pe2e > best[0]:
                best = (pe2e, c, pdec, ptot)
        return best

    cons_out, _, _, _ = sweep("cons")
    base_out, base_c, base_ps, base_tot = sweep("base")
    ceil_out, _, _, _ = sweep("ceil")

    c_ref = min(256, c_cap)
    ps_ref, out_ref, tot_ref = predict_point(
        arch,
        precision,
        kv_dtype,
        bw_tbs,
        c_ref,
        in_tok,
        out_tok,
        tp=tp,
        attn_bonus=attn_bonus,
        band="base",
        ple_in_hbm=ple_in_hbm,
    )

    mtok_out_hr = max(base_out * 3600.0 / 1e6, 1e-9)
    mtok_tot_hr = max(base_tot * 3600.0 / 1e6, 1e-9)
    is_api = in_tok >= 500
    be_a100 = round(mtok_out_hr * (REF_A100_API_COGS_PEAK if is_api else REF_CMP170_DEC_COGS), 2)
    be_pro6000 = round(mtok_out_hr * (REF_PRO6000_API_COGS if is_api else REF_PRO6000_DEC_COGS), 2)

    return {
        "name": name,
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "projected_unmeasured",
        "arch": arch,
        "precision": precision,
        "kv_dtype": kv_dtype,
        "tp": tp,
        "workload": f"{in_tok}in/{out_tok}out",
        "c_opt": base_c,
        "per_stream_tok_s": round(base_ps, 1),
        "out_tok_s_cons": round(cons_out),
        "out_tok_s_base": round(base_out),
        "out_tok_s_ceil": round(ceil_out),
        "tot_tok_s_base": round(base_tot),
        "at_c_ref": {"c": c_ref, "per_stream": round(ps_ref, 1), "out_tok_s": round(out_ref), "tot_tok_s": round(tot_ref)},
        "dph_spot": dph_spot,
        "dph_ondemand": dph_od,
        "cogs_out_100pct_spot": round(dph_spot / mtok_out_hr, 4),
        "cogs_out_50pct_spot": round((dph_spot / mtok_out_hr) * 2.0, 4),
        "cogs_tot_100pct_spot": round(dph_spot / mtok_tot_hr, 4),
        "cogs_out_100pct_od": round(dph_od / mtok_out_hr, 4),
        "mtok_out_per_usd_spot": round(mtok_out_hr / dph_spot, 1),
        "mtok_tot_per_usd_spot": round(mtok_tot_hr / dph_spot, 1),
        "wh_per_1m_out_est": round((tdp_w * tp * 0.94) / mtok_out_hr, 1),
        "breakeven_dph_vs_a100_or_cmp170": be_a100,
        "breakeven_dph_vs_pro6000_runpod": be_pro6000,
    }


def backtest() -> dict[str, Any]:
    """Run live-calibrated v2.0 backtest across all 23 live silicon points on 6 GPUs."""
    rows: list[dict[str, Any]] = []
    batch_sq_errs: list[float] = []
    for label, arch, prec, kv, bw, c, ae2e, adec, it, ot in LIVE_BACKTEST:
        pdec, pe2e, _ = predict_point(arch, prec, kv, bw, c, it, ot)
        e2e_err_pct = round(100.0 * (pe2e - ae2e) / ae2e, 2)
        dec_err_pct = round(100.0 * (pdec - adec) / adec, 2)
        if c > 1:
            batch_sq_errs.append((e2e_err_pct / 100.0) ** 2)
        rows.append(
            {
                "label": label,
                "arch": arch,
                "concurrency": c,
                "workload": f"{it}in/{ot}out",
                "actual_out_tok_s": ae2e,
                "predicted_out_tok_s": round(pe2e, 1),
                "e2e_error_pct": e2e_err_pct,
                "actual_decode_tok_s": adec,
                "predicted_decode_tok_s": round(pdec, 1),
                "decode_error_pct": dec_err_pct,
            }
        )
    rmspe_pct = round(math.sqrt(sum(batch_sq_errs) / len(batch_sq_errs)) * 100.0, 2)
    return {
        "schema_version": "2.0",
        "total_live_points": len(rows),
        "batch_points": len(batch_sq_errs),
        "gpus_covered": 6,
        "batch_e2e_rmspe_pct": rmspe_pct,
        "points": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipts", action="store_true", help="Print live_verified datacenter silicon receipts (A100 SXM4 80GB, B200 180GB)")
    p.add_argument("--backtest", "--calibrate", dest="backtest", action="store_true", help="Verify v2.0 fit across all 23 live silicon points on 6 GPUs")
    p.add_argument("--table", action="store_true", help="Print projected table for all catalog GPUs")
    p.add_argument("--workload", default="api", choices=["api", "decode"], help="api=1302in/384out (0%% cache) | decode=50in/512out (Radix cached)")
    p.add_argument("--in-tok", type=int)
    p.add_argument("--out-tok", type=int)
    p.add_argument("--min-ps", type=float, default=30.0)
    p.add_argument("--name")
    p.add_argument("--arch", default="sm100", choices=list(ARCH_PROFILES.keys()))
    p.add_argument("--precision", default="nvfp4", choices=["nvfp4", "mxfp4", "w4a16", "fp8"])
    p.add_argument("--kv", default="bf16", choices=["bf16", "fp8"])
    p.add_argument("--vram", type=float)
    p.add_argument("--bw", type=float)
    p.add_argument("--tdp", type=float, default=600.0)
    p.add_argument("--spot", type=float)
    p.add_argument("--od", type=float)
    p.add_argument("--attn-bonus", type=float, default=1.0)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--ple-in-hbm", action="store_true")
    args = p.parse_args(argv)

    in_tok = args.in_tok if args.in_tok is not None else (1302 if args.workload == "api" else 50)
    out_tok = args.out_tok if args.out_tok is not None else (384 if args.workload == "api" else 512)

    if args.receipts:
        print(json.dumps(list(LIVE_DATACENTER_RECEIPTS), indent=2))
        return 0

    if args.backtest:
        res = backtest()
        print(json.dumps(res, indent=2))
        return 0 if res["batch_e2e_rmspe_pct"] <= 10.0 else 1

    if args.table:
        out = [
            project(
                *row[:11],
                in_tok=in_tok,
                out_tok=out_tok,
                min_ps=args.min_ps,
                max_c_override=row[11],
                ple_in_hbm=args.ple_in_hbm,
            )
            for row in CANDIDATE_CATALOG
        ]
        print(json.dumps(out, indent=2))
        return 0

    if None in (args.vram, args.bw, args.spot):
        p.error("Provide --receipts, --backtest, --table, or --vram --bw --spot for a custom GPU")

    print(
        json.dumps(
            project(
                args.name or "custom",
                args.arch,
                args.precision,
                args.kv,
                args.vram,
                args.bw,
                args.tdp,
                args.spot,
                args.od or args.spot,
                args.tp,
                args.attn_bonus,
                in_tok=in_tok,
                out_tok=out_tok,
                min_ps=args.min_ps,
                ple_in_hbm=args.ple_in_hbm,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
