#!/usr/bin/env python3
"""Live-Calibrated 3-Way Triangle Roofline Projector (v2.1 FINAL) for Qwen/Qwen4-35B-A3B.

Calibrated across 47 live_verified batch measurements on 7 GPU configurations (2026-12-05/06):
  - Overall Batch E2E RMSPE: 6.62% | Per-user Decode RMSPE: 7.82%
  - Locked 3-Way Live Uncached API Triangle (1,302 in / 384 out, 0% prefix cache, tot/out=4.39x):
      1) 1x NVIDIA A100-SXM4-80GB (400W, $0.485/h spot, SM80 W4A16 + Pure BF16 KV):
         c=141 peak 2,210.0 out / 9,706.6 tot (20.5/usr, 47.14 Wh/1M out, $0.0610/1M out) — #1 Cost King
      2) 1x NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB (600W, $1.354/h OD, SM120):
         - NVFP4 + FP8 KV:  c=160 peak 2,938.9 out / 12,908.4 tot (40.64 Wh/1M out, $0.1280/1M out; $0.0841 @ $0.89)
         - NVFP4 + BF16 KV: c=160 peak 2,870.3 out / 12,607.3 tot (41.37 Wh/1M out, $0.1310/1M out; only -2.3% vs FP8 KV)
         - FP8   + BF16 KV: c=128 peak 2,477.4 out / 10,881.8 tot (44.30 Wh/1M out, $0.1518/1M out)
      3) 1x NVIDIA B200 180GB (1000W, $5.005/h spot, SM100):
         - NVFP4 + FP8 KV:  c=256 10,814.2 out / 47,499.4 tot (56.0/usr, 23.76 Wh/1M out, $0.1286/1M out)
         - NVFP4 + BF16 KV: c=256 10,151.6 out / 44,707.1 tot (51.9/usr, 25.80 Wh/1M out, $0.1370/1M out)
         - FP8   + BF16 KV: c=256  8,767.0 out / 38,507.7 tot (45.1/usr, 30.23 Wh/1M out, $0.1586/1M out)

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

# Physical constants proved by 3-way silicon subtraction across 47 live batch points (v2.1 FINAL)
W_NVFP4_TOTAL = 23.40
W_NVFP4_SH = 1.60
W_FP8_TOTAL = 37.75   # Confirmed identically on B200 & PRO 6000 Server: +14.35 GiB vs NVFP4
W_FP8_SH = 2.60
KV_GB_1K_BF16 = 0.041  # Verified on B200 & PRO 6000 Server
KV_GB_1K_FP8 = 0.021   # Verified on B200 & PRO 6000 Server
ZIPF_EXP = 0.90        # MoE expert activation Zipf exponent
MAMBA_RW_GB = 0.040    # 30-layer Gated-DeltaNet recurrent state R+W per stream/step
PREFILL_BW_GB = 0.045  # Interleaved chunked-prefill HBM traffic per uncached prefill token
PREFILL_E2E_K = 0.088  # Wave-start TTFT + tail drain tax coefficient

# Architecture calibration: (sustained_bw_eff, base_ms, sched_us_per_seq, is_live_calibrated)
ARCH_PROFILES: dict[str, tuple[float, float, float, bool]] = {
    "sm120": (0.88, 4.8, 7.2, True),     # RTX PRO 6000 Server 600W (monolithic GDDR7 + 128MB L2, live)
    "sm120_mq": (0.78, 4.8, 7.2, True),  # RTX PRO 6000 Max-Q 280W / PRO 5000 300W (-11% TDP cap, live)
    "sm100": (0.64, 2.8, 6.0, True),     # NVIDIA B200 / B300 Dual-Die HBM3e (live on B200)
    "sm80": (0.64, 7.8, 9.6, True),      # NVIDIA A100-SXM4 / CMP 170HX SM80 Marlin (live)
    "sm90": (0.66, 3.8, 7.2, False),     # NVIDIA H100 / H200 Monolithic HBM3/3e (projected)
    "cdna4": (0.58, 3.5, 7.2, False),    # AMD MI355X 8-XCD HBM3e ROCm MXFP4 (projected)
    "cdna3": (0.56, 4.8, 8.4, False),    # AMD MI300X / MI325X 8-XCD ROCm FP8 (projected)
    "tpu": (0.55, 4.2, 7.8, False),      # Google TPU v6e / v7 Ironwood XLA FP8 (projected)
}

# Reference COGS anchors ($/1M output tokens at 100% saturation)
REF_A100_API_COGS_LIVE = 0.0610     # Live A100-SXM4 @ $0.485/h spot, c=141 (2,210.0 out/s)
REF_P6KS_RP_API_COGS_LIVE = 0.0841  # Live PRO 6000 Server NVFP4+FP8 (2,938.9 out/s) @ $0.89/h
REF_CMP170_DEC_COGS_LIVE = 0.0388   # Live CMP 170HX @ $0.373/h, c=64 (2,669.1 out/s)
REF_PRO6K_DEC_COGS_LIVE = 0.0466    # Live PRO 6000 Max-Q @ $0.89/h, c=128 (5,306.7 out/s)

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
        "notes": "#1 Lowest-cost live-verified GPU on uncached API traffic; 1.23M KV tokens across 141 slots.",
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
        "notes": "+30% faster than 1x A100-SXM4-80GB and only -2.3% vs FP8 KV for pure BF16 KV fidelity; 1.59M KV tokens.",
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
        "notes": "Edges B200 spot ($0.1286/1M out) even at $1.354/h OD ($0.0841/1M out at $0.89/h); 3.18M KV tokens.",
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
        "notes": "#1 Low-TTFT, Density & Energy King: 47.5k total tok/s and 5.41 Wh/1M total tokens on a single GPU.",
    },
)

# Self-contained 47 live batch measurements (+ 1 flagged A100 c=128 thermal/sched dip) across 7 GPU configs:
# (label, arch, precision, kv_dtype, bw_tbs, concurrency, actual_e2e_out_tps, actual_decode_per_user, in_tok, out_tok, is_glitch)
LIVE_BACKTEST_BATCH: tuple[tuple[Any, ...], ...] = (
    ("A100_SXM4", "sm80", "w4a16", "bf16", 2.039, 8, 493.8, 81.4, 1261.9, 384.0, False),
    ("A100_SXM4", "sm80", "w4a16", "bf16", 2.039, 16, 879.4, 65.7, 1281.6, 384.0, False),
    ("A100_SXM4", "sm80", "w4a16", "bf16", 2.039, 32, 1285.7, 53.3, 1281.9, 384.0, False),
    ("A100_SXM4", "sm80", "w4a16", "bf16", 2.039, 64, 1769.4, 36.2, 1281.4, 384.0, False),
    ("A100_SXM4", "sm80", "w4a16", "bf16", 2.039, 96, 2030.8, 27.3, 1281.6, 384.0, False),
    ("A100_SXM4", "sm80", "w4a16", "bf16", 2.039, 128, 1650.8, 15.8, 1302.7, 384.0, True),
    ("A100_SXM4", "sm80", "w4a16", "bf16", 2.039, 141, 2210.0, 20.5, 1302.6, 384.0, False),
    ("B200_FP8B", "sm100", "fp8", "bf16", 8.000, 8, 1540.7, 214.5, 1261.9, 384.0, False),
    ("B200_FP8B", "sm100", "fp8", "bf16", 8.000, 16, 2115.3, 174.5, 1281.6, 384.0, False),
    ("B200_FP8B", "sm100", "fp8", "bf16", 8.000, 32, 3517.4, 132.2, 1281.9, 384.0, False),
    ("B200_FP8B", "sm100", "fp8", "bf16", 8.000, 64, 4939.0, 101.7, 1281.4, 384.0, False),
    ("B200_FP8B", "sm100", "fp8", "bf16", 8.000, 128, 7009.5, 70.7, 1302.7, 384.0, False),
    ("B200_FP8B", "sm100", "fp8", "bf16", 8.000, 192, 8128.3, 54.6, 1302.6, 384.0, False),
    ("B200_FP8B", "sm100", "fp8", "bf16", 8.000, 256, 8767.0, 45.1, 1302.7, 384.0, False),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 8, 1852.8, 259.2, 1260.9, 384.0, False),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 16, 2790.6, 209.1, 1281.6, 384.0, False),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 32, 4214.6, 158.7, 1281.9, 384.0, False),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 64, 6227.1, 120.6, 1281.4, 384.0, False),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 128, 8337.1, 83.9, 1302.7, 384.0, False),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 192, 9643.1, 64.5, 1302.6, 384.0, False),
    ("B200_N4B", "sm100", "nvfp4", "bf16", 8.000, 256, 10151.6, 51.9, 1302.7, 382.7, False),
    ("B200_N4F", "sm100", "nvfp4", "fp8", 8.000, 64, 6155.9, 124.3, 1281.4, 384.0, False),
    ("B200_N4F", "sm100", "nvfp4", "fp8", 8.000, 128, 8721.4, 88.9, 1302.7, 384.0, False),
    ("B200_N4F", "sm100", "nvfp4", "fp8", 8.000, 256, 10814.2, 56.0, 1302.7, 384.0, False),
    ("P6KS_FP8B", "sm120", "fp8", "bf16", 1.792, 32, 1434.3, 52.9, 1281.9, 384.0, False),
    ("P6KS_FP8B", "sm120", "fp8", "bf16", 1.792, 64, 1969.2, 36.6, 1281.4, 384.0, False),
    ("P6KS_FP8B", "sm120", "fp8", "bf16", 1.792, 96, 2243.3, 27.9, 1281.6, 384.0, False),
    ("P6KS_FP8B", "sm120", "fp8", "bf16", 1.792, 128, 2477.4, 23.5, 1302.7, 384.0, False),
    ("P6KS_N4B", "sm120", "nvfp4", "bf16", 1.792, 8, 788.9, 115.2, 1261.9, 384.0, False),
    ("P6KS_N4B", "sm120", "nvfp4", "bf16", 1.792, 16, 1235.5, 92.1, 1281.6, 384.0, False),
    ("P6KS_N4B", "sm120", "nvfp4", "bf16", 1.792, 32, 1733.2, 66.5, 1281.9, 384.0, False),
    ("P6KS_N4B", "sm120", "nvfp4", "bf16", 1.792, 64, 2295.5, 44.7, 1281.4, 384.0, False),
    ("P6KS_N4B", "sm120", "nvfp4", "bf16", 1.792, 96, 2510.3, 32.7, 1281.6, 382.0, False),
    ("P6KS_N4B", "sm120", "nvfp4", "bf16", 1.792, 128, 2734.2, 27.0, 1302.7, 384.0, False),
    ("P6KS_N4B", "sm120", "nvfp4", "bf16", 1.792, 160, 2870.3, 22.7, 1302.7, 384.0, False),
    ("P6KS_N4F", "sm120", "nvfp4", "fp8", 1.792, 32, 1720.3, 68.5, 1281.9, 384.0, False),
    ("P6KS_N4F", "sm120", "nvfp4", "fp8", 1.792, 64, 2341.5, 45.7, 1281.4, 384.0, False),
    ("P6KS_N4F", "sm120", "nvfp4", "fp8", 1.792, 96, 2590.1, 33.6, 1281.6, 384.0, False),
    ("P6KS_N4F", "sm120", "nvfp4", "fp8", 1.792, 128, 2805.0, 27.7, 1302.7, 384.0, False),
    ("P6KS_N4F", "sm120", "nvfp4", "fp8", 1.792, 160, 2938.9, 23.6, 1302.7, 384.0, False),
    ("P6KMQ_N4F", "sm120_mq", "nvfp4", "fp8", 1.792, 16, 1601.8, 110.1, 50.0, 512.0, False),
    ("P6KMQ_N4F", "sm120_mq", "nvfp4", "fp8", 1.792, 32, 2673.7, 86.6, 50.0, 512.0, False),
    ("P6KMQ_N4F", "sm120_mq", "nvfp4", "fp8", 1.792, 64, 3985.5, 65.6, 50.0, 512.0, False),
    ("P6KMQ_N4F", "sm120_mq", "nvfp4", "fp8", 1.792, 128, 5306.7, 43.1, 50.0, 512.0, False),
    ("P5K_N4F", "sm120_mq", "nvfp4", "fp8", 1.344, 32, 2245.3, 75.5, 50.0, 512.0, False),
    ("CMP170", "sm80", "w4a16", "bf16", 1.525, 16, 1062.3, 73.6, 50.0, 512.0, False),
    ("CMP170", "sm80", "w4a16", "bf16", 1.525, 32, 1782.4, 58.5, 50.0, 512.0, False),
    ("CMP170", "sm80", "w4a16", "bf16", 1.525, 64, 2669.1, 44.1, 50.0, 512.0, False),
)

# Catalog: (name, arch, precision, kv_dtype, vram_gb, bw_tbs, tdp_w, dph_spot, dph_od, tp, attn_bonus, max_c)
CANDIDATE_CATALOG: tuple[tuple[Any, ...], ...] = (
    ("1x NVIDIA A100-SXM4-80GB (SM80 BF16KV)", "sm80", "w4a16", "bf16", 80, 2.039, 400, 0.485, 0.594, 1, 1.0, 141),
    ("1x NVIDIA CMP 170HX 64GB (SM80 BF16KV)", "sm80", "w4a16", "bf16", 64, 1.525, 250, 0.373, 0.431, 1, 1.0, 98),
    ("1x NVIDIA RTX PRO 6000 Srv 600W (NVFP4+FP8)", "sm120", "nvfp4", "fp8", 96, 1.792, 500, 0.890, 1.354, 1, 1.0, 160),
    ("1x NVIDIA RTX PRO 6000 Srv 600W (NVFP4+BF16)", "sm120", "nvfp4", "bf16", 96, 1.792, 500, 0.890, 1.354, 1, 1.0, 160),
    ("1x NVIDIA RTX PRO 6000 Srv 600W (FP8+BF16)", "sm120", "fp8", "bf16", 96, 1.792, 465, 0.890, 1.354, 1, 1.0, 128),
    ("1x NVIDIA RTX PRO 6000 Max-Q 280W (NVFP4+FP8)", "sm120_mq", "nvfp4", "fp8", 96, 1.792, 280, 0.890, 1.221, 1, 1.0, 128),
    ("1x NVIDIA RTX PRO 5000 48GB (NVFP4+FP8)", "sm120_mq", "nvfp4", "fp8", 48, 1.344, 300, 0.607, 0.609, 1, 1.0, 64),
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
    in_tok: float,
    out_tok: float,
    tp: int = 1,
    attn_bonus: float = 1.0,
    band: str = "base",
    ple_in_hbm: bool = False,
) -> tuple[float, float, float]:
    """Return `(per_user_decode_tok_s, agg_output_tok_s, agg_total_tok_s)` at fixed concurrency."""
    if arch not in ARCH_PROFILES:
        raise ValueError(f"Unsupported arch: {arch!r}")
    if precision not in ("nvfp4", "mxfp4", "w4a16", "fp8"):
        raise ValueError(f"Unsupported precision: {precision!r}")
    if kv_dtype not in ("bf16", "fp8"):
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype!r}")
    if bw_tbs <= 0 or concurrency < 1 or in_tok < 0 or out_tok <= 0 or tp < 1:
        raise ValueError("Bandwidth, concurrency, output tokens, and TP must be positive")

    w_tot = W_FP8_TOTAL if precision == "fp8" else W_NVFP4_TOTAL
    w_sh = W_FP8_SH if precision == "fp8" else W_NVFP4_SH
    bw_eff, base_ms, sched_us, is_live = ARCH_PROFILES[arch]

    if band == "cons":
        bw_scale = 0.93 if is_live else 0.85
        ovh_scale = 1.12 if is_live else 1.25
    elif band == "ceil":
        bw_scale = 1.07 if is_live else 1.15
        ovh_scale = 0.90 if is_live else 0.82
    else:
        bw_scale = 1.00
        ovh_scale = 1.00

    tp_eff = 1.0 if tp == 1 else (0.92 if tp == 2 else 0.85)
    ple_bw = 1.05 if ple_in_hbm else 1.0
    if ple_in_hbm:
        base_ms = max(1.4, base_ms - 1.0)

    eff_bw = bw_tbs * tp * 1000.0 * bw_eff * tp_eff * ple_bw * bw_scale
    frac = 1.0 - (248.0 / 256.0) ** (concurrency ** ZIPF_EXP)
    avg_ctx_k = (in_tok + out_tok / 2.0) / 1000.0
    kv_1k = KV_GB_1K_BF16 if kv_dtype == "bf16" else KV_GB_1K_FP8
    prefill_toks = concurrency * (in_tok / out_tok) if concurrency > 1 else 0.0

    step_gb = (
        w_sh
        + (w_tot - w_sh) * frac
        + concurrency * (MAMBA_RW_GB + kv_1k * avg_ctx_k)
        + prefill_toks * PREFILL_BW_GB
    )
    t_bw = 1000.0 * step_gb / eff_bw
    if attn_bonus > 1.0:
        t_bw *= 1.0 / (1.0 + 0.06 * (attn_bonus - 1.0))

    t_step = ((t_bw ** 1.6) + ((base_ms * ovh_scale) ** 1.6)) ** (1.0 / 1.6) + concurrency * (
        (sched_us * ovh_scale) / 1000.0
    )
    pred_dec = 1000.0 / t_step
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
    min_ps: float = 20.0,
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

    w_tot = W_FP8_TOTAL if precision == "fp8" else W_NVFP4_TOTAL
    ple_gb = 21.0 if ple_in_hbm else 0.0
    free_vram = max(0.0, vram_gb * tp - w_tot - ple_gb - 4.2 * tp)
    slot_gb = 0.37 if kv_dtype == "bf16" else 0.28
    c_vram = max(1, int(free_vram / slot_gb))
    c_cap = min(c_vram, max_c_override if max_c_override else (512 * tp))

    def sweep(band: str, floor_ps: float) -> tuple[float, int, float, float]:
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
            if pdec >= floor_ps and pe2e > best[0]:
                best = (pe2e, c, pdec, ptot)
        return best

    cons_out, _, _, _ = sweep("cons", min_ps)
    base_out, base_c, base_ps, base_tot = sweep("base", min_ps)
    ceil_out, _, _, _ = sweep("ceil", min_ps)
    out_30s, c_30s, ps_30s, tot_30s = sweep("base", 30.0)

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
    be_a100 = round(mtok_out_hr * (REF_A100_API_COGS_LIVE if is_api else REF_CMP170_DEC_COGS_LIVE), 2)
    be_pro6000 = round(mtok_out_hr * (REF_P6KS_RP_API_COGS_LIVE if is_api else REF_PRO6K_DEC_COGS_LIVE), 2)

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
        "at_30tps_floor": {"c": c_30s, "per_stream": round(ps_30s, 1), "out_tok_s": round(out_30s), "tot_tok_s": round(tot_30s)},
        "at_c_ref": {"c": c_ref, "per_stream": round(ps_ref, 1), "out_tok_s": round(out_ref), "tot_tok_s": round(tot_ref)},
        "dph_spot": dph_spot,
        "dph_ondemand": dph_od,
        "cogs_out_100pct_spot": round(dph_spot / mtok_out_hr, 4),
        "cogs_out_50pct_spot": round((dph_spot / mtok_out_hr) * 2.0, 4),
        "cogs_tot_100pct_spot": round(dph_spot / mtok_tot_hr, 4),
        "cogs_out_100pct_od": round(dph_od / mtok_out_hr, 4),
        "mtok_out_per_usd_spot": round(mtok_out_hr / dph_spot, 1),
        "mtok_tot_per_usd_spot": round(mtok_tot_hr / dph_spot, 1),
        "wh_per_1m_out_est": round((tdp_w * tp * 0.85) / mtok_out_hr, 1),
        "breakeven_dph_vs_a100_or_cmp170": be_a100,
        "breakeven_dph_vs_pro6000_runpod": be_pro6000,
    }


def backtest() -> dict[str, Any]:
    """Run v2.1 FINAL backtest across all 47 live batch points on 7 GPU configurations."""
    rows: list[dict[str, Any]] = []
    ee_sq: list[float] = []
    de_sq: list[float] = []
    for label, arch, prec, kv, bw, c, ae2e, adec, it, ot, is_glitch in LIVE_BACKTEST_BATCH:
        pdec, pe2e, _ = predict_point(arch, prec, kv, bw, c, it, ot)
        ee = (pe2e - ae2e) / ae2e
        de = (pdec - adec) / adec
        if not is_glitch:
            ee_sq.append(ee * ee)
            de_sq.append(de * de)
        rows.append(
            {
                "label": label,
                "arch": arch,
                "concurrency": c,
                "workload": f"{int(round(it))}in/{int(round(ot))}out",
                "actual_out_tok_s": ae2e,
                "predicted_out_tok_s": round(pe2e, 1),
                "e2e_error_pct": round(ee * 100.0, 2),
                "actual_decode_tok_s": adec,
                "predicted_decode_tok_s": round(pdec, 1),
                "decode_error_pct": round(de * 100.0, 2),
                "excluded_glitch": is_glitch,
            }
        )
    return {
        "schema_version": "2.1",
        "batch_points_scored": len(ee_sq),
        "gpu_configs_covered": 7,
        "batch_e2e_rmspe_pct": round(math.sqrt(sum(ee_sq) / len(ee_sq)) * 100.0, 2),
        "batch_decode_rmspe_pct": round(math.sqrt(sum(de_sq) / len(de_sq)) * 100.0, 2),
        "points": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipts", action="store_true", help="Print all 7 live_verified datacenter silicon receipts")
    p.add_argument("--backtest", "--calibrate", dest="backtest", action="store_true", help="Verify v2.1 FINAL fit across 47 live batch points on 7 GPU configs")
    p.add_argument("--table", action="store_true", help="Print projected table for all catalog GPUs")
    p.add_argument("--workload", default="api", choices=["api", "decode"], help="api=1302in/384out (0%% cache) | decode=50in/512out (Radix cached)")
    p.add_argument("--in-tok", type=int)
    p.add_argument("--out-tok", type=int)
    p.add_argument("--min-ps", type=float, default=20.0)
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
        return 0 if res["batch_e2e_rmspe_pct"] <= 8.0 else 1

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
