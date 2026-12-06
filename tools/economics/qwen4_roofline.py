#!/usr/bin/env python3
"""Calibrated 3-wall + scheduler roofline projector for Qwen/Qwen4-35B-A3B.

Anchors theoretical throughput, energy (`Wh/1M`), and break-even hourly rental projections
for unmeasured GPUs directly to `automagik-si/alexandria` `live_verified` silicon receipts
(`gpu-economics.json`, 2026-12-05/06):
  - RTX PRO 6000 Max-Q 96GB: 5,306.7 tok/s @ c=128 (RunPod $0.89/h floor = $0.0466/1M)
  - CMP 170HX 64GB (SM80 Pure BF16 KV): 2,669.1 tok/s @ c=64 (Vast $0.373/h floor = $0.0388/1M)
  - RTX 5090 32GB: 1,241.4 tok/s @ c~11

Honesty invariant:
  Every projected row emits `"evidence_state": "projected_unmeasured"` — projections are
  for selecting which candidate GPUs deserve a bounded 1-hour live silicon benchmark, NEVER
  substituted for `live_verified` receipts.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

REF_PRO6000_COGS = 0.0466  # RunPod $0.89/h @ 5,306.7 tok/s (21.5 Mtok/$)
REF_CMP170_COGS = 0.0388   # Vast floor $0.373/h @ 2,669.1 tok/s (25.8 Mtok/$)

CALIBRATION_ANCHORS: tuple[dict[str, Any], ...] = (
    {
        "name": "NVIDIA RTX PRO 6000 Max-Q 96GB (c=128 live anchor)",
        "measured_tok_s": 5306.7,
        "precision": "nvfp4",
        "vram_gb": 96.0,
        "bw_tbs": 1.79,
        "dense_tflops": 1755.0,
        "tdp_w": 300.0,
        "dph_spot": 0.89,
        "dph_od": 1.22,
        "kv_dtype": "fp8",
        "stack_eff": 1.0,
        "attn_bonus": 1.0,
        "tp": 1,
        "c_max": 128,
        "max_abs_err_pct": 2.0,
    },
    {
        "name": "NVIDIA CMP 170HX 64GB (SM80 Pure BF16 KV c=64 live anchor)",
        "measured_tok_s": 2669.1,
        "precision": "w4a16",
        "vram_gb": 64.0,
        "bw_tbs": 1.525,
        "dense_tflops": 202.0,
        "tdp_w": 250.0,
        "dph_spot": 0.373,
        "dph_od": 0.43,
        "kv_dtype": "bf16",
        "stack_eff": 1.0,
        "attn_bonus": 1.0,
        "tp": 1,
        "c_max": 64,
        "max_abs_err_pct": 8.0,
    },
)

LIVE_DATACENTER_RECEIPTS: tuple[dict[str, Any], ...] = (
    {
        "id": "a100-sxm4-80gb-nvfp4-bf16kv",
        "name": "1x NVIDIA A100-SXM4-80GB (NVFP4 SM80 W4A16 + Pure BF16 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T13:51:43Z",
        "workload": "mixed_1024in_384out_unique_prompts_temp1_200ms_watts",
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
        "notes": "Beats 1x RTX PRO 6000 FP8 (1,984 out tok/s @ $1.80/h) at ~1/3 hourly rent; 1.23M KV tokens across 141 slots.",
    },
    {
        "id": "b200-180gb-fp8-bf16kv",
        "name": "1x NVIDIA B200 180GB (FP8 Native SM100 + Pure BF16 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T13:54:40Z",
        "workload": "mixed_1024in_384out_unique_prompts_temp1_200ms_watts",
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
        "workload": "mixed_1024in_384out_unique_prompts_temp1_200ms_watts",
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
        "notes": "SGLang 1.0.0 + FlashInfer TRT-LLM SM100 FP4; 3.55M KV tokens (409 slots).",
    },
    {
        "id": "b200-180gb-nvfp4-fp8kv",
        "name": "1x NVIDIA B200 180GB (NVFP4 Native SM100 + FP8 KV)",
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "live_verified",
        "measured_at_utc": "2026-12-06T14:01:54Z",
        "workload": "mixed_1024in_384out_unique_prompts_temp1_200ms_watts",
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
        "notes": "47.5k total tok/s and 5.41 Wh/1M total tokens on a single GPU; 6.89M KV tokens (409 slots). Mixed 1024-in/384-out uncached prefill+decode sits ~2.0-2.6x below decode-only steady roofline.",
    },
)

CANDIDATE_CATALOG: tuple[tuple[Any, ...], ...] = (
    ("NVIDIA B200 180GB (NVFP4+BF16KV)", "nvfp4", 180, 8.0, 9000, 1000, 4.11, 5.50, "bf16", 1.0, 1.0, 1),
    ("NVIDIA B200 180GB (NVFP4+FP8KV)", "nvfp4", 180, 8.0, 9000, 1000, 4.11, 5.50, "fp8", 1.0, 1.0, 1),
    ("NVIDIA B300 288GB (NVFP4+BF16KV)", "nvfp4", 270, 8.0, 13500, 1200, 4.00, 7.80, "bf16", 1.0, 2.0, 1),
    ("NVIDIA B300 288GB (NVFP4+FP8KV)", "nvfp4", 270, 8.0, 13500, 1200, 4.00, 7.80, "fp8", 1.0, 2.0, 1),
    ("AMD MI355X 288GB (MXFP4+BF16KV)", "mxfp4", 288, 8.0, 10066, 1400, 2.45, 5.00, "bf16", 0.90, 1.0, 1),
    ("AMD MI355X 288GB (MXFP4+FP8KV)", "mxfp4", 288, 8.0, 10066, 1400, 2.45, 5.00, "fp8", 0.90, 1.0, 1),
    ("AMD MI300X 192GB (FP8+BF16KV)", "fp8", 192, 5.3, 2615, 750, 1.85, 2.39, "bf16", 0.88, 1.0, 1),
    ("AMD MI325X 256GB (FP8+BF16KV)", "fp8", 256, 6.0, 2615, 1000, 2.50, 3.80, "bf16", 0.88, 1.0, 1),
    ("NVIDIA A100 80GB SXM (SM80)", "w4a16", 80, 2.039, 312, 400, 0.75, 1.20, "bf16", 0.96, 1.0, 1),
    ("NVIDIA H200 141GB (FP8+BF16KV)", "fp8", 141, 4.8, 1979, 700, 2.20, 3.99, "bf16", 1.0, 1.0, 1),
    ("NVIDIA H100 80GB (FP8+BF16KV)", "fp8", 80, 3.35, 1979, 700, 1.80, 2.69, "bf16", 1.0, 1.0, 1),
    ("Google TPU v7 Ironwood 192GB", "fp8", 192, 7.38, 4614, 900, 6.00, 12.00, "bf16", 0.88, 1.0, 1),
    ("Google TPU v6e-4 (4x32GB FP8)", "fp8", 32, 1.6, 918, 250, 5.40, 10.80, "fp8", 0.82, 1.0, 4),
)


def project(
    name: str,
    precision: str,
    vram_gb: float,
    bw_tbs: float,
    dense_tflops: float,
    tdp_w: float,
    dph_spot: float,
    dph_od: float,
    kv_dtype: str = "bf16",
    stack_eff: float = 1.0,
    attn_bonus: float = 1.0,
    tp: int = 1,
    c_max: int | None = None,
) -> dict[str, Any]:
    """Project conservative/base/ceiling throughput, COGS, energy, and break-even $/hr."""
    if precision not in ("nvfp4", "mxfp4", "w4a16", "fp8"):
        raise ValueError(f"Unsupported precision: {precision!r}")
    if kv_dtype not in ("bf16", "fp8"):
        raise ValueError(f"Unsupported kv_dtype: {kv_dtype!r}")
    if vram_gb <= 0 or bw_tbs <= 0 or dense_tflops <= 0 or tdp_w <= 0 or dph_spot <= 0 or dph_od <= 0 or tp < 1:
        raise ValueError("Hardware specs and hourly rates must be positive")

    w_total = 23.4 if precision in ("nvfp4", "mxfp4", "w4a16") else 41.0
    w_shared = 1.6 if precision in ("nvfp4", "mxfp4", "w4a16") else 3.0
    w_experts = w_total - w_shared
    compute_mult = 1.0 if precision in ("nvfp4", "mxfp4") else 2.0

    total_vram = vram_gb * tp
    total_bw = bw_tbs * tp
    total_tf = dense_tflops * tp
    total_tdp = tdp_w * tp

    ple_in_hbm = (total_vram - w_total) >= 100.0
    ple_gb = 21.0 if ple_in_hbm else 0.0
    free_vram = max(0.0, total_vram - w_total - ple_gb - 4.2 * tp)

    gb_per_stream = 0.44 if kv_dtype == "fp8" else 0.56
    kv_read = 0.035 if kv_dtype == "fp8" else 0.060
    c_vram_max = max(1, int(free_vram / gb_per_stream))

    tp_eff = 1.0 if tp == 1 else (0.92 if tp == 2 else 0.85)
    ple_bonus = 1.06 if ple_in_hbm else 1.0

    def run_band(eff_scale: float, sched_us: float, base_ms: float) -> tuple[tuple[float, int, float, str], float]:
        eff_bw = total_bw * 1000.0 * 0.72 * stack_eff * tp_eff * ple_bonus * eff_scale
        prefill = total_tf * (6.07 * compute_mult) * stack_eff * tp_eff
        comp_roof = prefill * 1.25 * (1.0 + 0.15 * (attn_bonus - 1.0)) * eff_scale
        best: tuple[float, int, float, str] = (0.0, 1, 0.0, "VRAM")
        c_cap = min(c_vram_max, 384 * tp)
        if c_max is not None:
            c_cap = min(c_cap, max(1, int(c_max)))
        for c in range(1, c_cap + 1):
            frac = 1.0 - ((248.0 / 256.0) ** c)
            step_gb = w_shared + w_experts * frac + c * kv_read
            t_bw = step_gb / eff_bw
            t_comp = c / comp_roof
            t_sched = (base_ms / 1000.0) + c * (sched_us / 1e6)
            t_step = max(t_bw, t_comp) + t_sched
            tps = c / t_step
            ps = tps / c
            if ps >= 30.0 and tps > best[0]:
                lim = (
                    "COMPUTE"
                    if t_comp > t_bw
                    else ("SCHED" if t_sched > max(t_bw, t_comp) else ("VRAM" if c == c_cap else "BW"))
                )
                best = (tps, c, ps, lim)
        return best, prefill

    (cons_tps, _, _, _), _ = run_band(0.85, 18.0, 2.0)
    (base_tps, base_c, base_ps, base_lim), pref = run_band(1.00, 12.0, 1.3)
    (ceil_tps, _, _, _), _ = run_band(1.12, 6.0, 0.9)

    mtok_hr = max(base_tps * 3600.0 / 1e6, 1e-9)
    return {
        "name": name,
        "model": "Qwen/Qwen4-35B-A3B",
        "evidence_state": "projected_unmeasured",
        "precision": precision,
        "kv_dtype": kv_dtype,
        "tp": tp,
        "ple_in_hbm": ple_in_hbm,
        "c_opt": base_c,
        "per_stream_tok_s": round(base_ps, 1),
        "limiter": base_lim,
        "tok_s_conservative": round(cons_tps),
        "tok_s_base": round(base_tps),
        "tok_s_ceiling": round(ceil_tps),
        "prefill_tok_s_est": round(pref),
        "mtok_per_hr_base": round(mtok_hr, 2),
        "dph_spot": dph_spot,
        "dph_ondemand": dph_od,
        "cogs_100pct_spot": round(dph_spot / mtok_hr, 4),
        "cogs_50pct_spot": round((dph_spot / mtok_hr) * 2.0, 4),
        "mtok_per_usd_spot": round(mtok_hr / dph_spot, 1),
        "cogs_100pct_od": round(dph_od / mtok_hr, 4),
        "mtok_per_usd_od": round(mtok_hr / dph_od, 1),
        "wh_per_1m_est": round((total_tdp * 0.90) / mtok_hr, 1),
        "breakeven_dph_vs_pro6000_runpod": round(mtok_hr * REF_PRO6000_COGS, 2),
        "breakeven_dph_vs_cmp170hx_vast": round(mtok_hr * REF_CMP170_COGS, 2),
    }


def calibrate() -> list[dict[str, Any]]:
    """Verify roofline fit against Alexandria's `live_verified` silicon anchors."""
    rows: list[dict[str, Any]] = []
    for anchor in CALIBRATION_ANCHORS:
        pred = project(
            name=anchor["name"],
            precision=anchor["precision"],
            vram_gb=anchor["vram_gb"],
            bw_tbs=anchor["bw_tbs"],
            dense_tflops=anchor["dense_tflops"],
            tdp_w=anchor["tdp_w"],
            dph_spot=anchor["dph_spot"],
            dph_od=anchor["dph_od"],
            kv_dtype=anchor["kv_dtype"],
            stack_eff=anchor["stack_eff"],
            attn_bonus=anchor["attn_bonus"],
            tp=anchor["tp"],
            c_max=anchor.get("c_max"),
        )
        measured = float(anchor["measured_tok_s"])
        err_pct = round(100.0 * (pred["tok_s_base"] - measured) / measured, 2)
        rows.append(
            {
                "name": anchor["name"],
                "measured_tok_s": measured,
                "projected_tok_s": pred["tok_s_base"],
                "error_pct": err_pct,
                "within_tolerance": abs(err_pct) <= float(anchor["max_abs_err_pct"]),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table", action="store_true", help="Print projected table for all candidate GPUs")
    p.add_argument("--calibrate", action="store_true", help="Verify fit against live_verified silicon anchors")
    p.add_argument("--receipts", action="store_true", help="Print live_verified datacenter silicon receipts (A100 SXM4 80GB, B200 180GB)")
    p.add_argument("--name")
    p.add_argument("--precision", default="nvfp4", choices=["nvfp4", "mxfp4", "w4a16", "fp8"])
    p.add_argument("--kv", default="bf16", choices=["bf16", "fp8"])
    p.add_argument("--vram", type=float)
    p.add_argument("--bw", type=float)
    p.add_argument("--tflops", type=float)
    p.add_argument("--tdp", type=float, default=600.0)
    p.add_argument("--spot", type=float)
    p.add_argument("--od", type=float)
    p.add_argument("--stack-eff", type=float, default=1.0)
    p.add_argument("--attn-bonus", type=float, default=1.0)
    p.add_argument("--tp", type=int, default=1)
    args = p.parse_args(argv)

    if args.receipts:
        print(json.dumps(list(LIVE_DATACENTER_RECEIPTS), indent=2))
        return 0

    if args.calibrate:
        rows = calibrate()
        print(json.dumps(rows, indent=2))
        return 0 if all(r["within_tolerance"] for r in rows) else 1

    if args.table:
        print(json.dumps([project(*row) for row in CANDIDATE_CATALOG], indent=2))
        return 0

    if None in (args.vram, args.bw, args.tflops, args.spot):
        p.error("Provide --table, --calibrate, or --vram --bw --tflops --spot for a custom GPU")

    print(
        json.dumps(
            project(
                args.name or "custom",
                args.precision,
                args.vram,
                args.bw,
                args.tflops,
                args.tdp,
                args.spot,
                args.od or args.spot,
                args.kv,
                args.stack_eff,
                args.attn_bonus,
                args.tp,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
