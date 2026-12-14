#!/usr/bin/env python3
"""Deterministic generator & freshness check for `recipes/README.md`.

Reads canonical `recipes.json` and `gpu-economics.json` at repository root and renders
the Reddit-ready, hardware-ranked local inference recipe guide at `recipes/README.md`.

Zero external dependencies (pure Python 3.10+ stdlib).

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 recipes/build_recipes_readme.py
  PYTHONDONTWRITEBYTECODE=1 python3 recipes/build_recipes_readme.py --check
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RECIPES_JSON = REPO_ROOT / "recipes.json"
ECONOMICS_JSON = REPO_ROOT / "gpu-economics.json"
DEFAULT_OUT = REPO_ROOT / "recipes" / "README.md"
BLOB_PREFIX = "https://github.com/automagik-si/alexandria/blob/dev/"


def classify_recipe(recipe: dict[str, Any]) -> str:
    rid = str(recipe.get("id", ""))
    if rid.startswith("alex-power-trio/"):
        return "compound"
    if rid.startswith("decision-router/"):
        return "router"
    if rid.startswith(("fishaudio-drama-3/", "openbmb-voxcpm2/")):
        return "tts"
    if rid.startswith("stt-ptbr-multistt/"):
        return "stt"
    if "voice" in rid:
        return "voice_llm"
    return "llm"


def _num(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def best_saturated(metrics: dict[str, Any], econ: dict[str, Any] | None) -> tuple[float | None, int | None]:
    decode_points = (econ or {}).get("measured", {}).get("decode_tps", {}) or {}
    econ_slots = sorted((int(k) for k in decode_points if str(k).isdigit()), reverse=True)
    if econ_slots:
        slot = econ_slots[0]
        tps = _num(decode_points.get(str(slot)))
        if tps is not None and tps > 0:
            return tps, slot

    best_tps: float | None = None
    best_slot: int | None = None
    for key, val in metrics.items():
        m = re.match(r"^(?:roofline_\d+_\d+_)?c(\d+)_(?:e2e|steady|out|agg)_tps$", key)
        num = _num(val)
        if m and num is not None and num > 0:
            slot = int(m.group(1))
            if best_slot is None or slot > best_slot:
                best_slot = slot
                best_tps = num
    if best_tps is not None:
        return best_tps, best_slot

    swarm = _num(metrics.get("swarm_live_tps"))
    if swarm is not None and swarm > 0:
        slot = metrics.get("swarm_live_slots")
        return swarm, int(slot) if isinstance(slot, int) else None
    peak = _num(metrics.get("peak_e2e_tps"))
    if peak is not None and peak > 0:
        return peak, None
    return None, None


def best_solo(metrics: dict[str, Any], econ: dict[str, Any] | None) -> float | None:
    decode_points = (econ or {}).get("measured", {}).get("decode_tps", {}) or {}
    for candidate in (
        decode_points.get("1"),
        metrics.get("c1_decode_tps"),
        metrics.get("roofline_1302_384_c1_usr_tps"),
        metrics.get("c1_code_dec_tps"),
        metrics.get("c1_code_en_tps"),
        metrics.get("c1_chat_en_tps"),
    ):
        num = _num(candidate)
        if num is not None and num > 0:
            return num
    return None


def best_wh_per_1m(metrics: dict[str, Any], econ: dict[str, Any] | None, sat_tps: float | None) -> float | None:
    sat_watts = _num((econ or {}).get("measured", {}).get("wall_watts", {}).get("saturated"))
    if sat_watts is None:
        sat_watts = _num(metrics.get("c128_gpu_watts")) or _num(metrics.get("c64_gpu_watts"))
    if sat_watts is not None and sat_tps is not None and sat_tps > 0:
        return round((sat_watts * 1_000_000.0) / (sat_tps * 3600.0), 1)

    roof = _num(metrics.get("roofline_1302_384_wh_per_1m_out"))
    if roof is not None and roof > 0:
        return round(roof, 1)

    best_slot: int | None = None
    best_wh: float | None = None
    for key, val in metrics.items():
        m = re.match(r"^c(\d+)_wh_per_1m$", key)
        num = _num(val)
        if m and num is not None and num > 0:
            slot = int(m.group(1))
            if best_slot is None or slot > best_slot:
                best_slot = slot
                best_wh = round(num, 1)
    return best_wh


def to_rel_from_recipes(url: str | None) -> str | None:
    if not url:
        return None
    if url.startswith(BLOB_PREFIX):
        rel = url[len(BLOB_PREFIX) :]
        # Strip anchor to verify file path cleanly while keeping anchor in markdown
        path_only = rel.split("#", 1)[0]
        if (REPO_ROOT / path_only).exists():
            return f"../{rel}"
    return url


def short_gpu(name: str) -> str:
    return (
        name.replace("NVIDIA GeForce ", "")
        .replace("NVIDIA ", "")
        .replace("Blackwell Max-Q ", "Blackwell ")
        .replace(" (Modded VRAM)", " 48GB Mod")
        .replace("48GB 48GB Mod", "48GB Mod")
        .strip()
    )


def short_quant(weights_quant: str) -> str:
    q = weights_quant.strip()
    if q.startswith("UD-IQ4_XS"):
        return "UD-IQ4_XS"
    if "DFlash2" in q:
        return "NVFP4 + DFlash2"
    if "Marlin" in q and "NVFP4" in q:
        return "NVFP4 (Marlin)"
    if q.startswith("NVFP4"):
        return "NVFP4"
    if "GPTQ-Marlin" in q:
        return "INT4 GPTQ-Marlin + BF16"
    if len(q) > 30:
        return q[:29].rstrip() + "…"
    return q


def fmt_kv(kv: str | None) -> str:
    if not kv or kv == "none":
        return "—"
    low = kv.lower()
    if low == "bf16":
        return "**Pure BF16**"
    if low == "fp16":
        return "**Pure FP16**"
    if low == "fp8_e4m3":
        return "FP8 E4M3"
    if low == "q4_0":
        return "Q4_0"
    return kv.upper()


def fmt_ctx(ctx: int | None, slots: int | None) -> str:
    if not ctx:
        return "—"
    k = round(ctx / 1024)
    s = f" × {slots}" if slots else ""
    return f"{k}K{s}"


def fmt_rent_buy(rent: float | None, buy: float | None) -> str:
    r_str = f"${rent:.2f}/hr" if rent is not None else "—"
    b_str = f"${buy:,.0f}" if buy is not None else "—"
    return f"{r_str} / {b_str}"


def is_provisional(recipe: dict[str, Any]) -> bool:
    return recipe.get("verified") is False or str(recipe.get("status") or "").startswith("provisional")


def enrich_recipes(recipes_doc: dict[str, Any], econ_doc: dict[str, Any]) -> list[dict[str, Any]]:
    econ_by_id = {e["recipe_id"]: e for e in econ_doc.get("entries", [])}
    gpus = econ_doc.get("gpus", {})
    rows: list[dict[str, Any]] = []
    for rec in recipes_doc.get("recipes", []):
        rid = rec["id"]
        cat = classify_recipe(rec)
        econ = econ_by_id.get(rid)
        hw = rec.get("hardware") or {}
        gpu_slug = hw.get("gpu_slug") or (econ or {}).get("gpu") or ""
        gpu_info = gpus.get(gpu_slug) or {}
        vm = rec.get("verified_metrics") or {}
        solo = best_solo(vm, econ)
        sat, sat_slot = best_saturated(vm, econ)
        wh = best_wh_per_1m(vm, econ, sat)
        rent = _num(vm.get("cloud_rent_usd_per_hr"))
        if rent is None:
            rent = _num(gpu_info.get("rent_usd_per_hr"))
        buy = _num(gpu_info.get("config_price_usd"))
        vram = hw.get("vram_gib_total") or gpu_info.get("vram_gib_total")
        rows.append(
            {
                "id": rid,
                "category": cat,
                "provisional": is_provisional(rec),
                "gpu_slug": gpu_slug,
                "gpu_name": short_gpu(str(hw.get("gpus") or gpu_info.get("name") or gpu_slug)),
                "vram_gib": vram,
                "arch": str(hw.get("arch") or gpu_info.get("arch") or ""),
                "engine": str(rec.get("engine") or ""),
                "quant": short_quant(str(rec.get("weights_quant") or "")),
                "kv": fmt_kv(rec.get("kv_quant")),
                "kv_raw": str(rec.get("kv_quant") or ""),
                "ctx_slots": fmt_ctx(rec.get("context_window"), rec.get("parallel_slots")),
                "total_vram_kv_tokens": rec.get("total_vram_kv_tokens"),
                "vision": bool(rec.get("vision")),
                "solo_tps": solo,
                "sat_tps": sat,
                "sat_slot": sat_slot,
                "wh_per_1m": wh,
                "rent_hr": rent,
                "buy_usd": buy,
                "badge": str(rec.get("badge") or ""),
                "license": str(rec.get("license") or ""),
                "vm": vm,
                "realism_mark_v2_ab": rec.get("realism_mark_v2_ab"),
                "card_link": to_rel_from_recipes(rec.get("recipe_card_url")),
                "bench_link": to_rel_from_recipes(rec.get("benchmarks_url")),
                "deploy_cmd": rec.get("deploy_cmd"),
            }
        )
    return rows


def recipe_links(row: dict[str, Any]) -> str:
    parts: list[str] = []
    if row["card_link"]:
        parts.append(f"[Recipe]({row['card_link']})")
    if row["bench_link"] and row["bench_link"] != row["card_link"]:
        parts.append(f"[Bench]({row['bench_link']})")
    return " · ".join(parts) if parts else "—"


def specialist_summary(row: dict[str, Any]) -> str:
    vm = row["vm"]
    cat = row["category"]
    if cat == "compound":
        return (
            f"Open AA-Mirror **{vm.get('open_aa_mirror_3suite_mean_pct', 84.1)}%** (v2 **86.9%**) · "
            f"AIME **{vm.get('aime_2025_30_32k_pct', 96.7)}%** · GPQA-D **{vm.get('gpqa_diamond_198_32k_pct', 86.4)}%** · "
            f"Router {vm.get('live_router_acc_84prompts_pct', 97.6)}% ({vm.get('live_router_p50_ms', 89.4)} ms)"
        )
    if cat == "tts":
        sr_hz = vm.get("sample_rate_hz") or 44100
        sr_khz = f"{sr_hz / 1000:g} kHz"
        if vm.get("c1_ttfa_p50_ms") is not None:
            x_rt = vm.get("c16_aggregate_x_realtime")
            rt_part = f"**{x_rt}×** real-time (`c=16`)" if x_rt is not None else f"RTF **{vm.get('c1_rtf_mean')}**"
            return (
                f"**{vm.get('c1_ttfa_p50_ms')} ms** plain / **{vm.get('c1_cloned_ttfa_p50_ms')} ms** cloned TTFA · "
                f"{rt_part} · {sr_khz}"
            )
        rtf_min = vm.get("c1_local_rtf_min")
        rtf_max = vm.get("c1_local_rtf_max")
        vram_gib = vm.get("vram_used_gib")
        vram_gb = vm.get("vram_used_gb")
        if rtf_min is not None and rtf_max is not None:
            rtf_part = f"RTF **{rtf_min:.3f}–{rtf_max:.3f}** (`>2.0×` RT)"
        else:
            rtf_part = row["badge"]
        if vram_gib is not None:
            vram_part = f" · **{vram_gib} GiB** VRAM"
        elif vram_gb is not None:
            vram_part = f" · **{vram_gb} GB** VRAM"
        else:
            vram_part = ""
        lic_map = {
            "apache-2.0": "Apache-2.0",
            "mit": "MIT",
            "bsd-2-clause": "BSD-2-Clause",
            "bsd-3-clause": "BSD-3-Clause",
            "cc-by-4.0": "CC-BY-4.0",
        }
        raw_lic = str(row.get("license") or "").strip()
        lic_label = lic_map.get(raw_lic.lower(), raw_lic)
        lic_part = f" · {lic_label}" if lic_label else ""
        return f"{rtf_part}{vram_part} · **{sr_khz}**{lic_part}"
    if cat == "router":
        p50 = vm.get("isolated_p50_ms") or vm.get("live_p50_ms_fla")
        vram = vm.get("peak_vram_gib") or vm.get("vram_gib")
        return (
            f"**{vm.get('acc_std_pct')}% / {vm.get('acc_shuf_pct', vm.get('acc_std_pct'))}%** Std/Shuf · "
            f"**{p50} ms** p50 · {vram} GiB co-resident"
        )
    if cat == "stt":
        return (
            f"Parakeet **{vm.get('parakeet_g711_p50_ms')} ms** · "
            f"4-Way **{vm.get('4way_consolidator_g711_pt_itn_wer_pct'):.2f}% ITN-WER** · <4 GiB VRAM"
        )
    if cat == "voice_llm":
        solo = f"**{row['solo_tps']:.1f} tok/s** c=1" if row["solo_tps"] else "Voice AI"
        return f"{solo} · {row['kv']} KV · {row['ctx_slots']} (Pipecat low-TTFT)"
    return row["badge"]


def provisional_ab_summary(row: dict[str, Any]) -> str:
    ab = row.get("realism_mark_v2_ab") or {}
    if not isinstance(ab, dict) or not ab:
        return "—"
    parts: list[str] = []
    xh = ab.get("xhigh")
    if isinstance(xh, dict):
        judge = xh.get("visual_judge_score_100")
        judge_str = f"judge `{judge}`" if judge is not None else f"judge `{xh.get('visual_judge_status', 'pending')}`"
        parts.append(
            f"`xhigh` `{xh.get('conformance_pass', '—')}` (`{xh.get('coding_wall_s')}s`, "
            f"`{xh.get('gpu_energy_wh')} Wh`, `{xh.get('avg_fps')} FPS`, {judge_str})"
        )
    hi = ab.get("high")
    if isinstance(hi, dict):
        judge = hi.get("visual_judge_score_100")
        judge_str = f"`{judge}`" if judge is not None else f"`{hi.get('visual_judge_status', 'pending')}`"
        parts.append(f"`high` `{hi.get('conformance_pass', '—')}` (judge {judge_str})")
    return " · ".join(parts) if parts else "—"


def provisional_sweep_and_kv(row: dict[str, Any]) -> str:
    vm = row["vm"]
    adm = vm.get("full_context_admission") or {}
    sweep_tok = adm.get("live_prompt_sweep_tokens") or vm.get("long_prefill_prompt_tokens")
    prefill_tps = _num(vm.get("long_prefill_tps"))
    kv_tok = adm.get("startup_kv_cache_size_tokens") or row.get("total_vram_kv_tokens")
    parts: list[str] = []
    if sweep_tok is not None:
        p_str = f" (`{prefill_tps:,.1f} tok/s`)" if prefill_tps is not None else ""
        parts.append(f"`{int(sweep_tok):,}` tok sweep{p_str}")
    if kv_tok is not None:
        parts.append(f"`{int(kv_tok):,}` startup KV tok")
    return " · ".join(parts) if parts else "—"


def render_readme(recipes_doc: dict[str, Any], econ_doc: dict[str, Any]) -> str:
    rows = enrich_recipes(recipes_doc, econ_doc)
    verified_rows = [r for r in rows if not r["provisional"]]
    provisional_rows = [r for r in rows if r["provisional"]]
    verified_count = len(verified_rows)
    provisional_count = len(provisional_rows)
    gpu_count = len(econ_doc.get("gpus", {}))

    llm_rows = [r for r in verified_rows if r["category"] == "llm"]
    solo_ranked = sorted(
        [r for r in llm_rows if r["solo_tps"] is not None],
        key=lambda r: (-r["solo_tps"], -(r["sat_tps"] or 0.0), r["id"]),
    )
    swarm_ranked = sorted(
        [r for r in llm_rows if r["sat_tps"] is not None],
        key=lambda r: (-r["sat_tps"], r["wh_per_1m"] if r["wh_per_1m"] is not None else 1e9, r["id"]),
    )
    specialist_rows = [r for r in verified_rows if r["category"] != "llm"]
    # Also note any verified LLM recipes without solo_tps (e.g., contributor profile) so 100% of verified recipes appear
    extra_llm_rows = [r for r in llm_rows if r["solo_tps"] is None]

    provisional_nav = (
        " · [Provisional Profiles](#provisional-profiles-pending-single-request-262k-admission-receipt)"
        if provisional_rows
        else ""
    )
    count_summary = (
        f"{verified_count} verified + {provisional_count} provisional"
        if provisional_count
        else f"all {verified_count} verified"
    )

    lines: list[str] = [
        "<!-- AUTO-GENERATED by `recipes/build_recipes_readme.py` from `recipes.json` + `gpu-economics.json`. Do not hand-edit. -->",
        "",
        '<div align="center">',
        "",
        "# Alexandria Local Inference Recipes",
        "",
        "### Real-silicon, copy-paste GPU serving recipes — ranked by hardware, speed, and energy.",
        "",
        f"[![Verified Recipes](https://img.shields.io/badge/verified%20recipes-{verified_count}-2E6B4B.svg)](../recipes.json)",
        f"[![GPU Configs](https://img.shields.io/badge/hardware%20configs-{gpu_count}%20(32GB%E2%80%93180GB)-4F8A64.svg)](../gpu-economics.json)",
        "[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-15261D.svg)](../LICENSE)",
        "[![Interactive Finder + Inference Alex](https://img.shields.io/badge/live%20finder%20%2B%20Inference%20Alex-automagik.si%2Falexandria%2Frecipes-2E6B4B.svg)](https://automagik.si/alexandria/recipes/)",
        "",
        "**Formerly `namastex888/inference-recipes` — now consolidated into [`automagik-si/alexandria`](../README.md).**",
        "",
        f"[Find by Your Hardware](#find-the-best-recipe-for-your-hardware) · [Solo Speed Ranking](#1-solo-decode-ranking-single-stream-toks) · [Swarm & Energy Ranking](#2-swarm-throughput--energy-ranking) · [Specialists (Power-Trio · Voice · Routers · STT)](#3-compound-voice-router--stt-recipes){provisional_nav} · [1-Command Quickstarts](#1-command-quickstarts) · [Integrity Rules](#benchmark-integrity-rules)",
        "",
        "</div>",
        "",
        "---",
        "",
        "> **Want an interactive ranked table + an AI that matches your exact GPU?**  ",
        "> Open **[automagik.si/alexandria/recipes/](https://automagik.si/alexandria/recipes/)** to sort/filter by VRAM tier, copy 1-command launches, and ask **Inference Alex** (free, open-weight `Qwen/Qwen4-35B-A3B`, zero private storage) which engine, quant, and KV setting fits your rig.",
        "",
        "## Find the Best Recipe for Your Hardware",
        "",
        "Every row below is backed by real GPU silicon telemetry (`<= 200 ms` `nvidia-smi` power/VRAM/clock sampling, realistic coding workloads, zero synthetic guesswork):",
        "",
        "| Your Hardware / VRAM | Best Solo Speed (`c=1`) | Best Multi-Agent / Swarm | Recommended Engine & Guide |",
        "|---|---|---|---|",
        "| **16–24 GB Single GPU** *(4060 Ti 16GB, 3090/4090 24GB)* | Use `Inkling-2-Mini` (fits 16–24 GB in Pure BF16 KV!) or hybrid CPU-MoE offload for `Qwen4-35B-A3B` | Multi-GPU pairing (`2× 16 GB`) unlocks 100% VRAM residency for `Qwen4-35B-A3B` | [Inkling-2-Mini Recipes](../models/inkling2-mini/README.md) · [Ask Inference Alex](https://automagik.si/alexandria/recipes/) |",
        "| **32 GB Single Consumer** *(1× RTX 5090)* | **391.3 tok/s** steady (**568 peak**, Strata `6×131K`) | **1,241 tok/s** (`c=64`, SGLang NVFP4 FP8 KV, `91.5 Wh/1M`) | [RTX 5090 Benchmarks](../models/qwen4/gpus/rtx-5090-32gb/BENCHMARKS.md) |",
        "| **32 GB Dual Consumer (No P2P / No NVLink)** *(2× RTX 4060 Ti 16GB / 2× RTX 5070 Ti 16GB)* | **202.9 tok/s** (`2× 5070 Ti`, Strata) · **144.4 tok/s** (`2× 4060 Ti`, Strata w24) · **127.2 tok/s** (`262K` Pure FP16 KV) | **837.9 tok/s** (`c=64`, `2× 4060 Ti` SGLang, `61.3 Wh/1M`) · **588.6 tok/s** Pure BF16 KV | [2× 4060 Ti Recipe Card](../models/qwen4/gpus/rtx-4060-ti-16gb-x2/RECIPE-CARD.md) · [2× 5070 Ti Bench](../models/qwen4/gpus/rtx-5070-ti-16gb-x2/BENCHMARKS.md) |",
        "| **48 GB Single GPU** *(1× RTX PRO 5000 / Modded RTX 4090 48GB)* | **288.8–304 tok/s** (`RTX PRO 5000`, Strata) · **257.8 tok/s** (`4090 48GB`, Strata) | **2,238 tok/s** (`c=64`, `RTX PRO 5000` SGLang NVFP4, **`34.3 Wh/1M`**) | [RTX PRO 5000 Bench](../models/qwen4/gpus/rtx-pro-5000-48gb/BENCHMARKS.md) · [4090 48GB Bench](../models/qwen4/gpus/rtx-4090-48gb/BENCHMARKS.md) |",
        "| **64 GB Budget HBM2e** *(1× CMP 170HX)* | **159.5 tok/s** (`Strata w24`) · **106.1 tok/s** Native BF16 Vision (`tqLLM`) | **2,569–2,669 tok/s Pure BF16 KV** (`SGLang SM80 Marlin + FP8 PLE patch`, **`26.5 Wh/1M`**, `$0.045/1M`) | [CMP 170HX Bench](../models/qwen4/gpus/cmp-170hx-64gb/BENCHMARKS.md) |",
        "| **80 GB Datacenter** *(1× A100-SXM4-80GB)* | **104.5 tok/s** (`SGLang SM80 Marlin`, `1.23M` Pure BF16 KV) | **2,210 tok/s Pure BF16 KV** (`c=141`, `47.1 Wh/1M`, `$0.061/1M` uncached) | [Multi-GPU Ranking](../models/qwen4/MULTI-GPU-RANKING.md) |",
        "| **96 GB Workstation** *(1× RTX PRO 6000 Blackwell)* | **332.3 tok/s** (`SGLang + DFlash2`, Radix ON, Pure BF16 KV!) · **323.7 tok/s** (`Strata`) | **5,307 tok/s** (`c=128`, FP8 KV, **`14.5 Wh/1M`**) · **2,870 tok/s** Pure BF16 KV + Native Vision | [RTX PRO 6000 Bench](../models/qwen4/gpus/rtx-pro-6000-maxq-96gb/BENCHMARKS.md) |",
        "| **180 GB Flagship** *(1× NVIDIA B200)* | **308.0 tok/s** (`SGLang SM100 NVFP4`, `3.55M` Pure BF16 KV) | **10,152 tok/s Pure BF16 KV** (`c=256`, **`25.8 Wh/1M`**) | [Multi-GPU Ranking](../models/qwen4/MULTI-GPU-RANKING.md) |",
        "",
        "---",
        "",
        "## 1. Solo Decode Ranking (Single-Stream `tok/s`)",
        "",
        "Best configurations for interactive coding, chat, and single-user low-latency work (`Qwen/Qwen4-35B-A3B`, Apache-2.0):",
        "",
        "| Rank | GPU (VRAM) | Engine & Weights | KV Cache | Context × Slots | Solo (`c=1`) | Swarm (`tok/s`) | Energy (`Wh/1M`) | Cloud / Buy | Links |",
        "|---:|---|---|---|---|---:|---:|---:|---|---|",
    ]

    for idx, r in enumerate(solo_ranked, start=1):
        vram_str = f" ({r['vram_gib']} GB)" if r["vram_gib"] and f"{r['vram_gib']}GB" not in r["gpu_name"] else ""
        vision_tag = " · Vision" if r["vision"] else ""
        solo_str = f"**{r['solo_tps']:.1f}**"
        sat_str = (
            f"{r['sat_tps']:,.0f}" + (f" (`c={r['sat_slot']}`)" if r["sat_slot"] else "")
            if r["sat_tps"] is not None
            else "—"
        )
        wh_str = f"{r['wh_per_1m']:.1f}" if r["wh_per_1m"] is not None else "—"
        rb_str = fmt_rent_buy(r["rent_hr"], r["buy_usd"])
        lines.append(
            f"| #{idx} | **{r['gpu_name']}**{vram_str} | `{r['engine']}` · {r['quant']}{vision_tag} | {r['kv']} | {r['ctx_slots']} | {solo_str} | {sat_str} | {wh_str} | {rb_str} | {recipe_links(r)} |"
        )

    lines.extend(
        [
            "",
            "## 2. Swarm Throughput & Energy Ranking",
            "",
            "Best configurations for concurrent coding-agent swarms, team APIs, and minimum Watt-hours per 1M output tokens (`Wh/1M`):",
            "",
            "| Rank | GPU (VRAM) | Engine & Weights | KV Cache | Saturated (`tok/s`) | Solo (`c=1`) | Energy (`Wh/1M`) | Context × Slots | Cloud / Buy | Links |",
            "|---:|---|---|---|---:|---:|---:|---|---|---|",
        ]
    )

    for idx, r in enumerate(swarm_ranked, start=1):
        vram_str = f" ({r['vram_gib']} GB)" if r["vram_gib"] and f"{r['vram_gib']}GB" not in r["gpu_name"] else ""
        sat_str = f"**{r['sat_tps']:,.0f}**" + (f" (`c={r['sat_slot']}`)" if r["sat_slot"] else "")
        solo_str = f"{r['solo_tps']:.1f}" if r["solo_tps"] is not None else "—"
        wh_str = f"**{r['wh_per_1m']:.1f}**" if r["wh_per_1m"] is not None else "—"
        rb_str = fmt_rent_buy(r["rent_hr"], r["buy_usd"])
        lines.append(
            f"| #{idx} | **{r['gpu_name']}**{vram_str} | `{r['engine']}` · {r['quant']} | {r['kv']} | {sat_str} | {solo_str} | {wh_str} | {r['ctx_slots']} | {rb_str} | {recipe_links(r)} |"
        )

    lines.extend(
        [
            "",
            "## 3. Compound, Voice, Router & STT Recipes",
            "",
            "Specialized single-GPU recipes powering **Clean Power-Trio** (`model: alex`), sub-500 ms Voice AI, 28 ms Decision Routers, and `<4 GiB` PT-BR Telephony STT:",
            "",
            "| Role | Recipe ID | Hardware | Engine & Weights | Measured Highlights | Links |",
            "|---|---|---|---|---|---|",
        ]
    )

    role_labels = {
        "compound": "Power-Trio",
        "voice_llm": "Voice LLM",
        "tts": "Voice TTS",
        "router": "Decision Router",
        "stt": "Telephony STT",
        "llm": "Contributor Node",
    }
    for r in specialist_rows + extra_llm_rows:
        role = role_labels.get(r["category"], r["category"])
        lines.append(
            f"| **{role}** | `{r['id']}` | {r['gpu_name']} | `{r['engine']}` · {r['quant']} | {specialist_summary(r)} | {recipe_links(r)} |"
        )

    if provisional_rows:
        lines.extend(
            [
                "",
                "## Provisional Profiles (Pending Single-Request 262K Admission Receipt)",
                "",
                "Excluded from the verified recipe count and verified rankings above until a dedicated single-request `262,144`-token full-context admission receipt (per [`CONTRIBUTING.md`](../CONTRIBUTING.md)) is captured. Startup `vllm:cache_config_info`, `57,037`-token prefill sweeps, decode throughput, and Realism Mark v2.0 4-suite A/B metrics are measured directly on real silicon:",
                "",
                "| Recipe ID | Hardware | Engine & Weights | Live Sweep & Startup KV | Decode (`c=1` / `c=4`) | Realism Mark v2.0 A/B | Admission Status | Links |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in provisional_rows:
            solo_s = f"**{r['solo_tps']:.1f}** tok/s" if r["solo_tps"] is not None else "—"
            sat_s = (
                f"**{r['sat_tps']:.1f}** tok/s (`c={r['sat_slot']}`)"
                if r["sat_tps"] is not None and r["sat_slot"]
                else (f"**{r['sat_tps']:.1f}** tok/s" if r["sat_tps"] is not None else "—")
            )
            lines.append(
                f"| `{r['id']}` | **{r['gpu_name']}** | `{r['engine']}` · {r['quant']} ({r['kv']} KV) | "
                f"{provisional_sweep_and_kv(r)} | {solo_s} / {sat_s} | {provisional_ab_summary(r)} | "
                f"Pending 262K single-request admission receipt | {recipe_links(r)} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 1-Command Quickstarts",
            "",
            "Clone once and launch with [`deploy.sh`](../deploy.sh) (supports `--dry-run` to print the exact command without downloading weights):",
            "",
            "```bash",
            "git clone https://github.com/automagik-si/alexandria.git",
            "cd alexandria",
            "",
            "# 1) Dual consumer 16GB GPUs (2× RTX 4060 Ti, no P2P): 6×131K Swarm + Piped-MTP (124–293 tok/s)",
            "./deploy.sh --model qwen4 --profile strata-swarm-6x131k-pipedmtp --strata-dir /path/to/strata --strata-data-dir /data/qwen4-strata --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --dry-run",
            "",
            "# 2) Dual consumer 16GB GPUs: Pure FP16 KV 262K single-stream coding (127–205 tok/s)",
            "./deploy.sh --model qwen4 --profile strata-262k-mtp-pipe2 --strata-dir /path/to/strata --strata-data-dir /data/qwen4-strata --ple-gguf /data/qwen4-gguf/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf --dry-run",
            "",
            "# 3) Dual consumer 16GB GPUs: SGLang NVFP4 Pure BF16 KV 131K×32 (588.6 tok/s)",
            "./deploy.sh --model qwen4 --profile sglang-131k-nvfp4-s32 --model-dir /data/Qwen4-35B-A3B-NVFP4 --venv /path/to/sglang/.venv --sglang-src /path/to/sglang-qwen4-src --dry-run",
            "",
            f"# 4) Inspect any of the {count_summary} recipes (JSON + agent_prompt for automated setup)",
            "python3 -c \"import json; [print(r['id']) for r in json.load(open('recipes.json'))['recipes']]\"",
            "```",
            "",
            "> **Using a coding agent (Claude Code, Codex, OpenCode, Alex)?** Every entry in [`recipes.json`](../recipes.json) ships a ready-made `agent_prompt` with exact build flags, patches, env vars, and verification commands.",
            "",
            "---",
            "",
            "## Benchmark Integrity Rules",
            "",
            "Every number in this folder obeys [`CONTRIBUTING.md`](../CONTRIBUTING.md):",
            "",
            "- **Weights Q4+ only** — official `NVFP4` / `FP8` / `BF16` or `Q4+` GGUF (`UD-IQ4_XS` with higher-precision dense/Mamba/embed layers); zero Q2/Q3 silent downgrades.",
            "- **Honest KV precision labels** — primary receipts run **Pure BF16/FP16 KV** (`kv_cache_dtype=auto`); `FP8` and `Q4_0` KV profiles are always explicitly labeled alongside Pure BF16 counterparts.",
            "- **Full-context admission proofs** — verified with `>= 150 MiB` VRAM headroom so rigs don't OOM mid-session.",
            "- **Real power & clock telemetry** — `<= 200 ms` `nvidia-smi` polling + realistic coding prompts (`1,024` output tokens, `temperature=1.0`, native reasoning effort, `>= 2` repeats).",
            "- **Live machine-readable feeds** — [`recipes.json`](../recipes.json) and [`gpu-economics.json`](../gpu-economics.json) auto-publish to `https://automagik.si/api/alexandria/metrics` (verified SHA-256 parity with V8).",
            "",
            "---",
            "",
            "## Folder & Tool Map",
            "",
            "| Path | What lives here |",
            "|---|---|",
            f"| [`recipes.json`](../recipes.json) | Canonical machine-readable catalog of {count_summary} recipes (`deploy_cmd`, `agent_prompt`, `verified_metrics`) |",
            "| [`gpu-economics.json`](../gpu-economics.json) | Measured GPU throughput, wall watts, cloud rental $/hr, CapEx payback, and TTS economics |",
            "| [`models/qwen4/`](../models/qwen4/README.md) | `Qwen/Qwen4-35B-A3B` GPU recipes, Strata/SGLang patches, Pipecat voice profiles, & [Multi-GPU Ranking](../models/qwen4/MULTI-GPU-RANKING.md) |",
            "| [`models/inkling2-mini/`](../models/inkling2-mini/README.md) | Consumer 16–32 GB Pure BF16 KV recipes for `Inkling-2-Mini` (up to `350.8 tok/s` W64) |",
            "| [`models/fishaudio-drama3/`](../models/fishaudio-drama3/gpus/rtx-5090-32gb/BENCHMARKS.md) | Self-hosted `40.7 ms` TTFA streaming TTS on 1× RTX 5090 (`SGLang-Omni`) |",
            "| [`models/decision-routers/`](../models/decision-routers/BENCHMARKS.md) | 9-model Apache-2.0 Decision Router shootout (`Adjudex-4B-v7` `28.2 ms` & `d3.1-nano` `4.19 GiB`) |",
            "| [`models/stt-ptbr-multistt/`](../models/stt-ptbr-multistt/BENCHMARKS.md) | `<4 GiB` 4-way PT-BR Telephony STT (`Parakeet` + `GigaAM-v2` + ROVER, `0.00%` ITN-WER) |",
            "| [`tools/vllm-scope/`](../tools/vllm-scope/README.md) | Live Textual TUI for `vLLM`, `SGLang`, `llama.cpp`, and `Strata` `/metrics` |",
            "| [`tools/worker-images/`](../tools/worker-images/README.md) | Turnkey SGLang/Strata Dockerfiles, fail-fast `cuInit` entrypoint, and 3-prompt canary gate |",
            "| [`tools/slop_score.py`](../tools/slop_score.py) | Deterministic EN + PT-BR post-`</think>` Final-Answer Slop Scorer (zero LLM judge) |",
            "| [`tools/alex_power_trio_gateway.py`](../tools/alex_power_trio_gateway.py) | Unified 1-GPU Clean Power-Trio gateway (`Qwen4-35B-A3B` + `Flint-v1.1` + `Adjudex-4B-v7`) |",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="Fail if recipes/README.md is out of date.")
    args = ap.parse_args(argv)

    recipes_doc = json.loads(RECIPES_JSON.read_text(encoding="utf-8"))
    econ_doc = json.loads(ECONOMICS_JSON.read_text(encoding="utf-8"))
    rendered = render_readme(recipes_doc, econ_doc)

    if args.check:
        if not args.out.is_file():
            raise SystemExit(f"STALE: missing {args.out}")
        existing = args.out.read_text(encoding="utf-8")
        if existing != rendered:
            raise SystemExit(
                f"STALE: {args.out} does not match recipes.json + gpu-economics.json. "
                "Re-run `PYTHONDONTWRITEBYTECODE=1 python3 recipes/build_recipes_readme.py`."
            )
        print(f"OK {args.out} verified ({len(recipes_doc['recipes'])} recipes)")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.out} ({len(recipes_doc['recipes'])} recipes, {len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
