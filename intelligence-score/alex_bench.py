#!/usr/bin/env python3
"""Alex-Bench Canonical 3-Pillar Open Intelligence Benchmark Aggregator (`intelligence-score/alex-bench.json`).

Implements Alexandria's unified 3-pillar evaluation contract for open-weight models served by Alex:
  1. Realism Mark v2.0 (`https://realism.automagik.si`) — Clean Full-Think + Gemini 4 Neon Medium
     visual craft, real-time rendering FPS, and deterministic gate pass rate (`>= 2026-12-06T08:00:00Z`,
     zero legacy pre-Full-Think / Opus / REJECT runs).
  2. Unfold Bench (`https://github.com/weunfold/unfold-bench`, MIT) — Open personal-agent cognitive
     benchmark covering bilingual (EN + PT-BR) memory decisions (24/24) and voice expression (160 cases).
  3. Artificial Analysis Intelligence Index v5.0.2 (`https://artificialanalysis.ai`) + Open AA-Mirror
     by quantization (AIME 2025, IFBench, GPQA-Diamond across 4-bit / FP8 / BF16).

Honesty invariant (fail-closed):
  - `alex_bench_sum_300` and `alex_bench_mean_100` stay strictly `null` whenever fewer than 3
    pillars carry completed verified receipts for a model (e.g., while Wave 3 clean 5/5 Realism Mark
    runs are finishing) — NEVER silently rescaled or fabricated!
  - Zero submitter handles, personal names, or private host aliases ever enter public outputs.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UNFOLD_RESULTS_URL = "https://raw.githubusercontent.com/weunfold/unfold-bench/main/data/results.json"
DEFAULT_PILLAR_RECEIPTS = REPO_ROOT / "intelligence-score" / "pillar-receipts.json"
DEFAULT_FRONTIER_LANDSCAPE = REPO_ROOT / "intelligence-score" / "frontier-landscape.json"
DEFAULT_QUANT_BENCHMARKS = REPO_ROOT / "intelligence-score" / "quant_benchmarks.json"
DEFAULT_SLOP_SPEC = REPO_ROOT / "intelligence-score" / "final-answer-slop-spec.json"
DEFAULT_PTBR_SPEC = REPO_ROOT / "intelligence-score" / "alex-bench-ptbr-spec.json"
DEFAULT_EVOLUTION_SPEC = REPO_ROOT / "intelligence-score" / "alex-evolution.json"
DEFAULT_AA_VISUAL_SPEC = REPO_ROOT / "intelligence-score" / "aa-visual-benchmarks.json"
DEFAULT_OUT_JSON = REPO_ROOT / "intelligence-score" / "alex-bench.json"
DEFAULT_OUT_MD = REPO_ROOT / "intelligence-score" / "ALEX-BENCH.md"
USER_AGENT = "alexandria-alex-bench/2.0 (+https://github.com/automagik-si/alexandria)"


def fetch_json(url: str, *, ipv4: bool = True) -> dict[str, Any]:
    orig = socket.getaddrinfo
    if ipv4:
        socket.getaddrinfo = lambda h, p, f=0, *r, **k: orig(h, p, socket.AF_INET, *r, **k)  # type: ignore[assignment]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    finally:
        socket.getaddrinfo = orig


def summarize_unfold_upstream(unfold: dict[str, Any] | None, *, has_alex_receipts: bool = False) -> dict[str, Any]:
    """Summarize real upstream `weunfold/unfold-bench` metrics cleanly without inventing scores."""
    if not unfold:
        return {
            "status": "live_verified" if has_alex_receipts else "pending_upstream_sync",
            "bench_version": None,
            "progress_index_pct": None,
            "skills_total": None,
            "memory_decide_runs_total": 0,
            "memory_decide_passing_local": [],
            "voice_expression_cases": 0,
            "voice_expression_top_local": None,
            "voice_expression_top_cloud": None,
        }

    prog = unfold.get("progress") or {}
    runs = unfold.get("runs") or []
    ve = unfold.get("voice_expression") or {}
    ve_rows = ve.get("rows") or []

    passing_local = [
        {
            "model": r.get("name"),
            "quant": r.get("quant"),
            "license": r.get("license"),
            "decisions_ok": r.get("decisions_ok"),
            "of": (unfold.get("criteria") or {}).get("of", 24),
            "p95_ms": r.get("p95_scored"),
        }
        for r in runs
        if r.get("passed") and "local" in str(r.get("runtime") or "").lower()
    ]
    passing_local.sort(key=lambda x: (-(x.get("decisions_ok") or 0), float(x.get("p95_ms") or 999999.0)))

    ve_local = [r for r in ve_rows if str(r.get("where") or "").lower() == "local"]
    ve_cloud = [r for r in ve_rows if str(r.get("where") or "").lower() == "cloud"]
    ve_local.sort(key=lambda x: -float(x.get("expression") or 0.0))
    ve_cloud.sort(key=lambda x: -float(x.get("expression") or 0.0))

    top_ve_local = (
        {
            "model": ve_local[0].get("name"),
            "expression_score": ve_local[0].get("expression"),
            "say_acc": ve_local[0].get("say_acc"),
            "latency_p50_ms": ve_local[0].get("latency_p50_ms"),
        }
        if ve_local
        else None
    )
    top_ve_cloud = (
        {
            "model": ve_cloud[0].get("name"),
            "expression_score": ve_cloud[0].get("expression"),
            "say_acc": ve_cloud[0].get("say_acc"),
            "latency_p50_ms": ve_cloud[0].get("latency_p50_ms"),
        }
        if ve_cloud
        else None
    )

    raw_cases = ve.get("cases")
    if isinstance(raw_cases, int):
        ve_cases_n = raw_cases
    else:
        m_cases = re.search(r"(\d+)\s+(?:dev\s+)?cases", str(raw_cases or ""), re.I)
        ve_cases_n = int(m_cases.group(1)) if m_cases else 0

    return {
        "status": "live_verified" if has_alex_receipts else "live_upstream_awaiting_alex_submission",
        "built_utc": unfold.get("built_utc"),
        "bench_version": prog.get("bench_version"),
        "progress_index_pct": prog.get("index_pct"),
        "held_out_pct": prog.get("held_out_pct"),
        "skills_total": prog.get("skills_total"),
        "memory_decide_runs_total": len(runs),
        "memory_decide_passing_local": passing_local[:5],
        "voice_expression_cases": ve_cases_n,
        "voice_expression_cases_note": str(raw_cases) if isinstance(raw_cases, str) else None,
        "voice_expression_top_local": top_ve_local,
        "voice_expression_top_cloud": top_ve_cloud,
    }


def compute_composite(
    realism_0_100: float | None,
    unfold_0_100: float | None,
    aa_0_100: float | None,
) -> tuple[float | None, float | None, int]:
    """Return (sum_0_300, mean_0_100, pillars_present). Strictly None unless all 3 pillars exist!"""
    vals = [v for v in (realism_0_100, unfold_0_100, aa_0_100) if v is not None]
    if len(vals) < 3:
        return None, None, len(vals)
    s = round(sum(vals), 2)
    return s, round(s / 3.0, 2), 3


def _format_stack(r: dict[str, Any]) -> dict[str, Any]:
    return {
        "rank": r.get("rank"),
        "recipe_id": r.get("recipe_id"),
        "engine": r.get("engine"),
        "weights_quant": r.get("weights_quant"),
        "kv_quant": r.get("kv_quant"),
        "gpu": r.get("gpu"),
        "judge_model": r.get("judge_model"),
        "scenes_completed": r.get("scenes_completed"),
        "scenes_passed": r.get("scenes_passed"),
        "scenes_total": r.get("scenes_total"),
        "composite_score": r.get("score"),
        "judge_rubric_0_100": r.get("avg_judge_score"),
        "peak_scene_rubric_0_100": r.get("peak_scene_judge_score"),
        "avg_fps": r.get("avg_fps"),
        "effective_tok_per_s": r.get("effective_tok_per_s"),
        "peak_decode_tps": r.get("peak_decode_tps"),
        "wh_per_1m_out": r.get("wh_per_1m_out"),
        "score_per_wh_1m": r.get("score_per_wh_1m"),
    }


def build_alex_bench(
    *,
    engine_ranking: dict[str, Any],
    unfold_data: dict[str, Any] | None = None,
    pillar_receipts: dict[str, Any] | None = None,
    frontier_landscape: dict[str, Any] | None = None,
    quant_benchmarks: dict[str, Any] | None = None,
    aa_snapshots: dict[str, dict[str, Any]] | None = None,
    unfold_alex_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build the canonical 3-pillar `alex-bench.json` feed (clean Full-Think baseline)."""
    receipts_models = (pillar_receipts or {}).get("models") or {}
    aa_map = aa_snapshots or {}
    unfold_scores = unfold_alex_scores or {}

    full_runs = engine_ranking.get("ranked_full_runs") or []
    partial_runs = engine_ranking.get("in_progress_partial_runs") or []

    model_id = "Qwen/Qwen4-35B-A3B"
    model_receipts = receipts_models.get(model_id) or {}
    creator_card_ref = model_receipts.get("official_model_card_reference")
    ub_rec = model_receipts.get("unfold_bench") or {}
    aa_rec = aa_map.get(model_id) or model_receipts.get("artificial_analysis") or {}

    unfold_score: float | None = (
        float(unfold_scores[model_id])
        if model_id in unfold_scores and unfold_scores[model_id] is not None
        else (float(ub_rec["score_0_100"]) if ub_rec.get("score_0_100") is not None else None)
    )
    aa_score: float | None = (
        float(aa_rec["intelligence_index"])
        if aa_rec.get("intelligence_index") is not None
        else None
    )

    unfold_summary = summarize_unfold_upstream(unfold_data, has_alex_receipts=(unfold_score is not None))

    # Pillar I: strictly clean Full-Think + Gemini 4 Neon Medium runs
    realism_full_score: float | None = None
    best_by_composite: dict[str, Any] | None = None
    best_by_judge: dict[str, Any] | None = None
    ref_5090_full: dict[str, Any] | None = None
    if full_runs:
        best_by_composite = max(full_runs, key=lambda r: float(r.get("score") or 0.0))
        best_by_judge = max(full_runs, key=lambda r: float(r.get("avg_judge_score") or 0.0))
        realism_full_score = float(best_by_judge["avg_judge_score"]) if best_by_judge.get("avg_judge_score") is not None else None
        rtx_5090_full = [
            r for r in full_runs
            if "5090" in str(r.get("gpu") or "").lower() or "5090" in str(r.get("recipe_id") or "").lower()
        ]
        if rtx_5090_full:
            ref_5090_full = max(rtx_5090_full, key=lambda r: float(r.get("avg_judge_score") or 0.0))

    in_prog_best = max(partial_runs, key=lambda r: float(r.get("avg_judge_score") or 0.0)) if partial_runs else None
    in_prog_peak = max(
        (float(r.get("peak_scene_judge_score") or r.get("avg_judge_score") or 0.0) for r in partial_runs),
        default=None,
    )
    rtx_5090_partial = [
        r for r in partial_runs
        if "5090" in str(r.get("gpu") or "").lower() or "5090" in str(r.get("recipe_id") or "").lower()
    ]
    ref_5090_partial = (
        max(rtx_5090_partial, key=lambda r: float(r.get("avg_judge_score") or 0.0))
        if rtx_5090_partial
        else None
    )

    realism_status = (
        "live_verified"
        if full_runs
        else ("live_wave3_in_progress" if partial_runs else "pending_clean_runs")
    )

    comp_sum, comp_mean, pillars_present = compute_composite(realism_full_score, unfold_score, aa_score)

    models_entries = [
        {
            "model": model_id,
            "alex_roles": ["alex", "alex-free", "alex-eco", "alex-fast", "alex-swarm", "alex-voice", "alex-vision", "alex-cx", "alex-code"],
            "license": "apache-2.0",
            "pillars_complete": f"{pillars_present}/3",
            "alex_bench_sum_300": comp_sum,
            "alex_bench_mean_100": comp_mean,
            "official_model_card_reference": creator_card_ref,
            "pillars": {
                "realism_mark": {
                    "status": realism_status,
                    "judge_model": (engine_ranking.get("clean_baseline_policy") or {}).get("canonical_judge", "gemini-4-neon-medium"),
                    "clean_cutoff_utc": (engine_ranking.get("clean_baseline_policy") or {}).get("min_run_utc", "2026-12-06T08:00:00Z"),
                    "full_5_of_5_stacks_evaluated": len(full_runs),
                    "in_progress_clean_arms": len(partial_runs),
                    "best_judge_rubric_0_100": realism_full_score,
                    "best_composite_score": best_by_composite.get("score") if best_by_composite else None,
                    "best_recipe_id": best_by_judge.get("recipe_id") if best_by_judge else None,
                    "in_progress_best_judge_rubric_0_100": in_prog_best.get("avg_judge_score") if in_prog_best else None,
                    "in_progress_peak_scene_0_100": round(in_prog_peak, 1) if in_prog_peak is not None else None,
                    "in_progress_best_recipe_id": in_prog_best.get("recipe_id") if in_prog_best else None,
                    "reference_5090_stack": _format_stack(ref_5090_full) if ref_5090_full else None,
                    "in_progress_reference_5090_stack": _format_stack(ref_5090_partial) if ref_5090_partial else None,
                    "stacks": [_format_stack(r) for r in full_runs],
                    "in_progress_stacks": [_format_stack(r) for r in partial_runs],
                },
                "unfold_bench": {
                    "status": "live_verified" if unfold_score is not None else "pending_alex_submission",
                    "score_0_100": unfold_score,
                    "verified_date": ub_rec.get("verified_date"),
                    "arms_completed": ub_rec.get("arms_completed"),
                    "cases_completed": ub_rec.get("cases_completed"),
                    "errors": ub_rec.get("errors"),
                    "voice_expression": ub_rec.get("voice_expression"),
                    "memory_decide": ub_rec.get("memory_decide"),
                    "upstream_repo": "https://github.com/weunfold/unfold-bench",
                    "target_runners": ["runners/memory_decide.py", "runners/voice_expression_run.py"],
                },
                "artificial_analysis": {
                    "status": "live_verified" if aa_score is not None else "pending_verified_snapshot",
                    "intelligence_index_0_100": aa_score,
                    "suite": aa_rec.get("suite"),
                    "effort": aa_rec.get("effort"),
                    "source_url": aa_rec.get("source_url", "https://artificialanalysis.ai/"),
                    "snapshot_date": aa_rec.get("snapshot_date"),
                    "reference_peers": aa_rec.get("reference_peers") or [],
                    "open_aa_mirror": aa_rec.get("open_aa_mirror"),
                },
            },
        }
    ]

    return {
        "schema_version": "2.0",
        "name": "Alex-Bench",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_repo": "https://github.com/automagik-si/alexandria",
        "platform_spec": "intelligence-score/open-benchmarks-platform-spec.json",
        "reference_gpu_default": "rtx-5090-32gb",
        "reference_benchmark_policy": {
            "reference_gpu": "rtx-5090-32gb",
            "reference_gpu_name": "1× NVIDIA GeForce RTX 5090 32GB",
            "rationale": "Public reference benchmark runs standardize on a single off-the-shelf RTX 5090 32GB so builders and buyers get a tangible baseline of what their money buys. Production Alex pools continue running heterogeneous GPUs (e.g., CMP 170HX 64GB, RTX PRO 6000, RTX 5090) and speed endpoints (alex-fast) whenever they deliver faster turnaround or lower Wh/1M.",
            "heterogeneous_production_fleet": True,
        },
        "clean_baseline_policy": engine_ranking.get("clean_baseline_policy") or {
            "min_run_timestamp": "20261206-080000",
            "min_run_utc": "2026-12-06T08:00:00Z",
            "excluded_judges": ["claude", "opus"],
            "canonical_judge": "gemini-4-neon-medium",
        },
        "description": "Open Artificial Analysis for open-weight models served by Alex: combines Realism Mark v2.0 (Full-Think + Gemini 4 Neon Medium visual craft), Unfold Bench (bilingual personal-agent cognition & voice expression), and Artificial Analysis Intelligence Index v5.0.2 + Open AA-Mirror quantization curves audited directly against original creator model card benchmarks.",
        "open_intelligence_fidelity_policy": (pillar_receipts or {}).get(
            "open_intelligence_fidelity_policy",
            "We do not sell blind, silently degraded model inference — we sell verifiable Open Intelligence optimized for both benchmark fidelity against the original creator's model card and real-world speed.",
        ),
        "composite_policy": {
            "total_pillars": 3,
            "pillar_ids": ["realism_mark", "unfold_bench", "artificial_analysis"],
            "formula": "Equal-weight sum (0-300) and mean (0-100) across the 3 normalized pillars.",
            "strict_completeness_rule": "Composite scores remain null until all 3 pillars carry completed verified receipts (including at least one clean 5/5 Realism Mark stack) — partial pillars are shown transparently without rescaling.",
        },
        "final_answer_slop_policy": {
            "spec_path": "intelligence-score/final-answer-slop-spec.json",
            "scorer_module": "intelligence-score/final_answer_slop.py",
            "scorer_id": "alex-bench-final-answer-slop-v2-data-driven",
            "zero_hardcoded_word_lists": True,
            "deterministic_zero_llm_judge": True,
            "final_answer_only_after_think": True,
            "zero_ptbr_bias_in_global_score": True,
            "signals": [
                "pre2022_reference_corpus_log_odds_and_kl",
                "cross_prompt_opener_shannon_entropy",
                "cross_prompt_ngram_template_reuse_and_distinct_n",
                "token_punctuation_formatting_and_script_density",
            ],
            "metrics": [
                "unslop_score",
                "slop_index",
                "em_dashes_per_1k",
                "headings_per_1k",
                "bold_bullets_per_1k",
                "exclamations_per_1k",
                "unexpected_script_leak_count",
                "opener_entropy_norm",
                "top_opener_share",
                "cross_prompt_trigram_reuse_rate",
                "cross_prompt_4gram_reuse_rate",
                "distinct_2",
                "distinct_3",
                "reference_kl_nats",
                "overrepresented_token_share_z3",
            ],
            "anti_lobotomy_rule": "Pristine base weights stay on deep reasoning/coding/SWE pools (<= 2.0 pp max regression on AIME 2025 / Open AA-Mirror); separate engine vs weight deploys; style adapters stay isolated to prose/voice pools unless trained with 100% <think> loss masking.",
        },
        "alex_bench_ptbr": (
            json.loads(DEFAULT_PTBR_SPEC.read_text(encoding="utf-8"))
            if DEFAULT_PTBR_SPEC.is_file()
            else None
        ),
        "alex_evolution": (
            {
                k: v
                for k, v in json.loads(DEFAULT_EVOLUTION_SPEC.read_text(encoding="utf-8")).items()
                if k != "aa_v502_self_eval"
            }
            if DEFAULT_EVOLUTION_SPEC.is_file()
            else None
        ),
        "aa_v502_self_eval": (
            json.loads(DEFAULT_EVOLUTION_SPEC.read_text(encoding="utf-8")).get("aa_v502_self_eval")
            if DEFAULT_EVOLUTION_SPEC.is_file()
            else None
        ),
        "aa_visual_benchmarks": (
            json.loads(DEFAULT_AA_VISUAL_SPEC.read_text(encoding="utf-8"))
            if DEFAULT_AA_VISUAL_SPEC.is_file()
            else None
        ),
        "pillars": {
            "realism_mark": {
                "id": "realism_mark",
                "title": "Realism Mark v2.0 (Clean Full-Think · Neon Medium)",
                "status": realism_status,
                "url": "https://realism.automagik.si",
                "repo": "https://github.com/automagik-si/realism-bench",
                "what_it_measures": "Multi-agent procedural WebGL coding, real-time FPS performance, deterministic gate pass rate, and independent Gemini 4 Neon Medium visual craft rubric across 5 canonical scenes (>= 2026-12-06T08:00:00Z).",
                "live_feed": "intelligence-score/engine-quality-ranking.json",
                "full_5_of_5_runs": len(full_runs),
                "in_progress_arms": len(partial_runs),
            },
            "unfold_bench": {
                "id": "unfold_bench",
                "title": "Unfold Bench",
                "status": "live_verified" if unfold_score is not None else unfold_summary["status"],
                "url": "https://weunfold.github.io/",
                "repo": "https://github.com/weunfold/unfold-bench",
                "license": "MIT",
                "what_it_measures": "Open personal-agent skills: memory decisions (24 dev tasks), bilingual EN + PT-BR voice expression (160 cases), reflection routing, and PT-BR emotional speech perception (emoUERJ).",
                "upstream_summary": unfold_summary,
            },
            "artificial_analysis": {
                "id": "artificial_analysis",
                "title": "Artificial Analysis Intelligence Index v5.0.2 + Open AA-Mirror",
                "status": "live_verified" if aa_score is not None else "pending_verified_snapshot",
                "url": "https://artificialanalysis.ai/",
                "what_it_measures": "Official Artificial Analysis Intelligence Index snapshot paired with Alexandria's reproducible Open AA-Mirror (AIME 2025, IFBench, GPQA-Diamond) measured per weight/KV quantization.",
                "quant_curve_feed": "intelligence-score/quant_benchmarks.json",
            },
        },
        "models": models_entries,
        "frontier_landscape": frontier_landscape,
        "quant_benchmarks": quant_benchmarks,
        "in_progress_experiments": [_format_stack(p) for p in partial_runs],
    }


def render_markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# Alex-Bench — 3-Pillar Open Intelligence Benchmark",
        "",
        f"- **Updated (UTC):** `{doc['updated_at_utc']}`",
        "- **Canonical Feed:** [`alex-bench.json`](alex-bench.json)",
        "- **Public Reference GPU:** **`1× NVIDIA GeForce RTX 5090 32GB`** (`rtx-5090-32gb`) — tangible single-GPU baseline for what your money buys *(production `alex-*` tiers freely mix heterogeneous GPUs and speed endpoints like `alex-fast` whenever faster or lower Wh/1M)*.",
        "- **Clean Baseline Rule:** Strictly `>= 2026-12-06T08:00:00Z` Full-Think + `gemini-4-neon-medium` judge — **zero** legacy pre-Full-Think, Opus-judged, or REJECT runs.",
        "- **Strict Honesty Rule:** Composite scores remain `null` until all 3 pillars have completed verified receipts (including clean `5/5` Realism Mark stacks) — never rescaled or invented.",
        "- **Final-Answer Unslop Standard (`alex-bench-final-answer-slop-v2-data-driven`):** 100% data-driven, zero-hardcoded-word-list, zero-LLM-judge scorer ([`final-answer-slop-spec.json`](final-answer-slop-spec.json) · [`final_answer_slop.py`](final_answer_slop.py)) run strictly post-`</think>` via pre-2022 human reference log-odds/KL divergence, cross-prompt opener & n-gram entropy, and token/formatting density, paired with an anti-lobotomy `<= 2.0 pp` Open AA-Mirror reasoning gate.",
        "- **Dedicated Brazilian Portuguese Section (`Alex-Bench PT-BR`):** [`alex-bench-ptbr-spec.json`](alex-bench-ptbr-spec.json) — zero Portuguese bias in global composite (`global_composite_ptbr_weight: 0.0`); dedicated Brazilian academic benchmark section covering ENEM, BLUEX (FUVEST/UNICAMP), OAB, Revalida, ASSIN 2, Poeta, Unfold Voice PT-BR, and BrWaC pre-2022 unslop.",
        "",
        "## Pillar Status",
        "",
        "| # | Pillar | Status | What It Measures | Source |",
        "|---:|---|---|---|---|",
    ]
    for idx, pid in enumerate(("realism_mark", "unfold_bench", "artificial_analysis"), start=1):
        p = doc["pillars"][pid]
        lines.append(f"| {idx} | **{p['title']}** | `{p['status']}` | {p['what_it_measures']} | [{p['url']}]({p['url']}) |")

    lines.extend(["", "## Model Summary", ""])
    lines.append("| Model | Pillars Complete | Pillar I: Realism Mark v2.0 (Neon) | Pillar II: Unfold Bench | Pillar III: Artificial Analysis + Open Mirror | Alex-Bench Composite |")
    lines.append("|---|---|---|---|---|---|")
    for m in doc["models"]:
        rm = m["pillars"]["realism_mark"]
        ub = m["pillars"]["unfold_bench"]
        aa = m["pillars"]["artificial_analysis"]
        if rm["full_5_of_5_stacks_evaluated"] > 0:
            rm_str = f"**{rm['best_judge_rubric_0_100']}**/100 ({rm['full_5_of_5_stacks_evaluated']} full 5/5 stacks)"
        elif rm["in_progress_clean_arms"] > 0:
            rm_str = f"`{rm['status']}` — **{rm['in_progress_best_judge_rubric_0_100']}**/100 avg (peak **{rm['in_progress_peak_scene_0_100']}**, {rm['in_progress_clean_arms']} clean arms)"
        else:
            rm_str = f"`{rm['status']}`"
        if ub["score_0_100"] is not None:
            md_ok = (ub.get("memory_decide") or {}).get("decisions_ok")
            md_tot = (ub.get("memory_decide") or {}).get("decisions_total")
            md_tag = f" · mem {md_ok}/{md_tot}" if md_ok is not None else ""
            ub_str = f"**{ub['score_0_100']}**/100 ({ub.get('cases_completed', 'verified')}{md_tag})"
        else:
            ub_str = f"`{ub['status']}`"
        if aa["intelligence_index_0_100"] is not None:
            mirror = aa.get("open_aa_mirror") or {}
            recs = mirror.get("completed_receipts") or []
            aime_tag = f" · AIME25 {recs[0]['solved']}/{recs[0]['total']} ({recs[0]['score_pct']}%)" if recs else ""
            aa_str = f"**{aa['intelligence_index_0_100']}** (AA v5.0.2{aime_tag})"
        else:
            aa_str = f"`{aa['status']}`"
        comp_str = f"**{m['alex_bench_mean_100']}** ({m['alex_bench_sum_300']}/300)" if m["alex_bench_mean_100"] is not None else "— *(awaiting clean 5/5 Pillar I)*"
        lines.append(f"| `{m['model']}` | `{m['pillars_complete']}` | {rm_str} | {ub_str} | {aa_str} | {comp_str} |")

    fl = doc.get("frontier_landscape")
    if fl and fl.get("models"):
        lines.extend(
            [
                "",
                "## Frontier Landscape — Where Alex Sits (AA v5.0.2, Real-World High / Xhigh Only — Zero Max)",
                "",
                f"- **Transparency Rule:** {fl['purpose']}",
                f"- **Effort Policy:** {fl.get('effort_policy', 'Real-world high and xhigh effort tiers only (zero Max).')}",
                "- **Easy to extend:** Edit [`frontier-landscape.json`](frontier-landscape.json) to add any model of interest in the middle of the frontier.",
                "",
                "| Model | Provider | Open? | AA Index v5.0.2 | Speed | Input / Output ($/1M) | Blended 3:1 ($/1M) | Verification |",
                "|---|---|---|---:|---|---:|---:|---|",
            ]
        )
        for row in fl["models"]:
            p = row.get("pricing_usd_per_1m") or {}
            io_str = f"${p['input']:.3g} / ${p['output']:.3g}" if p.get("input") is not None else "—"
            bl_str = f"**${p['blended_3_to_1']:.3g}**" if p.get("blended_3_to_1") is not None else "—"
            spd_str = str(row.get("speed_tok_s") or "—")
            open_str = "Apache 2.0" if row.get("license") == "apache-2.0" else ("Open" if row.get("open_weights") else "Closed")
            ver_str = "**Alexandria Verified ✓**" if row.get("verification_status") == "alexandria_verified" else "AA + Official *(unverified by Alexandria)*"
            name_str = f"**{row['model']}**" if row.get("is_alex_served") else row["model"]
            lines.append(
                f"| {name_str} | {row['provider']} | {open_str} | **{row['aa_intelligence_index_v5_0_2']}** | {spd_str} | {io_str} | {bl_str} | {ver_str} |"
            )

    qb = doc.get("quant_benchmarks")
    if qb and (qb.get("models") or {}):
        lines.extend(
            [
                "",
                "## Open AA-Mirror Quantization Fidelity Curve (`quant_benchmarks.json`)",
                "",
                "- **Trace & Anti-Contamination Policy:** Future benchmark runs route via `https://llm.automagik.si/v1` (`alex-bench-*`) with 100% raw JSONLs archived on sovereign storage; public receipts publish aggregated metrics and SHA-256 hashes only (zero verbatim GPQA/IFBench/AIME prompts in git).",
            ]
        )
        for qmodel, qdoc in qb["models"].items():
            for finding in qdoc.get("key_findings") or []:
                lines.append(f"- {finding}")

    unfold_up = doc["pillars"]["unfold_bench"]["upstream_summary"]
    for m in doc["models"]:
        cref = m.get("official_model_card_reference")
        if cref and cref.get("benchmarks"):
            lines.extend(
                [
                    "",
                    f"## Creator Model Card Reference (`{m['model']}` — {cref['creator']} Official Hugging Face Card)",
                    "",
                    f"- **Why we compare against the creator card:** {doc['open_intelligence_fidelity_policy']}",
                    f"- **Primary Source:** [{cref['source_url']}]({cref['source_url']}) *(audited `{cref['audited_date']}`)*",
                    "",
                    "| Official Benchmark | Category | Creator Published Score | Alex Served Parity Status |",
                    "|---|---|---:|---|",
                ]
            )
            for bname, binfo in cref["benchmarks"].items():
                unit = " Elo" if binfo.get("unit") == "elo" else ""
                match = binfo.get("direct_open_aa_mirror_match")
                parity = f"Direct Open AA-Mirror parity active (`{match}` across 4-bit / FP8 / BF16)" if match else "Published creator reference baseline"
                lines.append(f"| **{bname}** | {binfo['category']} | `{binfo['score']}{unit}` | {parity} |")

    if unfold_up.get("bench_version"):
        lines.extend(
            [
                "",
                f"## Unfold Bench Reference (`{unfold_up['bench_version']}`, MIT)",
                "",
                f"- **Skills Map:** `{unfold_up['skills_total']}` skills (`progress_index: {unfold_up['progress_index_pct']}%`), `{unfold_up['memory_decide_runs_total']}` memory-decide runs, `{unfold_up['voice_expression_cases']}` bilingual EN+PT-BR voice-expression cases.",
            ]
        )
        if unfold_up.get("voice_expression_top_local"):
            vl = unfold_up["voice_expression_top_local"]
            lines.append(
                f"- **Upstream Top Local Voice Expression:** `{vl['model']}` — `{vl['expression_score']}` (`say_acc {vl['say_acc']}%`, p50 `{vl['latency_p50_ms']} ms`)."
            )
        if unfold_up.get("voice_expression_top_cloud"):
            vc = unfold_up["voice_expression_top_cloud"]
            lines.append(
                f"- **Upstream Top Cloud Voice Expression:** `{vc['model']}` — `{vc['expression_score']}` (`say_acc {vc['say_acc']}%`, p50 `{vc['latency_p50_ms']} ms`)."
            )

    lines.extend(
        [
            "",
            "Refresh live anytime:",
            "```bash",
            "PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/engine_quality_loop.py",
            "PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/alex_bench.py",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ranking-file", type=Path, default=REPO_ROOT / "intelligence-score" / "engine-quality-ranking.json")
    ap.add_argument("--receipts-file", type=Path, default=DEFAULT_PILLAR_RECEIPTS)
    ap.add_argument("--frontier-file", type=Path, default=DEFAULT_FRONTIER_LANDSCAPE)
    ap.add_argument("--quant-file", type=Path, default=DEFAULT_QUANT_BENCHMARKS)
    ap.add_argument("--unfold-url", default=DEFAULT_UNFOLD_RESULTS_URL)
    ap.add_argument("--unfold-file", type=Path, default=None, help="Optional offline unfold-bench results.json")
    ap.add_argument("--skip-unfold-fetch", action="store_true")
    ap.add_argument("--ipv4", action="store_true", default=True, help="Force IPv4 DNS resolution")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = ap.parse_args()

    ranking = json.loads(args.ranking_file.read_text(encoding="utf-8"))
    receipts = json.loads(args.receipts_file.read_text(encoding="utf-8")) if args.receipts_file.is_file() else None
    frontier = json.loads(args.frontier_file.read_text(encoding="utf-8")) if args.frontier_file.is_file() else None
    quant_bench = json.loads(args.quant_file.read_text(encoding="utf-8")) if args.quant_file.is_file() else None
    unfold: dict[str, Any] | None = None
    if args.unfold_file:
        unfold = json.loads(args.unfold_file.read_text(encoding="utf-8"))
    elif not args.skip_unfold_fetch:
        unfold = fetch_json(args.unfold_url, ipv4=args.ipv4)

    doc = build_alex_bench(
        engine_ranking=ranking,
        unfold_data=unfold,
        pillar_receipts=receipts,
        frontier_landscape=frontier,
        quant_benchmarks=quant_bench,
    )
    args.out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(doc), encoding="utf-8")
    print(f"Wrote {args.out_json} & {args.out_md} ({len(doc['models'])} models, 3 pillars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
