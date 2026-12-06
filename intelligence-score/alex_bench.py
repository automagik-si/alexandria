#!/usr/bin/env python3
"""Alex-Bench Canonical 3-Pillar Open Intelligence Benchmark Aggregator (`intelligence-score/alex-bench.json`).

Implements Alexandria's unified 3-pillar evaluation contract:
  1. Realism Mark v2.0 (`https://realism.automagik.si`) — LIVE verified multi-agent procedural coding,
     real-time rendering, and Claude Opus visual rubric across inference stacks.
  2. Unfold Bench (`https://github.com/weunfold/unfold-bench`, MIT) — Open personal-agent cognitive
     benchmark covering bilingual (EN + PT-BR) memory decisions, voice expression, reflection, and
     emotional speech perception.
  3. Artificial Analysis Intelligence Index (`https://artificialanalysis.ai`) — External general
     intelligence reference benchmark included as-is (strictly `null` / `pending_verified_snapshot`
     until a dated, attributed public snapshot is verified).

Honesty invariant (fail-closed):
  - `alex_bench_composite` (equal-weight sum/average across all 3 normalized 0–100 pillars) is
    strictly `null` whenever fewer than 3 pillars have verified receipts for a model — NEVER
    silently rescaled or fabricated!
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
DEFAULT_OUT_JSON = REPO_ROOT / "intelligence-score" / "alex-bench.json"
DEFAULT_OUT_MD = REPO_ROOT / "intelligence-score" / "ALEX-BENCH.md"
USER_AGENT = "alexandria-alex-bench/1.0 (+https://github.com/automagik-si/alexandria)"


def fetch_json(url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def summarize_unfold_upstream(unfold: dict[str, Any] | None) -> dict[str, Any]:
    """Summarize real upstream `weunfold/unfold-bench` metrics cleanly without inventing scores."""
    if not unfold:
        return {
            "status": "pending_upstream_sync",
            "bench_version": None,
            "progress_index_pct": None,
            "skills_total": None,
            "memory_decide_runs_total": 0,
            "memory_decide_passing_local": [],
            "voice_expression_cases": 0,
            "voice_expression_top_local": None,
            "voice_expression_top_cloud": None,
            "alex_submissions": [],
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
        "status": "live_upstream_awaiting_alex_submission",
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
        "alex_submissions": [],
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


def build_alex_bench(
    *,
    engine_ranking: dict[str, Any],
    unfold_data: dict[str, Any] | None = None,
    aa_snapshots: dict[str, dict[str, Any]] | None = None,
    unfold_alex_scores: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build the canonical 3-pillar `alex-bench.json` feed."""
    aa_map = aa_snapshots or {}
    unfold_scores = unfold_alex_scores or {}
    unfold_summary = summarize_unfold_upstream(unfold_data)

    full_runs = engine_ranking.get("ranked_full_runs") or []
    partial_runs = engine_ranking.get("in_progress_partial_runs") or []

    # Group Realism Mark runs into model-level Alex-Bench rows + stack breakdown
    models_entries: list[dict[str, Any]] = []
    if full_runs:
        best_by_composite = full_runs[0]
        best_by_opus = max(full_runs, key=lambda r: float(r.get("avg_judge_score") or 0.0))
        rental_runs = [r for r in full_runs if "4060-ti" not in str(r.get("gpu") or "").lower()]
        best_rental_opus = (
            max(rental_runs, key=lambda r: float(r.get("avg_judge_score") or 0.0))
            if rental_runs
            else best_by_opus
        )
        rtx_5090_runs = [
            r
            for r in full_runs
            if "5090" in str(r.get("gpu") or "").lower() or "5090" in str(r.get("recipe_id") or "").lower()
        ]
        ref_5090 = (
            max(rtx_5090_runs, key=lambda r: float(r.get("avg_judge_score") or 0.0))
            if rtx_5090_runs
            else None
        )

        # Primary canonical open-weight backbone currently serving Alex LLM tiers: Qwen/Qwen4-35B-A3B
        model_id = "Qwen/Qwen4-35B-A3B"
        realism_opus = float(best_by_opus["avg_judge_score"]) if best_by_opus.get("avg_judge_score") is not None else None
        unfold_score = unfold_scores.get(model_id)
        aa_entry = aa_map.get(model_id)
        aa_score = float(aa_entry["intelligence_index"]) if aa_entry and aa_entry.get("intelligence_index") is not None else None

        comp_sum, comp_mean, pillars_present = compute_composite(realism_opus, unfold_score, aa_score)

        models_entries.append(
            {
                "model": model_id,
                "alex_roles": ["alex", "alex-free", "alex-eco", "alex-fast", "alex-swarm", "alex-voice", "alex-vision", "alex-cx", "alex-code"],
                "license": "apache-2.0",
                "pillars_complete": f"{pillars_present}/3",
                "alex_bench_sum_300": comp_sum,
                "alex_bench_mean_100": comp_mean,
                "pillars": {
                    "realism_mark": {
                        "status": "live_verified",
                        "full_5_of_5_stacks_evaluated": len(full_runs),
                        "best_opus_rubric_0_100": realism_opus,
                        "best_composite_score": best_by_composite.get("score"),
                        "best_recipe_id": best_by_composite.get("recipe_id"),
                        "best_rental_opus_rubric_0_100": best_rental_opus.get("avg_judge_score"),
                        "best_rental_recipe_id": best_rental_opus.get("recipe_id"),
                        "reference_5090_stack": (
                            {
                                "recipe_id": ref_5090.get("recipe_id"),
                                "engine": ref_5090.get("engine"),
                                "weights_quant": ref_5090.get("weights_quant"),
                                "kv_quant": ref_5090.get("kv_quant"),
                                "gpu": ref_5090.get("gpu"),
                                "scenes_passed": ref_5090.get("scenes_passed"),
                                "scenes_total": ref_5090.get("scenes_total"),
                                "composite_score": ref_5090.get("score"),
                                "opus_rubric_0_100": ref_5090.get("avg_judge_score"),
                            }
                            if ref_5090
                            else None
                        ),
                        "stacks": [
                            {
                                "rank": r.get("rank"),
                                "recipe_id": r.get("recipe_id"),
                                "engine": r.get("engine"),
                                "weights_quant": r.get("weights_quant"),
                                "kv_quant": r.get("kv_quant"),
                                "gpu": r.get("gpu"),
                                "scenes_passed": r.get("scenes_passed"),
                                "scenes_total": r.get("scenes_total"),
                                "composite_score": r.get("score"),
                                "opus_rubric_0_100": r.get("avg_judge_score"),
                                "peak_decode_tps": r.get("peak_decode_tps"),
                                "wh_per_1m_out": r.get("wh_per_1m_out"),
                                "score_per_wh_1m": r.get("score_per_wh_1m"),
                            }
                            for r in full_runs
                        ],
                    },
                    "unfold_bench": {
                        "status": "live_verified" if unfold_score is not None else "pending_alex_submission",
                        "score_0_100": unfold_score,
                        "upstream_repo": "https://github.com/weunfold/unfold-bench",
                        "target_runners": ["runners/memory_decide.py", "runners/voice_expression_run.py"],
                    },
                    "artificial_analysis": {
                        "status": "live_verified" if aa_score is not None else "pending_verified_snapshot",
                        "intelligence_index_0_100": aa_score,
                        "source_url": "https://artificialanalysis.ai/",
                        "snapshot_date": aa_entry.get("snapshot_date") if aa_entry else None,
                    },
                },
            }
        )

    return {
        "schema_version": "1.0",
        "name": "Alex-Bench",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_repo": "https://github.com/automagik-si/alexandria",
        "reference_gpu_default": "rtx-5090-32gb",
        "reference_benchmark_policy": {
            "reference_gpu": "rtx-5090-32gb",
            "reference_gpu_name": "1× NVIDIA GeForce RTX 5090 32GB",
            "rationale": "Public reference benchmark runs standardize on a single off-the-shelf RTX 5090 32GB so builders and buyers get a tangible baseline of what their money buys. Production Alex pools continue running heterogeneous GPUs (e.g., CMP 170HX 64GB, RTX PRO 6000, RTX 5090) and speed endpoints (alex-fast) whenever they deliver faster turnaround or lower Wh/1M.",
            "heterogeneous_production_fleet": True,
        },
        "description": "Unified 3-pillar Open Intelligence benchmark combining Realism Mark v2.0 (agentic procedural coding & visual craft), Unfold Bench (bilingual personal-agent cognition & voice expression), and Artificial Analysis Intelligence Index (external general intelligence reference, included as-is).",
        "composite_policy": {
            "total_pillars": 3,
            "pillar_ids": ["realism_mark", "unfold_bench", "artificial_analysis"],
            "formula": "Equal-weight sum (0-300) and mean (0-100) across the 3 normalized pillars.",
            "strict_completeness_rule": "Composite scores remain null until all 3 pillars carry verified receipts for a model — partial pillars are shown transparently without rescaling.",
        },
        "pillars": {
            "realism_mark": {
                "id": "realism_mark",
                "title": "Realism Mark v2.0",
                "status": "live_verified",
                "url": "https://realism.automagik.si",
                "repo": "https://github.com/automagik-si/realism-bench",
                "what_it_measures": "Multi-agent procedural WebGL coding, real-time FPS performance, deterministic gate pass rate, and independent Claude Opus visual craft rubric across 5 canonical scenes.",
                "live_feed": "intelligence-score/engine-quality-ranking.json",
                "full_5_of_5_runs": len(full_runs),
                "in_progress_arms": len(partial_runs),
            },
            "unfold_bench": {
                "id": "unfold_bench",
                "title": "Unfold Bench",
                "status": unfold_summary["status"],
                "url": "https://weunfold.github.io/",
                "repo": "https://github.com/weunfold/unfold-bench",
                "license": "MIT",
                "what_it_measures": "Open personal-agent skills: memory decisions (24 dev tasks), bilingual EN + PT-BR voice expression (160 cases), reflection routing, and PT-BR emotional speech perception (emoUERJ).",
                "upstream_summary": unfold_summary,
            },
            "artificial_analysis": {
                "id": "artificial_analysis",
                "title": "Artificial Analysis Intelligence Index (AA)",
                "status": "pending_verified_snapshot" if not aa_map else "live_verified",
                "url": "https://artificialanalysis.ai/",
                "what_it_measures": "Independent external general-intelligence benchmark suite included as-is for apples-to-apples comparison against frontier proprietary and open models.",
                "note": "No scores fabricated; awaits dated, attributed Artificial Analysis snapshot ingestion.",
            },
        },
        "models": models_entries,
        "in_progress_experiments": [
            {
                "recipe_id": p.get("recipe_id"),
                "engine": p.get("engine"),
                "kv_quant": p.get("kv_quant"),
                "scenes_completed": p.get("scenes_completed"),
                "scenes_passed": p.get("scenes_passed"),
                "scenes_total": p.get("scenes_total"),
                "opus_rubric_0_100": p.get("avg_judge_score"),
            }
            for p in partial_runs
        ],
    }


def render_markdown(doc: dict[str, Any]) -> str:
    lines = [
        "# Alex-Bench — 3-Pillar Open Intelligence Benchmark",
        "",
        f"- **Updated (UTC):** `{doc['updated_at_utc']}`",
        "- **Canonical Feed:** [`alex-bench.json`](alex-bench.json)",
        "- **Public Reference GPU:** **`1× NVIDIA GeForce RTX 5090 32GB`** (`rtx-5090-32gb`) — tangible single-GPU baseline for what your money buys *(production `alex-*` tiers freely mix heterogeneous GPUs and speed endpoints like `alex-fast` whenever faster or lower Wh/1M)*.",
        "- **3 Pillars:** **1) Realism Mark v2.0** (live) + **2) Unfold Bench** (`weunfold/unfold-bench`, MIT) + **3) Artificial Analysis Intelligence Index (AA)** (external as-is)",
        "- **Strict Honesty Rule:** Composite scores remain `null` (`1/3`) until all 3 pillars carry verified receipts — never rescaled or invented.",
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
    lines.append("| Model | Pillars Complete | Realism Mark (Opus 0-100 / Best Composite) | Unfold Bench | Artificial Analysis | Alex-Bench Composite |")
    lines.append("|---|---|---|---|---|---|")
    for m in doc["models"]:
        rm = m["pillars"]["realism_mark"]
        ub = m["pillars"]["unfold_bench"]
        aa = m["pillars"]["artificial_analysis"]
        rm_str = f"**{rm['best_opus_rubric_0_100']}** / `{rm['best_composite_score']}` ({rm['full_5_of_5_stacks_evaluated']} stacks 5/5)"
        ub_str = f"**{ub['score_0_100']}**" if ub["score_0_100"] is not None else f"`{ub['status']}`"
        aa_str = f"**{aa['intelligence_index_0_100']}**" if aa["intelligence_index_0_100"] is not None else f"`{aa['status']}`"
        comp_str = f"**{m['alex_bench_mean_100']}** ({m['alex_bench_sum_300']}/300)" if m["alex_bench_mean_100"] is not None else "— *(pending 3/3)*"
        lines.append(f"| `{m['model']}` | `{m['pillars_complete']}` | {rm_str} | {ub_str} | {aa_str} | {comp_str} |")

    unfold_up = doc["pillars"]["unfold_bench"]["upstream_summary"]
    if unfold_up.get("bench_version"):
        lines.extend(
            [
                "",
                f"## Unfold Bench Upstream Reference (`{unfold_up['bench_version']}`, MIT)",
                "",
                f"- **Skills Map:** `{unfold_up['skills_total']}` skills (`progress_index: {unfold_up['progress_index_pct']}%`), `{unfold_up['memory_decide_runs_total']}` memory-decide runs, `{unfold_up['voice_expression_cases']}` bilingual EN+PT-BR voice-expression cases.",
            ]
        )
        if unfold_up.get("voice_expression_top_local"):
            vl = unfold_up["voice_expression_top_local"]
            lines.append(
                f"- **Top Local Voice Expression (Upstream):** `{vl['model']}` — `{vl['expression_score']}` (`say_acc {vl['say_acc']}%`, p50 `{vl['latency_p50_ms']} ms`)."
            )
        if unfold_up.get("voice_expression_top_cloud"):
            vc = unfold_up["voice_expression_top_cloud"]
            lines.append(
                f"- **Top Cloud Voice Expression (Upstream):** `{vc['model']}` — `{vc['expression_score']}` (`say_acc {vc['say_acc']}%`, p50 `{vc['latency_p50_ms']} ms`)."
            )

    lines.extend(
        [
            "",
            "Refresh live anytime:",
            "```bash",
            "PYTHONDONTWRITEBYTECODE=1 python3 intelligence-score/alex_bench.py",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ranking-file", type=Path, default=REPO_ROOT / "intelligence-score" / "engine-quality-ranking.json")
    ap.add_argument("--unfold-url", default=DEFAULT_UNFOLD_RESULTS_URL)
    ap.add_argument("--unfold-file", type=Path, default=None, help="Optional offline unfold-bench results.json")
    ap.add_argument("--skip-unfold-fetch", action="store_true")
    ap.add_argument("--ipv4", action="store_true", help="Force IPv4 DNS resolution")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = ap.parse_args()

    if args.ipv4:
        _orig = socket.getaddrinfo
        socket.getaddrinfo = lambda h, p, f=0, *r, **k: _orig(h, p, socket.AF_INET, *r, **k)  # type: ignore[assignment]

    ranking = json.loads(args.ranking_file.read_text(encoding="utf-8"))
    unfold: dict[str, Any] | None = None
    if args.unfold_file:
        unfold = json.loads(args.unfold_file.read_text(encoding="utf-8"))
    elif not args.skip_unfold_fetch:
        unfold = fetch_json(args.unfold_url)

    doc = build_alex_bench(engine_ranking=ranking, unfold_data=unfold)
    args.out_json.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_md.write_text(render_markdown(doc), encoding="utf-8")
    print(f"Wrote {args.out_json} & {args.out_md} ({len(doc['models'])} models, 3 pillars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
