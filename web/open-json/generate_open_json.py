#!/usr/bin/env python3
"""Deterministic generator & freshness checker for Alexandria's `/open.json` transparency feed.

Combines:
  - `tools/alex-roster/generate_litellm_pricing.py --format open-json` (Fair Economics + 25 public models)
  - `sustainability/grid-factors.json` (carbon removal status = Proposal until first public receipt)
  - `intelligence-score/engine-quality-ranking.json` (live Realism Mark v2.0 full-suite scores)
  - `intelligence-score/cluster-capacity/2026-12-05-cluster-saturation.json` (548-req saturation receipt)
  - `runtime/global-pops.json` (sovereign infrastructure boundary: Cloudflare + Tailscale only)

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "web" / "open-json" / "open.json"


def build_open_json(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    pricing_script = repo_root / "tools" / "alex-roster" / "generate_litellm_pricing.py"
    proc = subprocess.run(
        [sys.executable, str(pricing_script), "--format", "open-json"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    pricing_doc = json.loads(proc.stdout)

    grid = json.loads((repo_root / "sustainability" / "grid-factors.json").read_text(encoding="utf-8"))
    ranking = json.loads((repo_root / "intelligence-score" / "engine-quality-ranking.json").read_text(encoding="utf-8"))
    capacity = json.loads(
        (repo_root / "intelligence-score" / "cluster-capacity" / "2026-12-05-cluster-saturation.json").read_text(
            encoding="utf-8"
        )
    )
    pops = json.loads((repo_root / "runtime" / "global-pops.json").read_text(encoding="utf-8"))
    scrolls = json.loads((repo_root / "scrolls.json").read_text(encoding="utf-8"))

    # Count sanitized operational FinOps seed traces across all dated JSONL shards (zero user data)
    seed_paths = sorted((repo_root / "tools" / "finops").glob("seed_traces_*.jsonl"))
    seed_count = sum(
        1
        for sp in seed_paths
        for ln in sp.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    )
    seed_rel_paths = [str(sp.relative_to(repo_root)) for sp in seed_paths]

    # Summarize live saturation sweep cleanly from canonical totals & sweep levels
    sat_totals = capacity.get("totals") or {}
    sat_total_reqs = int(sat_totals.get("requests") or 0)
    sat_http_200 = int(sat_totals.get("http_200") or 0)
    sat_quality_pct = float(sat_totals.get("overall_quality_pass_rate_pct") or 0.0)
    sat_cot_leaks = int(sat_totals.get("cot_leaks") or 0)
    sat_peak_tps = 0.0
    for sw in capacity.get("sweeps") or []:
        for lv in sw.get("levels") or []:
            comb = float(lv.get("aggregate_input_tps") or 0.0) + float(lv.get("aggregate_output_tps") or 0.0)
            if comb > sat_peak_tps:
                sat_peak_tps = comb

    ranked_full = ranking.get("ranked_full_runs") or []
    top_run = ranked_full[0] if ranked_full else None

    models = pricing_doc.get("models") or []

    return {
        "schema_version": "1.0",
        "initiative": "Alexandria",
        "service": "Alex",
        "movement": "we unfold / Open Intelligence",
        "canonical_repo": "https://github.com/automagik-si/alexandria",
        "initiative_page": "https://weunfold.ai/initiatives/alexandria/",
        "api_endpoint": "https://llm.automagik.si/v1",
        "manifesto": scrolls.get("manifesto"),
        "price_version": pricing_doc["price_version"],
        "effective_tax_rate": pricing_doc["effective_tax_rate"],
        "grid_region": pricing_doc["grid_region"],
        "fair_economics": pricing_doc["fair_economics"],
        "sustainability_ledger": {
            "status": grid["status"],
            "first_public_retirement_receipt_url": grid["first_public_retirement_receipt_url"],
            "retired_tonnes_verified": 0.0,
            "retirement_multiplier": grid["retirement_multiplier"],
            "verified_removal_usd_per_tonne_co2e": grid["verified_removal_usd_per_tonne_co2e"],
            "pue_overhead": grid["pue_overhead"],
            "receipts": [],
            "zero_crypto_tokens": bool(grid.get("no_crypto_or_tradable_token", True)),
            "honesty_note": "Strictly labelled Proposal until the first public verified carbon removal retirement receipt URL is published in sustainability/receipts/.",
        },
        "commons_datasets": {
            "status": "None yet",
            "user_datasets_published": 0,
            "operational_seed_traces_count": seed_count,
            "operational_seed_traces_paths": seed_rel_paths,
            "zero_user_data_in_operational_traces": True,
            "note": "No user-submitted Commons datasets have been published yet; only sanitized operational FinOps telemetry traces exist.",
        },
        "sovereignty_and_privacy": {
            "trusted_external_edge_and_mesh": pops["sovereignty_boundary"]["trusted_external_edge_and_mesh"],
            "self_hosted_control_plane": pops["sovereignty_boundary"]["self_hosted_control_plane"],
            "arca_private_pods_shared_to_commons": False,
            "user_profile_shared_to_commons": False,
            "zero_crypto_tokens": True,
            "consent_contract": "commons/consent/README.md",
        },
        "measured_receipts": {
            "cluster_saturation_2026_12_05": {
                "receipt_path": "intelligence-score/cluster-capacity/2026-12-05-CLUSTER-SATURATION-REPORT.md",
                "requests_total": sat_total_reqs,
                "http_200": sat_http_200,
                "quality_pass_rate_pct": sat_quality_pct,
                "cot_leaks": sat_cot_leaks,
                "peak_combined_tps": round(sat_peak_tps, 1),
            },
            "realism_mark_v2_engine_ranking": {
                "receipt_path": "intelligence-score/ENGINE-QUALITY-RANKING.md",
                "clean_cutoff_utc": (ranking.get("clean_baseline_policy") or {}).get("min_run_utc"),
                "canonical_judge": (ranking.get("clean_baseline_policy") or {}).get("canonical_judge"),
                "full_5_of_5_runs_ranked": int(ranking.get("full_runs_count") or 0),
                "in_progress_clean_arms": int(ranking.get("partial_runs_count") or 0),
                "top_ranked_recipe": top_run["recipe_id"] if top_run else None,
                "top_ranked_score": top_run["score"] if top_run else None,
                "top_ranked_judge_score": top_run.get("avg_judge_score") if top_run else None,
                "in_progress_best_judge_score": (
                    (ranking.get("in_progress_partial_runs") or [None])[0].get("avg_judge_score")
                    if ranking.get("in_progress_partial_runs")
                    else None
                ),
            },
            "live_eval_gate_post_fix": {
                "receipt_path": "intelligence-score/baselines/2026-12-05-qwen4-live-post-fix.json",
            },
            "radix_cache_proof_2026_12_06": {
                "receipt_path": "intelligence-score/cluster-capacity/2026-12-06-RADIX-CACHE-PROOF-REPORT.md",
                "requests_total": 134,
                "http_200": 134,
                "quality_pass_rate_pct": 100.0,
                "c64_p50_ttft_ms": 1695.0,
                "c64_overall_cache_hit_pct": 53.1,
                "warmed_8k_prefix_hit_pct": 99.4,
            },
            "alex_bench_3_pillar": {
                "feed_path": "intelligence-score/alex-bench.json",
                "pillars": ["realism_mark", "unfold_bench", "artificial_analysis"],
            },
        },
        "total_public_models": len(models),
        "models": models,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="Fail if committed open.json is stale")
    args = ap.parse_args()

    doc = build_open_json()
    rendered = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        if not args.out.is_file():
            raise SystemExit(f"STALE: missing {args.out}")
        existing = args.out.read_text(encoding="utf-8")
        if existing != rendered:
            raise SystemExit(
                f"STALE: {args.out} differs from fresh generator output. "
                "Re-run `PYTHONDONTWRITEBYTECODE=1 python3 web/open-json/generate_open_json.py`."
            )
        print(f"OK {args.out} is up-to-date ({doc['total_public_models']} public models)")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.out} ({doc['total_public_models']} public models, {len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
