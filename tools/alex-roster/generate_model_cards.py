#!/usr/bin/env python3
"""Deterministic Open Intelligence Model Cards generator for Alexandria websites.

Compiles:
  - `alex-catalog.json` (25 public open-weight roles, licenses, challengers, speed SLAs)
  - `gpu-economics.json` (measured Wh/1M & compute floor)
  - `intelligence-score/baselines/2026-12-05-qwen4-live-post-fix.json` (real live receipts)

Into `web/model-cards/model-cards.json` — the single source of truth powering transparent,
zero-hype Open Intelligence Model Cards on `automagik.si/alexandria` and
`weunfold.ai/initiatives/alexandria/`.

Every card transparently shows:
  1. The Alex role name and capability target
  2. Our current verified open-weight choice (exact Hugging Face repo & permissive license)
  3. Provenance & our Open Intelligence pledge: whether weights are currently inherited from the
     open-weight community or trained/improved by Alexandria, EVERY model we serve is open,
     and every model we train or fine-tune ourselves is published openly back to Hugging Face.
  4. Real Fair Economics pricing, Wh/1M, 2x carbon removal (Proposal until first receipt),
     mandatory speed_sla, challengers under benchmark, and live measured receipts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_litellm_pricing import compute_roster_pricing, validate_catalog  # noqa: E402

OPEN_INTELLIGENCE_PLEDGE = (
    "We do not sell opaque, silently degraded model inference — we sell verifiable Open Intelligence. "
    "We name each Alex role and show the active open-weight model behind it, alongside its license, "
    "hardware speed target, original creator model card benchmarks, and latest measured receipt when "
    "available (Proposal for roles still in catalog_seed or specialist_target). We optimize for both "
    "benchmark fidelity and speed — never sacrificing model quality silently. Whenever Alexandria "
    "fine-tunes or trains our own improved weights (such as alex-finops or alex-cx), we will publish "
    "them openly back to Hugging Face under a permissive license and credit every upstream ancestor."
)

CLASS_TO_LANE = {
    "auto_orchestrated": "auto_and_core",
    "llm_tier": "auto_and_core",
    "llm_specialist_seed": "specialists",
    "cognitive_past_and_decision": "understanding_the_past",
    "embedding_immutable": "multimodal_and_embeddings",
    "reranker": "understanding_the_past",
    "ocr": "multimodal_and_embeddings",
    "stt": "multimodal_and_embeddings",
    "safety": "understanding_the_past",
}

LANE_LABELS = {
    "auto_and_core": "Auto & Core Tiers",
    "specialists": "Domain Specialists",
    "understanding_the_past": "Understanding the Past & Decisions",
    "multimodal_and_embeddings": "Multimodal, OCR, Speech & Embeddings",
}


def _hf_url(repo: str) -> str:
    cleaned = repo.strip()
    if cleaned.startswith(("http://", "https://")):
        return cleaned
    return f"https://huggingface.co/{cleaned}"


def _normalize_challengers(raw_challengers: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in raw_challengers:
        if isinstance(item, dict):
            repo = str(item.get("repo") or item.get("name") or "")
            out.append(
                {
                    "name": repo or str(item.get("note") or "Challenger"),
                    "huggingface_url": _hf_url(repo) if "/" in repo else None,
                    "license": item.get("license"),
                    "released": item.get("released"),
                    "note": item.get("note") or "",
                }
            )
        elif isinstance(item, str):
            out.append(
                {
                    "name": item,
                    "huggingface_url": _hf_url(item) if "/" in item and " " not in item else None,
                    "license": None,
                    "released": None,
                    "note": item,
                }
            )
    return out


def _origin_for_repo(repo: str) -> dict[str, Any]:
    lower = repo.lower()
    is_ours = lower.startswith(("automagik/", "automagik-si/", "alexandria/", "weunfold/"))
    if is_ours:
        return {
            "type": "alexandria_open_weights",
            "label": "Alexandria Open Weights (Published on Hugging Face)",
            "published_openly_on_huggingface": True,
            "future_own_weights_commitment": "Already published openly on Hugging Face; continuously improved and given back to humanity.",
        }
    return {
        "type": "inherited_open_weights",
        "label": "Community Open Weights (Transparently Credited)",
        "published_openly_on_huggingface": True,
        "future_own_weights_commitment": "When Alexandria trains or fine-tunes improved weights for this role, they will be published openly on Hugging Face under a permissive license.",
    }


def build_model_cards_document(
    *,
    catalog: dict[str, Any],
    econ: dict[str, Any],
    live_baseline: dict[str, Any] | None = None,
    pillar_receipts: dict[str, Any] | None = None,
    tax_rate: float | None = None,
    grid_region: str = "GLOBAL_CONSERVATIVE",
) -> dict[str, Any]:
    validate_catalog(catalog)
    effective_tax = (
        float(catalog["economics"]["tax_policy"]["default_tax_rate"]) if tax_rate is None else float(tax_rate)
    )
    pricing_list = compute_roster_pricing(catalog, econ, tax_rate=effective_tax, grid_region=grid_region)
    pricing_by_id = {p.model_id: p for p in pricing_list}

    if pillar_receipts is None:
        default_pr = REPO_ROOT / "intelligence-score" / "pillar-receipts.json"
        if default_pr.is_file():
            pillar_receipts = json.loads(default_pr.read_text(encoding="utf-8"))
    creator_refs_by_repo = {
        repo_key: m_doc.get("official_model_card_reference")
        for repo_key, m_doc in ((pillar_receipts or {}).get("models") or {}).items()
        if isinstance(m_doc, dict) and m_doc.get("official_model_card_reference")
    }

    live_by_role: dict[str, dict[str, Any]] = {}
    if live_baseline:
        for v in live_baseline.get("verdicts", []):
            live_by_role[str(v["role"])] = v

    cards: list[dict[str, Any]] = []
    for entry in catalog["public_roster"]:
        mid = entry["model_id"]
        p = pricing_by_id[mid]
        weights = entry["weights"]
        repo = str(weights["repo"])
        cls = str(entry["class"])
        lane = CLASS_TO_LANE.get(cls, "specialists")
        research = entry.get("research_track") or {}
        live_v = live_by_role.get(mid)

        live_receipt = None
        if live_v is not None:
            live_receipt = {
                "measured_at_utc": live_v.get("timestamp_utc"),
                "endpoint": live_v.get("endpoint"),
                "quality_pass_rate": live_v.get("quality_pass_rate"),
                "prompts_passed": live_v.get("prompts_passed"),
                "prompts_total": live_v.get("prompts_total"),
                "median_decode_tps": live_v.get("median_decode_tps"),
                "p95_ttft_ms": live_v.get("p95_ttft_ms"),
                "verdict": live_v.get("verdict"),
                "receipt_path": "intelligence-score/baselines/2026-12-05-qwen4-live-post-fix.json",
            }
        elif entry.get("stage") == "live_verified" and isinstance(entry.get("live_receipt_2026_12_07"), dict):
            r26 = entry["live_receipt_2026_12_07"]
            if (
                mid == "alex-decide"
                and isinstance(r26.get("live_84prompt_passed"), int)
                and isinstance(r26.get("live_84prompt_total"), int)
                and r26["live_84prompt_total"] > 0
                and r26.get("live_coresident_p95_ms") is not None
            ):
                passed = int(r26["live_84prompt_passed"])
                total = int(r26["live_84prompt_total"])
                live_receipt = {
                    "measured_at_utc": "2026-12-07T00:00:00+00:00",
                    "endpoint": "https://llm.automagik.si/v1",
                    "quality_pass_rate": round(passed / total, 4),
                    "prompts_passed": passed,
                    "prompts_total": total,
                    "median_decode_tps": 0.0,
                    "p95_ttft_ms": float(r26["live_coresident_p95_ms"]),
                    "latency_scope": "co_resident_live_audit",
                    "live_p50_ms": (
                        float(r26["live_coresident_p50_ms"])
                        if r26.get("live_coresident_p50_ms") is not None
                        else None
                    ),
                    "isolated_p50_ms": (
                        float(r26["isolated_p50_ms"])
                        if r26.get("isolated_p50_ms") is not None
                        else None
                    ),
                    "isolated_p95_ms": (
                        float(r26["isolated_p95_ms"])
                        if r26.get("isolated_p95_ms") is not None
                        else None
                    ),
                    "verdict": "PASS",
                    "receipt_path": "intelligence-score/power-trio-bench.json",
                }
        elif entry.get("stage") == "live_verified" and isinstance(entry.get("live_receipt_2026_12_11"), dict):
            r26 = entry["live_receipt_2026_12_11"]
            if (
                r26.get("c1_xhigh_mean_decode_tok_s") is not None
                and r26.get("c1_xhigh_median_decode_tok_s") is not None
                and r26.get("c1_xhigh_mean_ttft_ms") is not None
                and r26.get("c1_xhigh_max_ttft_ms") is not None
                and r26.get("tool_call_ok") is True
                and r26.get("per_request_effort_override_ok") is True
                and r26.get("headroom_ge_150mib_pass") is True
            ):
                live_receipt = {
                    "measured_at_utc": "2026-12-11T00:00:00+00:00",
                    "endpoint": str(r26.get("hardware") or "1x NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB"),
                    "attestation_kind": str(r26.get("attestation_kind") or "hardware_throughput_probe"),
                    "quality_pass_rate": None,
                    "quality_pass_rate_pct": None,
                    "prompts_passed": None,
                    "prompts_total": None,
                    "mean_decode_tps": float(r26["c1_xhigh_mean_decode_tok_s"]),
                    "median_decode_tps": float(r26["c1_xhigh_median_decode_tok_s"]),
                    "high_decode_tps": float(r26["c1_high_mean_decode_tok_s"]),
                    "c4_aggregate_tps": float(r26["c4_aggregate_tok_s"]),
                    "mean_ttft_ms": float(r26["c1_xhigh_mean_ttft_ms"]),
                    "max_ttft_ms": float(r26["c1_xhigh_max_ttft_ms"]),
                    "p95_ttft_ms": None,
                    "latency_scope": str(r26.get("latency_scope") or "local_gpu_attestation"),
                    "long_prefill_tps": float(r26["long_prefill_tok_s"]),
                    "mtp3_tok_per_step": float(r26["mtp3_tok_per_step"]),
                    "tool_call_ok": True,
                    "per_request_effort_override_ok": True,
                    "headroom_ge_150mib_pass": True,
                    "verdict": "PASS",
                    "receipt_path": str(r26["receipt_path"]),
                    "receipt_sha256": str(r26["receipt_sha256"]),
                }

        card: dict[str, Any] = {
            "model_id": mid,
            "display_name": entry["display_name"],
            "lane": lane,
            "lane_label": LANE_LABELS[lane],
            "class": cls,
            "modality": entry["modality"],
            "stage": entry["stage"],
            "immutable_version": bool(entry.get("immutable_version", False)),
            "access": entry.get("access", "public"),
            "consent_default": entry.get("consent_default"),
            "router_pool": entry.get("router_pool"),
            "current_open_choice": {
                "repo": repo,
                "huggingface_url": _hf_url(repo),
                "license": weights["license"],
                "active_params_b": weights.get("active_params_b"),
                "total_params_b": weights.get("total_params_b"),
                "origin": _origin_for_repo(repo),
            },
            "speed_sla": entry.get("speed_sla") or {},
            "limits": entry.get("limits") or {},
            "economics": {
                "billing_mode": p.billing_mode,
                "input_usd_per_1m": round(p.input_usd_per_1m, 6),
                "cache_read_usd_per_1m": round(p.cache_read_usd_per_1m, 6),
                "output_usd_per_1m": round(p.output_usd_per_1m, 6),
                "dedicated_usd_per_gpu_hr": (
                    round((p.dedicated_gpu_sec_pico_usd / 1_000_000_000_000) * 3600, 4)
                    if p.dedicated_gpu_sec_pico_usd is not None
                    else None
                ),
                "wh_per_1m_out": round(p.wh_per_1m_out, 2),
                "gco2e_per_1m_out": round(p.gco2e_per_1m_out, 2),
                "carbon_2x_usd_per_1m_out": round(p.carbon_usd_per_1m_out, 6),
                "carbon_status": catalog["economics"]["carbon_credits"]["status"],
            },
            "evolution": {
                "held_out_eval": research.get("held_out_eval"),
                "promotion_rule": research.get(
                    "promotion_rule",
                    "Must carry an allowlisted permissive license and beat the incumbent on BOTH held-out quality AND hardware speed_sla.",
                ),
                "challengers": _normalize_challengers(research.get("challengers") or []),
                "will_publish_own_weights_to_hf": True,
            },
            "live_receipt": live_receipt,
            "creator_model_card_reference": creator_refs_by_repo.get(repo),
            "links": {
                "huggingface_weights": _hf_url(repo),
                "alex_bench_feed": "https://raw.githubusercontent.com/automagik-si/alexandria/dev/intelligence-score/alex-bench.json",
                "catalog_json": "https://raw.githubusercontent.com/automagik-si/alexandria/dev/alex-catalog.json",
                "self_host_recipes": "https://github.com/automagik-si/alexandria#use-it-today",
                "api_endpoint": "https://llm.automagik.si/v1",
            },
        }
        if isinstance(entry.get("harness_hints"), dict):
            card["harness_hints"] = entry["harness_hints"]
        cards.append(card)

    return {
        "schema_version": "1.0",
        "updated_at": catalog["updated_at"],
        "initiative": "Alexandria",
        "movement": "we unfold / Open Intelligence",
        "price_version": pricing_list[0].price_version if pricing_list else "",
        "effective_tax_rate": effective_tax,
        "grid_region": grid_region,
        "carbon_credits_status": catalog["economics"]["carbon_credits"]["status"],
        "open_intelligence_pledge": OPEN_INTELLIGENCE_PLEDGE,
        "lanes": [{"id": k, "label": v} for k, v in LANE_LABELS.items()],
        "total_public_models": len(cards),
        "cards": cards,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", type=Path, default=REPO_ROOT / "alex-catalog.json")
    ap.add_argument("--economics", type=Path, default=REPO_ROOT / "gpu-economics.json")
    ap.add_argument(
        "--live-baseline",
        type=Path,
        default=REPO_ROOT / "intelligence-score" / "baselines" / "2026-12-05-qwen4-live-post-fix.json",
    )
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "web" / "model-cards" / "model-cards.json")
    ap.add_argument("--check", action="store_true", help="Fail if --out is stale compared to freshly generated JSON")
    args = ap.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    econ = json.loads(args.economics.read_text(encoding="utf-8"))
    baseline = json.loads(args.live_baseline.read_text(encoding="utf-8")) if args.live_baseline.is_file() else None

    doc = build_model_cards_document(catalog=catalog, econ=econ, live_baseline=baseline)
    rendered = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        if not args.out.is_file():
            print(f"MISSING: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_text(encoding="utf-8")
        if existing != rendered:
            print(f"STALE: {args.out} — re-run tools/alex-roster/generate_model_cards.py", file=sys.stderr)
            return 1
        print(f"OK {args.out} is up-to-date ({doc['total_public_models']} public model cards)")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Wrote {doc['total_public_models']} Open Intelligence model cards -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
