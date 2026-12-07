#!/usr/bin/env python3
"""Thesis 1 Benchmark: Naive Per-Turn Routing vs Static Single-Model vs Alex Cache-Aware Hysteresis.

Loads real computed pricing & Wh/1M figures directly from `alex-catalog.json` and
`gpu-economics.json` via `tools/alex-roster/generate_litellm_pricing.py`, then replays
4 realistic multi-turn session profiles (1-turn, 5-turn, 20-turn coding, 50-turn deep agent)
to quantify exact prefill tokens, Wh energy, gCO2e, and USD saved by Thesis 1 hysteresis
plus zero-invalidation sidecars (`alex-date`, `alex-ocr-triage`, `alex-memory-guard`).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools" / "alex-roster"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_litellm_pricing import TokenPricing, compute_roster_pricing  # noqa: E402
from hysteresis import CandidateDecision, SessionState, choose_route  # noqa: E402


@dataclass(frozen=True)
class TurnSpec:
    turn_index: int
    context_tokens: int
    new_input_tokens: int
    output_tokens: int
    proposed_model: str
    expected_gain_usd: float
    needs_temporal_recall: bool = False
    has_pdf_attachment: bool = False
    proposes_memory_write: bool = False


@dataclass(frozen=True)
class StrategyMetrics:
    strategy: str
    workload: str
    turns: int
    model_switches: int
    cache_hit_turns: int
    uncached_prefill_tokens: int
    cached_read_tokens: int
    output_tokens: int
    total_wh: float
    total_gco2e: float
    total_usd: float
    sidecar_calls: int


def build_standard_workloads(ref_prefill_usd_per_1m: float = 0.023221) -> dict[str, list[TurnSpec]]:
    """Four realistic workloads representing daily Alex traffic.

    Soft specialist gains are expressed as prefill-equivalent token thresholds scaled by
    `ref_prefill_usd_per_1m` so Thesis 1 hysteresis stays invariant as token prices fall.
    """
    tok_usd = ref_prefill_usd_per_1m / 1_000_000.0
    # 1. Single-turn quick Q&A (cold start — no hysteresis penalty)
    w_single = [
        TurnSpec(1, 350, 350, 220, "alex-cx", 12_000 * tok_usd, needs_temporal_recall=True),
    ]

    # 2. 5-turn mixed chat + PDF + relative date recall (climbs to 12K ctx)
    w_chat5 = [
        TurnSpec(1, 400, 400, 300, "alex-cx", 12_000 * tok_usd),
        TurnSpec(2, 2200, 300, 350, "alex-code", 6_500 * tok_usd, needs_temporal_recall=True),
        TurnSpec(3, 6400, 900, 450, "alex-eco", 5_000 * tok_usd, has_pdf_attachment=True),
        TurnSpec(4, 9200, 450, 400, "alex-translate", 3_500 * tok_usd),
        TurnSpec(5, 12000, 500, 500, "alex-cx", 6_000 * tok_usd, proposes_memory_write=True),
    ]

    # 3. 20-turn coding session (climbs from 1K to 48K ctx; occasional minor intent shifts + 1 genuine vision screenshot)
    w_code20: list[TurnSpec] = []
    ctx = 1200
    cycle = ["alex-code", "alex-eco", "alex-fast", "alex-code", "alex-cyber-blue"]
    for t in range(1, 21):
        is_vision = t == 14
        proposed = "alex-vision" if is_vision else cycle[(t - 1) % len(cycle)]
        gain = 0.08 if is_vision else ((12_000 if proposed != "alex-code" else 3_000) * tok_usd)
        w_code20.append(
            TurnSpec(
                turn_index=t,
                context_tokens=ctx,
                new_input_tokens=850,
                output_tokens=650,
                proposed_model=proposed,
                expected_gain_usd=gain,
                needs_temporal_recall=(t % 6 == 0),
                has_pdf_attachment=(t == 9),
                proposes_memory_write=(t % 5 == 0),
            )
        )
        ctx += 2400

    # 4. 50-turn deep agentic session (climbs to 96K ctx — where naive switching burns massive Wh)
    w_agent50: list[TurnSpec] = []
    ctx = 1800
    agent_cycle = ["alex-swarm", "alex-code", "alex-eco", "alex-fast", "alex-cyber-blue"]
    for t in range(1, 51):
        proposed = agent_cycle[(t - 1) % len(agent_cycle)]
        w_agent50.append(
            TurnSpec(
                turn_index=t,
                context_tokens=ctx,
                new_input_tokens=700,
                output_tokens=550,
                proposed_model=proposed,
                expected_gain_usd=9_500 * tok_usd,
                needs_temporal_recall=(t % 10 == 0),
                has_pdf_attachment=(t % 17 == 0),
                proposes_memory_write=(t % 8 == 0),
            )
        )
        ctx = min(96_000, ctx + 1950)

    return {
        "1-turn-qa": w_single,
        "5-turn-mixed": w_chat5,
        "20-turn-coding": w_code20,
        "50-turn-agentic": w_agent50,
    }


def _sidecar_cost_and_energy(
    sidecars: tuple[str, ...],
    pricing_by_id: dict[str, TokenPricing],
) -> tuple[float, float, float]:
    wh, gco2, usd = 0.0, 0.0, 0.0
    for sc in sidecars:
        p = pricing_by_id.get(sc)
        if not p:
            continue
        # Sidecar micro-call processes ~500 tokens outside the main KV prefix
        mtok = 500 / 1_000_000.0
        wh += mtok * p.wh_per_1m_out
        gco2 += mtok * p.gco2e_per_1m_out
        usd += mtok * p.input_usd_per_1m
    return wh, gco2, usd


def simulate_workload(
    workload_name: str,
    turns: list[TurnSpec],
    strategy: str,
    pricing_by_id: dict[str, TokenPricing],
    sticky_threshold_tokens: int = 4096,
) -> StrategyMetrics:
    pinned_model: str | None = None
    switches = 0
    cache_hits = 0
    uncached_in = 0
    cached_in = 0
    out_toks = 0
    total_wh = 0.0
    total_gco2 = 0.0
    total_usd = 0.0
    sidecar_calls = 0

    for turn in turns:
        target_p = pricing_by_id.get(turn.proposed_model, pricing_by_id["alex-eco"])
        if strategy == "naive_per_turn":
            chosen = turn.proposed_model
            hit = pinned_model == chosen and turn.turn_index > 1
            if pinned_model is not None and pinned_model != chosen:
                switches += 1
            sidecars: tuple[str, ...] = ()
        elif strategy == "static_alex_eco":
            chosen = "alex-eco"
            hit = pinned_model == chosen and turn.turn_index > 1
            sidecars = ()
        elif strategy == "alex_thesis1_hysteresis":
            outcome = choose_route(
                SessionState("bench", pinned_model, turn.context_tokens),
                CandidateDecision(
                    proposed_model=turn.proposed_model,
                    confidence=0.88,
                    expected_gain_usd=turn.expected_gain_usd,
                    target_prefill_usd_per_1m=target_p.input_usd_per_1m,
                    target_prefill_wh_per_1m=target_p.wh_per_1m_out,
                    needs_temporal_recall=turn.needs_temporal_recall,
                    has_pdf_attachment=turn.has_pdf_attachment,
                    proposes_memory_write=turn.proposes_memory_write,
                ),
                sticky_threshold_tokens=sticky_threshold_tokens,
            )
            chosen = outcome.chosen_model
            hit = outcome.session_pinned_hit or (pinned_model == chosen and turn.turn_index > 1)
            if outcome.switched_model:
                switches += 1
            sidecars = outcome.sidecar_primitives
            sidecar_calls += len(sidecars)
            sc_wh, sc_g, sc_usd = _sidecar_cost_and_energy(sidecars, pricing_by_id)
            total_wh += sc_wh
            total_gco2 += sc_g
            total_usd += sc_usd
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        p = pricing_by_id.get(chosen, pricing_by_id["alex-eco"])
        # On a warm cache hit, 94% of prior context hits Radix/KV cache (empirical SGLang/Strata range: 93-96%)
        if hit and turn.context_tokens > turn.new_input_tokens:
            prior = turn.context_tokens - turn.new_input_tokens
            c_read = int(prior * 0.94)
            u_in = (prior - c_read) + turn.new_input_tokens
            cache_hits += 1
        else:
            c_read = 0
            u_in = turn.context_tokens

        uncached_in += u_in
        cached_in += c_read
        out_toks += turn.output_tokens

        # Cache reads consume ~10% of prefill compute/energy (matching cache_read_input_discount_ratio)
        eff_in_mtok = (u_in + 0.10 * c_read) / 1_000_000.0
        out_mtok = turn.output_tokens / 1_000_000.0
        # Prefill Wh/1M is ~0.25x decode Wh/1M on MoE hardware; total turn energy sums both honestly
        turn_wh = (eff_in_mtok * p.wh_per_1m_out * 0.25) + (out_mtok * p.wh_per_1m_out)
        turn_gco2 = (eff_in_mtok * p.gco2e_per_1m_out * 0.25) + (out_mtok * p.gco2e_per_1m_out)
        turn_usd = (
            (u_in / 1_000_000.0) * p.input_usd_per_1m
            + (c_read / 1_000_000.0) * p.cache_read_usd_per_1m
            + out_mtok * p.output_usd_per_1m
        )

        total_wh += turn_wh
        total_gco2 += turn_gco2
        total_usd += turn_usd
        pinned_model = chosen

    return StrategyMetrics(
        strategy=strategy,
        workload=workload_name,
        turns=len(turns),
        model_switches=switches,
        cache_hit_turns=cache_hits,
        uncached_prefill_tokens=uncached_in,
        cached_read_tokens=cached_in,
        output_tokens=out_toks,
        total_wh=round(total_wh, 4),
        total_gco2e=round(total_gco2, 4),
        total_usd=round(total_usd, 6),
        sidecar_calls=sidecar_calls,
    )


def run_benchmark(tax_rate: float | None = None, grid_region: str = "GLOBAL_CONSERVATIVE") -> dict[str, object]:
    catalog = json.loads((REPO_ROOT / "alex-catalog.json").read_text(encoding="utf-8"))
    econ = json.loads((REPO_ROOT / "gpu-economics.json").read_text(encoding="utf-8"))
    pricing = compute_roster_pricing(catalog, econ, tax_rate=tax_rate, grid_region=grid_region)
    by_id = {p.model_id: p for p in pricing}
    sticky = int(catalog["auto_router_policy"]["thesis_1_cache_aware_hysteresis"]["sticky_threshold_tokens"])

    workloads = build_standard_workloads(ref_prefill_usd_per_1m=by_id["alex-eco"].input_usd_per_1m)
    results: list[dict[str, object]] = []
    comparisons: list[dict[str, object]] = []

    for w_name, turns in workloads.items():
        naive = simulate_workload(w_name, turns, "naive_per_turn", by_id, sticky)
        static = simulate_workload(w_name, turns, "static_alex_eco", by_id, sticky)
        thesis1 = simulate_workload(w_name, turns, "alex_thesis1_hysteresis", by_id, sticky)
        results.extend([asdict(naive), asdict(static), asdict(thesis1)])

        wh_saved_pct = ((naive.total_wh - thesis1.total_wh) / naive.total_wh * 100.0) if naive.total_wh > 0 else 0.0
        usd_saved_pct = ((naive.total_usd - thesis1.total_usd) / naive.total_usd * 100.0) if naive.total_usd > 0 else 0.0
        prefill_saved_pct = (
            ((naive.uncached_prefill_tokens - thesis1.uncached_prefill_tokens) / naive.uncached_prefill_tokens * 100.0)
            if naive.uncached_prefill_tokens > 0
            else 0.0
        )
        comparisons.append(
            {
                "workload": w_name,
                "turns": len(turns),
                "naive_switches": naive.model_switches,
                "thesis1_switches": thesis1.model_switches,
                "naive_uncached_prefill": naive.uncached_prefill_tokens,
                "thesis1_uncached_prefill": thesis1.uncached_prefill_tokens,
                "prefill_tokens_saved_pct": round(prefill_saved_pct, 1),
                "naive_wh": naive.total_wh,
                "thesis1_wh": thesis1.total_wh,
                "wh_saved_pct": round(wh_saved_pct, 1),
                "naive_usd": naive.total_usd,
                "thesis1_usd": thesis1.total_usd,
                "usd_saved_pct": round(usd_saved_pct, 1),
                "sidecar_calls": thesis1.sidecar_calls,
            }
        )

    return {
        "schema_version": "1.0",
        "price_version": pricing[0].price_version,
        "sticky_threshold_tokens": sticky,
        "tax_rate": tax_rate,
        "grid_region": grid_region,
        "comparisons": comparisons,
        "raw_results": results,
    }


def format_markdown(report: dict[str, object]) -> str:
    lines = [
        "# Thesis 1 Cache-Aware Session Hysteresis — Quantitative Simulation",
        "",
        f"- **Catalog Pricing Version:** `{report['price_version']}` (`tax={float(report['tax_rate'])*100:.1f}% por dentro`, `grid={report['grid_region']}`)",
        f"- **Sticky Threshold:** `{report['sticky_threshold_tokens']}` context tokens (94% empirical Radix/KV hit rate when session stays pinned)",
        "- **Methodology:** Replays identical multi-turn workloads through `naive_per_turn` (switches models whenever turn intent shifts) vs `alex_thesis1_hysteresis` (`alex-decide` Turn 1 + Thesis 1 hysteresis + zero-invalidation `alex-date`/`alex-ocr-triage`/`alex-memory-guard` sidecars).",
        "",
        "| Workload | Turns | Switches (Naive → Thesis 1) | Uncached Prefill Saved | Energy Saved (`Wh`) | Cost Saved (`USD`) | Sidecars Run |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["comparisons"]:
        lines.append(
            f"| `{row['workload']}` | {row['turns']} | {row['naive_switches']} → **{row['thesis1_switches']}** "
            f"| **{row['prefill_tokens_saved_pct']}%** ({row['naive_uncached_prefill']:,} → {row['thesis1_uncached_prefill']:,}) "
            f"| **{row['wh_saved_pct']}%** ({row['naive_wh']:.3f} → {row['thesis1_wh']:.3f}) "
            f"| **{row['usd_saved_pct']}%** (${row['naive_usd']:.4f} → ${row['thesis1_usd']:.4f}) "
            f"| {row['sidecar_calls']} |"
        )
    lines.append("")
    lines.append(
        "> Notice `20-turn-coding`: Thesis 1 keeps the warm KV prefix through minor intent shifts, **still upgrades cleanly to `alex-vision` on Turn 14 when a real image arrives (gain > recompute penalty)**, and runs `alex-date`, `alex-ocr-triage`, and `alex-memory-guard` as zero-invalidation sidecars without touching the main KV cache."
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--format", choices=["markdown", "json"], default="markdown")
    ap.add_argument("--tax-rate", type=float, default=0.15)
    ap.add_argument("--grid-region", default="GLOBAL_CONSERVATIVE")
    args = ap.parse_args()

    report = run_benchmark(tax_rate=args.tax_rate, grid_region=args.grid_region)
    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
