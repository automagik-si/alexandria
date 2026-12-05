#!/usr/bin/env python3
"""Thesis 1 Reference Implementation: Cache-Aware Session Hysteresis for `model: alex`.

Solves the core multi-model routing trade-off:
- Switching models mid-session on a warm >4K context destroys 93-96% Radix/KV prefix
  cache hits, multiplying prefill latency and Wh energy.
- On cold Turn 1 (ctx <= sticky_threshold_tokens), `alex-decide` picks the best tier
  and pins the session.
- On warm Turn N (ctx > sticky_threshold_tokens), stay sticky on the pinned model
  UNLESS `expected_quality_or_cost_gain_usd > prefill_recompute_cost_usd + energy_penalty_usd`.
- Zero-invalidation sidecar primitives (`alex-date`, `alex-ocr-triage`, `alex-rerank`,
  `alex-memory-guard`, `alex-turn`) can ALWAYS run outside the main KV prefix without
  invalidating the warm session cache.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SessionState:
    session_id: str
    pinned_model: str | None
    context_tokens: int


@dataclass(frozen=True)
class CandidateDecision:
    proposed_model: str
    confidence: float
    expected_gain_usd: float
    target_prefill_usd_per_1m: float
    target_prefill_wh_per_1m: float
    needs_temporal_recall: bool = False
    has_pdf_attachment: bool = False
    proposes_memory_write: bool = False


@dataclass(frozen=True)
class RoutingOutcome:
    chosen_model: str
    session_pinned_hit: bool
    switched_model: bool
    estimated_prefill_tokens_saved: int
    estimated_wh_saved: float
    sidecar_primitives: tuple[str, ...]
    reason: str


def choose_route(
    session: SessionState,
    decision: CandidateDecision,
    sticky_threshold_tokens: int = 4096,
    kwh_penalty_usd: float = 0.25,
) -> RoutingOutcome:
    """Apply Thesis 1 cache-aware hysteresis and return chosen model + sidecars."""
    sidecars: list[str] = []
    if decision.needs_temporal_recall:
        sidecars.append("alex-date")
    if decision.has_pdf_attachment:
        sidecars.append("alex-ocr-triage")
    if decision.proposes_memory_write:
        sidecars.append("alex-memory-guard")

    # Cold start or short context: route directly and pin session
    if session.pinned_model is None or session.context_tokens <= sticky_threshold_tokens:
        return RoutingOutcome(
            chosen_model=decision.proposed_model,
            session_pinned_hit=False,
            switched_model=session.pinned_model is not None and session.pinned_model != decision.proposed_model,
            estimated_prefill_tokens_saved=0,
            estimated_wh_saved=0.0,
            sidecar_primitives=tuple(sidecars),
            reason="cold_or_short_context_route_and_pin",
        )

    # Same model recommended: warm prefix preserved
    if decision.proposed_model == session.pinned_model:
        wh_saved = (session.context_tokens / 1_000_000.0) * decision.target_prefill_wh_per_1m
        return RoutingOutcome(
            chosen_model=session.pinned_model,
            session_pinned_hit=True,
            switched_model=False,
            estimated_prefill_tokens_saved=session.context_tokens,
            estimated_wh_saved=wh_saved,
            sidecar_primitives=tuple(sidecars),
            reason="same_model_warm_prefix_hit",
        )

    # Different model proposed mid-session: compute exact cache-invalidation penalty
    mtok = session.context_tokens / 1_000_000.0
    prefill_recompute_usd = mtok * decision.target_prefill_usd_per_1m
    recompute_wh = mtok * decision.target_prefill_wh_per_1m
    energy_penalty_usd = (recompute_wh / 1000.0) * kwh_penalty_usd
    total_switch_penalty = prefill_recompute_usd + energy_penalty_usd

    if decision.expected_gain_usd > total_switch_penalty:
        return RoutingOutcome(
            chosen_model=decision.proposed_model,
            session_pinned_hit=False,
            switched_model=True,
            estimated_prefill_tokens_saved=0,
            estimated_wh_saved=0.0,
            sidecar_primitives=tuple(sidecars),
            reason="switch_gain_exceeds_cache_recompute_penalty",
        )

    return RoutingOutcome(
        chosen_model=session.pinned_model,
        session_pinned_hit=True,
        switched_model=False,
        estimated_prefill_tokens_saved=session.context_tokens,
        estimated_wh_saved=recompute_wh,
        sidecar_primitives=tuple(sidecars),
        reason="hysteresis_kept_warm_prefix",
    )
