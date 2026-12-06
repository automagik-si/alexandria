#!/usr/bin/env python3
"""Fail-Closed Commons Distillation, Consent, LGPD & Idle-GPU Gate (`commons/distill/`).

Enforces Alexandria's Two-Boundary Consent Contract (`commons/consent/README.md`) in code
before any opt-in trace can enter an open CC BY 4.0 distillation / RLVR shard:
  1. Hard isolation: rejects `arca_private_pod`, `user_profile`, `private_brain`, or any
     record lacking explicit `consent_opt_in=True` on `source_lane="commons_opt_in"`.
  2. LGPD & Security Gate: blocks prompt injections, raw secrets, private Tailscale IPs,
     and LGPD special-category health/legal/biometric domains by default.
  3. Zero-Raw-PII Scrubbing: runs deterministic Brazilian & universal PII validators
     (`commons/pii/brazil_validators.py`) before storage and attaches an auditable
     zero-raw-PII `PiiManifest`.
  4. Cryptographic Withdrawal Tombstones: `apply_withdrawal_tombstones` purges any withdrawn
     contributor or trace ID from shards cleanly.
  5. Idle-Compute GPU Yielding: `should_run_idle_distill` runs background distillation ONLY
     on genuinely idle capacity (`paid_utilization < 0.25`) and yields immediately (`>= 0.35`)
     so live user TTFT and `alex-voice` are never impacted.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for sub in (REPO_ROOT / "commons" / "pii", REPO_ROOT / "cognition" / "past"):
    if str(sub) not in sys.path:
        sys.path.insert(0, str(sub))

from brazil_validators import scrub_text  # noqa: E402
from memory_guard import evaluate_memory_write  # noqa: E402

FORBIDDEN_SOURCE_LANES: frozenset[str] = frozenset(
    {"arca_private_pod", "user_profile", "private_brain", "internal_ops_secret"}
)


@dataclass(frozen=True)
class CandidateTrace:
    trace_id: str
    contributor_hash: str  # opaque salted hash — never a raw user name or email
    source_lane: str  # must be "commons_opt_in"
    consent_opt_in: bool
    prompt: str
    completion: str
    verifier_reward: float


@dataclass(frozen=True)
class DistillAdmissionResult:
    admitted: bool
    reason: str
    record: dict[str, Any] | None


def admit_commons_trace(
    trace: CandidateTrace,
    *,
    withdrawn_contributors: set[str] | None = None,
    min_verifier_reward: float = 0.5,
) -> DistillAdmissionResult:
    """Validate consent, LGPD exclusion, secret safety, and PII scrubbing for a Commons trace."""
    withdrawn = withdrawn_contributors or set()

    if trace.source_lane in FORBIDDEN_SOURCE_LANES or trace.source_lane != "commons_opt_in":
        return DistillAdmissionResult(False, f"rejected_source_lane:{trace.source_lane}", None)
    if not trace.consent_opt_in:
        return DistillAdmissionResult(False, "rejected_missing_explicit_opt_in_consent", None)
    if trace.contributor_hash in withdrawn:
        return DistillAdmissionResult(False, "rejected_withdrawn_contributor_tombstone", None)
    if trace.verifier_reward < min_verifier_reward:
        return DistillAdmissionResult(False, "rejected_below_verifier_reward_threshold", None)

    combined = f"{trace.prompt}\n{trace.completion}"
    guard = evaluate_memory_write(combined)
    if not guard.admitted:
        return DistillAdmissionResult(False, f"rejected_guard:{guard.reason}", None)
    if guard.lgpd_sensitive:
        return DistillAdmissionResult(False, "rejected_lgpd_health_or_legal_default_exclusion", None)

    clean_prompt, m_prompt = scrub_text(trace.prompt)
    clean_completion, m_comp = scrub_text(trace.completion)

    return DistillAdmissionResult(
        admitted=True,
        reason="admitted_commons_scrubbed",
        record={
            "trace_id": trace.trace_id,
            "contributor_hash": trace.contributor_hash,
            "license": "CC-BY-4.0",
            "consent_lane": "commons_opt_in",
            "prompt": clean_prompt,
            "completion": clean_completion,
            "verifier_reward": round(float(trace.verifier_reward), 4),
            "pii_manifests": {
                "prompt": m_prompt.to_dict(),
                "completion": m_comp.to_dict(),
            },
        },
    )


def apply_withdrawal_tombstones(
    records: list[dict[str, Any]],
    *,
    withdrawn_contributors: set[str] | None = None,
    withdrawn_trace_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Purge records matching withdrawn contributor hashes or trace IDs and emit tombstone audit."""
    w_contrib = withdrawn_contributors or set()
    w_traces = withdrawn_trace_ids or set()
    kept: list[dict[str, Any]] = []
    removed_ids: list[str] = []

    for rec in records:
        if rec.get("contributor_hash") in w_contrib or rec.get("trace_id") in w_traces:
            removed_ids.append(str(rec.get("trace_id") or ""))
        else:
            kept.append(rec)

    return kept, {
        "input_count": len(records),
        "kept_count": len(kept),
        "purged_count": len(removed_ids),
        "purged_trace_ids": sorted(removed_ids),
    }


def should_run_idle_distill(
    *,
    paid_cluster_utilization: float,
    voice_queue_wait_ms: float,
    active_incidents: int = 0,
    currently_running: bool = False,
    start_below_util: float = 0.25,
    yield_at_util: float = 0.35,
    max_voice_queue_ms: float = 50.0,
) -> tuple[bool, str]:
    """Hysteresis scheduler: run offline distillation only on truly idle GPUs and yield immediately under load."""
    if active_incidents > 0:
        return False, "paused_active_cluster_incident"
    if voice_queue_wait_ms > max_voice_queue_ms:
        return False, "yielded_to_realtime_voice_lane"
    if currently_running:
        if paid_cluster_utilization >= yield_at_util:
            return False, "yielded_to_paid_cluster_pressure"
        return True, "continue_idle_distill"
    if paid_cluster_utilization < start_below_util:
        return True, "start_idle_distill"
    return False, "waiting_for_idle_capacity"
