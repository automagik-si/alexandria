#!/usr/bin/env python3
"""Reference Elastic Scaling, Concurrency Admission & Graceful Drain Controller (`rfc_spec`).

Implements the unified Alexandria x Arca x Akasha/Jerry workload scaling contract:
  1. Strict Telemetry Trust Boundary: accepts ONLY `router` or `node_cross_checked`
     host/kernel telemetry — rejects `guest_self_reported` metrics fail-closed.
  2. Hard per-replica admission guard (`inflight < max_concurrent_streams` AND
     `rss_ratio < 0.75` AND `memory_psi_some_avg10 < 5.0` AND `state == "ready"`).
  3. Strict `alex-free` Isolation: `alex-free` NEVER triggers paid scale-out; its AIMD
     shock absorber backs off (`x0.5` down to `0`) on the first signal of paid
     `queue_wait > 0`, rising `paid p95 TTFT`, `kv_cache_usage_pct > 78%`, or RSS/PSI pressure.
  4. Asymmetric Anti-Oscillation Deadband (`policy.rs` parity):
     - Scale-up cushion: `max(16, 10% cap)`
     - Scale-down safe remaining headroom: `max(16, 15% remaining cap)`
     - Min uptime `>= 900s` + workload idle soak (`300s` stateless / `1500s` GPU Radix)
     - `protected_anchor=True` replicas are untouchable; victim selection sorts by
       `(cost_usd_per_hr DESC, prefix_cache_hit_ratio ASC, inflight_paid ASC)`.
  5. Tier-0 (`observe_only`) vs Tier-1 (`autonomous inside Passkey-approved [min..max] envelope`,
     `max_step=±1` outside Viral gear, fail-closed `passkey_required=True` at cap) +
     `T+60s` post-scale health rollback evaluator.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

TRUSTED_TELEMETRY_SOURCES = frozenset({"router", "node_cross_checked"})


@dataclass(frozen=True)
class ScalingEnvelope:
    """Passkey-approved hardware, budget & concurrency envelope."""

    min_replicas: int = 2
    max_replicas: int = 6
    max_concurrent_streams_per_replica: int = 256
    rss_watermark_ratio: float = 0.75
    memory_psi_watermark_some_avg10: float = 5.0
    kv_free_throttle_pct: float = 78.0
    scale_out_concurrency_ratio: float = 0.70
    scale_in_concurrency_ratio: float = 0.25
    scale_out_p95_ttft_ms: float = 1500.0
    scale_up_cushion_min_slots: int = 16
    scale_up_cushion_ratio: float = 0.10
    scale_down_headroom_min_slots: int = 16
    scale_down_headroom_ratio: float = 0.15
    min_replica_uptime_s: float = 900.0
    idle_soak_s: float = 300.0
    drain_timeout_s: float = 120.0
    max_hourly_budget_usd: float | None = None
    autonomy_tier: int = 1  # 0 = observe_only, 1 = autonomous inside envelope

    def __post_init__(self) -> None:
        if self.min_replicas < 1 or self.max_replicas < self.min_replicas:
            raise ValueError("Invalid replica envelope: require 1 <= min_replicas <= max_replicas")
        if self.max_concurrent_streams_per_replica < 1:
            raise ValueError("max_concurrent_streams_per_replica must be >= 1")
        if not (0.1 <= self.rss_watermark_ratio <= 0.95):
            raise ValueError("rss_watermark_ratio must be in [0.1, 0.95]")
        if self.autonomy_tier not in (0, 1):
            raise ValueError("autonomy_tier must be 0 (observe_only) or 1 (autonomous_bounded)")


@dataclass
class ReplicaSnapshot:
    replica_id: str
    state: str = "ready"  # "ready" | "draining" | "starting" | "stopped"
    inflight_paid: int = 0
    inflight_free: int = 0
    paid_queue_wait_ms: float = 0.0
    rss_ratio: float = 0.15
    memory_psi_some_avg10: float = 0.0
    kv_cache_usage_pct: float = 20.0
    prefix_cache_hit_ratio: float = 0.90
    p95_ttft_ms: float = 120.0
    uptime_s: float = 1800.0
    cost_usd_per_hr: float = 0.50
    protected_anchor: bool = False
    gateway_runtime: str = "rust"  # "rust" | "python"
    telemetry_source: str = "node_cross_checked"  # must be in TRUSTED_TELEMETRY_SOURCES
    drain_elapsed_s: float = 0.0

    @property
    def inflight_total(self) -> int:
        return self.inflight_paid + self.inflight_free

    def can_admit(self, envelope: ScalingEnvelope) -> bool:
        if self.state != "ready":
            return False
        if self.telemetry_source not in TRUSTED_TELEMETRY_SOURCES:
            return False
        if self.inflight_total >= envelope.max_concurrent_streams_per_replica:
            return False
        if self.rss_ratio >= envelope.rss_watermark_ratio:
            return False
        if self.memory_psi_some_avg10 >= envelope.memory_psi_watermark_some_avg10:
            return False
        return True

    def health_http_status(self) -> int:
        return 200 if self.state == "ready" else 503


@dataclass
class ScalingDecision:
    action: str  # "noop" | "observe_proposal" | "throttle_alex_free" | "scale_out" | "start_drain" | "terminate_drained" | "envelope_exhausted" | "reject_untrusted_telemetry"
    target_replicas: int
    passkey_required: bool = False
    proposed_action: str | None = None
    drain_replica_id: str | None = None
    terminate_replica_ids: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    reason: str = ""


def route_tenant_session(
    tenant_session_hmac: str,
    replicas: list[ReplicaSnapshot],
    envelope: ScalingEnvelope,
) -> ReplicaSnapshot | None:
    """Rendezvous (HRW) consistent-hash pick across admitting replicas to protect warm Radix caches."""
    admitting = [r for r in replicas if r.can_admit(envelope)]
    if not admitting:
        return None

    def score(rep: ReplicaSnapshot) -> tuple[int, str]:
        h = hashlib.sha256(f"{tenant_session_hmac}:{rep.replica_id}".encode("utf-8")).digest()
        return (int.from_bytes(h[:8], "big"), rep.replica_id)

    return max(admitting, key=score)


def evaluate_post_scale_health(
    *,
    healthz_ok: bool,
    paid_p95_ttft_before_ms: float,
    paid_p95_ttft_after_ms: float,
    error_rate_after: float,
    degradation_ratio: float = 1.5,
    max_error_rate: float = 0.02,
) -> tuple[bool, str]:
    """T+60s post-scale guard: return (should_rollback, reason) for automatic Arca rollback + RLVR feedback."""
    if not healthz_ok:
        return True, "healthz_failed_at_t_plus_60s"
    if error_rate_after > max_error_rate:
        return True, f"error_rate_spike:{error_rate_after:.3f}>{max_error_rate:.3f}"
    if paid_p95_ttft_before_ms > 0 and paid_p95_ttft_after_ms > paid_p95_ttft_before_ms * degradation_ratio:
        return True, f"paid_ttft_degraded:{paid_p95_ttft_before_ms:.0f}ms->{paid_p95_ttft_after_ms:.0f}ms"
    return False, "healthy"


def _apply_tier(decision: ScalingDecision, envelope: ScalingEnvelope) -> ScalingDecision:
    if envelope.autonomy_tier == 0 and decision.action in ("scale_out", "start_drain", "terminate_drained"):
        return ScalingDecision(
            action="observe_proposal",
            proposed_action=decision.action,
            target_replicas=decision.target_replicas,
            passkey_required=False,
            drain_replica_id=decision.drain_replica_id,
            terminate_replica_ids=decision.terminate_replica_ids,
            alerts=decision.alerts,
            reason=f"[Tier-0 observe_only] {decision.reason}",
        )
    return decision


def evaluate_cluster(
    replicas: list[ReplicaSnapshot],
    envelope: ScalingEnvelope,
    *,
    seconds_since_last_scale: float = 600.0,
    next_replica_cost_usd_per_hr: float = 0.50,
) -> ScalingDecision:
    """Compute the next deterministic elastic scaling / drain action for a service group."""
    # 0. Fail closed on untrusted guest/engine self-reported telemetry
    untrusted = [r.replica_id for r in replicas if r.telemetry_source not in TRUSTED_TELEMETRY_SOURCES]
    if untrusted:
        return ScalingDecision(
            action="reject_untrusted_telemetry",
            target_replicas=len([r for r in replicas if r.state in ("ready", "starting")]),
            passkey_required=False,
            alerts=[f"untrusted_telemetry_source:{','.join(sorted(untrusted))}"],
            reason="Autoscale refuses guest/engine self-reported telemetry; require Router or NodeCrossChecked.",
        )

    alerts: list[str] = []
    if any(r.gateway_runtime == "python" and r.state in ("ready", "draining") for r in replicas):
        alerts.append("rust_fallback_detected:python_sse_data_plane_burning_excess_ram")

    # 1. Reap fully drained (or drain-timed-out) replicas immediately to reclaim watts & RAM
    reapable = [
        r.replica_id
        for r in replicas
        if r.state == "draining" and (r.inflight_total == 0 or r.drain_elapsed_s >= envelope.drain_timeout_s)
    ]
    if reapable:
        active_after = sum(1 for r in replicas if r.state in ("ready", "starting"))
        return _apply_tier(
            ScalingDecision(
                action="terminate_drained",
                target_replicas=max(envelope.min_replicas, active_after),
                passkey_required=False,
                terminate_replica_ids=sorted(reapable),
                alerts=alerts,
                reason="Drained replicas reached 0 inflight SSE streams; safe to stop/hibernate to 0 W.",
            ),
            envelope,
        )

    ready = [r for r in replicas if r.state == "ready"]
    starting = [r for r in replicas if r.state == "starting"]
    active_count = len(ready) + len(starting)

    # 2. Enforce minimum HA replica floor
    if active_count < envelope.min_replicas:
        return _apply_tier(
            ScalingDecision(
                action="scale_out",
                target_replicas=envelope.min_replicas,
                passkey_required=False,
                alerts=alerts,
                reason=f"Active replicas ({active_count}) below approved min_replicas ({envelope.min_replicas}).",
            ),
            envelope,
        )

    total_cap = max(1, active_count * envelope.max_concurrent_streams_per_replica)
    total_paid = sum(r.inflight_paid for r in ready)
    total_free = sum(r.inflight_free for r in ready)
    total_inflight = total_paid + total_free
    paid_util = total_paid / total_cap
    max_rss = max((r.rss_ratio for r in ready), default=0.0)
    max_psi = max((r.memory_psi_some_avg10 for r in ready), default=0.0)
    max_kv = max((r.kv_cache_usage_pct for r in ready), default=0.0)
    max_paid_qwait = max((r.paid_queue_wait_ms for r in ready), default=0.0)
    max_ttft = max((r.p95_ttft_ms for r in ready), default=0.0)
    admitting_count = sum(1 for r in ready if r.can_admit(envelope))

    # 3. alex-free AIMD shock absorber fires FIRST on any early pressure (and NEVER triggers paid scale-out!)
    early_free_pressure = (
        max_paid_qwait > 0.0
        or max_kv >= envelope.kv_free_throttle_pct
        or max_ttft >= envelope.scale_out_p95_ttft_ms
        or max_rss >= envelope.rss_watermark_ratio
        or max_psi >= envelope.memory_psi_watermark_some_avg10
        or (total_inflight / total_cap) >= envelope.scale_out_concurrency_ratio
    )
    if total_free > 0 and early_free_pressure and paid_util < envelope.scale_out_concurrency_ratio:
        return ScalingDecision(
            action="throttle_alex_free",
            target_replicas=active_count,
            passkey_required=False,
            alerts=alerts,
            reason="alex-free AIMD multiplicative decrease (x0.5 -> 0); free traffic never triggers paid scale-out.",
        )

    # 4. Paid-only + host-kernel scale-out trigger (asymmetric cushion)
    up_cushion = max(envelope.scale_up_cushion_min_slots, int(total_cap * envelope.scale_up_cushion_ratio))
    paid_headroom_low = (total_cap - total_paid) <= up_cushion
    paid_under_pressure = (
        paid_util >= envelope.scale_out_concurrency_ratio
        or (total_paid > 0 and paid_headroom_low)
        or max_rss >= envelope.rss_watermark_ratio
        or max_psi >= envelope.memory_psi_watermark_some_avg10
        or (total_paid > 0 and max_ttft >= envelope.scale_out_p95_ttft_ms)
        or admitting_count == 0
    )

    if paid_under_pressure:
        current_cost = sum(r.cost_usd_per_hr for r in ready + starting)
        budget_exceeded = (
            envelope.max_hourly_budget_usd is not None
            and (current_cost + next_replica_cost_usd_per_hr) > envelope.max_hourly_budget_usd
        )
        if active_count < envelope.max_replicas and not budget_exceeded:
            return _apply_tier(
                ScalingDecision(
                    action="scale_out",
                    target_replicas=active_count + 1,
                    passkey_required=False,
                    alerts=alerts,
                    reason=(
                        f"Paid/host saturation (paid_util={paid_util:.2f}, max_rss={max_rss:.2f}, "
                        f"psi={max_psi:.1f}, p95_ttft={max_ttft:.0f}ms); +1 snapshot replica within envelope."
                    ),
                ),
                envelope,
            )
        return ScalingDecision(
            action="envelope_exhausted",
            target_replicas=active_count,
            passkey_required=True,
            alerts=alerts + (["hourly_budget_ceiling_reached"] if budget_exceeded else ["approved_max_replicas_reached"]),
            reason="Demand exceeds Passkey-approved replica or $/hr budget envelope; human Passkey approval required.",
        )

    # 5. Asymmetric graceful scale-in with min uptime, idle soak, protected_anchor & cache-aware victim pick
    draining_now = [r for r in replicas if r.state == "draining"]
    if len(ready) > envelope.min_replicas and not starting and not draining_now:
        remaining_cap = (len(ready) - 1) * envelope.max_concurrent_streams_per_replica
        safe_headroom = max(
            envelope.scale_down_headroom_min_slots,
            int(remaining_cap * envelope.scale_down_headroom_ratio),
        )
        candidates = [
            r
            for r in ready
            if not r.protected_anchor and r.uptime_s >= envelope.min_replica_uptime_s
        ]
        if (
            candidates
            and (remaining_cap - total_paid) >= safe_headroom
            and (total_paid / max(1, remaining_cap)) <= envelope.scale_in_concurrency_ratio
            and max_rss < 0.50
            and max_psi == 0.0
            and seconds_since_last_scale >= envelope.idle_soak_s
        ):
            # cost_first_descale + lowest prefix_cache_hit_ratio + fewest paid inflight
            victim = min(
                candidates,
                key=lambda r: (-r.cost_usd_per_hr, r.prefix_cache_hit_ratio, r.inflight_paid, r.replica_id),
            )
            return _apply_tier(
                ScalingDecision(
                    action="start_drain",
                    target_replicas=len(ready) - 1,
                    passkey_required=False,
                    drain_replica_id=victim.replica_id,
                    alerts=alerts,
                    reason=(
                        f"Safe asymmetric headroom ({remaining_cap - total_paid} >= {safe_headroom}); "
                        f"draining highest-cost / coldest-cache victim {victim.replica_id} (/healthz 503)."
                    ),
                ),
                envelope,
            )

    return ScalingDecision(
        action="noop",
        target_replicas=active_count,
        passkey_required=False,
        alerts=alerts,
        reason="Cluster balanced within approved elastic envelope.",
    )
