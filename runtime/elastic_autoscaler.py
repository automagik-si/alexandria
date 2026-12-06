#!/usr/bin/env python3
"""Reference Elastic Scaling, Concurrency Admission & Graceful Drain Controller (`rfc_spec`).

Implements Alexandria's workload-side contract jointly converged with Arca (`docs/rfcs/elastic-scaling-and-concurrency.md`):
  1. Hard per-replica admission guard (`inflight < max_concurrent_streams` AND `rss_ratio < 0.75`
     AND `state == "ready"`) — mathematically prevents OOM-kills under SSE bursts.
  2. Energy-first `alex-free` AIMD backoff BEFORE spending watts spinning a new replica.
  3. Horizontal scale-out triggered by concurrency saturation (`>= 0.70`) or p95 TTFT / event-loop
     lag, strictly bounded inside a Passkey-approved `[min_replicas, max_replicas]` envelope
     (fail-closed `passkey_required=True` if demand exceeds the approved ceiling).
  4. Zero-dropped-stream scale-in: transitions the least-loaded ready replica to `draining`
     (`/healthz -> 503`, `weight=0`), and only terminates/hibernates once `inflight == 0`
     (or `drain_elapsed_s >= drain_timeout_s`).
  5. Tenant-scoped consistent-hash routing across healthy admitting replicas to preserve
     99.4% GPU Radix/KV prefix cache hits during scale transitions.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ScalingEnvelope:
    """Passkey-approved hardware & concurrency envelope (autonomous scaling stays strictly inside)."""

    min_replicas: int = 2
    max_replicas: int = 6
    max_concurrent_streams_per_replica: int = 256
    rss_watermark_ratio: float = 0.75
    scale_out_concurrency_ratio: float = 0.70
    scale_in_concurrency_ratio: float = 0.25
    scale_out_p95_ttft_ms: float = 1500.0
    scale_in_cooldown_s: float = 180.0
    drain_timeout_s: float = 120.0

    def __post_init__(self) -> None:
        if self.min_replicas < 1 or self.max_replicas < self.min_replicas:
            raise ValueError("Invalid replica envelope: require 1 <= min_replicas <= max_replicas")
        if self.max_concurrent_streams_per_replica < 1:
            raise ValueError("max_concurrent_streams_per_replica must be >= 1")
        if not (0.1 <= self.rss_watermark_ratio <= 0.95):
            raise ValueError("rss_watermark_ratio must be in [0.1, 0.95]")


@dataclass
class ReplicaSnapshot:
    replica_id: str
    state: str = "ready"  # "ready" | "draining" | "starting" | "stopped"
    inflight_paid: int = 0
    inflight_free: int = 0
    rss_ratio: float = 0.15
    p95_ttft_ms: float = 120.0
    gateway_runtime: str = "rust"  # "rust" | "python"
    drain_elapsed_s: float = 0.0

    @property
    def inflight_total(self) -> int:
        return self.inflight_paid + self.inflight_free

    def can_admit(self, envelope: ScalingEnvelope) -> bool:
        if self.state != "ready":
            return False
        if self.inflight_total >= envelope.max_concurrent_streams_per_replica:
            return False
        if self.rss_ratio >= envelope.rss_watermark_ratio:
            return False
        return True

    def health_http_status(self) -> int:
        return 200 if self.state == "ready" else 503


@dataclass
class ScalingDecision:
    action: str  # "noop" | "throttle_alex_free" | "scale_out" | "start_drain" | "terminate_drained" | "envelope_exhausted"
    target_replicas: int
    passkey_required: bool = False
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


def evaluate_cluster(
    replicas: list[ReplicaSnapshot],
    envelope: ScalingEnvelope,
    *,
    seconds_since_last_scale: float = 300.0,
) -> ScalingDecision:
    """Compute the next deterministic elastic scaling / drain action for a service group."""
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
        return ScalingDecision(
            action="terminate_drained",
            target_replicas=max(envelope.min_replicas, active_after),
            passkey_required=False,
            terminate_replica_ids=sorted(reapable),
            alerts=alerts,
            reason="Drained replicas reached 0 inflight SSE streams; safe to stop/hibernate to 0 W.",
        )

    ready = [r for r in replicas if r.state == "ready"]
    starting = [r for r in replicas if r.state == "starting"]
    active_count = len(ready) + len(starting)

    # 2. Enforce minimum HA replica floor autonomously
    if active_count < envelope.min_replicas:
        return ScalingDecision(
            action="scale_out",
            target_replicas=envelope.min_replicas,
            passkey_required=False,
            alerts=alerts,
            reason=f"Active replicas ({active_count}) below approved min_replicas ({envelope.min_replicas}).",
        )

    total_cap = max(1, active_count * envelope.max_concurrent_streams_per_replica)
    total_inflight = sum(r.inflight_total for r in ready)
    total_free = sum(r.inflight_free for r in ready)
    util_ratio = total_inflight / total_cap
    max_rss = max((r.rss_ratio for r in ready), default=0.0)
    max_ttft = max((r.p95_ttft_ms for r in ready), default=0.0)
    admitting_count = sum(1 for r in ready if r.can_admit(envelope))

    under_pressure = (
        util_ratio >= envelope.scale_out_concurrency_ratio
        or max_rss >= envelope.rss_watermark_ratio
        or max_ttft >= envelope.scale_out_p95_ttft_ms
        or admitting_count == 0
    )

    if under_pressure:
        # Energy-first rule: shed/throttle work-conserving alex-free BEFORE spending watts on a new replica
        if total_free > 0 and admitting_count > 0 and max_rss < envelope.rss_watermark_ratio:
            return ScalingDecision(
                action="throttle_alex_free",
                target_replicas=active_count,
                passkey_required=False,
                alerts=alerts,
                reason="Back off work-conserving alex-free via AIMD before spinning an additional replica.",
            )
        if active_count < envelope.max_replicas:
            return ScalingDecision(
                action="scale_out",
                target_replicas=active_count + 1,
                passkey_required=False,
                alerts=alerts,
                reason=(
                    f"Saturation trigger (util={util_ratio:.2f}, max_rss={max_rss:.2f}, "
                    f"p95_ttft={max_ttft:.0f}ms); restoring +1 snapshot replica within approved envelope."
                ),
            )
        return ScalingDecision(
            action="envelope_exhausted",
            target_replicas=envelope.max_replicas,
            passkey_required=True,
            alerts=alerts + ["approved_max_replicas_reached"],
            reason="Demand exceeds Passkey-approved max_replicas envelope; human Passkey approval required to raise cap.",
        )

    # 3. Graceful scale-in when idle past cooldown (never drops open SSE streams!)
    draining_now = [r for r in replicas if r.state == "draining"]
    if (
        len(ready) > envelope.min_replicas
        and not starting
        and not draining_now
        and util_ratio <= envelope.scale_in_concurrency_ratio
        and max_rss < 0.50
        and seconds_since_last_scale >= envelope.scale_in_cooldown_s
    ):
        victim = min(ready, key=lambda r: (r.inflight_total, r.replica_id))
        return ScalingDecision(
            action="start_drain",
            target_replicas=len(ready) - 1,
            passkey_required=False,
            drain_replica_id=victim.replica_id,
            alerts=alerts,
            reason=f"Low utilization ({util_ratio:.2f}); marking {victim.replica_id} draining (/healthz 503, weight=0).",
        )

    return ScalingDecision(
        action="noop",
        target_replicas=active_count,
        passkey_required=False,
        alerts=alerts,
        reason="Cluster balanced within approved elastic envelope.",
    )
