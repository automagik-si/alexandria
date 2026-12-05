#!/usr/bin/env python3
"""Alexandria Cloud Resilience Core (Reference Implementation for `crates/arca-roster`).

Implements the production resilience & adversarial-node controls specified in
`runtime/resilience-policy.json` and `runtime/network-resilience-spec.json`:
  1. Bounded-Load Prefix-Affinity Consistent Hash Ring (`ResilientPoolRouter`)
     - Maps shared conversation/system prefixes to the same GPU worker to preserve
       80-95% Radix/KV prefix cache hits instead of round-robin 0% thrashing.
     - Automatically spills to the next healthy ring neighbor when a worker hits `max_inflight`.
  2. 3-State Per-Worker Circuit Breaker (`CLOSED` -> `OPEN` -> `HALF_OPEN`) + Retry Budget
     - Trips on consecutive upstream 404/5xx/timeouts (default 3) or severe TTFT breaches.
     - Pre-first-token failover capped by a rolling retry traffic budget (`<= 10%`) to prevent
       cascading retry storms.
     - Immediate host-wide drain on PCIe drop / `cuInit 999` faults emitting `node.health.fault`.
  3. Work-Conserving Priority Admission (`alex-voice` > `alex-fast` > paid > `alex-free`)
     - Allows `alex-free` to consume 100% of idle spare capacity with zero static rate limit.
     - Instantly yields `alex-free` (`Retry-After: 5`) when paid cluster load crosses 65%.
  4. Graceful Worker Drain (`READY` -> `DRAINING` -> `OFFLINE`)
     - Zero new requests admitted to draining workers while in-flight SSE streams finish cleanly.
  5. Phase 2 Adversarial Community-Node Defenses (Fable 5.2 Dissent Controls)
     - Trusted-tier routing isolation: sensitive requests (`require_trusted_tier=True`) NEVER
       route to or fail over onto untrusted `community` nodes, even during outages.
     - Router-side telemetry (`RouterTelemetry`): measures metrics 1-7 and 10 strictly at the
       trusted router so dishonest nodes cannot spoof cache hits, speed, or safety metrics.
     - Hidden known-answer verification probes (`record_hidden_probe`): ties community node
       reputation/payouts to hidden probe pass rates and quarantines failing nodes.
  6. 4-Step Arca Auto-Rollback Evaluator (`evaluate_canary_rollback`)
     - Trips immediately on error-rate delta (> +2.0 pp), ANY contract violation (think leak,
       bad tool call, empty, truncated), TTFT p95 > 1.5x baseline, or prefix cache hit < 70%.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import bisect
import hashlib
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

T = TypeVar("T")

PRIORITY_BY_MODEL: dict[str, int] = {
    "alex-voice": 0,
    "alex-turn": 0,
    "alex-fast": 1,
    "alex-cx": 1,
    "alex-decide": 1,
    "alex-free": 3,
}

VALID_TRUST_TIERS = ("trusted", "community")
VALID_OUTCOMES = ("ok", "retried_ok", "failed_pre_token", "failed_mid_stream", "client_abort")
VALID_CONTRACT_VIOLATIONS = ("think_leak", "bad_tool_call", "empty", "truncated")


def model_priority(model_id: str) -> int:
    return PRIORITY_BY_MODEL.get(model_id.strip().lower(), 2)


@dataclass
class WorkerNode:
    worker_id: str
    endpoint: str
    max_inflight: int = 12
    host_id: str = ""
    trust_tier: str = "trusted"  # trusted | community
    inflight: int = 0
    lifecycle: str = "READY"  # READY | DRAINING | OFFLINE
    breaker_state: str = "CLOSED"  # CLOSED | OPEN | HALF_OPEN
    consecutive_failures: int = 0
    opened_at: float = 0.0
    total_routed: int = 0
    total_failures: int = 0
    probe_passes: int = 0
    probe_failures: int = 0
    reputation_score: float = 1.0
    quarantined: bool = False

    def __post_init__(self) -> None:
        if not self.host_id:
            self.host_id = self.worker_id
        if self.trust_tier not in VALID_TRUST_TIERS:
            raise ValueError(f"Invalid trust_tier: {self.trust_tier!r}")

    def is_admissible(self, now: float, cooldown_s: float, *, require_trusted_tier: bool = False) -> bool:
        if self.quarantined or self.lifecycle != "READY":
            return False
        if require_trusted_tier and self.trust_tier != "trusted":
            return False
        if self.inflight >= self.max_inflight:
            return False
        if self.breaker_state == "OPEN":
            if (now - self.opened_at) >= cooldown_s:
                self.breaker_state = "HALF_OPEN"
                return True
            return False
        return True


@dataclass
class AdmissionDecision:
    admitted: bool
    worker: WorkerNode | None
    reason: str
    retry_after_s: int | None = None
    spilled_from_primary: bool = False


class RouterTelemetry:
    """Trusted-router measurement plane for Metrics 1-7 and 10 (never trusts node self-reports)."""

    def __init__(self) -> None:
        self.request_outcome_total: Counter[str] = Counter()
        self.retry_total: Counter[str] = Counter()
        self.ttft_samples_s: list[float] = []
        self.output_tps_samples: list[float] = []
        self.queue_wait_samples_s: list[float] = []
        self.prompt_tokens_total: int = 0
        self.cached_prompt_tokens_total: int = 0
        self.wasted_tokens_total: Counter[str] = Counter()
        self.contract_violation_total: Counter[str] = Counter()

    def record_request(
        self,
        *,
        outcome: str,
        ttft_s: float | None = None,
        output_tps: float | None = None,
        queue_wait_s: float | None = None,
        prompt_tokens: int = 0,
        cached_prompt_tokens: int = 0,
    ) -> None:
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"Invalid outcome: {outcome!r}")
        self.request_outcome_total[outcome] += 1
        if ttft_s is not None:
            self.ttft_samples_s.append(max(0.0, float(ttft_s)))
        if output_tps is not None:
            self.output_tps_samples.append(max(0.0, float(output_tps)))
        if queue_wait_s is not None:
            self.queue_wait_samples_s.append(max(0.0, float(queue_wait_s)))
        if prompt_tokens > 0:
            self.prompt_tokens_total += int(prompt_tokens)
            self.cached_prompt_tokens_total += min(int(cached_prompt_tokens), int(prompt_tokens))

    def record_retry(self, reason: str) -> None:
        self.retry_total[reason] += 1

    def record_wasted_tokens(self, category: str, count: int) -> None:
        if count > 0:
            self.wasted_tokens_total[category] += int(count)

    def record_contract_violation(self, violation: str) -> None:
        if violation not in VALID_CONTRACT_VIOLATIONS:
            raise ValueError(f"Invalid contract violation: {violation!r}")
        self.contract_violation_total[violation] += 1

    def prefix_cache_hit_ratio(self) -> float:
        if self.prompt_tokens_total <= 0:
            return 0.0
        return self.cached_prompt_tokens_total / self.prompt_tokens_total

    def ttft_p95_seconds(self) -> float:
        if not self.ttft_samples_s:
            return 0.0
        ordered = sorted(self.ttft_samples_s)
        idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        return ordered[idx]

    def snapshot(self) -> dict[str, Any]:
        return {
            "measured_at": "router",
            "request_outcome_total": dict(self.request_outcome_total),
            "retry_total": dict(self.retry_total),
            "ttft_p95_seconds": round(self.ttft_p95_seconds(), 4),
            "avg_output_tokens_per_second": round(
                sum(self.output_tps_samples) / len(self.output_tps_samples), 2
            )
            if self.output_tps_samples
            else 0.0,
            "prefix_cache_hit_ratio": round(self.prefix_cache_hit_ratio(), 4),
            "wasted_tokens_total": dict(self.wasted_tokens_total),
            "avg_queue_wait_seconds": round(
                sum(self.queue_wait_samples_s) / len(self.queue_wait_samples_s), 4
            )
            if self.queue_wait_samples_s
            else 0.0,
            "contract_violation_total": dict(self.contract_violation_total),
        }


@dataclass(frozen=True)
class CanaryWindowMetrics:
    recipe_hash: str
    deploy_gen: str
    total_requests: int
    error_requests: int
    ttft_p95_seconds: float
    contract_violations: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0

    @property
    def error_rate_pct(self) -> float:
        if self.total_requests <= 0:
            return 0.0
        return (self.error_requests / self.total_requests) * 100.0

    @property
    def prefix_cache_hit_pct(self) -> float:
        if self.prompt_tokens <= 0:
            return 100.0
        return (min(self.cached_prompt_tokens, self.prompt_tokens) / self.prompt_tokens) * 100.0


@dataclass(frozen=True)
class RollbackDecision:
    should_rollback: bool
    tripped_rules: tuple[str, ...]
    actions: tuple[str, ...]
    nats_subject: str | None
    event_payload: dict[str, Any] | None


def evaluate_canary_rollback(
    *,
    baseline: CanaryWindowMetrics,
    candidate: CanaryWindowMetrics,
    max_error_delta_pp: float = 2.0,
    max_ttft_p95_multiplier: float = 1.5,
    min_prefix_cache_hit_pct: float = 70.0,
) -> RollbackDecision:
    """Evaluate the 4 deterministic Arca auto-rollback trips from `network-resilience-spec.json`."""
    tripped: list[str] = []

    err_delta_pp = candidate.error_rate_pct - baseline.error_rate_pct
    if err_delta_pp > max_error_delta_pp:
        tripped.append(f"error_rate_delta_pp={err_delta_pp:.2f}>{max_error_delta_pp:.2f}")

    active_violations = {k: v for k, v in candidate.contract_violations.items() if v > 0}
    if active_violations:
        tripped.append(f"contract_violations={active_violations}")

    if baseline.ttft_p95_seconds > 0 and candidate.ttft_p95_seconds > (
        baseline.ttft_p95_seconds * max_ttft_p95_multiplier
    ):
        mult = candidate.ttft_p95_seconds / baseline.ttft_p95_seconds
        tripped.append(f"ttft_p95_multiplier={mult:.2f}x>{max_ttft_p95_multiplier:.2f}x")

    if candidate.prompt_tokens > 0 and candidate.prefix_cache_hit_pct < min_prefix_cache_hit_pct:
        tripped.append(
            f"prefix_cache_hit_pct={candidate.prefix_cache_hit_pct:.1f}%<{min_prefix_cache_hit_pct:.1f}%"
        )

    if not tripped:
        return RollbackDecision(
            should_rollback=False,
            tripped_rules=(),
            actions=("promote_canary_25_to_100",),
            nats_subject=None,
            event_payload=None,
        )

    return RollbackDecision(
        should_rollback=True,
        tripped_rules=tuple(tripped),
        actions=(
            "set_candidate_router_weight_zero",
            "invoke_deploy_rollback_to_previous_warm_gen",
            "publish_nats_deploy_rollback_event",
        ),
        nats_subject="deploy.rollback",
        event_payload={
            "event": "arca_auto_rollback",
            "candidate_recipe_hash": candidate.recipe_hash,
            "candidate_deploy_gen": candidate.deploy_gen,
            "rollback_to_recipe_hash": baseline.recipe_hash,
            "rollback_to_deploy_gen": baseline.deploy_gen,
            "tripped_rules": tripped,
            "contains_inference_token_bytes": False,
        },
    )


class ResilientPoolRouter:
    """Bounded-load prefix-affinity router with circuit breakers, retry budgets, trust-tier isolation & drain."""

    def __init__(
        self,
        workers: list[WorkerNode],
        *,
        virtual_nodes: int = 64,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        free_shed_ratio: float = 0.65,
        retry_after_s: int = 5,
        retry_budget_max_traffic_pct: float = 10.0,
        retry_budget_min_samples: int = 10,
        min_probe_pass_rate: float = 0.98,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.workers: dict[str, WorkerNode] = {w.worker_id: w for w in workers}
        self.virtual_nodes = virtual_nodes
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.free_shed_ratio = free_shed_ratio
        self.retry_after_s = retry_after_s
        self.retry_budget_max_traffic_pct = retry_budget_max_traffic_pct
        self.retry_budget_min_samples = retry_budget_min_samples
        self.min_probe_pass_rate = min_probe_pass_rate
        self._clock = clock_fn
        self._ring_keys: list[int] = []
        self._ring_nodes: list[str] = []
        self._total_primary_requests: int = 0
        self._total_retry_attempts: int = 0
        self.telemetry = RouterTelemetry()
        self._rebuild_ring()

    def _hash_int(self, text: str) -> int:
        return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)

    def _rebuild_ring(self) -> None:
        pairs: list[tuple[int, str]] = []
        for wid in sorted(self.workers.keys()):
            for vn in range(self.virtual_nodes):
                pairs.append((self._hash_int(f"{wid}#vn{vn}"), wid))
        pairs.sort(key=lambda x: x[0])
        self._ring_keys = [p[0] for p in pairs]
        self._ring_nodes = [p[1] for p in pairs]

    def set_lifecycle(self, worker_id: str, state: str) -> None:
        if state not in ("READY", "DRAINING", "OFFLINE"):
            raise ValueError(f"Invalid worker lifecycle: {state}")
        self.workers[worker_id].lifecycle = state

    def drain_host(self, host_id: str, *, fault_reason: str = "pcie_drop") -> dict[str, Any]:
        """Drain every worker sharing a physical host on fatal GPU/PCIe faults and emit NATS event payload."""
        affected: list[str] = []
        for wid, node in self.workers.items():
            if node.host_id == host_id:
                node.lifecycle = "DRAINING"
                node.breaker_state = "OPEN"
                node.opened_at = self._clock()
                affected.append(wid)
        return {
            "nats_subject": f"node.health.fault.{host_id}",
            "host_id": host_id,
            "fault_reason": fault_reason,
            "action": "drain_entire_host",
            "affected_workers": sorted(affected),
            "contains_inference_token_bytes": False,
        }

    def record_hidden_probe(self, worker_id: str, *, passed: bool) -> dict[str, Any] | None:
        """Record a router-side hidden known-answer verification probe and quarantine dishonest community nodes."""
        node = self.workers[worker_id]
        if passed:
            node.probe_passes += 1
        else:
            node.probe_failures += 1
        total = node.probe_passes + node.probe_failures
        pass_rate = node.probe_passes / total if total > 0 else 1.0
        # Penalize failures steeply on community nodes so serving cheaper weights destroys payout reputation
        node.reputation_score = max(0.0, round(pass_rate - (0.25 * node.probe_failures), 4))

        if node.trust_tier == "community" and (not passed or pass_rate < self.min_probe_pass_rate):
            node.quarantined = True
            node.lifecycle = "OFFLINE"
            return {
                "nats_subject": f"node.health.probe_failed.{worker_id}",
                "worker_id": worker_id,
                "trust_tier": node.trust_tier,
                "probe_passes": node.probe_passes,
                "probe_failures": node.probe_failures,
                "pass_rate": round(pass_rate, 4),
                "reputation_score": node.reputation_score,
                "action": "quarantine_and_slash_payout",
                "contains_inference_token_bytes": False,
            }
        return None

    def retry_budget_allows(self) -> bool:
        """Enforce max retry traffic ratio (default <= 10%) once minimum sample floor is reached."""
        if self._total_primary_requests < self.retry_budget_min_samples:
            return True
        projected_pct = ((self._total_retry_attempts + 1) / max(1, self._total_primary_requests)) * 100.0
        return projected_pct <= self.retry_budget_max_traffic_pct

    def pool_utilization_ratio(self, *, require_trusted_tier: bool = False) -> float:
        ready = [
            w
            for w in self.workers.values()
            if not w.quarantined
            and w.lifecycle == "READY"
            and w.breaker_state != "OPEN"
            and (not require_trusted_tier or w.trust_tier == "trusted")
        ]
        cap = sum(w.max_inflight for w in ready)
        if cap <= 0:
            return 1.0
        used = sum(w.inflight for w in ready)
        return used / cap

    def acquire(
        self,
        *,
        model_id: str,
        prefix_key: str,
        exclude_workers: set[str] | None = None,
        require_trusted_tier: bool = False,
    ) -> AdmissionDecision:
        now = self._clock()
        prio = model_priority(model_id)
        excluded = exclude_workers or set()

        # Work-conserving free tier: 100% spare capacity when idle, instant graceful yield under paid pressure
        if prio >= 3 and self.pool_utilization_ratio(require_trusted_tier=require_trusted_tier) >= self.free_shed_ratio:
            return AdmissionDecision(
                admitted=False,
                worker=None,
                reason="alex_free_yielded_to_paid_pressure",
                retry_after_s=self.retry_after_s,
            )

        if not self._ring_keys:
            return AdmissionDecision(
                admitted=False, worker=None, reason="no_workers_configured", retry_after_s=self.retry_after_s
            )

        # Prefix-affinity consistent hash lookup (bounded-load ring walk)
        h = self._hash_int(prefix_key[:4096])
        start_idx = bisect.bisect_left(self._ring_keys, h) % len(self._ring_keys)
        visited: set[str] = set()
        primary_wid: str | None = None

        for offset in range(len(self._ring_keys)):
            wid = self._ring_nodes[(start_idx + offset) % len(self._ring_keys)]
            if wid in visited:
                continue
            visited.add(wid)
            node = self.workers[wid]
            if require_trusted_tier and node.trust_tier != "trusted":
                continue
            if primary_wid is None:
                primary_wid = wid
            if wid in excluded:
                continue
            if node.is_admissible(now, self.cooldown_s, require_trusted_tier=require_trusted_tier):
                node.inflight += 1
                node.total_routed += 1
                return AdmissionDecision(
                    admitted=True,
                    worker=node,
                    reason="prefix_affinity_hit" if wid == primary_wid else "bounded_load_spillover",
                    spilled_from_primary=(wid != primary_wid),
                )

        reason = (
            "no_trusted_workers_available"
            if require_trusted_tier
            else "pool_saturated_or_all_breakers_open"
        )
        return AdmissionDecision(
            admitted=False,
            worker=None,
            reason=reason,
            retry_after_s=self.retry_after_s,
        )

    def release_success(self, worker_id: str) -> None:
        node = self.workers[worker_id]
        node.inflight = max(0, node.inflight - 1)
        node.consecutive_failures = 0
        if node.breaker_state == "HALF_OPEN":
            node.breaker_state = "CLOSED"

    def release_failure(self, worker_id: str) -> None:
        now = self._clock()
        node = self.workers[worker_id]
        node.inflight = max(0, node.inflight - 1)
        node.consecutive_failures += 1
        node.total_failures += 1
        if node.breaker_state == "HALF_OPEN" or node.consecutive_failures >= self.failure_threshold:
            node.breaker_state = "OPEN"
            node.opened_at = now

    def execute_with_pre_token_failover(
        self,
        *,
        model_id: str,
        prefix_key: str,
        fn: Callable[[WorkerNode], T],
        max_retries: int = 2,
        require_trusted_tier: bool = False,
    ) -> tuple[WorkerNode, T, int]:
        """Run `fn(worker)` with bounded-budget pre-first-token failover and strict trust-tier isolation."""
        excluded: set[str] = set()
        attempts = 0
        last_err: Exception | None = None
        self._total_primary_requests += 1

        while attempts <= max_retries:
            if attempts > 0:
                if not self.retry_budget_allows():
                    self.telemetry.record_request(outcome="failed_pre_token")
                    if last_err is not None:
                        raise RuntimeError(f"Retry budget exhausted ({self.retry_budget_max_traffic_pct}%): {last_err}") from last_err
                    raise RuntimeError("Retry budget exhausted")
                self._total_retry_attempts += 1
                self.telemetry.record_retry("pre_first_token_failover")

            decision = self.acquire(
                model_id=model_id,
                prefix_key=prefix_key,
                exclude_workers=excluded,
                require_trusted_tier=require_trusted_tier,
            )
            if not decision.admitted or decision.worker is None:
                self.telemetry.record_request(outcome="failed_pre_token")
                if last_err is not None:
                    raise last_err
                raise RuntimeError(f"Admission rejected ({decision.reason}, retry_after={decision.retry_after_s}s)")
            worker = decision.worker
            attempts += 1
            try:
                result = fn(worker)
                self.release_success(worker.worker_id)
                self.telemetry.record_request(outcome="ok" if attempts == 1 else "retried_ok")
                return worker, result, attempts
            except Exception as exc:
                self.release_failure(worker.worker_id)
                excluded.add(worker.worker_id)
                last_err = exc

        self.telemetry.record_request(outcome="failed_pre_token")
        assert last_err is not None
        raise last_err
