#!/usr/bin/env python3
"""Work-Conserving Fair-Access Scheduler for Humanitarian `alex-free` (`runtime/free_access_scheduler.py`).

Implements Alexandria's exact `free_capacity_scheduler` contract from `alex-catalog.json`:
  - `algorithm`: `work_conserving_vtc_decay` (Virtual Token Counter with exponential decay,
    half-life 1200 s / 20 min, `tokens_reserved_then_trued_up`).
  - `static_rate_limit_when_idle`: `False` -> a solo student, teacher, or builder on `alex-free`
    receives up to **100% of spare idle GPU capacity** (zero artificial daily paywall caps when
    hardware is idle!).
  - `sybil_bucket_hierarchy`: `["verified_account_id", "ip_prefix_24_or_48", "asn"]` ->
    verified Automagik ID passkey humans get isolated personal fairness buckets so shared
    university/school/public-library NAT IPs never punish verified students, while unverified
    anonymous scrapers share IP-prefix & ASN buckets so bot swarms cannot starve normal people.
  - `paid_over_free_strict_priority`: `True` + `aimd_paid_p95_ttft_guard`: `True` ->
    AIMD smoothly contracts free concurrency slots whenever paid `p95 TTFT` exceeds SLA and
    recovers additively once paid TTFT is healthy, ensuring sustainable economics fund free
    human access forever without ads or data exploitation.
  - `yield_order`:
      1. `stop_admitting_new_free`
      2. `shed_youngest_free_stream_with_503_retry_after` (protects nearly-finished responses).

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class FreeRequest:
    request_id: str
    estimated_tokens: int
    arrived_at_s: float
    verified_account_id: str | None = None
    ip_prefix: str | None = None
    asn: str | None = None

    def bucket_key(self) -> tuple[str, str]:
        """Follow alex-catalog.json sybil_bucket_hierarchy: verified_account_id > ip_prefix > asn."""
        if self.verified_account_id:
            return ("verified_account_id", self.verified_account_id)
        if self.ip_prefix:
            return ("ip_prefix_24_or_48", self.ip_prefix)
        if self.asn:
            return ("asn", self.asn)
        return ("asn", "unknown")


@dataclass
class ActiveFreeStream:
    request_id: str
    bucket_key: tuple[str, str]
    reserved_tokens: int
    started_at_s: float


@dataclass
class SchedulerDecision:
    admitted: bool
    reason: str
    http_status: int
    retry_after_s: int | None = None
    shed_stream_ids: tuple[str, ...] = ()


@dataclass
class WorkConservingFreeScheduler:
    total_gpu_slots: int
    decay_half_life_s: float = 1200.0
    paid_ttft_sla_ms: float = 800.0
    aimd_min_free_slots: int = 0
    _free_slot_cap: int = field(init=False)
    _paid_active_slots: int = 0
    _vtc_debt: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    _active_free: dict[str, ActiveFreeStream] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.total_gpu_slots < 1:
            raise ValueError("total_gpu_slots must be >= 1")
        self._free_slot_cap = self.total_gpu_slots

    def spare_slots(self) -> int:
        raw_spare = max(0, self.total_gpu_slots - self._paid_active_slots)
        return min(raw_spare, self._free_slot_cap)

    def get_decayed_vtc(self, bucket: tuple[str, str], now_s: float) -> float:
        entry = self._vtc_debt.get(bucket)
        if not entry:
            return 0.0
        debt, last_s = entry
        dt = max(0.0, now_s - last_s)
        if dt == 0.0:
            return debt
        return debt * math.pow(0.5, dt / self.decay_half_life_s)

    def _add_vtc(self, bucket: tuple[str, str], delta_tokens: float, now_s: float) -> float:
        cur = self.get_decayed_vtc(bucket, now_s)
        updated = max(0.0, cur + delta_tokens)
        self._vtc_debt[bucket] = (updated, now_s)
        return updated

    def update_paid_telemetry(self, *, paid_active_slots: int, paid_p95_ttft_ms: float) -> tuple[str, ...]:
        """Apply strict paid priority + AIMD TTFT guard; yield order stops admission first, sheds youngest last."""
        self._paid_active_slots = max(0, paid_active_slots)
        if paid_p95_ttft_ms > self.paid_ttft_sla_ms:
            # Multiplicative decrease under paid TTFT pressure
            self._free_slot_cap = max(self.aimd_min_free_slots, self._free_slot_cap // 2)
        else:
            # Additive recovery up to 100% spare capacity when paid TTFT is healthy
            self._free_slot_cap = min(self.total_gpu_slots, self._free_slot_cap + 1)

        allowed = self.spare_slots()
        if len(self._active_free) <= allowed:
            return ()

        # Yield step 2: shed YOUNGEST active free streams first with polite 503 Retry-After
        excess = len(self._active_free) - allowed
        youngest_first = sorted(self._active_free.values(), key=lambda s: s.started_at_s, reverse=True)
        shed_ids: list[str] = []
        for st in youngest_first[:excess]:
            self._active_free.pop(st.request_id, None)
            shed_ids.append(st.request_id)
        return tuple(shed_ids)

    def select_next_batch(self, queued: list[FreeRequest], now_s: float) -> tuple[list[FreeRequest], list[FreeRequest]]:
        """Work-conserving VTC selection: fill 100% of available spare slots by lowest decayed VTC debt."""
        available = max(0, self.spare_slots() - len(self._active_free))
        if available == 0 or not queued:
            return [], list(queued)

        # Verified humans at equal debt break ties ahead of anonymous IP/ASN buckets
        tier_order = {"verified_account_id": 0, "ip_prefix_24_or_48": 1, "asn": 2}
        ranked = sorted(
            queued,
            key=lambda r: (
                round(self.get_decayed_vtc(r.bucket_key(), now_s), 4),
                tier_order.get(r.bucket_key()[0], 3),
                r.arrived_at_s,
            ),
        )
        admitted: list[FreeRequest] = []
        deferred: list[FreeRequest] = []
        for req in ranked:
            if len(admitted) < available:
                admitted.append(req)
                self._reserve_active(req, now_s)
            else:
                deferred.append(req)
        return admitted, deferred

    def admit_now(self, req: FreeRequest, now_s: float) -> SchedulerDecision:
        """Immediate admission check for a single incoming `alex-free` request."""
        if len(self._active_free) >= self.spare_slots():
            return SchedulerDecision(
                admitted=False,
                reason="stop_admitting_new_free",
                http_status=503,
                retry_after_s=5,
            )
        self._reserve_active(req, now_s)
        return SchedulerDecision(admitted=True, reason="admitted_work_conserving_vtc", http_status=200)

    def _reserve_active(self, req: FreeRequest, now_s: float) -> None:
        bucket = req.bucket_key()
        reserved = max(1, int(req.estimated_tokens))
        self._add_vtc(bucket, float(reserved), now_s)
        self._active_free[req.request_id] = ActiveFreeStream(
            request_id=req.request_id,
            bucket_key=bucket,
            reserved_tokens=reserved,
            started_at_s=now_s,
        )

    def complete_stream(self, request_id: str, *, actual_tokens: int, now_s: float) -> None:
        """True-up reserved tokens against actual completion tokens (`tokens_reserved_then_trued_up`)."""
        st = self._active_free.pop(request_id, None)
        if not st:
            return
        delta = float(max(0, actual_tokens) - st.reserved_tokens)
        if delta != 0.0:
            self._add_vtc(st.bucket_key, delta, now_s)
