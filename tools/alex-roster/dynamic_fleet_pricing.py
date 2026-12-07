#!/usr/bin/env python3
"""Deterministic Dynamic Fleet-Cost Pricing Engine for Alexandria / Arca.

Eliminates manual daily price edits as engines get faster, spot GPUs get cheaper, or
community contributors add $0/h rent nodes:

1. Capacity-weighted real fleet floor per pool:
     raw_in_$/1M  = sum(effective_hourly_usd) / sum(measured_prefill_Mtok/hr)
     raw_out_$/1M = sum(effective_hourly_usd) / sum(measured_decode_Mtok/hr)
   Owned & contributor GPUs contribute electricity-only cost (avg_watts * PUE / 1000 * kWh_rate).
2. Asymmetric fair-governance ratchet:
   - Optimization drops (>= drop_trigger_pct) apply IMMEDIATELY.
   - Temporary spot-price spikes are smoothed via EMA and bounded by a hard ceiling.
3. Pure integer pico-USD outputs + deterministic `price_version` + per-rail checkout tax/IOF
   itemization (e.g., 6.38% Brazil IOF on international cards, 0% on PIX) so taxes are never
   silently baked into token list prices.

Zero external dependencies (Python 3.10+ stdlib only).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

PICO_PER_USD = 10**12
BRAZIL_INTL_CARD_IOF_RATE = 0.0638

PAYMENT_RAIL_IOF_RATES: dict[str, float] = {
    "pix_br": 0.0,
    "us_ach": 0.0,
    "sepa_wire": 0.0,
    "credit_card_domestic": 0.0,
    "credit_card_intl_br": BRAZIL_INTL_CARD_IOF_RATE,
}


class FleetPricingError(ValueError):
    """Raised when fleet telemetry inputs violate safety or honesty bounds."""


@dataclass(frozen=True)
class ActiveFleetNode:
    node_id: str
    pool: str
    ownership: str  # rented_cloud | owned_self_hosted | community_contributor
    gpu_sku: str
    hourly_rent_usd: float
    avg_watts: float
    measured_prefill_tps: float
    measured_decode_tps: float
    kwh_rate_usd: float = 0.15
    pue_overhead: float = 1.15
    healthy: bool = True

    def effective_hourly_usd(self) -> float:
        if self.hourly_rent_usd < 0 or self.avg_watts < 0 or self.kwh_rate_usd < 0:
            raise FleetPricingError(f"Negative cost or power telemetry on node {self.node_id!r}")
        if self.ownership == "rented_cloud":
            return float(self.hourly_rent_usd)
        if self.ownership in ("owned_self_hosted", "community_contributor"):
            power_usd_hr = (self.avg_watts * self.pue_overhead / 1000.0) * self.kwh_rate_usd
            return float(self.hourly_rent_usd) + power_usd_hr
        raise FleetPricingError(f"Unsupported ownership class {self.ownership!r} on node {self.node_id!r}")


@dataclass(frozen=True)
class DynamicRatchetPolicy:
    global_margin_rate: float = 0.0  # 0% launch at-cost; steady-state cap 0.15
    target_utilization: float = 1.0  # 1.0 during at-cost launch
    cache_read_discount_ratio: float = 0.10
    drop_trigger_pct: float = 0.02  # apply drops >= 2% immediately
    spike_ema_alpha: float = 0.15  # smooth upward spot blips
    max_ceiling_input_usd_per_1m: float = 0.12
    max_ceiling_output_usd_per_1m: float = 0.45
    min_floor_usd_per_1m: float = 0.001  # guard against divide-by-zero / negative noise


@dataclass(frozen=True)
class PoolLivePricing:
    pool: str
    active_nodes: int
    contributor_nodes: int
    total_hourly_usd: float
    aggregate_prefill_tps: float
    aggregate_decode_tps: float
    wh_per_1m_in: float
    wh_per_1m_out: float
    raw_input_usd_per_1m: float
    raw_output_usd_per_1m: float
    input_pico_usd_per_token: int
    cache_read_pico_usd_per_token: int
    output_pico_usd_per_token: int
    blended_3_to_1_usd_per_1m: float
    ratchet_action: str  # cold_init | drop_immediate | hold_deadband | spike_smoothed | ceiling_clamped
    price_version: str

    @property
    def input_usd_per_1m(self) -> float:
        return self.input_pico_usd_per_token * 1e-6

    @property
    def cache_read_usd_per_1m(self) -> float:
        return self.cache_read_pico_usd_per_token * 1e-6

    @property
    def output_usd_per_1m(self) -> float:
        return self.output_pico_usd_per_token * 1e-6


def _to_pico_per_token(usd_per_1m: float) -> int:
    if not math.isfinite(usd_per_1m) or usd_per_1m < 0:
        raise FleetPricingError(f"Invalid usd_per_1m value: {usd_per_1m}")
    return int(round(usd_per_1m * 1_000_000.0))


def apply_asymmetric_ratchet(
    *,
    observed_raw_usd_per_1m: float,
    previous_published_usd_per_1m: float | None,
    ceiling_usd_per_1m: float,
    policy: DynamicRatchetPolicy,
) -> tuple[float, str]:
    """Apply asymmetric fair governance: immediate drops on efficiency gains, smoothed & capped spikes."""
    if not (0.0 < policy.target_utilization <= 1.0):
        raise FleetPricingError(f"target_utilization out of bounds: {policy.target_utilization}")
    if not (0.0 <= policy.global_margin_rate <= 0.15):
        raise FleetPricingError(
            f"global_margin_rate {policy.global_margin_rate} exceeds Open Books 15% cap"
        )

    target = (observed_raw_usd_per_1m / policy.target_utilization) * (1.0 + policy.global_margin_rate)
    target = max(policy.min_floor_usd_per_1m, target)

    if previous_published_usd_per_1m is None:
        if target > ceiling_usd_per_1m:
            return ceiling_usd_per_1m, "ceiling_clamped"
        return target, "cold_init"

    prev = max(policy.min_floor_usd_per_1m, float(previous_published_usd_per_1m))
    if target < prev:
        rel_drop = (prev - target) / prev
        if rel_drop >= policy.drop_trigger_pct:
            return target, "drop_immediate"
        return prev, "hold_deadband"

    if target > prev:
        smoothed = policy.spike_ema_alpha * target + (1.0 - policy.spike_ema_alpha) * prev
        if smoothed >= ceiling_usd_per_1m:
            return ceiling_usd_per_1m, "ceiling_clamped"
        rel_rise = (smoothed - prev) / prev
        if rel_rise < policy.drop_trigger_pct:
            return prev, "hold_deadband"
        return smoothed, "spike_smoothed"

    return prev, "hold_deadband"


def compute_pool_live_pricing(
    pool: str,
    nodes: Iterable[ActiveFleetNode],
    *,
    previous_input_usd_per_1m: float | None = None,
    previous_output_usd_per_1m: float | None = None,
    policy: DynamicRatchetPolicy | None = None,
    snapshot_date: str = "2026-12-07",
) -> PoolLivePricing:
    """Compute capacity-weighted live pricing for one Arca inference pool."""
    pol = policy or DynamicRatchetPolicy()
    healthy = [
        n
        for n in nodes
        if n.pool == pool and n.healthy and n.measured_prefill_tps > 0 and n.measured_decode_tps > 0
    ]
    if not healthy:
        raise FleetPricingError(f"No healthy active nodes available for pool {pool!r}")

    total_hourly_usd = sum(n.effective_hourly_usd() for n in healthy)
    agg_prefill_tps = sum(n.measured_prefill_tps for n in healthy)
    agg_decode_tps = sum(n.measured_decode_tps for n in healthy)
    total_watts = sum(n.avg_watts for n in healthy)
    contributor_nodes = sum(1 for n in healthy if n.ownership in ("owned_self_hosted", "community_contributor"))

    mtok_in_hr = agg_prefill_tps * 3600.0 / 1_000_000.0
    mtok_out_hr = agg_decode_tps * 3600.0 / 1_000_000.0

    raw_in = total_hourly_usd / mtok_in_hr
    raw_out = total_hourly_usd / mtok_out_hr
    wh_in = total_watts / mtok_in_hr
    wh_out = total_watts / mtok_out_hr

    pub_in, act_in = apply_asymmetric_ratchet(
        observed_raw_usd_per_1m=raw_in,
        previous_published_usd_per_1m=previous_input_usd_per_1m,
        ceiling_usd_per_1m=pol.max_ceiling_input_usd_per_1m,
        policy=pol,
    )
    pub_out, act_out = apply_asymmetric_ratchet(
        observed_raw_usd_per_1m=raw_out,
        previous_published_usd_per_1m=previous_output_usd_per_1m,
        ceiling_usd_per_1m=pol.max_ceiling_output_usd_per_1m,
        policy=pol,
    )

    in_pico = _to_pico_per_token(pub_in)
    cache_pico = _to_pico_per_token(pub_in * pol.cache_read_discount_ratio)
    out_pico = _to_pico_per_token(pub_out)
    blended = round((3.0 * (in_pico * 1e-6) + (out_pico * 1e-6)) / 4.0, 4)

    action = act_out if act_out != "hold_deadband" else act_in
    ver_payload = json.dumps(
        {
            "pool": pool,
            "in_pico": in_pico,
            "cache_pico": cache_pico,
            "out_pico": out_pico,
            "margin": pol.global_margin_rate,
        },
        sort_keys=True,
    )
    price_version = f"alex-live-{snapshot_date}-{hashlib.sha256(ver_payload.encode()).hexdigest()[:10]}"

    return PoolLivePricing(
        pool=pool,
        active_nodes=len(healthy),
        contributor_nodes=contributor_nodes,
        total_hourly_usd=round(total_hourly_usd, 4),
        aggregate_prefill_tps=round(agg_prefill_tps, 1),
        aggregate_decode_tps=round(agg_decode_tps, 1),
        wh_per_1m_in=round(wh_in, 2),
        wh_per_1m_out=round(wh_out, 2),
        raw_input_usd_per_1m=round(raw_in, 6),
        raw_output_usd_per_1m=round(raw_out, 6),
        input_pico_usd_per_token=in_pico,
        cache_read_pico_usd_per_token=cache_pico,
        output_pico_usd_per_token=out_pico,
        blended_3_to_1_usd_per_1m=blended,
        ratchet_action=action,
        price_version=price_version,
    )


def compute_checkout_total(
    subtotal_usd: float,
    *,
    payment_rail: str = "pix_br",
    local_tax_rate: float = 0.0,
) -> dict[str, Any]:
    """Itemize payment-rail fees (e.g., Brazil 6.38% IOF on international cards) transparently at checkout."""
    if subtotal_usd < 0 or not math.isfinite(subtotal_usd):
        raise FleetPricingError(f"Invalid subtotal_usd: {subtotal_usd}")
    if payment_rail not in PAYMENT_RAIL_IOF_RATES:
        raise FleetPricingError(
            f"Unsupported payment_rail {payment_rail!r}; choose from {sorted(PAYMENT_RAIL_IOF_RATES)}"
        )
    if not (0.0 <= local_tax_rate < 0.90):
        raise FleetPricingError(f"local_tax_rate out of bounds: {local_tax_rate}")

    iof_rate = PAYMENT_RAIL_IOF_RATES[payment_rail]
    iof_usd = round(subtotal_usd * iof_rate, 6)
    local_tax_usd = round(subtotal_usd * local_tax_rate, 6)
    total_usd = round(subtotal_usd + iof_usd + local_tax_usd, 6)

    disclosure = (
        f"Includes {iof_rate * 100:.2f}% Brazil IOF for international credit card rail (itemized at checkout, 0% on PIX)."
        if iof_rate > 0
        else "0% international card IOF on this payment rail; token list price is pure at-cost compute."
    )
    return {
        "payment_rail": payment_rail,
        "subtotal_usd": round(subtotal_usd, 6),
        "iof_rate": iof_rate,
        "iof_usd": iof_usd,
        "local_tax_rate": local_tax_rate,
        "local_tax_usd": local_tax_usd,
        "total_usd": total_usd,
        "disclosure": disclosure,
    }


def build_live_pricing_feed(
    pools: Iterable[PoolLivePricing],
    *,
    policy: DynamicRatchetPolicy | None = None,
    generated_at_utc: str = "2026-12-07T00:00:00Z",
) -> dict[str, Any]:
    """Build the canonical `/v1/open/pricing` JSON payload consumed by LiteLLM and automagik.si."""
    pol = policy or DynamicRatchetPolicy()
    pool_list = list(pools)
    return {
        "schema_version": "1.0",
        "generated_at_utc": generated_at_utc,
        "pricing_phase": "launch_at_cost" if pol.global_margin_rate == 0.0 else "fair_economics",
        "global_margin_rate": pol.global_margin_rate,
        "steady_state_fair_margin_cap": 0.15,
        "tax_disclosure_mode": "itemized_at_checkout",
        "brazil_international_card_iof_rate": BRAZIL_INTL_CARD_IOF_RATE,
        "pools": [
            {
                **asdict(p),
                "input_usd_per_1m": round(p.input_usd_per_1m, 6),
                "cache_read_usd_per_1m": round(p.cache_read_usd_per_1m, 6),
                "output_usd_per_1m": round(p.output_usd_per_1m, 6),
            }
            for p in pool_list
        ],
    }
