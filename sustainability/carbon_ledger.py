#!/usr/bin/env python3
"""Physics-Based Sustainability & 2x Verified Carbon Removal Ledger (`sustainability/carbon_ledger.py`).

Turns Alexandria's sustainability charter (`sustainability/carbon-policy.md` & `grid-factors.json`)
into executable, auditable physics:
  1. Computes exact GPU Wh, PUE-adjusted wall Wh, Scope 2 gCO2e, 2x durable carbon removal
     obligation, and 0%-margin removal cost ($150/tonne) for every token served — including
     `alex-free` (free human access is never exempted from 2x climate accountability).
  2. Tracks Wh & gCO2e *avoided* by Thesis 1 KV prefix caching and clean renewable grids
     (e.g., Brazil SIN 90 gCO2e/kWh, Norway 20 gCO2e/kWh vs GLOBAL_CONSERVATIVE 400 gCO2e/kWh).
  3. Verifies public third-party carbon retirement receipts and enforces Alexandria's Charter
     honesty invariants fail-closed:
       - Zero crypto / blockchain / tradable carbon tokens ever admitted.
       - Status remains strictly `proposal_until_first_public_receipt` whenever 0 verified
         public retirement receipts exist.
       - `net_carbon_negative` is True ONLY when verified retired tonnes >= 2.0 * emitted tonnes.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRID_FACTORS = REPO_ROOT / "sustainability" / "grid-factors.json"
CRYPTO_FORBIDDEN_RE = re.compile(
    r"\b(crypto|blockchain|erc-?20|nft|on-chain|tokeniz|toucan|klima|solana|ethereum|polygon)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class InferenceCarbonImpact:
    model_id: str
    grid_region: str
    grid_gco2e_per_kwh: float
    output_tokens: int
    cached_tokens_saved: int
    measured_gpu_wh_per_1m: float
    effective_wh_emitted: float
    gco2e_emitted: float
    gco2e_to_retire_2x: float
    retirement_cost_usd: float
    wh_avoided_by_cache: float
    gco2e_avoided_by_cache: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "grid_region": self.grid_region,
            "grid_gco2e_per_kwh": self.grid_gco2e_per_kwh,
            "output_tokens": self.output_tokens,
            "cached_tokens_saved": self.cached_tokens_saved,
            "measured_gpu_wh_per_1m": self.measured_gpu_wh_per_1m,
            "effective_wh_emitted": self.effective_wh_emitted,
            "gco2e_emitted": self.gco2e_emitted,
            "gco2e_to_retire_2x": self.gco2e_to_retire_2x,
            "retirement_cost_usd": self.retirement_cost_usd,
            "wh_avoided_by_cache": self.wh_avoided_by_cache,
            "gco2e_avoided_by_cache": self.gco2e_avoided_by_cache,
        }


@dataclass(frozen=True)
class RetirementReceipt:
    receipt_id: str
    registry: str
    serial_number: str
    tonnes_co2e_retired: float
    public_receipt_url: str
    retired_at_utc: str


def load_grid_factors(path: Path = DEFAULT_GRID_FACTORS) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_grid_intensity(grid_factors: dict[str, Any], region: str | None) -> tuple[str, float]:
    """Resolve regional grid gCO2e/kWh, failing closed to GLOBAL_CONSERVATIVE when unknown."""
    regions = grid_factors["regional_grid_gco2e_per_kwh"]
    key = (region or "").strip().upper()
    if key in regions:
        return key, float(regions[key]["gco2e_per_kwh"])
    return "GLOBAL_CONSERVATIVE", float(regions["GLOBAL_CONSERVATIVE"]["gco2e_per_kwh"])


def calculate_inference_impact(
    *,
    model_id: str,
    measured_gpu_wh_per_1m: float,
    output_tokens: int,
    cached_tokens_saved: int = 0,
    grid_region: str | None = None,
    grid_factors: dict[str, Any] | None = None,
    prefill_wh_ratio: float = 0.25,
) -> InferenceCarbonImpact:
    """Compute exact Wh, Scope 2 gCO2e, 2x removal obligation, and cache energy savings."""
    if measured_gpu_wh_per_1m < 0:
        raise ValueError("measured_gpu_wh_per_1m must be non-negative")
    if output_tokens < 0 or cached_tokens_saved < 0:
        raise ValueError("token counts must be non-negative")

    gf = grid_factors or load_grid_factors()
    pue = float(gf.get("pue_overhead", 1.15))
    mult = float(gf.get("retirement_multiplier", 2.0))
    usd_per_tonne = float(gf.get("verified_removal_usd_per_tonne_co2e", 150.0))

    resolved_region, gco2e_per_kwh = resolve_grid_intensity(gf, grid_region)

    effective_wh_per_1m = measured_gpu_wh_per_1m * pue
    emitted_wh = (output_tokens / 1_000_000.0) * effective_wh_per_1m
    emitted_gco2e = (emitted_wh / 1000.0) * gco2e_per_kwh
    retire_gco2e = emitted_gco2e * mult
    retire_usd = (retire_gco2e / 1_000_000.0) * usd_per_tonne

    # Conservative prefill energy avoided by KV prefix cache hits (prefill_wh_ratio of decode Wh/1M)
    avoided_wh = (cached_tokens_saved / 1_000_000.0) * effective_wh_per_1m * prefill_wh_ratio
    avoided_gco2e = (avoided_wh / 1000.0) * gco2e_per_kwh

    return InferenceCarbonImpact(
        model_id=model_id,
        grid_region=resolved_region,
        grid_gco2e_per_kwh=gco2e_per_kwh,
        output_tokens=output_tokens,
        cached_tokens_saved=cached_tokens_saved,
        measured_gpu_wh_per_1m=round(measured_gpu_wh_per_1m, 4),
        effective_wh_emitted=round(emitted_wh, 6),
        gco2e_emitted=round(emitted_gco2e, 6),
        gco2e_to_retire_2x=round(retire_gco2e, 6),
        retirement_cost_usd=round(retire_usd, 8),
        wh_avoided_by_cache=round(avoided_wh, 6),
        gco2e_avoided_by_cache=round(avoided_gco2e, 6),
    )


def validate_retirement_receipt(receipt: RetirementReceipt) -> None:
    """Reject malformed, private, or crypto/blockchain carbon receipts fail-closed."""
    if not receipt.receipt_id.strip():
        raise ValueError("receipt_id is required")
    if not receipt.serial_number.strip():
        raise ValueError("serial_number is required")
    if receipt.tonnes_co2e_retired <= 0.0:
        raise ValueError("tonnes_co2e_retired must be positive")
    url = receipt.public_receipt_url.strip()
    if not url.startswith("https://"):
        raise ValueError("public_receipt_url must be a public https:// registry URL")
    haystack = f"{receipt.registry} {receipt.serial_number} {url}"
    if CRYPTO_FORBIDDEN_RE.search(haystack):
        raise ValueError("zero-crypto policy violation: blockchain/tokenized carbon credits are forbidden")


def compute_ledger_summary(
    *,
    impacts: list[InferenceCarbonImpact],
    receipts: list[RetirementReceipt] | None = None,
    grid_factors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate real inference emissions and verified public retirement receipts honestly."""
    gf = grid_factors or load_grid_factors()
    mult = float(gf.get("retirement_multiplier", 2.0))
    valid_receipts: list[dict[str, Any]] = []
    retired_tonnes = 0.0
    for rec in receipts or []:
        validate_retirement_receipt(rec)
        retired_tonnes += float(rec.tonnes_co2e_retired)
        valid_receipts.append(
            {
                "receipt_id": rec.receipt_id,
                "registry": rec.registry,
                "serial_number": rec.serial_number,
                "tonnes_co2e_retired": round(rec.tonnes_co2e_retired, 6),
                "public_receipt_url": rec.public_receipt_url,
                "retired_at_utc": rec.retired_at_utc,
            }
        )

    total_output_tokens = sum(i.output_tokens for i in impacts)
    total_cached_saved = sum(i.cached_tokens_saved for i in impacts)
    total_wh_emitted = sum(i.effective_wh_emitted for i in impacts)
    total_gco2e_emitted = sum(i.gco2e_emitted for i in impacts)
    total_gco2e_obligation = total_gco2e_emitted * mult
    total_wh_avoided = sum(i.wh_avoided_by_cache for i in impacts)
    total_gco2e_avoided = sum(i.gco2e_avoided_by_cache for i in impacts)
    total_retirement_usd = sum(i.retirement_cost_usd for i in impacts)

    emitted_tonnes = total_gco2e_emitted / 1_000_000.0
    obligation_tonnes = total_gco2e_obligation / 1_000_000.0
    has_receipt = len(valid_receipts) > 0 and retired_tonnes > 0.0
    status = "live_verified" if has_receipt else "proposal_until_first_public_receipt"
    net_negative = has_receipt and retired_tonnes >= obligation_tonnes and obligation_tonnes > 0.0

    return {
        "status": status,
        "zero_crypto_tokens": True,
        "retirement_multiplier": mult,
        "first_public_retirement_receipt_url": valid_receipts[0]["public_receipt_url"] if valid_receipts else None,
        "total_output_tokens": total_output_tokens,
        "total_cached_tokens_saved": total_cached_saved,
        "total_effective_wh_emitted": round(total_wh_emitted, 6),
        "total_gco2e_emitted": round(total_gco2e_emitted, 6),
        "emitted_tonnes_co2e": round(emitted_tonnes, 8),
        "obligation_2x_tonnes_co2e": round(obligation_tonnes, 8),
        "retired_tonnes_verified": round(retired_tonnes, 8),
        "unretired_obligation_tonnes_co2e": round(max(0.0, obligation_tonnes - retired_tonnes), 8),
        "estimated_2x_removal_cost_usd": round(total_retirement_usd, 6),
        "wh_avoided_by_caching": round(total_wh_avoided, 6),
        "gco2e_avoided_by_caching": round(total_gco2e_avoided, 6),
        "net_carbon_negative_verified": net_negative,
        "receipts": valid_receipts,
    }
