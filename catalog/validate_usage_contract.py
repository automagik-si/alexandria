#!/usr/bin/env python3
"""Fail-closed validator for the RFC-0018 `GET /v1/alex/me/usage` contract (`alex.usage.v1`).

Enforces both structural schema conformance (matching `catalog/schemas/alex-usage-v1.schema.json`)
and all RFC-0018 financial, privacy, energy, GHG Protocol, and safe-assistant hard invariants:
  - Strict integer minor-unit money fields (rejects floats, bools, and negatives)
  - Non-negative decimal integer string `spending.used_pico_usd` (`^(0|[1-9][0-9]*)$`)
  - Exact cap reconciliation: `remaining_minor == max(0, monthly_cap_minor - used_minor - reserved_inflight_minor)`
  - Exact cost breakdown reconciliation: `sum(parts) == cost_breakdown_minor.total_minor == spending.used_minor`
  - Orthogonal privacy non-downgrade: `privacy_lane == "private"` forbids `commons.lane_enabled == true`,
    and `execution_boundary == "arca_isolated_pod"` requires `privacy_lane == "private"`
  - Unified omni-modal access: `plan.modality_access == "multimodal_auto"`
  - Self-balancing Commons Dividend cap: `estimated_dividend_credit_minor <= spending.used_minor // 2`
  - Energy provenance sum: `abs(energy_wh.total - (measured + allocated + estimated)) <= 1e-6`
  - GHG Protocol honesty: `retirement_status == "target_only_no_retirement_receipt"` requires
    `retired_gco2e == 0`, `retirement_receipt_url is None`, and `carbon_removal_minor == 0`
  - Zero-write LLM assistant: `assistant_capabilities.direct_mutation_permitted` MUST be `false`,
    `conversational_yes_permitted` MUST be `false`, `confirmation_mechanism` MUST be
    `"trusted_ui_single_use_hmac_token"`, and `fail_closed_http_status` MUST be `503`

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_PATH = REPO_ROOT / "catalog" / "schemas" / "alex-usage-v1.schema.json"
DEFAULT_FIXTURE_PATH = REPO_ROOT / "catalog" / "fixtures" / "alex-usage-v1.sample.json"

SCHEMA_VERSION = "alex.usage.v1"
EXPECTED_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

RFC3339_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
PERIOD_ID_RE = re.compile(r"^\d{4}-\d{2}$")
ACCOUNT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
NON_NEG_INT_STR_RE = re.compile(r"^(0|[1-9][0-9]*)$")
PRICE_VERSION_RE = re.compile(r"^alex-price-\d{4}-\d{2}-\d{2}-[0-9a-f]{10}$")
GRID_REGION_RE = re.compile(r"^[A-Z0-9_]{2,32}$")
HTTPS_URL_RE = re.compile(r"^https://[^\s]+$")

CONTRACT_STATUSES = frozenset({"proposal_contract", "shadow_metering", "live_billing"})
BILLING_MODES = frozenset({"capped_metered", "prepaid_wallet", "spare_capacity_only"})
SCHEDULING_MODES = frozenset({"paid_priority", "spare_capacity", "paused"})
PRIVACY_LANES = frozenset({"private", "commons_opt_in"})
EXECUTION_BOUNDARIES = frozenset({"hosted_shared", "arca_isolated_pod"})
CAP_EXHAUSTION_POLICIES = frozenset(
    {
        "pause_paid_never_downgrade_privacy",
        "yield_to_spare_capacity_keep_privacy_lane",
    }
)
DIVIDEND_STATUSES = frozenset({"not_enrolled", "enrolled_zero_surplus", "enrolled_accruing"})
RETIREMENT_STATUSES = frozenset(
    {
        "target_only_no_retirement_receipt",
        "verified_retirement_receipt_published",
    }
)

ROOT_KEYS = frozenset(
    {
        "schema_version",
        "contract_status",
        "generated_at_utc",
        "account",
        "period",
        "plan",
        "spending",
        "cost_breakdown_minor",
        "tokens",
        "commons",
        "sustainability",
        "assistant_capabilities",
    }
)
ACCOUNT_KEYS = frozenset({"account_id", "state_version"})
PERIOD_KEYS = frozenset({"period_id", "start_utc", "end_utc"})
PLAN_KEYS = frozenset(
    {
        "billing_mode",
        "scheduling",
        "privacy_lane",
        "execution_boundary",
        "cap_exhaustion_policy",
        "modality_access",
    }
)
SPENDING_KEYS = frozenset(
    {
        "currency",
        "minor_unit_exponent",
        "monthly_cap_minor",
        "settlement_threshold_minor",
        "used_minor",
        "reserved_inflight_minor",
        "remaining_minor",
        "used_pico_usd",
        "prepaid_balance_minor",
        "commons_credit_balance_minor",
        "disputed_hold_minor",
        "price_version",
    }
)
BREAKDOWN_PART_KEYS = (
    "compute_minor",
    "infrastructure_reserve_minor",
    "commons_slice_minor",
    "carbon_removal_minor",
    "payment_fees_minor",
    "taxes_minor",
)
BREAKDOWN_KEYS = frozenset((*BREAKDOWN_PART_KEYS, "total_minor"))
TOKEN_KEYS = frozenset(
    {"input_tokens", "cache_read_tokens", "output_tokens", "multimodal_requests"}
)
COMMONS_KEYS = frozenset(
    {
        "lane_enabled",
        "text_reviewed_only",
        "consent_version",
        "dividend_status",
        "verified_usefulness_units",
        "estimated_dividend_credit_minor",
        "tombstones_active",
    }
)
SUSTAINABILITY_KEYS = frozenset(
    {
        "grid_region",
        "pue_overhead",
        "energy_wh",
        "operating_emissions_gco2e",
        "target_removal_multiplier",
        "target_removal_gco2e",
        "retirement_status",
        "retired_gco2e",
        "retirement_receipt_url",
    }
)
ENERGY_WH_KEYS = frozenset({"measured", "allocated", "estimated", "total"})
ASSISTANT_KEYS = frozenset(
    {
        "read_usage_permitted",
        "propose_actions_permitted",
        "direct_mutation_permitted",
        "confirmation_mechanism",
        "conversational_yes_permitted",
        "fail_closed_http_status",
    }
)

ENERGY_EPSILON = 1e-6


class UsageContractError(ValueError):
    """Raised when an `alex.usage.v1` schema or payload violates any hard invariant."""


def _reject_json_constant(constant: str) -> Any:
    raise UsageContractError(f"Non-standard JSON numeric constant is forbidden: {constant}")


def load_strict_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError as exc:
        raise UsageContractError(f"Invalid JSON in {path}: {exc}") from exc


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _check_exact_keys(
    obj: Any, expected: frozenset[str], path: str, errors: list[str]
) -> Mapping[str, Any] | None:
    if not isinstance(obj, Mapping):
        errors.append(f"{path}: expected object, got {type(obj).__name__}")
        return None
    actual = set(obj.keys())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing:
        errors.append(f"{path}: missing required keys {missing}")
    if extra:
        errors.append(f"{path}: unexpected extra keys {extra} (additionalProperties=false)")
    return obj


def _parse_rfc3339_utc(value: Any, path: str, errors: list[str]) -> datetime | None:
    if not isinstance(value, str) or not RFC3339_UTC_RE.match(value):
        errors.append(f"{path}: must be RFC3339 UTC timestamp ending in 'Z', got {value!r}")
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        errors.append(f"{path}: invalid calendar timestamp {value!r} ({exc})")
        return None


def _require_non_neg_int(obj: Mapping[str, Any], key: str, prefix: str, errors: list[str]) -> int | None:
    if key not in obj:
        return None
    val = obj[key]
    if not _is_strict_int(val) or val < 0:
        errors.append(f"{prefix}.{key}: must be a non-negative integer, got {val!r}")
        return None
    return val


def _require_non_neg_number(obj: Mapping[str, Any], key: str, prefix: str, errors: list[str]) -> float | None:
    if key not in obj:
        return None
    val = obj[key]
    if not _is_finite_number(val) or float(val) < 0.0:
        errors.append(f"{prefix}.{key}: must be a finite non-negative number, got {val!r}")
        return None
    return float(val)


def validate_schema_document(schema: Any) -> list[str]:
    """Validate that `alex-usage-v1.schema.json` matches Draft 2020-12 and fail-closed settings."""
    errors: list[str] = []
    if not isinstance(schema, Mapping):
        return ["schema root must be a JSON object"]

    if schema.get("$schema") != EXPECTED_JSON_SCHEMA_DRAFT:
        errors.append(
            f"$schema must be {EXPECTED_JSON_SCHEMA_DRAFT!r}, got {schema.get('$schema')!r}"
        )
    if not isinstance(schema.get("$id"), str) or not schema["$id"].startswith("https://"):
        errors.append("$id must be a valid https:// URI")
    if schema.get("type") != "object":
        errors.append("root schema type must be 'object'")
    if schema.get("additionalProperties") is not False:
        errors.append("root schema must set additionalProperties=false")

    required = set(schema.get("required") or [])
    if required != ROOT_KEYS:
        errors.append(f"root required keys mismatch: expected {sorted(ROOT_KEYS)}, got {sorted(required)}")

    props = schema.get("properties")
    if not isinstance(props, Mapping):
        errors.append("root schema missing 'properties' mapping")
        return errors

    if (props.get("schema_version") or {}).get("const") != SCHEMA_VERSION:
        errors.append(f"properties.schema_version.const must be {SCHEMA_VERSION!r}")

    nested_expected: dict[str, frozenset[str]] = {
        "account": ACCOUNT_KEYS,
        "period": PERIOD_KEYS,
        "plan": PLAN_KEYS,
        "spending": SPENDING_KEYS,
        "cost_breakdown_minor": BREAKDOWN_KEYS,
        "tokens": TOKEN_KEYS,
        "commons": COMMONS_KEYS,
        "sustainability": SUSTAINABILITY_KEYS,
        "assistant_capabilities": ASSISTANT_KEYS,
    }
    for section, keys in nested_expected.items():
        sub = props.get(section)
        if not isinstance(sub, Mapping):
            errors.append(f"properties.{section} missing object schema")
            continue
        if sub.get("additionalProperties") is not False:
            errors.append(f"properties.{section} must set additionalProperties=false")
        if set(sub.get("required") or []) != keys:
            errors.append(f"properties.{section}.required mismatch")

    sust_props = (props.get("sustainability") or {}).get("properties") or {}
    energy_schema = sust_props.get("energy_wh")
    if not isinstance(energy_schema, Mapping) or energy_schema.get("additionalProperties") is not False:
        errors.append("properties.sustainability.properties.energy_wh must set additionalProperties=false")
    elif set(energy_schema.get("required") or []) != ENERGY_WH_KEYS:
        errors.append("properties.sustainability.properties.energy_wh.required mismatch")

    assistant_props = (props.get("assistant_capabilities") or {}).get("properties") or {}
    if (assistant_props.get("direct_mutation_permitted") or {}).get("const") is not False:
        errors.append("assistant_capabilities.direct_mutation_permitted must enforce const=false")
    if (assistant_props.get("conversational_yes_permitted") or {}).get("const") is not False:
        errors.append("assistant_capabilities.conversational_yes_permitted must enforce const=false")

    return errors


def validate_usage_payload(payload: Any) -> list[str]:
    """Validate an `alex.usage.v1` payload and return a list of all violation strings."""
    errors: list[str] = []
    root = _check_exact_keys(payload, ROOT_KEYS, "root", errors)
    if root is None:
        return errors

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"root.schema_version: must be {SCHEMA_VERSION!r}, got {root.get('schema_version')!r}")

    if root.get("contract_status") not in CONTRACT_STATUSES:
        errors.append(
            f"root.contract_status: must be one of {sorted(CONTRACT_STATUSES)}, got {root.get('contract_status')!r}"
        )

    _parse_rfc3339_utc(root.get("generated_at_utc"), "root.generated_at_utc", errors)

    # 1. account
    account = _check_exact_keys(root.get("account"), ACCOUNT_KEYS, "account", errors)
    if account is not None:
        acct_id = account.get("account_id")
        if not isinstance(acct_id, str) or not ACCOUNT_ID_RE.match(acct_id):
            errors.append(f"account.account_id: invalid identifier {acct_id!r}")
        _require_non_neg_int(account, "state_version", "account", errors)

    # 2. period
    period = _check_exact_keys(root.get("period"), PERIOD_KEYS, "period", errors)
    if period is not None:
        pid = period.get("period_id")
        if not isinstance(pid, str) or not PERIOD_ID_RE.match(pid):
            errors.append(f"period.period_id: must match YYYY-MM, got {pid!r}")
        else:
            month = int(pid.split("-", 1)[1])
            if not (1 <= month <= 12):
                errors.append(f"period.period_id: invalid month in {pid!r}")
        start_dt = _parse_rfc3339_utc(period.get("start_utc"), "period.start_utc", errors)
        end_dt = _parse_rfc3339_utc(period.get("end_utc"), "period.end_utc", errors)
        if start_dt is not None and end_dt is not None and start_dt >= end_dt:
            errors.append("period: start_utc must be strictly earlier than end_utc")

    # 3. plan (3 orthogonal dimensions + unified omni-modal invariant)
    plan = _check_exact_keys(root.get("plan"), PLAN_KEYS, "plan", errors)
    privacy_lane: str | None = None
    execution_boundary: str | None = None
    if plan is not None:
        if plan.get("billing_mode") not in BILLING_MODES:
            errors.append(f"plan.billing_mode: invalid value {plan.get('billing_mode')!r}")
        if plan.get("scheduling") not in SCHEDULING_MODES:
            errors.append(f"plan.scheduling: invalid value {plan.get('scheduling')!r}")
        if plan.get("privacy_lane") not in PRIVACY_LANES:
            errors.append(f"plan.privacy_lane: invalid value {plan.get('privacy_lane')!r}")
        else:
            privacy_lane = str(plan["privacy_lane"])
        if plan.get("execution_boundary") not in EXECUTION_BOUNDARIES:
            errors.append(
                f"plan.execution_boundary: invalid value {plan.get('execution_boundary')!r}"
            )
        else:
            execution_boundary = str(plan["execution_boundary"])
        if plan.get("cap_exhaustion_policy") not in CAP_EXHAUSTION_POLICIES:
            errors.append(
                f"plan.cap_exhaustion_policy: invalid value {plan.get('cap_exhaustion_policy')!r}"
            )
        if plan.get("modality_access") != "multimodal_auto":
            errors.append(
                f"plan.modality_access: unified omni-modal invariant requires 'multimodal_auto', got {plan.get('modality_access')!r}"
            )

    # 4. spending (strict integer money + pico-USD string + exact cap reconciliation)
    spending = _check_exact_keys(root.get("spending"), SPENDING_KEYS, "spending", errors)
    used_minor: int | None = None
    if spending is not None:
        currency = spending.get("currency")
        if not isinstance(currency, str) or not CURRENCY_RE.match(currency):
            errors.append(f"spending.currency: must be 3-letter uppercase ISO code, got {currency!r}")

        exp = spending.get("minor_unit_exponent")
        if not _is_strict_int(exp) or not (0 <= exp <= 6):
            errors.append(f"spending.minor_unit_exponent: must be integer in 0..6, got {exp!r}")

        monthly_cap = _require_non_neg_int(spending, "monthly_cap_minor", "spending", errors)
        _require_non_neg_int(spending, "settlement_threshold_minor", "spending", errors)
        used_minor = _require_non_neg_int(spending, "used_minor", "spending", errors)
        reserved_inflight = _require_non_neg_int(spending, "reserved_inflight_minor", "spending", errors)
        remaining_minor = _require_non_neg_int(spending, "remaining_minor", "spending", errors)
        _require_non_neg_int(spending, "prepaid_balance_minor", "spending", errors)
        _require_non_neg_int(spending, "commons_credit_balance_minor", "spending", errors)
        _require_non_neg_int(spending, "disputed_hold_minor", "spending", errors)

        pico = spending.get("used_pico_usd")
        if not isinstance(pico, str) or not NON_NEG_INT_STR_RE.match(pico):
            errors.append(
                f"spending.used_pico_usd: must be non-negative canonical decimal integer string, got {pico!r}"
            )

        pv = spending.get("price_version")
        if not isinstance(pv, str) or not PRICE_VERSION_RE.match(pv):
            errors.append(f"spending.price_version: invalid format {pv!r}")

        if (
            monthly_cap is not None
            and used_minor is not None
            and reserved_inflight is not None
            and remaining_minor is not None
        ):
            expected_remaining = max(0, monthly_cap - used_minor - reserved_inflight)
            if remaining_minor != expected_remaining:
                errors.append(
                    "spending.remaining_minor: cap reconciliation mismatch: "
                    f"got {remaining_minor}, expected max(0, {monthly_cap} - {used_minor} - {reserved_inflight}) = {expected_remaining}"
                )

    # 5. cost_breakdown_minor (exact integer parts sum == total_minor == spending.used_minor)
    breakdown = _check_exact_keys(
        root.get("cost_breakdown_minor"), BREAKDOWN_KEYS, "cost_breakdown_minor", errors
    )
    carbon_removal_minor: int | None = None
    if breakdown is not None:
        parts: list[int] = []
        for part_key in BREAKDOWN_PART_KEYS:
            val = _require_non_neg_int(breakdown, part_key, "cost_breakdown_minor", errors)
            if val is not None:
                parts.append(val)
            if part_key == "carbon_removal_minor":
                carbon_removal_minor = val
        total_minor = _require_non_neg_int(breakdown, "total_minor", "cost_breakdown_minor", errors)

        if len(parts) == len(BREAKDOWN_PART_KEYS) and total_minor is not None:
            parts_sum = sum(parts)
            if parts_sum != total_minor:
                errors.append(
                    f"cost_breakdown_minor: sum of parts ({parts_sum}) != total_minor ({total_minor})"
                )
        if total_minor is not None and used_minor is not None and total_minor != used_minor:
            errors.append(
                f"cost_breakdown_minor.total_minor ({total_minor}) != spending.used_minor ({used_minor})"
            )

    # 6. tokens
    tokens = _check_exact_keys(root.get("tokens"), TOKEN_KEYS, "tokens", errors)
    if tokens is not None:
        for k in sorted(TOKEN_KEYS):
            _require_non_neg_int(tokens, k, "tokens", errors)

    # 7. commons (privacy non-downgrade, Arca isolation, text-reviewed-only, 50% dividend cap)
    commons = _check_exact_keys(root.get("commons"), COMMONS_KEYS, "commons", errors)
    if commons is not None:
        lane_enabled = commons.get("lane_enabled")
        if not _is_strict_bool(lane_enabled):
            errors.append(f"commons.lane_enabled: must be boolean, got {lane_enabled!r}")
            lane_enabled = None

        if commons.get("text_reviewed_only") is not True:
            errors.append(
                f"commons.text_reviewed_only: Commons launch invariant requires true, got {commons.get('text_reviewed_only')!r}"
            )

        consent_ver = commons.get("consent_version")
        if consent_ver is not None and (not isinstance(consent_ver, str) or not consent_ver.strip()):
            errors.append(f"commons.consent_version: must be null or non-empty string, got {consent_ver!r}")

        div_status = commons.get("dividend_status")
        if div_status not in DIVIDEND_STATUSES:
            errors.append(f"commons.dividend_status: invalid value {div_status!r}")

        _require_non_neg_int(commons, "verified_usefulness_units", "commons", errors)
        est_credit = _require_non_neg_int(commons, "estimated_dividend_credit_minor", "commons", errors)
        _require_non_neg_int(commons, "tombstones_active", "commons", errors)

        if execution_boundary == "arca_isolated_pod":
            if privacy_lane != "private":
                errors.append(
                    "plan.execution_boundary='arca_isolated_pod' requires plan.privacy_lane='private'"
                )
            if lane_enabled is True:
                errors.append(
                    "plan.execution_boundary='arca_isolated_pod' forbids commons.lane_enabled=true"
                )

        if privacy_lane == "private":
            if lane_enabled is True:
                errors.append("plan.privacy_lane='private' forbids commons.lane_enabled=true")
            if consent_ver is not None:
                errors.append("plan.privacy_lane='private' requires commons.consent_version=null")
            if div_status != "not_enrolled":
                errors.append(
                    f"plan.privacy_lane='private' requires commons.dividend_status='not_enrolled', got {div_status!r}"
                )
            if est_credit is not None and est_credit != 0:
                errors.append(
                    f"plan.privacy_lane='private' requires commons.estimated_dividend_credit_minor=0, got {est_credit}"
                )
        elif privacy_lane == "commons_opt_in" and lane_enabled is True:
            if not isinstance(consent_ver, str) or not consent_ver.strip():
                errors.append(
                    "commons.lane_enabled=true requires a non-empty commons.consent_version"
                )
            if div_status == "not_enrolled":
                errors.append(
                    "commons.lane_enabled=true cannot have commons.dividend_status='not_enrolled'"
                )

        if lane_enabled is False and est_credit is not None and est_credit != 0:
            errors.append(
                f"commons.lane_enabled=false requires commons.estimated_dividend_credit_minor=0, got {est_credit}"
            )

        if est_credit is not None and used_minor is not None and est_credit > (used_minor // 2):
            errors.append(
                f"commons.estimated_dividend_credit_minor ({est_credit}) exceeds 50% cap of spending.used_minor ({used_minor // 2})"
            )

    # 8. sustainability (energy provenance sum + GHG Protocol claim discipline)
    sust = _check_exact_keys(root.get("sustainability"), SUSTAINABILITY_KEYS, "sustainability", errors)
    if sust is not None:
        region = sust.get("grid_region")
        if not isinstance(region, str) or not GRID_REGION_RE.match(region):
            errors.append(f"sustainability.grid_region: invalid region {region!r}")

        pue = sust.get("pue_overhead")
        if not _is_finite_number(pue) or float(pue) < 1.0:
            errors.append(f"sustainability.pue_overhead: must be finite number >= 1.0, got {pue!r}")

        energy = _check_exact_keys(sust.get("energy_wh"), ENERGY_WH_KEYS, "sustainability.energy_wh", errors)
        if energy is not None:
            e_measured = _require_non_neg_number(energy, "measured", "sustainability.energy_wh", errors)
            e_allocated = _require_non_neg_number(energy, "allocated", "sustainability.energy_wh", errors)
            e_estimated = _require_non_neg_number(energy, "estimated", "sustainability.energy_wh", errors)
            e_total = _require_non_neg_number(energy, "total", "sustainability.energy_wh", errors)
            if (
                e_measured is not None
                and e_allocated is not None
                and e_estimated is not None
                and e_total is not None
            ):
                expected_total = e_measured + e_allocated + e_estimated
                if abs(e_total - expected_total) > ENERGY_EPSILON:
                    errors.append(
                        f"sustainability.energy_wh.total ({e_total}) != measured + allocated + estimated ({expected_total}) within {ENERGY_EPSILON}"
                    )

        _require_non_neg_number(sust, "operating_emissions_gco2e", "sustainability", errors)
        _require_non_neg_number(sust, "target_removal_multiplier", "sustainability", errors)
        _require_non_neg_number(sust, "target_removal_gco2e", "sustainability", errors)
        retired = _require_non_neg_number(sust, "retired_gco2e", "sustainability", errors)

        ret_status = sust.get("retirement_status")
        receipt_url = sust.get("retirement_receipt_url")
        if ret_status not in RETIREMENT_STATUSES:
            errors.append(f"sustainability.retirement_status: invalid value {ret_status!r}")
        elif ret_status == "target_only_no_retirement_receipt":
            if retired is not None and retired != 0.0:
                errors.append(
                    f"sustainability: retirement_status='target_only_no_retirement_receipt' requires retired_gco2e == 0, got {retired}"
                )
            if receipt_url is not None:
                errors.append(
                    f"sustainability: retirement_status='target_only_no_retirement_receipt' requires retirement_receipt_url=null, got {receipt_url!r}"
                )
            if carbon_removal_minor is not None and carbon_removal_minor != 0:
                errors.append(
                    f"cost_breakdown_minor.carbon_removal_minor must be 0 when retirement_status='target_only_no_retirement_receipt', got {carbon_removal_minor}"
                )
        elif ret_status == "verified_retirement_receipt_published":
            if retired is not None and retired <= 0.0:
                errors.append(
                    f"sustainability: retirement_status='verified_retirement_receipt_published' requires retired_gco2e > 0, got {retired}"
                )
            if not isinstance(receipt_url, str) or not HTTPS_URL_RE.match(receipt_url):
                errors.append(
                    f"sustainability: retirement_status='verified_retirement_receipt_published' requires https:// retirement_receipt_url, got {receipt_url!r}"
                )

    # 9. assistant_capabilities (fail-closed zero LLM write authority)
    assistant = _check_exact_keys(
        root.get("assistant_capabilities"), ASSISTANT_KEYS, "assistant_capabilities", errors
    )
    if assistant is not None:
        if not _is_strict_bool(assistant.get("read_usage_permitted")):
            errors.append("assistant_capabilities.read_usage_permitted: must be boolean")
        if not _is_strict_bool(assistant.get("propose_actions_permitted")):
            errors.append("assistant_capabilities.propose_actions_permitted: must be boolean")
        if assistant.get("direct_mutation_permitted") is not False:
            errors.append(
                f"assistant_capabilities.direct_mutation_permitted: MUST be false (fail-closed zero LLM write authority), got {assistant.get('direct_mutation_permitted')!r}"
            )
        if assistant.get("conversational_yes_permitted") is not False:
            errors.append(
                f"assistant_capabilities.conversational_yes_permitted: MUST be false, got {assistant.get('conversational_yes_permitted')!r}"
            )
        if assistant.get("confirmation_mechanism") != "trusted_ui_single_use_hmac_token":
            errors.append(
                f"assistant_capabilities.confirmation_mechanism: must be 'trusted_ui_single_use_hmac_token', got {assistant.get('confirmation_mechanism')!r}"
            )
        status_code = assistant.get("fail_closed_http_status")
        if not _is_strict_int(status_code) or status_code != 503:
            errors.append(
                f"assistant_capabilities.fail_closed_http_status: must be integer 503, got {status_code!r}"
            )

    return errors


def assert_valid_usage_payload(payload: Any) -> None:
    errors = validate_usage_payload(payload)
    if errors:
        raise UsageContractError("alex.usage.v1 validation failed:\n  - " + "\n  - ".join(errors))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to alex-usage-v1.schema.json",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Validate schema and fixture/payload files and exit non-zero on any violation",
    )
    ap.add_argument(
        "payloads",
        nargs="*",
        type=Path,
        help="Payload JSON files to validate (defaults to catalog/fixtures/alex-usage-v1.sample.json)",
    )
    args = ap.parse_args(argv)

    targets = list(args.payloads) if args.payloads else [DEFAULT_FIXTURE_PATH]
    all_errors: list[str] = []

    try:
        schema_doc = load_strict_json(args.schema)
    except UsageContractError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    schema_errors = validate_schema_document(schema_doc)
    for err in schema_errors:
        all_errors.append(f"{args.schema}: {err}")

    for path in targets:
        try:
            payload = load_strict_json(path)
        except UsageContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_usage_payload(payload):
            all_errors.append(f"{path}: {err}")

    if all_errors:
        print(f"FAILED alex.usage.v1 validation ({len(all_errors)} errors):", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OK {args.schema} and {len(targets)} alex.usage.v1 payload(s) verified "
        f"(schema={SCHEMA_VERSION}, fail-closed invariants passed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
