#!/usr/bin/env python3
"""Fail-closed validator for the RFC-0018 `GET /v1/alex/me/usage` contract (`alex.usage.v1`).

Evaluates payloads against BOTH the loaded JSON Schema Draft 2020-12 file
(`catalog/schemas/alex-usage-v1.schema.json`, via a fail-closed stdlib recursive schema
evaluator supporting `type`, `const`, `enum`, `required`, `properties`, `additionalProperties`,
`minLength`, `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`,
`exclusiveMaximum`, `items`, `allOf`, and `if`/`then`/`else`) AND all RFC-0018 semantic,
financial, privacy, energy, GHG Protocol, and safe-assistant invariants:
  - Strict JSON parsing: rejects duplicate object keys and `NaN`/`Infinity`, parses floats as `Decimal`
  - Strict integer minor-unit money fields (rejects floats, bools, negatives, and hostile types)
  - Non-negative canonical decimal integer string `spending.used_pico_usd` (`\\A(0|[1-9][0-9]*)\\Z`)
  - Exact cap enforcement (zero overshoot): `used_minor + reserved_inflight_minor <= monthly_cap_minor`
    AND `remaining_minor == monthly_cap_minor - used_minor - reserved_inflight_minor`
  - Exact cost breakdown reconciliation: `sum(parts) == cost_breakdown_minor.total_minor == spending.used_minor`
  - Orthogonal privacy non-downgrade: `privacy_lane == "private"` forbids `commons.lane_enabled == true`,
    and `execution_boundary == "arca_isolated_pod"` requires `privacy_lane == "private"`
  - Unified omni-modal access: `plan.modality_access == "multimodal_auto"`
  - Self-balancing Commons Dividend: `lane_enabled == false`, `dividend_status == "enrolled_zero_surplus"`,
    or `verified_usefulness_units == 0` all require `estimated_dividend_credit_minor == 0`;
    and `estimated_dividend_credit_minor <= spending.used_minor // 2`
  - Exact `Decimal` energy & removal target reconciliation:
    `abs(energy_wh.total - (measured + allocated + estimated)) <= Decimal("1e-6")`,
    `target_removal_multiplier > 0`, and
    `abs(target_removal_gco2e - operating_emissions_gco2e * target_removal_multiplier) <= Decimal("1e-4")`
  - GHG Protocol honesty & strict public HTTPS receipt URL:
    `target_only_no_retirement_receipt` requires `retired_gco2e == 0`, `retirement_receipt_url is None`,
    and `carbon_removal_minor == 0`; `verified_retirement_receipt_published` requires `retired_gco2e > 0`
    and a valid public dotted-hostname `https://` URL (rejecting `https:///`, userinfo, IP literals, localhost)
  - Zero-write LLM assistant: `direct_mutation_permitted == false`, `conversational_yes_permitted == false`,
    `confirmation_mechanism == "trusted_ui_single_use_hmac_token"`, `fail_closed_http_status == 503`

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from decimal import Decimal, InvalidOperation
import ipaddress
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_PATH = REPO_ROOT / "catalog" / "schemas" / "alex-usage-v1.schema.json"
DEFAULT_FIXTURE_PATH = REPO_ROOT / "catalog" / "fixtures" / "alex-usage-v1.sample.json"

SCHEMA_VERSION = "alex.usage.v1"
EXPECTED_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

RFC3339_UTC_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\Z")
PERIOD_ID_RE = re.compile(r"\A\d{4}-\d{2}\Z")
ACCOUNT_ID_RE = re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\Z")
CURRENCY_RE = re.compile(r"\A[A-Z]{3}\Z")
NON_NEG_INT_STR_RE = re.compile(r"\A(0|[1-9][0-9]*)\Z")
PRICE_VERSION_RE = re.compile(r"\Aalex-price-\d{4}-\d{2}-\d{2}-[0-9a-f]{10}\Z")
GRID_REGION_RE = re.compile(r"\A[A-Z0-9_]{2,32}\Z")
HTTPS_URL_RE = re.compile(
    r"\Ahttps://[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+(?:/[^\s]*)?\Z"
)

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

SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "title",
        "description",
        "format",
        "type",
        "const",
        "enum",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "required",
        "properties",
        "additionalProperties",
        "items",
        "allOf",
        "if",
        "then",
        "else",
    }
)

ENERGY_EPSILON = Decimal("1e-6")
REMOVAL_EPSILON = Decimal("1e-4")
MAX_FINITE_DECIMAL = Decimal("1e100")
FORBIDDEN_HOST_SUFFIXES = (".localhost", ".local", ".internal")


class UsageContractError(ValueError):
    """Raised when an `alex.usage.v1` schema or payload violates any hard invariant."""


def _reject_json_constant(constant: str) -> Any:
    raise UsageContractError(f"Non-standard JSON numeric constant is forbidden: {constant}")


def _no_duplicate_keys_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise UsageContractError(f"Duplicate JSON object key is forbidden: {key!r}")
        obj[key] = value
    return obj


def loads_strict_json(raw: str, *, source: str = "<string>") -> Any:
    """Parse JSON fail-closed: reject duplicate keys & NaN/Infinity, preserve exact `Decimal` floats."""
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_float=Decimal,
            object_pairs_hook=_no_duplicate_keys_pairs_hook,
        )
    except json.JSONDecodeError as exc:
        raise UsageContractError(f"Invalid JSON in {source}: {exc}") from exc


def load_strict_json(path: Path) -> Any:
    return loads_strict_json(path.read_text(encoding="utf-8"), source=str(path))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _to_finite_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        if not value.is_finite() or abs(value) > MAX_FINITE_DECIMAL:
            return None
        return value
    if isinstance(value, int):
        try:
            d = Decimal(value)
        except (InvalidOperation, ValueError):
            return None
        if not d.is_finite() or abs(d) > MAX_FINITE_DECIMAL:
            return None
        return d
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        try:
            d = Decimal(str(value))
        except (InvalidOperation, ValueError):
            return None
        if not d.is_finite() or abs(d) > MAX_FINITE_DECIMAL:
            return None
        return d
    return None


def _json_value_equal(a: Any, b: Any) -> bool:
    """Type-aware JSON Schema equality: bools never equal numbers; numbers compare via exact Decimal."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    da = _to_finite_decimal(a)
    db = _to_finite_decimal(b)
    if da is not None and db is not None:
        return da == db
    if (da is None) != (db is None):
        return False
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_json_value_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_value_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _matches_schema_type(instance: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return instance is None
    if expected_type == "boolean":
        return _is_strict_bool(instance)
    if expected_type == "integer":
        return _is_strict_int(instance)
    if expected_type == "number":
        return _to_finite_decimal(instance) is not None
    if expected_type == "string":
        return isinstance(instance, str)
    if expected_type == "object":
        return isinstance(instance, Mapping)
    if expected_type == "array":
        return isinstance(instance, list)
    return False


def _match_schema_pattern(pattern: str, value: str) -> bool:
    """Match JSON Schema regex without Python's `$`-matches-trailing-newline pitfall."""
    if pattern.startswith("^") and pattern.endswith("$"):
        return re.fullmatch(pattern[1:-1], value) is not None
    if pattern.endswith("$") and value.endswith("\n"):
        return False
    return re.search(pattern, value) is not None


def _is_valid_public_https_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    if any(ord(c) < 0x20 or ord(c) == 0x7F or c.isspace() for c in value):
        return False
    if HTTPS_URL_RE.fullmatch(value) is None:
        return False
    parts = urlsplit(value)
    if parts.scheme != "https":
        return False
    if parts.username is not None or parts.password is not None:
        return False
    if parts.port is not None:
        return False
    host = parts.hostname
    if not host or "." not in host:
        return False
    lower_host = host.lower().rstrip(".")
    if lower_host == "localhost" or lower_host.endswith(FORBIDDEN_HOST_SUFFIXES):
        return False
    try:
        ipaddress.ip_address(lower_host)
        return False
    except ValueError:
        pass
    return True


def validate_against_schema(
    instance: Any, schema: Mapping[str, Any], path: str = "$"
) -> list[str]:
    """Fail-closed stdlib JSON Schema Draft 2020-12 evaluator covering all contract keywords."""
    if not isinstance(schema, Mapping):
        return [f"{path}: schema node must be an object"]

    errors: list[str] = []
    unknown_kw = sorted(set(schema.keys()) - SUPPORTED_SCHEMA_KEYWORDS)
    if unknown_kw:
        errors.append(f"{path}: unsupported JSON Schema keyword(s) {unknown_kw}")

    if "type" in schema:
        raw_types = schema["type"]
        allowed_types = [raw_types] if isinstance(raw_types, str) else list(raw_types)
        if not any(_matches_schema_type(instance, t) for t in allowed_types):
            errors.append(
                f"{path}: expected type {raw_types!r}, got {type(instance).__name__} ({instance!r})"
            )
            return errors

    if "const" in schema:
        if not _json_value_equal(instance, schema["const"]):
            errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not any(_json_value_equal(instance, v) for v in enum_vals):
            errors.append(f"{path}: value {instance!r} not in enum {enum_vals!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and not _match_schema_pattern(schema["pattern"], instance):
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    dec_val = _to_finite_decimal(instance)
    if dec_val is not None:
        if "minimum" in schema:
            bound = _to_finite_decimal(schema["minimum"])
            if bound is None or dec_val < bound:
                errors.append(f"{path}: value {dec_val} < minimum {schema['minimum']}")
        if "maximum" in schema:
            bound = _to_finite_decimal(schema["maximum"])
            if bound is None or dec_val > bound:
                errors.append(f"{path}: value {dec_val} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema:
            bound = _to_finite_decimal(schema["exclusiveMinimum"])
            if bound is None or dec_val <= bound:
                errors.append(f"{path}: value {dec_val} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema:
            bound = _to_finite_decimal(schema["exclusiveMaximum"])
            if bound is None or dec_val >= bound:
                errors.append(f"{path}: value {dec_val} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(instance, Mapping):
        for req_key in schema.get("required") or []:
            if req_key not in instance:
                errors.append(f"{path}: missing required key {req_key!r}")
        props = schema.get("properties") or {}
        for key, prop_schema in props.items():
            if key in instance:
                errors.extend(validate_against_schema(instance[key], prop_schema, f"{path}.{key}"))
        addl = schema.get("additionalProperties", True)
        if addl is False:
            extra = sorted(set(instance.keys()) - set(props.keys()))
            if extra:
                errors.append(f"{path}: unexpected additionalProperties {extra}")
        elif isinstance(addl, Mapping):
            for key in sorted(set(instance.keys()) - set(props.keys())):
                errors.extend(validate_against_schema(instance[key], addl, f"{path}.{key}"))

    if isinstance(instance, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(instance):
            errors.extend(validate_against_schema(item, item_schema, f"{path}[{idx}]"))

    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            errors.extend(validate_against_schema(instance, sub, path))
            _ = idx

    if "if" in schema:
        if_errors = validate_against_schema(instance, schema["if"], path)
        if not if_errors:
            if "then" in schema:
                errors.extend(validate_against_schema(instance, schema["then"], path))
        elif "else" in schema:
            errors.extend(validate_against_schema(instance, schema["else"], path))

    return errors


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
    if not isinstance(value, str) or RFC3339_UTC_RE.fullmatch(value) is None:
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


def _require_non_neg_decimal(
    obj: Mapping[str, Any], key: str, prefix: str, errors: list[str]
) -> Decimal | None:
    if key not in obj:
        return None
    val = obj[key]
    dec = _to_finite_decimal(val)
    if dec is None or dec < Decimal(0):
        errors.append(f"{prefix}.{key}: must be a finite non-negative number, got {val!r}")
        return None
    return dec


def _is_str_in(value: Any, allowed: frozenset[str]) -> bool:
    return isinstance(value, str) and value in allowed


def validate_schema_document(schema: Any) -> list[str]:
    """Validate that `alex-usage-v1.schema.json` matches Draft 2020-12 and fail-closed settings."""
    errors: list[str] = []
    if not isinstance(schema, Mapping):
        return ["schema root must be a JSON object"]

    if schema.get("$schema") != EXPECTED_JSON_SCHEMA_DRAFT:
        errors.append(
            f"$schema must be {EXPECTED_JSON_SCHEMA_DRAFT!r}, got {schema.get('$schema')!r}"
        )
    if not _is_valid_public_https_url(schema.get("$id")):
        errors.append(f"$id must be a valid public https:// URI, got {schema.get('$id')!r}")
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

    all_of = schema.get("allOf")
    if not isinstance(all_of, list) or len(all_of) < 8:
        errors.append("root schema must include allOf conditional invariants (>=8 rules)")

    return errors


def validate_usage_payload(payload: Any) -> list[str]:
    """Validate an `alex.usage.v1` payload against all semantic & arithmetic hard invariants."""
    errors: list[str] = []
    root = _check_exact_keys(payload, ROOT_KEYS, "root", errors)
    if root is None:
        return errors

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"root.schema_version: must be {SCHEMA_VERSION!r}, got {root.get('schema_version')!r}")

    if not _is_str_in(root.get("contract_status"), CONTRACT_STATUSES):
        errors.append(
            f"root.contract_status: must be one of {sorted(CONTRACT_STATUSES)}, got {root.get('contract_status')!r}"
        )

    _parse_rfc3339_utc(root.get("generated_at_utc"), "root.generated_at_utc", errors)

    # 1. account
    account = _check_exact_keys(root.get("account"), ACCOUNT_KEYS, "account", errors)
    if account is not None:
        acct_id = account.get("account_id")
        if not isinstance(acct_id, str) or ACCOUNT_ID_RE.fullmatch(acct_id) is None:
            errors.append(f"account.account_id: invalid identifier {acct_id!r}")
        _require_non_neg_int(account, "state_version", "account", errors)

    # 2. period
    period = _check_exact_keys(root.get("period"), PERIOD_KEYS, "period", errors)
    if period is not None:
        pid = period.get("period_id")
        if not isinstance(pid, str) or PERIOD_ID_RE.fullmatch(pid) is None:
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
        if not _is_str_in(plan.get("billing_mode"), BILLING_MODES):
            errors.append(f"plan.billing_mode: invalid value {plan.get('billing_mode')!r}")
        if not _is_str_in(plan.get("scheduling"), SCHEDULING_MODES):
            errors.append(f"plan.scheduling: invalid value {plan.get('scheduling')!r}")
        if not _is_str_in(plan.get("privacy_lane"), PRIVACY_LANES):
            errors.append(f"plan.privacy_lane: invalid value {plan.get('privacy_lane')!r}")
        else:
            privacy_lane = str(plan["privacy_lane"])
        if not _is_str_in(plan.get("execution_boundary"), EXECUTION_BOUNDARIES):
            errors.append(
                f"plan.execution_boundary: invalid value {plan.get('execution_boundary')!r}"
            )
        else:
            execution_boundary = str(plan["execution_boundary"])
        if not _is_str_in(plan.get("cap_exhaustion_policy"), CAP_EXHAUSTION_POLICIES):
            errors.append(
                f"plan.cap_exhaustion_policy: invalid value {plan.get('cap_exhaustion_policy')!r}"
            )
        if plan.get("modality_access") != "multimodal_auto":
            errors.append(
                f"plan.modality_access: unified omni-modal invariant requires 'multimodal_auto', got {plan.get('modality_access')!r}"
            )

    # 4. spending (strict integer money + pico-USD string + exact zero-overshoot cap reconciliation)
    spending = _check_exact_keys(root.get("spending"), SPENDING_KEYS, "spending", errors)
    used_minor: int | None = None
    if spending is not None:
        currency = spending.get("currency")
        if not isinstance(currency, str) or CURRENCY_RE.fullmatch(currency) is None:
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
        if not isinstance(pico, str) or NON_NEG_INT_STR_RE.fullmatch(pico) is None:
            errors.append(
                f"spending.used_pico_usd: must be non-negative canonical decimal integer string, got {pico!r}"
            )

        pv = spending.get("price_version")
        if not isinstance(pv, str) or PRICE_VERSION_RE.fullmatch(pv) is None:
            errors.append(f"spending.price_version: invalid format {pv!r}")

        if (
            monthly_cap is not None
            and used_minor is not None
            and reserved_inflight is not None
            and remaining_minor is not None
        ):
            committed = used_minor + reserved_inflight
            if committed > monthly_cap:
                errors.append(
                    "spending: cap overshoot forbidden: "
                    f"used_minor ({used_minor}) + reserved_inflight_minor ({reserved_inflight}) = {committed} "
                    f"> monthly_cap_minor ({monthly_cap})"
                )
            else:
                expected_remaining = monthly_cap - committed
                if remaining_minor != expected_remaining:
                    errors.append(
                        "spending.remaining_minor: exact cap reconciliation mismatch: "
                        f"got {remaining_minor}, expected {monthly_cap} - {used_minor} - {reserved_inflight} = {expected_remaining}"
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

    # 7. commons (privacy non-downgrade, Arca isolation, text-reviewed-only, unfunded dividend & 50% cap)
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
        if consent_ver is not None and (
            not isinstance(consent_ver, str)
            or not consent_ver
            or consent_ver != consent_ver.strip()
            or "\n" in consent_ver
            or "\r" in consent_ver
        ):
            errors.append(f"commons.consent_version: must be null or trimmed non-empty string, got {consent_ver!r}")

        div_status = commons.get("dividend_status")
        if not _is_str_in(div_status, DIVIDEND_STATUSES):
            errors.append(f"commons.dividend_status: invalid value {div_status!r}")
            div_status = None

        usefulness = _require_non_neg_int(commons, "verified_usefulness_units", "commons", errors)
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
            if div_status is not None and div_status != "not_enrolled":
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

        if lane_enabled is False:
            if consent_ver is not None:
                errors.append("commons.lane_enabled=false requires commons.consent_version=null")
            if div_status is not None and div_status != "not_enrolled":
                errors.append(
                    f"commons.lane_enabled=false requires commons.dividend_status='not_enrolled', got {div_status!r}"
                )
            if est_credit is not None and est_credit != 0:
                errors.append(
                    f"commons.lane_enabled=false requires commons.estimated_dividend_credit_minor=0, got {est_credit}"
                )

        if div_status == "enrolled_zero_surplus" and est_credit is not None and est_credit != 0:
            errors.append(
                f"commons.dividend_status='enrolled_zero_surplus' requires estimated_dividend_credit_minor=0, got {est_credit}"
            )

        if usefulness == 0 and est_credit is not None and est_credit != 0:
            errors.append(
                f"commons.verified_usefulness_units=0 requires estimated_dividend_credit_minor=0, got {est_credit}"
            )

        if est_credit is not None and used_minor is not None and est_credit > (used_minor // 2):
            errors.append(
                f"commons.estimated_dividend_credit_minor ({est_credit}) exceeds 50% cap of spending.used_minor ({used_minor // 2})"
            )

    # 8. sustainability (exact Decimal energy & removal target reconciliation + GHG Protocol claim discipline)
    sust = _check_exact_keys(root.get("sustainability"), SUSTAINABILITY_KEYS, "sustainability", errors)
    if sust is not None:
        region = sust.get("grid_region")
        if not isinstance(region, str) or GRID_REGION_RE.fullmatch(region) is None:
            errors.append(f"sustainability.grid_region: invalid region {region!r}")

        pue = _to_finite_decimal(sust.get("pue_overhead"))
        if pue is None or pue < Decimal("1.0"):
            errors.append(f"sustainability.pue_overhead: must be finite number >= 1.0, got {sust.get('pue_overhead')!r}")

        energy = _check_exact_keys(sust.get("energy_wh"), ENERGY_WH_KEYS, "sustainability.energy_wh", errors)
        if energy is not None:
            e_measured = _require_non_neg_decimal(energy, "measured", "sustainability.energy_wh", errors)
            e_allocated = _require_non_neg_decimal(energy, "allocated", "sustainability.energy_wh", errors)
            e_estimated = _require_non_neg_decimal(energy, "estimated", "sustainability.energy_wh", errors)
            e_total = _require_non_neg_decimal(energy, "total", "sustainability.energy_wh", errors)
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

        op_emissions = _require_non_neg_decimal(sust, "operating_emissions_gco2e", "sustainability", errors)
        target_mult = _require_non_neg_decimal(sust, "target_removal_multiplier", "sustainability", errors)
        if target_mult is not None and target_mult <= Decimal(0):
            errors.append(
                f"sustainability.target_removal_multiplier: must be strictly > 0, got {target_mult}"
            )
        target_removal = _require_non_neg_decimal(sust, "target_removal_gco2e", "sustainability", errors)
        if op_emissions is not None and target_mult is not None and target_removal is not None:
            expected_target = op_emissions * target_mult
            if abs(target_removal - expected_target) > REMOVAL_EPSILON:
                errors.append(
                    f"sustainability.target_removal_gco2e ({target_removal}) != "
                    f"operating_emissions_gco2e * target_removal_multiplier ({expected_target}) within {REMOVAL_EPSILON}"
                )

        retired = _require_non_neg_decimal(sust, "retired_gco2e", "sustainability", errors)

        ret_status = sust.get("retirement_status")
        receipt_url = sust.get("retirement_receipt_url")
        if not _is_str_in(ret_status, RETIREMENT_STATUSES):
            errors.append(f"sustainability.retirement_status: invalid value {ret_status!r}")
        elif ret_status == "target_only_no_retirement_receipt":
            if retired is not None and retired != Decimal(0):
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
            if retired is not None and retired <= Decimal(0):
                errors.append(
                    f"sustainability: retirement_status='verified_retirement_receipt_published' requires retired_gco2e > 0, got {retired}"
                )
            if not _is_valid_public_https_url(receipt_url):
                errors.append(
                    f"sustainability: retirement_status='verified_retirement_receipt_published' requires valid public https:// retirement_receipt_url, got {receipt_url!r}"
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


def validate_usage_document(payload: Any, schema: Mapping[str, Any]) -> list[str]:
    """Run BOTH live JSON Schema evaluation and semantic invariant validation."""
    errors = [f"[schema] {e}" for e in validate_against_schema(payload, schema)]
    errors.extend(validate_usage_payload(payload))
    return errors


def assert_valid_usage_payload(payload: Any, schema: Mapping[str, Any] | None = None) -> None:
    errors = (
        validate_usage_document(payload, schema)
        if schema is not None
        else validate_usage_payload(payload)
    )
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

    for err in validate_schema_document(schema_doc):
        all_errors.append(f"{args.schema}: {err}")

    for path in targets:
        try:
            payload = load_strict_json(path)
        except UsageContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_usage_document(payload, schema_doc):
            all_errors.append(f"{path}: {err}")

    if all_errors:
        print(f"FAILED alex.usage.v1 validation ({len(all_errors)} errors):", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OK {args.schema} and {len(targets)} alex.usage.v1 payload(s) verified "
        f"(schema={SCHEMA_VERSION}, schema+invariants fail-closed passed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
