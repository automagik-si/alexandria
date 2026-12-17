#!/usr/bin/env python3
"""Fail-closed validator for the RFC-0018 `GET /v1/alex/me/usage` contract (`alex.usage.v1`).

Evaluates payloads against BOTH the loaded JSON Schema Draft 2020-12 file
(`catalog/schemas/alex-usage-v1.schema.json`, via a fail-closed stdlib recursive schema
pre-validator + evaluator supporting `type`, `const`, `enum`, `required`, `properties`,
`additionalProperties`, `minLength`, `maxLength`, `pattern` with `re.ASCII`, `minimum`,
`maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `items`, `allOf`, and `if`/`then`/`else`)
AND all RFC-0018 semantic, financial, privacy, energy, GHG Protocol, and safe-assistant invariants:
  - Strict JSON parsing: rejects duplicate object keys, `NaN`/`Infinity`, numeric tokens > 64 chars,
    and out-of-range exponents cleanly as `UsageContractError`
  - Strict integer minor-unit money fields (rejects floats, bools, negatives, and hostile types)
  - Non-negative canonical decimal integer string `spending.used_pico_usd` (`\\A(0|[1-9][0-9]*)\\Z`, ASCII)
  - Exact cap enforcement (zero overshoot): `used_minor + reserved_inflight_minor <= monthly_cap_minor`
    AND `remaining_minor == monthly_cap_minor - used_minor - reserved_inflight_minor`
  - Exact cost breakdown reconciliation: `sum(parts) == cost_breakdown_minor.total_minor == spending.used_minor`
  - Orthogonal privacy non-downgrade: `privacy_lane == "private"` forbids `commons.lane_enabled == true`,
    and `execution_boundary == "arca_isolated_pod"` requires `privacy_lane == "private"`
  - Unified omni-modal access: `plan.modality_access == "multimodal_auto"`
  - Self-balancing Commons Dividend: `lane_enabled == false`, `dividend_status == "enrolled_zero_surplus"`,
    or `verified_usefulness_units == 0` all require `estimated_dividend_credit_minor == 0`;
    and `estimated_dividend_credit_minor <= spending.used_minor // 2`
  - Exact `fractions.Fraction` energy & removal target reconciliation (bounded finite magnitude <= 1e18):
    `abs(energy_wh.total - (measured + allocated + estimated)) <= 1e-6`, `target_removal_multiplier > 0`,
    and `abs(target_removal_gco2e - operating_emissions_gco2e * target_removal_multiplier) <= 1e-4`
  - GHG Protocol honesty & strict public HTTPS receipt URL:
    `target_only_no_retirement_receipt` requires `retired_gco2e == 0`, `retirement_receipt_url is None`,
    and `carbon_removal_minor == 0`; `verified_retirement_receipt_published` requires `retired_gco2e > 0`
    and a canonical ASCII-only public HTTPS URL with ASCII alphabetic TLD, host <= 253 chars,
    zero `xn--` punycode labels (avoiding IDNA2003/UTS#46 drift and homographs), no IP literals,
    no userinfo/ports, and no localhost/internal suffixes
  - Zero-write LLM assistant: `direct_mutation_permitted == false`, `conversational_yes_permitted == false`,
    `confirmation_mechanism == "trusted_ui_single_use_hmac_token"`, `fail_closed_http_status == 503`

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from decimal import Decimal, InvalidOperation, Overflow
from fractions import Fraction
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

RFC3339_UTC_RE = re.compile(
    r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?Z\Z", re.ASCII
)
PERIOD_ID_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}\Z", re.ASCII)
ACCOUNT_ID_RE = re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}\Z", re.ASCII)
CURRENCY_RE = re.compile(r"\A[A-Z]{3}\Z", re.ASCII)
NON_NEG_INT_STR_RE = re.compile(r"\A(0|[1-9][0-9]*)\Z", re.ASCII)
PRICE_VERSION_RE = re.compile(
    r"\Aalex-price-[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9a-f]{10}\Z", re.ASCII
)
GRID_REGION_RE = re.compile(r"\A[A-Z0-9_]{2,32}\Z", re.ASCII)
CONSENT_VERSION_RE = re.compile(r"\A[!-~](?:[ -~]*[!-~])?\Z", re.ASCII)
ALPHA_TLD_RE = re.compile(r"\A[A-Za-z]{2,63}\Z", re.ASCII)
HTTPS_URL_RE = re.compile(
    r"\Ahttps://(?:(?![Xx][Nn]--)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}(?:/[!-~]*)?\Z",
    re.ASCII,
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

MAX_JSON_NUMBER_CHARS = 64
MAX_JSON_EXPONENT = 100
MAX_INMEM_INT_BITS = 4096
MAX_DECIMAL_EXPONENT_FOR_FRACTION = 100
MAX_METRIC_MAGNITUDE = Fraction(10**18)
MAX_METRIC_SCALE = 18

ENERGY_EPSILON = Fraction(1, 10**6)
REMOVAL_EPSILON = Fraction(1, 10**4)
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


def _parse_strict_int(token: str) -> int:
    if len(token) > MAX_JSON_NUMBER_CHARS:
        raise UsageContractError(
            f"JSON integer token exceeds max length {MAX_JSON_NUMBER_CHARS} chars"
        )
    try:
        return int(token)
    except ValueError as exc:
        raise UsageContractError(f"Invalid JSON integer token: {exc}") from exc


def _parse_strict_float(token: str) -> Decimal:
    if len(token) > MAX_JSON_NUMBER_CHARS:
        raise UsageContractError(
            f"JSON number token exceeds max length {MAX_JSON_NUMBER_CHARS} chars"
        )
    try:
        dec = Decimal(token)
    except (InvalidOperation, Overflow, ValueError) as exc:
        raise UsageContractError(f"Invalid JSON number token {token!r}: {exc}") from exc
    if not dec.is_finite():
        raise UsageContractError(f"Non-finite JSON number token is forbidden: {token!r}")
    if dec != 0 and abs(dec.adjusted()) > MAX_JSON_EXPONENT:
        raise UsageContractError(
            f"JSON number exponent exceeds safe bound +/-{MAX_JSON_EXPONENT}: {token!r}"
        )
    return dec


def loads_strict_json(raw: str, *, source: str = "<string>") -> Any:
    """Parse JSON fail-closed: reject duplicate keys, NaN/Infinity, huge/overflow numeric tokens."""
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_float=_parse_strict_float,
            parse_int=_parse_strict_int,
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


def _is_safe_int(value: Any) -> bool:
    return _is_strict_int(value) and value.bit_length() <= MAX_INMEM_INT_BITS


def _safe_repr(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 1024:
        return f"<int({value.bit_length()} bits)>"
    if isinstance(value, Decimal) and (not value.is_finite() or (value != 0 and abs(value.adjusted()) > 100)):
        return f"<Decimal(exp={value.as_tuple().exponent})>"
    try:
        rendered = repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
    return rendered if len(rendered) <= 120 else rendered[:117] + "..."


def _to_schema_fraction(value: Any) -> tuple[Fraction | None, str | None]:
    """Convert any JSON number to an exact `Fraction` for schema bounds without silent skipping.

    Returns `(fraction, error_reason)`.
    - For non-numbers (including `bool`): returns `(None, None)`.
    - For hostile/overflow/non-finite numbers: returns `(None, reason)` so callers fail closed.
    """
    if isinstance(value, bool):
        return None, None
    if isinstance(value, int):
        if value.bit_length() > MAX_INMEM_INT_BITS:
            return None, f"integer exceeds safe bit-length limit ({MAX_INMEM_INT_BITS} bits)"
        return Fraction(value), None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None, "non-finite Decimal"
        if value == 0:
            return Fraction(0), None
        exp = value.as_tuple().exponent
        if not isinstance(exp, int):
            return None, "non-finite Decimal exponent"
        if abs(value.adjusted()) > MAX_DECIMAL_EXPONENT_FOR_FRACTION or abs(exp) > MAX_DECIMAL_EXPONENT_FOR_FRACTION:
            return None, f"Decimal exponent exceeds safe bound +/-{MAX_DECIMAL_EXPONENT_FOR_FRACTION}"
        return Fraction(value), None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None, "non-finite float"
        try:
            dec = Decimal(str(value))
        except (InvalidOperation, Overflow, ValueError):
            return None, "unconvertible float"
        return _to_schema_fraction(dec)
    return None, None


def _to_metric_fraction(value: Any) -> tuple[Fraction | None, str | None]:
    """Convert energy/sustainability metric numbers to exact `Fraction` with strict magnitude & scale bounds."""
    if isinstance(value, bool):
        return None, "boolean is not a number"
    if isinstance(value, int):
        if value.bit_length() > 128:
            return None, "metric integer exceeds magnitude bound 1e18"
        frac = Fraction(value)
        if abs(frac) > MAX_METRIC_MAGNITUDE:
            return None, "metric value exceeds magnitude bound 1e18"
        return frac, None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None, "non-finite Decimal"
        if value == 0:
            return Fraction(0), None
        exp = value.as_tuple().exponent
        if not isinstance(exp, int):
            return None, "non-finite Decimal exponent"
        if value.adjusted() > 18:
            return None, "metric value exceeds magnitude bound 1e18"
        if exp < -MAX_METRIC_SCALE or exp > 18:
            return None, f"metric scale exceeds +/-{MAX_METRIC_SCALE} decimal places"
        frac = Fraction(value)
        if abs(frac) > MAX_METRIC_MAGNITUDE:
            return None, "metric value exceeds magnitude bound 1e18"
        return frac, None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None, "non-finite float"
        try:
            dec = Decimal(str(value))
        except (InvalidOperation, Overflow, ValueError):
            return None, "invalid float"
        return _to_metric_fraction(dec)
    return None, f"expected number, got {type(value).__name__}"


def _json_value_equal(a: Any, b: Any) -> bool:
    """Type-aware JSON Schema equality: bools never equal numbers; numbers compare via exact Fraction."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    fa, ea = _to_schema_fraction(a)
    fb, eb = _to_schema_fraction(b)
    if ea is not None or eb is not None:
        return False
    if fa is not None and fb is not None:
        return fa == fb
    if (fa is None) != (fb is None):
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
        return _is_safe_int(instance)
    if expected_type == "number":
        frac, err = _to_schema_fraction(instance)
        return frac is not None and err is None
    if expected_type == "string":
        return isinstance(instance, str)
    if expected_type == "object":
        return isinstance(instance, Mapping)
    if expected_type == "array":
        return isinstance(instance, list)
    return False


def _match_schema_pattern(pattern: str, value: str) -> bool:
    """Match JSON Schema regex with ASCII parity (re.ASCII) and no trailing-newline bypass."""
    if pattern.startswith("^") and pattern.endswith("$"):
        return re.fullmatch(pattern[1:-1], value, re.ASCII) is not None
    if pattern.endswith("$") and value.endswith("\n"):
        return False
    return re.search(pattern, value, re.ASCII) is not None


def is_valid_public_https_url(value: Any) -> bool:
    """Validate a canonical ASCII-only public HTTPS URL (forbids `xn--` punycode, IP literals, local hosts)."""
    if not isinstance(value, str):
        return False
    if any(ord(c) < 0x20 or ord(c) == 0x7F or c in "\u2028\u2029" or c.isspace() for c in value):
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
    if not host or "." not in host or len(host) > 253:
        return False
    lower_host = host.lower()
    if lower_host.endswith("."):
        return False
    if lower_host == "localhost" or lower_host.endswith(FORBIDDEN_HOST_SUFFIXES):
        return False
    try:
        ipaddress.ip_address(lower_host)
        return False
    except ValueError:
        pass

    labels = lower_host.split(".")
    if len(labels) < 2:
        return False
    if ALPHA_TLD_RE.fullmatch(labels[-1]) is None:
        return False
    for label in labels:
        if not (1 <= len(label) <= 63):
            return False
        if label.startswith("xn--"):
            return False
    return True


def validate_schema_structure(schema: Any, path: str = "$") -> list[str]:
    """Recursively pre-validate the entire schema tree before evaluating any payload.

    Fails closed if ANY unsupported JSON Schema keyword appears anywhere in the schema
    (including inside `if`/`then`/`else`, `allOf`, `properties`, `additionalProperties`, or `items`).
    """
    if not isinstance(schema, Mapping):
        return [f"{path}: schema node must be an object"]

    errors: list[str] = []
    unknown_kw = sorted(set(schema.keys()) - SUPPORTED_SCHEMA_KEYWORDS)
    if unknown_kw:
        errors.append(f"{path}: unsupported JSON Schema keyword(s) {unknown_kw}")

    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, Mapping):
            errors.append(f"{path}.properties: must be an object")
        else:
            for key, sub in props.items():
                errors.extend(validate_schema_structure(sub, f"{path}.properties.{key}"))

    addl = schema.get("additionalProperties")
    if addl is not None and not isinstance(addl, bool):
        errors.extend(validate_schema_structure(addl, f"{path}.additionalProperties"))

    if "items" in schema:
        errors.extend(validate_schema_structure(schema["items"], f"{path}.items"))

    if "allOf" in schema:
        all_of = schema["allOf"]
        if not isinstance(all_of, list):
            errors.append(f"{path}.allOf: must be an array")
        else:
            for idx, sub in enumerate(all_of):
                errors.extend(validate_schema_structure(sub, f"{path}.allOf[{idx}]"))

    for branch in ("if", "then", "else"):
        if branch in schema:
            errors.extend(validate_schema_structure(schema[branch], f"{path}.{branch}"))

    return errors


def _eval_schema_node(instance: Any, schema: Mapping[str, Any], path: str) -> list[str]:
    errors: list[str] = []

    if "type" in schema:
        raw_types = schema["type"]
        allowed_types = [raw_types] if isinstance(raw_types, str) else list(raw_types)
        if not any(_matches_schema_type(instance, t) for t in allowed_types):
            errors.append(
                f"{path}: expected type {raw_types!r}, got {type(instance).__name__} ({_safe_repr(instance)})"
            )
            return errors

    if "const" in schema:
        if not _json_value_equal(instance, schema["const"]):
            errors.append(f"{path}: expected const {_safe_repr(schema['const'])}, got {_safe_repr(instance)}")

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not any(_json_value_equal(instance, v) for v in enum_vals):
            errors.append(f"{path}: value {_safe_repr(instance)} not in enum {_safe_repr(enum_vals)}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and not _match_schema_pattern(schema["pattern"], instance):
            errors.append(f"{path}: string {_safe_repr(instance)} does not match pattern {schema['pattern']!r}")

    num_frac, num_err = _to_schema_fraction(instance)
    if num_err is not None:
        errors.append(f"{path}: invalid numeric value ({num_err})")
    elif num_frac is not None:
        for kw, op_desc in (
            ("minimum", "<"),
            ("maximum", ">"),
            ("exclusiveMinimum", "<="),
            ("exclusiveMaximum", ">="),
        ):
            if kw in schema:
                bound, bound_err = _to_schema_fraction(schema[kw])
                if bound is None or bound_err is not None:
                    errors.append(f"{path}: invalid schema bound {kw}={_safe_repr(schema[kw])}")
                elif (
                    (kw == "minimum" and num_frac < bound)
                    or (kw == "maximum" and num_frac > bound)
                    or (kw == "exclusiveMinimum" and num_frac <= bound)
                    or (kw == "exclusiveMaximum" and num_frac >= bound)
                ):
                    errors.append(f"{path}: value {_safe_repr(instance)} {op_desc} {kw} {_safe_repr(schema[kw])}")

    if isinstance(instance, Mapping):
        for req_key in schema.get("required") or []:
            if req_key not in instance:
                errors.append(f"{path}: missing required key {req_key!r}")
        props = schema.get("properties") or {}
        for key, prop_schema in props.items():
            if key in instance:
                errors.extend(_eval_schema_node(instance[key], prop_schema, f"{path}.{key}"))
        addl = schema.get("additionalProperties", True)
        if addl is False:
            extra = sorted(_safe_repr(k) for k in (set(instance.keys()) - set(props.keys())))
            if extra:
                errors.append(f"{path}: unexpected additionalProperties {extra}")
        elif isinstance(addl, Mapping):
            for key in sorted(set(instance.keys()) - set(props.keys()), key=_safe_repr):
                errors.extend(_eval_schema_node(instance[key], addl, f"{path}.{_safe_repr(key)}"))

    if isinstance(instance, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(instance):
            errors.extend(_eval_schema_node(item, item_schema, f"{path}[{idx}]"))

    if "allOf" in schema:
        for sub in schema["allOf"]:
            errors.extend(_eval_schema_node(instance, sub, path))

    if "if" in schema:
        if_errors = _eval_schema_node(instance, schema["if"], path)
        if not if_errors:
            if "then" in schema:
                errors.extend(_eval_schema_node(instance, schema["then"], path))
        elif "else" in schema:
            errors.extend(_eval_schema_node(instance, schema["else"], path))

    return errors


def validate_against_schema(
    instance: Any, schema: Mapping[str, Any], path: str = "$"
) -> list[str]:
    """Fail-closed stdlib JSON Schema Draft 2020-12 evaluator with recursive keyword pre-validation."""
    struct_errors = validate_schema_structure(schema, path)
    if struct_errors:
        return struct_errors
    return _eval_schema_node(instance, schema, path)


def _check_exact_keys(
    obj: Any, expected: frozenset[str], path: str, errors: list[str]
) -> Mapping[str, Any] | None:
    if not isinstance(obj, Mapping):
        errors.append(f"{path}: expected object, got {type(obj).__name__}")
        return None
    actual = set(obj.keys())
    missing = sorted(expected - actual)
    extra = sorted(_safe_repr(k) for k in (actual - expected))
    if missing:
        errors.append(f"{path}: missing required keys {missing}")
    if extra:
        errors.append(f"{path}: unexpected extra keys {extra} (additionalProperties=false)")
    return obj


def _parse_rfc3339_utc(value: Any, path: str, errors: list[str]) -> datetime | None:
    if not isinstance(value, str) or RFC3339_UTC_RE.fullmatch(value) is None:
        errors.append(f"{path}: must be RFC3339 UTC timestamp ending in 'Z', got {_safe_repr(value)}")
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        errors.append(f"{path}: invalid calendar timestamp {_safe_repr(value)} ({exc})")
        return None


def _require_non_neg_int(obj: Mapping[str, Any], key: str, prefix: str, errors: list[str]) -> int | None:
    if key not in obj:
        return None
    val = obj[key]
    if not _is_safe_int(val) or val < 0:
        errors.append(f"{prefix}.{key}: must be a bounded non-negative integer, got {_safe_repr(val)}")
        return None
    return val


def _require_non_neg_metric(
    obj: Mapping[str, Any], key: str, prefix: str, errors: list[str]
) -> Fraction | None:
    if key not in obj:
        return None
    val = obj[key]
    frac, err = _to_metric_fraction(val)
    if frac is None or err is not None or frac < 0:
        reason = err or "must be non-negative"
        errors.append(f"{prefix}.{key}: invalid metric number ({reason})")
        return None
    return frac


def _is_str_in(value: Any, allowed: frozenset[str]) -> bool:
    return isinstance(value, str) and value in allowed


def validate_schema_document(schema: Any) -> list[str]:
    """Validate that `alex-usage-v1.schema.json` matches Draft 2020-12 and fail-closed settings."""
    errors = validate_schema_structure(schema)
    if not isinstance(schema, Mapping):
        return errors

    if schema.get("$schema") != EXPECTED_JSON_SCHEMA_DRAFT:
        errors.append(
            f"$schema must be {EXPECTED_JSON_SCHEMA_DRAFT!r}, got {_safe_repr(schema.get('$schema'))}"
        )
    if not is_valid_public_https_url(schema.get("$id")):
        errors.append(f"$id must be a valid public https:// URI, got {_safe_repr(schema.get('$id'))}")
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
    """Validate an `alex.usage.v1` payload against all semantic & exact-rational hard invariants."""
    errors: list[str] = []
    root = _check_exact_keys(payload, ROOT_KEYS, "root", errors)
    if root is None:
        return errors

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"root.schema_version: must be {SCHEMA_VERSION!r}, got {_safe_repr(root.get('schema_version'))}"
        )

    if not _is_str_in(root.get("contract_status"), CONTRACT_STATUSES):
        errors.append(
            f"root.contract_status: must be one of {sorted(CONTRACT_STATUSES)}, got {_safe_repr(root.get('contract_status'))}"
        )

    _parse_rfc3339_utc(root.get("generated_at_utc"), "root.generated_at_utc", errors)

    # 1. account
    account = _check_exact_keys(root.get("account"), ACCOUNT_KEYS, "account", errors)
    if account is not None:
        acct_id = account.get("account_id")
        if not isinstance(acct_id, str) or ACCOUNT_ID_RE.fullmatch(acct_id) is None:
            errors.append(f"account.account_id: invalid identifier {_safe_repr(acct_id)}")
        _require_non_neg_int(account, "state_version", "account", errors)

    # 2. period
    period = _check_exact_keys(root.get("period"), PERIOD_KEYS, "period", errors)
    if period is not None:
        pid = period.get("period_id")
        if not isinstance(pid, str) or PERIOD_ID_RE.fullmatch(pid) is None:
            errors.append(f"period.period_id: must match YYYY-MM (ASCII), got {_safe_repr(pid)}")
        else:
            month = int(pid.split("-", 1)[1])
            if not (1 <= month <= 12):
                errors.append(f"period.period_id: invalid month in {_safe_repr(pid)}")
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
            errors.append(f"plan.billing_mode: invalid value {_safe_repr(plan.get('billing_mode'))}")
        if not _is_str_in(plan.get("scheduling"), SCHEDULING_MODES):
            errors.append(f"plan.scheduling: invalid value {_safe_repr(plan.get('scheduling'))}")
        if not _is_str_in(plan.get("privacy_lane"), PRIVACY_LANES):
            errors.append(f"plan.privacy_lane: invalid value {_safe_repr(plan.get('privacy_lane'))}")
        else:
            privacy_lane = str(plan["privacy_lane"])
        if not _is_str_in(plan.get("execution_boundary"), EXECUTION_BOUNDARIES):
            errors.append(
                f"plan.execution_boundary: invalid value {_safe_repr(plan.get('execution_boundary'))}"
            )
        else:
            execution_boundary = str(plan["execution_boundary"])
        if not _is_str_in(plan.get("cap_exhaustion_policy"), CAP_EXHAUSTION_POLICIES):
            errors.append(
                f"plan.cap_exhaustion_policy: invalid value {_safe_repr(plan.get('cap_exhaustion_policy'))}"
            )
        if plan.get("modality_access") != "multimodal_auto":
            errors.append(
                f"plan.modality_access: unified omni-modal invariant requires 'multimodal_auto', got {_safe_repr(plan.get('modality_access'))}"
            )

    # 4. spending (strict integer money + pico-USD string + exact zero-overshoot cap reconciliation)
    spending = _check_exact_keys(root.get("spending"), SPENDING_KEYS, "spending", errors)
    used_minor: int | None = None
    if spending is not None:
        currency = spending.get("currency")
        if not isinstance(currency, str) or CURRENCY_RE.fullmatch(currency) is None:
            errors.append(f"spending.currency: must be 3-letter uppercase ISO code, got {_safe_repr(currency)}")

        exp = spending.get("minor_unit_exponent")
        if not _is_strict_int(exp) or not (0 <= exp <= 6):
            errors.append(f"spending.minor_unit_exponent: must be integer in 0..6, got {_safe_repr(exp)}")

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
                f"spending.used_pico_usd: must be non-negative canonical ASCII decimal integer string, got {_safe_repr(pico)}"
            )

        pv = spending.get("price_version")
        if not isinstance(pv, str) or PRICE_VERSION_RE.fullmatch(pv) is None:
            errors.append(f"spending.price_version: invalid format {_safe_repr(pv)}")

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
                    f"used_minor ({_safe_repr(used_minor)}) + reserved_inflight_minor ({_safe_repr(reserved_inflight)}) = {_safe_repr(committed)} "
                    f"> monthly_cap_minor ({_safe_repr(monthly_cap)})"
                )
            else:
                expected_remaining = monthly_cap - committed
                if remaining_minor != expected_remaining:
                    errors.append(
                        "spending.remaining_minor: exact cap reconciliation mismatch: "
                        f"got {_safe_repr(remaining_minor)}, expected {_safe_repr(monthly_cap)} - {_safe_repr(used_minor)} - {_safe_repr(reserved_inflight)} = {_safe_repr(expected_remaining)}"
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
                    f"cost_breakdown_minor: sum of parts ({_safe_repr(parts_sum)}) != total_minor ({_safe_repr(total_minor)})"
                )
        if total_minor is not None and used_minor is not None and total_minor != used_minor:
            errors.append(
                f"cost_breakdown_minor.total_minor ({_safe_repr(total_minor)}) != spending.used_minor ({_safe_repr(used_minor)})"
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
            errors.append(f"commons.lane_enabled: must be boolean, got {_safe_repr(lane_enabled)}")
            lane_enabled = None

        if commons.get("text_reviewed_only") is not True:
            errors.append(
                f"commons.text_reviewed_only: Commons launch invariant requires true, got {_safe_repr(commons.get('text_reviewed_only'))}"
            )

        consent_ver = commons.get("consent_version")
        if consent_ver is not None and (
            not isinstance(consent_ver, str) or CONSENT_VERSION_RE.fullmatch(consent_ver) is None
        ):
            errors.append(
                f"commons.consent_version: must be null or printable ASCII trimmed string, got {_safe_repr(consent_ver)}"
            )

        div_status = commons.get("dividend_status")
        if not _is_str_in(div_status, DIVIDEND_STATUSES):
            errors.append(f"commons.dividend_status: invalid value {_safe_repr(div_status)}")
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
                    f"plan.privacy_lane='private' requires commons.dividend_status='not_enrolled', got {_safe_repr(div_status)}"
                )
            if est_credit is not None and est_credit != 0:
                errors.append(
                    f"plan.privacy_lane='private' requires commons.estimated_dividend_credit_minor=0, got {_safe_repr(est_credit)}"
                )
        elif privacy_lane == "commons_opt_in" and lane_enabled is True:
            if not isinstance(consent_ver, str) or CONSENT_VERSION_RE.fullmatch(consent_ver) is None:
                errors.append(
                    "commons.lane_enabled=true requires a valid non-empty commons.consent_version"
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
                    f"commons.lane_enabled=false requires commons.dividend_status='not_enrolled', got {_safe_repr(div_status)}"
                )
            if est_credit is not None and est_credit != 0:
                errors.append(
                    f"commons.lane_enabled=false requires commons.estimated_dividend_credit_minor=0, got {_safe_repr(est_credit)}"
                )

        if div_status == "enrolled_zero_surplus" and est_credit is not None and est_credit != 0:
            errors.append(
                f"commons.dividend_status='enrolled_zero_surplus' requires estimated_dividend_credit_minor=0, got {_safe_repr(est_credit)}"
            )

        if usefulness == 0 and est_credit is not None and est_credit != 0:
            errors.append(
                f"commons.verified_usefulness_units=0 requires estimated_dividend_credit_minor=0, got {_safe_repr(est_credit)}"
            )

        if est_credit is not None and used_minor is not None and est_credit > (used_minor // 2):
            errors.append(
                f"commons.estimated_dividend_credit_minor ({_safe_repr(est_credit)}) exceeds 50% cap of spending.used_minor ({_safe_repr(used_minor // 2)})"
            )

    # 8. sustainability (exact Fraction energy & removal target reconciliation + GHG Protocol discipline)
    sust = _check_exact_keys(root.get("sustainability"), SUSTAINABILITY_KEYS, "sustainability", errors)
    if sust is not None:
        region = sust.get("grid_region")
        if not isinstance(region, str) or GRID_REGION_RE.fullmatch(region) is None:
            errors.append(f"sustainability.grid_region: invalid region {_safe_repr(region)}")

        pue, pue_err = _to_metric_fraction(sust.get("pue_overhead"))
        if pue is None or pue_err is not None or pue < Fraction(1):
            errors.append(
                f"sustainability.pue_overhead: must be finite number >= 1.0, got {_safe_repr(sust.get('pue_overhead'))}"
            )

        energy = _check_exact_keys(sust.get("energy_wh"), ENERGY_WH_KEYS, "sustainability.energy_wh", errors)
        if energy is not None:
            e_measured = _require_non_neg_metric(energy, "measured", "sustainability.energy_wh", errors)
            e_allocated = _require_non_neg_metric(energy, "allocated", "sustainability.energy_wh", errors)
            e_estimated = _require_non_neg_metric(energy, "estimated", "sustainability.energy_wh", errors)
            e_total = _require_non_neg_metric(energy, "total", "sustainability.energy_wh", errors)
            if (
                e_measured is not None
                and e_allocated is not None
                and e_estimated is not None
                and e_total is not None
            ):
                expected_total = e_measured + e_allocated + e_estimated
                if abs(e_total - expected_total) > ENERGY_EPSILON:
                    errors.append(
                        f"sustainability.energy_wh.total ({e_total}) != measured + allocated + estimated ({expected_total}) within 1e-6"
                    )

        op_emissions = _require_non_neg_metric(sust, "operating_emissions_gco2e", "sustainability", errors)
        target_mult = _require_non_neg_metric(sust, "target_removal_multiplier", "sustainability", errors)
        if target_mult is not None and target_mult <= 0:
            errors.append(
                f"sustainability.target_removal_multiplier: must be strictly > 0, got {target_mult}"
            )
        target_removal = _require_non_neg_metric(sust, "target_removal_gco2e", "sustainability", errors)
        if op_emissions is not None and target_mult is not None and target_removal is not None:
            expected_target = op_emissions * target_mult
            if abs(target_removal - expected_target) > REMOVAL_EPSILON:
                errors.append(
                    f"sustainability.target_removal_gco2e ({target_removal}) != "
                    f"operating_emissions_gco2e * target_removal_multiplier ({expected_target}) within 1e-4"
                )

        retired = _require_non_neg_metric(sust, "retired_gco2e", "sustainability", errors)

        ret_status = sust.get("retirement_status")
        receipt_url = sust.get("retirement_receipt_url")
        if not _is_str_in(ret_status, RETIREMENT_STATUSES):
            errors.append(f"sustainability.retirement_status: invalid value {_safe_repr(ret_status)}")
        elif ret_status == "target_only_no_retirement_receipt":
            if retired is not None and retired != 0:
                errors.append(
                    f"sustainability: retirement_status='target_only_no_retirement_receipt' requires retired_gco2e == 0, got {retired}"
                )
            if receipt_url is not None:
                errors.append(
                    f"sustainability: retirement_status='target_only_no_retirement_receipt' requires retirement_receipt_url=null, got {_safe_repr(receipt_url)}"
                )
            if carbon_removal_minor is not None and carbon_removal_minor != 0:
                errors.append(
                    f"cost_breakdown_minor.carbon_removal_minor must be 0 when retirement_status='target_only_no_retirement_receipt', got {_safe_repr(carbon_removal_minor)}"
                )
        elif ret_status == "verified_retirement_receipt_published":
            if retired is not None and retired <= 0:
                errors.append(
                    f"sustainability: retirement_status='verified_retirement_receipt_published' requires retired_gco2e > 0, got {retired}"
                )
            if not is_valid_public_https_url(receipt_url):
                errors.append(
                    f"sustainability: retirement_status='verified_retirement_receipt_published' requires valid public https:// retirement_receipt_url, got {_safe_repr(receipt_url)}"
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
                f"assistant_capabilities.direct_mutation_permitted: MUST be false (fail-closed zero LLM write authority), got {_safe_repr(assistant.get('direct_mutation_permitted'))}"
            )
        if assistant.get("conversational_yes_permitted") is not False:
            errors.append(
                f"assistant_capabilities.conversational_yes_permitted: MUST be false, got {_safe_repr(assistant.get('conversational_yes_permitted'))}"
            )
        if assistant.get("confirmation_mechanism") != "trusted_ui_single_use_hmac_token":
            errors.append(
                f"assistant_capabilities.confirmation_mechanism: must be 'trusted_ui_single_use_hmac_token', got {_safe_repr(assistant.get('confirmation_mechanism'))}"
            )
        status_code = assistant.get("fail_closed_http_status")
        if not _is_strict_int(status_code) or status_code != 503:
            errors.append(
                f"assistant_capabilities.fail_closed_http_status: must be integer 503, got {_safe_repr(status_code)}"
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
