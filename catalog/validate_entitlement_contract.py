#!/usr/bin/env python3
"""Fail-closed validator for the RFC-0019 MicroVM Entitlement Contracts.

Evaluates request/response payloads against BOTH the loaded JSON Schema Draft 2020-12 files:
  - `catalog/schemas/alex-entitlement-create-v1.schema.json` (`POST /v1/alex/me/entitlements` request)
  - `catalog/schemas/alex-entitlement-v1.schema.json` (`201 created` and `GET /v1/alex/me/entitlements` list)
via a fail-closed stdlib recursive schema pre-validator + evaluator supporting `$defs`, `$ref`
(internal `#/$defs/*` with cycle & dangling-ref rejection), `oneOf`, `allOf`, `if`/`then`/`else`,
`type`, `const`, `enum`, `minLength`, `maxLength`, `pattern` (`re.ASCII`), `minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, `required`, `properties`, `additionalProperties`, `items`,
`minItems`, and `maxItems` — AND all RFC-0019 semantic invariants:
  - Strict JSON parsing: rejects duplicate object keys, `NaN`/`Infinity`, numeric tokens > 64 chars,
    and out-of-range exponents cleanly as `EntitlementContractError`
  - Safe error rendering (`_safe_repr`) on every untrusted value so hostile huge ints (e.g. `10**4499`)
    or oversized Decimals never raise `ValueError`
  - Real calendar UTC RFC3339 whole-second timestamp parsing (`YYYY-MM-DDTHH:MM:SSZ`, rejecting
    invalid calendar dates such as `2026-02-30T00:00:00Z`)
  - Strict temporal invariants:
      * `created_at <= lease_expires_at <= key_expires_at`
      * `key_expires_at - created_at <= 86400s` (24h absolute virtual-key lifetime)
      * `lease_expires_at - created_at <= 60s` when `status == "pending"` (60s activation deadline)
      * Live `list` unexpired enforcement at `generated_at_utc`: `created_at <= generated_at_utc`,
        `key_expires_at > generated_at_utc`, `0 < (lease_expires_at - generated_at_utc) <= 60s`
        for `pending`, and `0 < (lease_expires_at - generated_at_utc) <= 300s` for `active`
  - Secret redaction: plaintext `api_key` values (and any `sk-*` token or container holding one)
    are ALWAYS redacted as `<redacted-secret>` in every schema and semantic diagnostic message
  - Privacy & scope hard locks: `privacy_lane == "private"`, `scope == "inference:invoke"`
  - `created` response invariant: `status == "pending"`, valid `api_key`, `api_key_delivery == "one_time_plaintext"`
  - `list` response invariants: live `pending`/`active` ONLY (forbids `revoked`/`expired`),
    `len(entitlements) <= 10`, unique `entitlement_id`, and unique `(device_id, vm_id)` across live items
  - Optional `vm_cap_minor`: `null` or bounded integer `0..9007199254740991` (2^53 - 1)

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from decimal import Decimal, InvalidOperation, Overflow
from fractions import Fraction
from functools import wraps
import ipaddress
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CREATE_SCHEMA_PATH = (
    REPO_ROOT / "catalog" / "schemas" / "alex-entitlement-create-v1.schema.json"
)
DEFAULT_ENTITLEMENT_SCHEMA_PATH = (
    REPO_ROOT / "catalog" / "schemas" / "alex-entitlement-v1.schema.json"
)
DEFAULT_CREATE_FIXTURE_PATH = (
    REPO_ROOT / "catalog" / "fixtures" / "alex-entitlement-create-v1.sample.json"
)
DEFAULT_CREATED_FIXTURE_PATH = (
    REPO_ROOT / "catalog" / "fixtures" / "alex-entitlement-created-v1.sample.json"
)
DEFAULT_LIST_FIXTURE_PATH = (
    REPO_ROOT / "catalog" / "fixtures" / "alex-entitlement-list-v1.sample.json"
)

SCHEMA_VERSION = "alex.entitlement.v1"
EXPECTED_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

UUID_LOWER_RE = re.compile(
    r"\A[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z", re.ASCII
)
BINDING_SHA256_RE = re.compile(r"\A[A-Za-z0-9_-]{43}\Z", re.ASCII)
RFC3339_UTC_SECONDS_RE = re.compile(
    r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z\Z", re.ASCII
)
API_KEY_RE = re.compile(r"\Ask-alex-vm-[A-Za-z0-9_-]{43}\Z", re.ASCII)
ALPHA_TLD_RE = re.compile(r"\A[A-Za-z]{2,63}\Z", re.ASCII)
HTTPS_URL_RE = re.compile(
    r"\Ahttps://(?:(?![Xx][Nn]--)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}(?:/[!-~]*)?\Z",
    re.ASCII,
)

CONTRACT_STATUSES = frozenset({"proposal_contract", "shadow_enforcement", "live_enforcement"})
ENTITLEMENT_STATUSES = frozenset({"pending", "active", "revoked", "expired"})
LIVE_ENTITLEMENT_STATUSES = frozenset({"pending", "active"})
SCHEDULING_MODES = frozenset({"spare_capacity", "paid_priority", "paused"})

CREATE_REQUIRED_KEYS = frozenset({"device_id", "vm_id", "binding_sha256"})
CREATE_ALLOWED_KEYS = frozenset({"device_id", "vm_id", "binding_sha256", "vm_cap_minor"})

ENTITLEMENT_KEYS = frozenset(
    {
        "entitlement_id",
        "device_id",
        "vm_id",
        "status",
        "privacy_lane",
        "scheduling",
        "scope",
        "binding_sha256",
        "vm_cap_minor",
        "created_at",
        "lease_expires_at",
        "key_expires_at",
    }
)
CREATED_KEYS = frozenset(
    {
        "schema_version",
        "contract_status",
        "entitlement",
        "api_key",
        "api_key_delivery",
    }
)
LIST_KEYS = frozenset(
    {
        "schema_version",
        "contract_status",
        "generated_at_utc",
        "entitlements",
    }
)

VALID_PRIMITIVE_TYPES = frozenset(
    {"null", "boolean", "integer", "number", "string", "object", "array"}
)

SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "$defs",
        "$ref",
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
        "minItems",
        "maxItems",
        "allOf",
        "oneOf",
        "if",
        "then",
        "else",
    }
)

MAX_SAFE_INT = 9007199254740991  # 2^53 - 1
MAX_LIVE_ENTITLEMENTS = 10
PENDING_ACTIVATION_DEADLINE_SECONDS = 60
ACTIVE_LEASE_WINDOW_SECONDS = 300
MAX_KEY_LIFETIME_SECONDS = 86400  # 24 hours

MAX_JSON_NUMBER_CHARS = 64
MAX_JSON_EXPONENT = 100
MAX_INMEM_INT_BITS = 4096
MAX_DECIMAL_EXPONENT_FOR_FRACTION = 100
FORBIDDEN_HOST_SUFFIXES = (".localhost", ".local", ".internal")


class EntitlementContractError(ValueError):
    """Raised when an RFC-0019 schema or payload violates any hard invariant."""


EMBEDDED_SECRET_RE = re.compile(r"sk-[A-Za-z0-9_-]+", re.IGNORECASE | re.ASCII)


def _is_secret_path(path: str) -> bool:
    if not path:
        return False
    seg = path.rsplit(".", 1)[-1]
    if "[" in seg:
        seg = seg.rsplit("[", 1)[-1].rstrip("]")
    seg = seg.strip().strip("'\"").lower()
    return seg == "api_key" or seg.endswith("api_key")


def _is_secret_string(value: str) -> bool:
    return EMBEDDED_SECRET_RE.search(value) is not None


def _redact_secret_segment(segment: Any) -> str:
    if isinstance(segment, str):
        return "<redacted-secret>" if _is_secret_string(segment) else segment
    return _safe_repr(segment)


def _sanitize_errors(errors: list[str]) -> list[str]:
    return [EMBEDDED_SECRET_RE.sub("<redacted-secret>", err) for err in errors]


def _scrub_returned_errors(fn: Any) -> Any:
    """Decorator guaranteeing every return path (including early returns) scrubs secret tokens."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = fn(*args, **kwargs)
        if isinstance(result, list):
            return _sanitize_errors(result)
        if isinstance(result, tuple) and result and isinstance(result[0], list):
            return (_sanitize_errors(result[0]), *result[1:])
        return result

    return wrapper


def _contains_secret_value(value: Any, *, _depth: int = 0) -> bool:
    if _depth > 8:
        return True
    if isinstance(value, str):
        return _is_secret_string(value)
    if isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(k, str) and _is_secret_path(k):
                return True
            if _contains_secret_value(k, _depth=_depth + 1) or _contains_secret_value(
                v, _depth=_depth + 1
            ):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_secret_value(item, _depth=_depth + 1) for item in value)
    return False


def _safe_repr(value: Any, *, path: str = "", force_redact: bool = False) -> str:
    if force_redact or _is_secret_path(path) or _contains_secret_value(value):
        return "<redacted-secret>"
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 1024:
        return f"<int({value.bit_length()} bits)>"
    if isinstance(value, Decimal) and (
        not value.is_finite() or (value != 0 and abs(value.adjusted()) > 100)
    ):
        return f"<Decimal(exp={value.as_tuple().exponent})>"
    try:
        rendered = repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
    return rendered if len(rendered) <= 120 else rendered[:117] + "..."


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _reject_json_constant(constant: str) -> Any:
    raise EntitlementContractError(
        f"Non-standard JSON numeric constant is forbidden: {_safe_repr(constant)}"
    )


def _no_duplicate_keys_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise EntitlementContractError(
                f"Duplicate JSON object key is forbidden: {_safe_repr(key)}"
            )
        obj[key] = value
    return obj


def _parse_strict_int(token: str) -> int:
    if len(token) > MAX_JSON_NUMBER_CHARS:
        raise EntitlementContractError(
            f"JSON integer token exceeds max length {MAX_JSON_NUMBER_CHARS} chars"
        )
    try:
        return int(token)
    except ValueError as exc:
        raise EntitlementContractError(f"Invalid JSON integer token: {exc}") from exc


def _parse_strict_float(token: str) -> Decimal:
    if len(token) > MAX_JSON_NUMBER_CHARS:
        raise EntitlementContractError(
            f"JSON number token exceeds max length {MAX_JSON_NUMBER_CHARS} chars"
        )
    try:
        dec = Decimal(token)
    except (InvalidOperation, Overflow, ValueError) as exc:
        raise EntitlementContractError(
            f"Invalid JSON number token {_safe_repr(token)}: {exc}"
        ) from exc
    if not dec.is_finite():
        raise EntitlementContractError(
            f"Non-finite JSON number token is forbidden: {_safe_repr(token)}"
        )
    if dec != 0 and abs(dec.adjusted()) > MAX_JSON_EXPONENT:
        raise EntitlementContractError(
            f"JSON number exponent exceeds safe bound +/-{MAX_JSON_EXPONENT}: {_safe_repr(token)}"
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
        raise EntitlementContractError(f"Invalid JSON in {source}: {exc}") from exc


def load_strict_json(path: Path) -> Any:
    return loads_strict_json(path.read_text(encoding="utf-8"), source=str(path))


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_safe_int(value: Any) -> bool:
    return _is_strict_int(value) and value.bit_length() <= MAX_INMEM_INT_BITS


def _is_str_in(value: Any, allowed: frozenset[str]) -> bool:
    return isinstance(value, str) and value in allowed


def _to_schema_fraction(value: Any) -> tuple[Fraction | None, str | None]:
    """Convert any JSON number to an exact `Fraction` for schema bounds without silent skipping."""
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
        if (
            abs(value.adjusted()) > MAX_DECIMAL_EXPONENT_FOR_FRACTION
            or abs(exp) > MAX_DECIMAL_EXPONENT_FOR_FRACTION
        ):
            return (
                None,
                f"Decimal exponent exceeds safe bound +/-{MAX_DECIMAL_EXPONENT_FOR_FRACTION}",
            )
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
    if any(
        ord(c) < 0x20 or ord(c) == 0x7F or c in "\u2028\u2029" or c.isspace()
        for c in value
    ):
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


def _resolve_local_ref(
    ref: Any, root_schema: Mapping[str, Any]
) -> tuple[str | None, Mapping[str, Any] | None, str | None]:
    """Resolve an internal `#/$defs/<name>` reference fail-closed."""
    if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
        return None, None, f"unsupported $ref {_safe_repr(ref)} (only '#/$defs/<name>' is permitted)"
    def_name = ref[len("#/$defs/") :]
    if not def_name or "/" in def_name or "~" in def_name:
        return None, None, f"malformed $ref {_safe_repr(ref)}"
    defs = root_schema.get("$defs")
    if not isinstance(defs, Mapping) or def_name not in defs:
        return None, None, f"dangling $ref {_safe_repr(ref)} (not found in root $defs)"
    target = defs[def_name]
    if not isinstance(target, Mapping):
        return None, None, f"$ref target {_safe_repr(ref)} must be a schema object"
    return def_name, target, None


def _validate_schema_structure(
    schema: Any,
    path: str = "$",
    root_schema: Mapping[str, Any] | None = None,
    active_refs: frozenset[str] = frozenset(),
) -> list[str]:
    if not isinstance(schema, Mapping):
        return [f"{path}: schema node must be an object, got {_safe_repr(schema)}"]

    if root_schema is None:
        root_schema = schema

    errors: list[str] = []
    unknown_kw = sorted(_safe_repr(k) for k in (set(schema.keys()) - SUPPORTED_SCHEMA_KEYWORDS))
    if unknown_kw:
        errors.append(f"{path}: unsupported JSON Schema keyword(s) {unknown_kw}")

    for str_kw in ("$schema", "$id", "title", "description", "format"):
        if str_kw in schema and not isinstance(schema[str_kw], str):
            errors.append(f"{path}.{str_kw}: must be a string, got {_safe_repr(schema[str_kw])}")

    if "$defs" in schema:
        defs = schema["$defs"]
        if not isinstance(defs, Mapping):
            errors.append(f"{path}.$defs: must be an object, got {_safe_repr(defs)}")
        else:
            for def_name, sub in defs.items():
                if not isinstance(def_name, str):
                    errors.append(
                        f"{path}.$defs: definition key must be a string, got {_safe_repr(def_name)}"
                    )
                    continue
                errors.extend(
                    _validate_schema_structure(
                        sub, f"{path}.$defs.{_safe_repr(def_name)}", root_schema, active_refs
                    )
                )

    if "$ref" in schema:
        def_name, target, ref_err = _resolve_local_ref(schema["$ref"], root_schema)
        if ref_err is not None:
            errors.append(f"{path}.$ref: {ref_err}")
        elif def_name is not None and target is not None:
            if def_name in active_refs:
                errors.append(f"{path}.$ref: cyclic reference to {_safe_repr(schema['$ref'])}")
            else:
                errors.extend(
                    _validate_schema_structure(
                        target,
                        f"{path}->$defs.{_redact_secret_segment(def_name)}",
                        root_schema,
                        active_refs | {def_name},
                    )
                )

    if "type" in schema:
        raw_types = schema["type"]
        if isinstance(raw_types, str):
            if raw_types not in VALID_PRIMITIVE_TYPES:
                errors.append(f"{path}.type: invalid type {_safe_repr(raw_types)}")
        elif isinstance(raw_types, list) and raw_types:
            for idx, item in enumerate(raw_types):
                if not isinstance(item, str) or item not in VALID_PRIMITIVE_TYPES:
                    errors.append(f"{path}.type[{idx}]: invalid type {_safe_repr(item)}")
        else:
            errors.append(f"{path}.type: must be a valid type string or non-empty list of types")

    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not schema["enum"]:
            errors.append(f"{path}.enum: must be a non-empty array")

    for int_kw in ("minLength", "maxLength", "minItems", "maxItems"):
        if int_kw in schema:
            val = schema[int_kw]
            if not _is_safe_int(val) or val < 0:
                errors.append(
                    f"{path}.{int_kw}: must be a bounded non-negative integer, got {_safe_repr(val)}"
                )

    for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if num_kw in schema:
            frac, err = _to_schema_fraction(schema[num_kw])
            if frac is None or err is not None:
                errors.append(
                    f"{path}.{num_kw}: invalid numeric bound {_safe_repr(schema[num_kw])}"
                )

    if "pattern" in schema:
        pat = schema["pattern"]
        if not isinstance(pat, str):
            errors.append(f"{path}.pattern: must be a string, got {_safe_repr(pat)}")
        else:
            try:
                re.compile(pat, re.ASCII)
            except (re.error, ValueError, OverflowError) as exc:
                errors.append(f"{path}.pattern: invalid regex {_safe_repr(pat)} ({exc})")

    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            errors.append(f"{path}.required: must be an array of strings, got {_safe_repr(req)}")
        elif len(set(req)) != len(req):
            errors.append(
                f"{path}.required: duplicate required keys are forbidden ({_safe_repr(req)})"
            )

    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, Mapping):
            errors.append(f"{path}.properties: must be an object, got {_safe_repr(props)}")
        else:
            for key, sub in props.items():
                if not isinstance(key, str):
                    errors.append(
                        f"{path}.properties: property key must be a string, got {_safe_repr(key)}"
                    )
                    continue
                errors.extend(
                    _validate_schema_structure(
                        sub, f"{path}.properties.{_safe_repr(key)}", root_schema, active_refs
                    )
                )

    if "additionalProperties" in schema:
        addl = schema["additionalProperties"]
        if isinstance(addl, bool):
            pass
        elif isinstance(addl, Mapping):
            errors.extend(
                _validate_schema_structure(
                    addl, f"{path}.additionalProperties", root_schema, active_refs
                )
            )
        else:
            errors.append(
                f"{path}.additionalProperties: must be a boolean or object, got {_safe_repr(addl)}"
            )

    if "items" in schema:
        errors.extend(
            _validate_schema_structure(schema["items"], f"{path}.items", root_schema, active_refs)
        )

    for comb_kw in ("allOf", "oneOf"):
        if comb_kw in schema:
            comb = schema[comb_kw]
            if not isinstance(comb, list) or not comb:
                errors.append(f"{path}.{comb_kw}: must be a non-empty array, got {_safe_repr(comb)}")
            else:
                for idx, sub in enumerate(comb):
                    errors.extend(
                        _validate_schema_structure(
                            sub, f"{path}.{comb_kw}[{idx}]", root_schema, active_refs
                        )
                    )

    for branch in ("if", "then", "else"):
        if branch in schema:
            errors.extend(
                _validate_schema_structure(
                    schema[branch], f"{path}.{branch}", root_schema, active_refs
                )
            )

    return errors


@_scrub_returned_errors
def validate_schema_structure(
    schema: Any,
    path: str = "$",
    root_schema: Mapping[str, Any] | None = None,
    active_refs: frozenset[str] = frozenset(),
) -> list[str]:
    """Recursively pre-validate the entire schema tree before evaluating any payload.

    Fails closed if ANY unsupported JSON Schema keyword, invalid keyword shape, dangling `$ref`,
    external `$ref`, or cyclic `$ref` appears anywhere in the schema (including inside `$defs`,
    `oneOf`, `allOf`, `if`/`then`/`else`, `properties`, `additionalProperties`, or `items`).
    """
    return _validate_schema_structure(schema, path, root_schema, active_refs)


def _eval_schema_node(
    instance: Any,
    schema: Mapping[str, Any],
    path: str,
    root_schema: Mapping[str, Any],
    active_refs: frozenset[str] = frozenset(),
    secret_context: bool = False,
) -> list[str]:
    errors: list[str] = []
    in_secret = secret_context or _is_secret_path(path)

    if "$ref" in schema:
        def_name, target, ref_err = _resolve_local_ref(schema["$ref"], root_schema)
        if ref_err is not None or def_name is None or target is None:
            errors.append(f"{path}: {ref_err or 'invalid $ref'}")
        elif def_name in active_refs:
            errors.append(f"{path}: cyclic $ref {_safe_repr(schema['$ref'])}")
        else:
            errors.extend(
                _eval_schema_node(
                    instance,
                    target,
                    path,
                    root_schema,
                    active_refs | {def_name},
                    secret_context=in_secret,
                )
            )

    if "type" in schema:
        raw_types = schema["type"]
        allowed_types = [raw_types] if isinstance(raw_types, str) else list(raw_types)
        if not any(_matches_schema_type(instance, t) for t in allowed_types):
            errors.append(
                f"{path}: expected type {_safe_repr(raw_types)}, got {type(instance).__name__} ({_safe_repr(instance, path=path, force_redact=in_secret)})"
            )
            return errors

    if "const" in schema:
        if not _json_value_equal(instance, schema["const"]):
            errors.append(
                f"{path}: expected const {_safe_repr(schema['const'])}, got {_safe_repr(instance, path=path, force_redact=in_secret)}"
            )

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not any(
            _json_value_equal(instance, v) for v in enum_vals
        ):
            errors.append(
                f"{path}: value {_safe_repr(instance, path=path, force_redact=in_secret)} not in enum {_safe_repr(enum_vals)}"
            )

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and not _match_schema_pattern(schema["pattern"], instance):
            errors.append(
                f"{path}: string {_safe_repr(instance, path=path, force_redact=in_secret)} does not match pattern {_safe_repr(schema['pattern'])}"
            )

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
                    errors.append(
                        f"{path}: value {_safe_repr(instance, path=path, force_redact=in_secret)} {op_desc} {kw} {_safe_repr(schema[kw])}"
                    )

    if isinstance(instance, Mapping):
        for req_key in schema.get("required") or []:
            if req_key not in instance:
                errors.append(f"{path}: missing required key {_safe_repr(req_key)}")
        props = schema.get("properties") or {}
        for key, prop_schema in props.items():
            if key in instance:
                key_secret = in_secret or (isinstance(key, str) and _is_secret_path(key))
                errors.extend(
                    _eval_schema_node(
                        instance[key],
                        prop_schema,
                        f"{path}.{_redact_secret_segment(key)}",
                        root_schema,
                        active_refs,
                        secret_context=key_secret,
                    )
                )
        addl = schema.get("additionalProperties", True)
        if addl is False:
            extra = sorted(_safe_repr(k) for k in (set(instance.keys()) - set(props.keys())))
            if extra:
                errors.append(f"{path}: unexpected additionalProperties {extra}")
        elif isinstance(addl, Mapping):
            for key in sorted(set(instance.keys()) - set(props.keys()), key=_safe_repr):
                key_secret = in_secret or (isinstance(key, str) and _is_secret_path(key))
                child_path = (
                    f"{path}.{key}"
                    if isinstance(key, str) and not _is_secret_string(key)
                    else f"{path}[{_safe_repr(key)}]"
                )
                errors.extend(
                    _eval_schema_node(
                        instance[key],
                        addl,
                        child_path,
                        root_schema,
                        active_refs,
                        secret_context=key_secret,
                    )
                )

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if "items" in schema:
            item_schema = schema["items"]
            for idx, item in enumerate(instance):
                errors.extend(
                    _eval_schema_node(
                        item,
                        item_schema,
                        f"{path}[{idx}]",
                        root_schema,
                        active_refs,
                        secret_context=in_secret,
                    )
                )

    if "allOf" in schema:
        for sub in schema["allOf"]:
            errors.extend(
                _eval_schema_node(
                    instance, sub, path, root_schema, active_refs, secret_context=in_secret
                )
            )

    if "oneOf" in schema:
        branch_errors: list[list[str]] = []
        matches = 0
        for sub in schema["oneOf"]:
            errs = _eval_schema_node(
                instance, sub, path, root_schema, active_refs, secret_context=in_secret
            )
            branch_errors.append(errs)
            if not errs:
                matches += 1
        if matches == 0:
            preview = "; ".join(
                f"branch[{i}]: {errs[0]}" for i, errs in enumerate(branch_errors) if errs
            )
            errors.append(f"{path}: instance did not match any oneOf branch ({preview})")
        elif matches > 1:
            errors.append(f"{path}: instance matched {matches} oneOf branches (must match exactly 1)")

    if "if" in schema:
        if_errors = _eval_schema_node(
            instance, schema["if"], path, root_schema, active_refs, secret_context=in_secret
        )
        if not if_errors:
            if "then" in schema:
                errors.extend(
                    _eval_schema_node(
                        instance,
                        schema["then"],
                        path,
                        root_schema,
                        active_refs,
                        secret_context=in_secret,
                    )
                )
        elif "else" in schema:
            errors.extend(
                _eval_schema_node(
                    instance,
                    schema["else"],
                    path,
                    root_schema,
                    active_refs,
                    secret_context=in_secret,
                )
            )

    return errors


@_scrub_returned_errors
def validate_against_schema(
    instance: Any,
    schema: Mapping[str, Any],
    path: str = "$",
    *,
    root_schema: Mapping[str, Any] | None = None,
) -> list[str]:
    """Fail-closed stdlib JSON Schema Draft 2020-12 evaluator with recursive keyword pre-validation."""
    effective_root = root_schema if root_schema is not None else schema
    struct_errors = validate_schema_structure(effective_root, "$", effective_root)
    if struct_errors:
        return _sanitize_errors(struct_errors)
    if schema is not effective_root:
        sub_struct_errors = validate_schema_structure(schema, path, effective_root)
        if sub_struct_errors:
            return _sanitize_errors(sub_struct_errors)
    return _sanitize_errors(_eval_schema_node(instance, schema, path, effective_root))


def _check_exact_keys(
    obj: Any, expected: frozenset[str], path: str, errors: list[str]
) -> Mapping[str, Any] | None:
    if not isinstance(obj, Mapping):
        errors.append(
            f"{path}: expected object, got {type(obj).__name__} ({_safe_repr(obj, path=path)})"
        )
        return None
    actual = set(obj.keys())
    missing = sorted(expected - actual)
    extra = sorted(_safe_repr(k) for k in (actual - expected))
    if missing:
        errors.append(f"{path}: missing required keys {missing}")
    if extra:
        errors.append(f"{path}: unexpected extra keys {extra} (additionalProperties=false)")
    return obj


def _parse_utc_seconds_timestamp(value: Any, path: str, errors: list[str]) -> datetime | None:
    if not isinstance(value, str) or RFC3339_UTC_SECONDS_RE.fullmatch(value) is None:
        errors.append(
            f"{path}: must be strict UTC RFC3339 whole-second timestamp (YYYY-MM-DDTHH:MM:SSZ), got {_safe_repr(value, path=path)}"
        )
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        errors.append(f"{path}: invalid calendar timestamp {_safe_repr(value, path=path)} ({exc})")
        return None


def _validate_uuid(value: Any, path: str, errors: list[str]) -> str | None:
    if not isinstance(value, str) or UUID_LOWER_RE.fullmatch(value) is None:
        errors.append(
            f"{path}: must be canonical lowercase UUID, got {_safe_repr(value, path=path)}"
        )
        return None
    return value


def _validate_binding_sha256(value: Any, path: str, errors: list[str]) -> str | None:
    if not isinstance(value, str) or BINDING_SHA256_RE.fullmatch(value) is None:
        errors.append(
            f"{path}: must match ^[A-Za-z0-9_-]{{43}}$ (unpadded base64url SHA-256), got {_safe_repr(value, path=path)}"
        )
        return None
    return value


def _validate_optional_vm_cap_minor(value: Any, path: str, errors: list[str]) -> int | None:
    if value is None:
        return None
    if not _is_safe_int(value) or not (0 <= value <= MAX_SAFE_INT):
        errors.append(
            f"{path}: must be null or integer in 0..{MAX_SAFE_INT}, got {_safe_repr(value, path=path)}"
        )
        return None
    return value


@_scrub_returned_errors
def validate_create_schema_document(schema: Any) -> list[str]:
    """Validate `alex-entitlement-create-v1.schema.json` structural and fail-closed guarantees."""
    errors = validate_schema_structure(schema)
    if not isinstance(schema, Mapping):
        return errors

    if schema.get("$schema") != EXPECTED_JSON_SCHEMA_DRAFT:
        errors.append(
            f"$schema must be {EXPECTED_JSON_SCHEMA_DRAFT!r}, got {_safe_repr(schema.get('$schema'))}"
        )
    if not is_valid_public_https_url(schema.get("$id")):
        errors.append(
            f"$id must be a valid public https:// URI, got {_safe_repr(schema.get('$id'))}"
        )
    if schema.get("type") != "object":
        errors.append("root schema type must be 'object'")
    if schema.get("additionalProperties") is not False:
        errors.append("root schema must set additionalProperties=false")

    raw_required = schema.get("required")
    if not isinstance(raw_required, list) or not all(isinstance(k, str) for k in raw_required):
        errors.append(f"root required must be an array of strings, got {_safe_repr(raw_required)}")
    elif set(raw_required) != CREATE_REQUIRED_KEYS:
        errors.append(
            f"root required keys mismatch: expected {sorted(CREATE_REQUIRED_KEYS)}, got {_safe_repr(sorted(set(raw_required)))}"
        )

    props = schema.get("properties")
    if not isinstance(props, Mapping):
        errors.append("root schema missing 'properties' mapping")
        return errors

    if set(props.keys()) != CREATE_ALLOWED_KEYS:
        errors.append(
            f"root properties mismatch: expected {sorted(CREATE_ALLOWED_KEYS)}, got {sorted(_safe_repr(k) for k in props.keys())}"
        )

    vm_cap = props.get("vm_cap_minor")
    if not isinstance(vm_cap, Mapping):
        errors.append("properties.vm_cap_minor missing")
    else:
        if vm_cap.get("minimum") != 0 or vm_cap.get("maximum") != MAX_SAFE_INT:
            errors.append(f"properties.vm_cap_minor must enforce 0..{MAX_SAFE_INT}")

    return _sanitize_errors(errors)


@_scrub_returned_errors
def validate_entitlement_schema_document(schema: Any) -> list[str]:
    """Validate `alex-entitlement-v1.schema.json` structural and fail-closed guarantees."""
    errors = validate_schema_structure(schema)
    if not isinstance(schema, Mapping):
        return errors

    if schema.get("$schema") != EXPECTED_JSON_SCHEMA_DRAFT:
        errors.append(
            f"$schema must be {EXPECTED_JSON_SCHEMA_DRAFT!r}, got {_safe_repr(schema.get('$schema'))}"
        )
    if not is_valid_public_https_url(schema.get("$id")):
        errors.append(
            f"$id must be a valid public https:// URI, got {_safe_repr(schema.get('$id'))}"
        )

    one_of = schema.get("oneOf")
    expected_refs = [{"$ref": "#/$defs/created"}, {"$ref": "#/$defs/list"}]
    if one_of != expected_refs:
        errors.append("root schema must define oneOf=[#/$defs/created, #/$defs/list]")

    defs = schema.get("$defs")
    if not isinstance(defs, Mapping):
        errors.append("root schema missing '$defs' mapping")
        return errors

    for def_name, expected_keys in (
        ("entitlement", ENTITLEMENT_KEYS),
        ("created", CREATED_KEYS),
        ("list", LIST_KEYS),
    ):
        sub = defs.get(def_name)
        if not isinstance(sub, Mapping):
            errors.append(f"$defs.{def_name} missing object schema")
            continue
        if sub.get("type") != "object":
            errors.append(f"$defs.{def_name} must have type='object'")
        if sub.get("additionalProperties") is not False:
            errors.append(f"$defs.{def_name} must set additionalProperties=false")
        sub_req = sub.get("required")
        if not isinstance(sub_req, list) or not all(isinstance(k, str) for k in sub_req):
            errors.append(
                f"$defs.{def_name}.required must be an array of strings, got {_safe_repr(sub_req)}"
            )
        elif set(sub_req) != expected_keys:
            errors.append(f"$defs.{def_name}.required mismatch")

    ent_props = _as_mapping(_as_mapping(defs.get("entitlement")).get("properties"))
    if _as_mapping(ent_props.get("privacy_lane")).get("const") != "private":
        errors.append("$defs.entitlement.properties.privacy_lane must enforce const='private'")
    if _as_mapping(ent_props.get("scope")).get("const") != "inference:invoke":
        errors.append("$defs.entitlement.properties.scope must enforce const='inference:invoke'")

    created_props = _as_mapping(_as_mapping(defs.get("created")).get("properties"))
    if _as_mapping(created_props.get("schema_version")).get("const") != SCHEMA_VERSION:
        errors.append(f"$defs.created.properties.schema_version must enforce const={SCHEMA_VERSION!r}")
    if _as_mapping(created_props.get("api_key_delivery")).get("const") != "one_time_plaintext":
        errors.append("$defs.created.properties.api_key_delivery must enforce const='one_time_plaintext'")

    list_props = _as_mapping(_as_mapping(defs.get("list")).get("properties"))
    if _as_mapping(list_props.get("schema_version")).get("const") != SCHEMA_VERSION:
        errors.append(f"$defs.list.properties.schema_version must enforce const={SCHEMA_VERSION!r}")
    ent_arr = list_props.get("entitlements")
    if not isinstance(ent_arr, Mapping) or ent_arr.get("maxItems") != MAX_LIVE_ENTITLEMENTS:
        errors.append(
            f"$defs.list.properties.entitlements must enforce maxItems={MAX_LIVE_ENTITLEMENTS}"
        )

    return _sanitize_errors(errors)


@_scrub_returned_errors
def validate_create_payload(payload: Any) -> list[str]:
    """Validate `POST /v1/alex/me/entitlements` request payload (`alex.entitlement.create.v1`)."""
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return _sanitize_errors(
            [f"create: expected object, got {type(payload).__name__} ({_safe_repr(payload)})"]
        )

    actual = set(payload.keys())
    missing = sorted(CREATE_REQUIRED_KEYS - actual)
    extra = sorted(_safe_repr(k) for k in (actual - CREATE_ALLOWED_KEYS))
    if missing:
        errors.append(f"create: missing required keys {missing}")
    if extra:
        errors.append(f"create: unexpected extra keys {extra} (additionalProperties=false)")

    if "device_id" in payload:
        _validate_uuid(payload["device_id"], "create.device_id", errors)
    if "vm_id" in payload:
        _validate_uuid(payload["vm_id"], "create.vm_id", errors)
    if "binding_sha256" in payload:
        _validate_binding_sha256(payload["binding_sha256"], "create.binding_sha256", errors)
    if "vm_cap_minor" in payload:
        _validate_optional_vm_cap_minor(payload["vm_cap_minor"], "create.vm_cap_minor", errors)

    return _sanitize_errors(errors)


@_scrub_returned_errors
def validate_entitlement_record(
    record: Any,
    path: str = "entitlement",
    *,
    allowed_statuses: frozenset[str] = ENTITLEMENT_STATUSES,
    generated_at: datetime | None = None,
) -> tuple[list[str], tuple[str | None, str | None, str | None]]:
    """Validate an entitlement record against all RFC-0019 lifecycle, privacy, and temporal invariants.

    Returns `(errors, (entitlement_id, device_id, vm_id))`.
    """
    errors: list[str] = []
    obj = _check_exact_keys(record, ENTITLEMENT_KEYS, path, errors)
    if obj is None:
        return errors, (None, None, None)

    ent_id = _validate_uuid(obj.get("entitlement_id"), f"{path}.entitlement_id", errors)
    dev_id = _validate_uuid(obj.get("device_id"), f"{path}.device_id", errors)
    vm_id = _validate_uuid(obj.get("vm_id"), f"{path}.vm_id", errors)

    status = obj.get("status")
    if not _is_str_in(status, allowed_statuses):
        errors.append(
            f"{path}.status: must be one of {sorted(allowed_statuses)}, got {_safe_repr(status)}"
        )
        status = None

    if obj.get("privacy_lane") != "private":
        errors.append(
            f"{path}.privacy_lane: RFC-0019 requires 'private' (zero silent privacy downgrade), got {_safe_repr(obj.get('privacy_lane'))}"
        )

    if not _is_str_in(obj.get("scheduling"), SCHEDULING_MODES):
        errors.append(
            f"{path}.scheduling: must be one of {sorted(SCHEDULING_MODES)}, got {_safe_repr(obj.get('scheduling'))}"
        )

    if obj.get("scope") != "inference:invoke":
        errors.append(
            f"{path}.scope: must be 'inference:invoke', got {_safe_repr(obj.get('scope'))}"
        )

    _validate_binding_sha256(obj.get("binding_sha256"), f"{path}.binding_sha256", errors)
    if "vm_cap_minor" in obj:
        _validate_optional_vm_cap_minor(obj.get("vm_cap_minor"), f"{path}.vm_cap_minor", errors)

    created_dt = _parse_utc_seconds_timestamp(obj.get("created_at"), f"{path}.created_at", errors)
    lease_dt = _parse_utc_seconds_timestamp(
        obj.get("lease_expires_at"), f"{path}.lease_expires_at", errors
    )
    key_dt = _parse_utc_seconds_timestamp(
        obj.get("key_expires_at"), f"{path}.key_expires_at", errors
    )

    if created_dt is not None and lease_dt is not None:
        if created_dt > lease_dt:
            errors.append(
                f"{path}: created_at ({obj.get('created_at')}) must be <= lease_expires_at ({obj.get('lease_expires_at')})"
            )
        elif status == "pending":
            pending_delta = (lease_dt - created_dt).total_seconds()
            if pending_delta > PENDING_ACTIVATION_DEADLINE_SECONDS:
                errors.append(
                    f"{path}: pending entitlement lease_expires_at - created_at ({pending_delta:.0f}s) "
                    f"exceeds {PENDING_ACTIVATION_DEADLINE_SECONDS}s activation deadline"
                )

    if lease_dt is not None and key_dt is not None and lease_dt > key_dt:
        errors.append(
            f"{path}: lease_expires_at ({obj.get('lease_expires_at')}) must be <= key_expires_at ({obj.get('key_expires_at')})"
        )

    if created_dt is not None and key_dt is not None:
        lifetime_seconds = (key_dt - created_dt).total_seconds()
        if lifetime_seconds < 0:
            errors.append(
                f"{path}: created_at ({obj.get('created_at')}) must be <= key_expires_at ({obj.get('key_expires_at')})"
            )
        elif lifetime_seconds > MAX_KEY_LIFETIME_SECONDS:
            errors.append(
                f"{path}: key_expires_at - created_at ({lifetime_seconds:.0f}s) exceeds 24h ({MAX_KEY_LIFETIME_SECONDS}s) absolute lifetime"
            )

    if generated_at is not None:
        if created_dt is not None and created_dt > generated_at:
            errors.append(
                f"{path}: created_at ({obj.get('created_at')}) cannot be later than generated_at_utc"
            )
        if key_dt is not None and key_dt <= generated_at:
            errors.append(
                f"{path}: expired entitlement key (key_expires_at {obj.get('key_expires_at')} <= generated_at_utc)"
            )
        if lease_dt is not None:
            remaining_lease = (lease_dt - generated_at).total_seconds()
            if remaining_lease <= 0:
                errors.append(
                    f"{path}: expired live lease (lease_expires_at {obj.get('lease_expires_at')} <= generated_at_utc)"
                )
            elif status == "pending" and remaining_lease > PENDING_ACTIVATION_DEADLINE_SECONDS:
                errors.append(
                    f"{path}: pending lease_expires_at - generated_at_utc ({remaining_lease:.0f}s) "
                    f"exceeds {PENDING_ACTIVATION_DEADLINE_SECONDS}s activation deadline"
                )
            elif remaining_lease > ACTIVE_LEASE_WINDOW_SECONDS:
                errors.append(
                    f"{path}: lease_expires_at - generated_at_utc ({remaining_lease:.0f}s) "
                    f"exceeds {ACTIVE_LEASE_WINDOW_SECONDS}s sliding lease window"
                )

    return _sanitize_errors(errors), (ent_id, dev_id, vm_id)


@_scrub_returned_errors
def validate_created_payload(payload: Any) -> list[str]:
    """Validate `POST /v1/alex/me/entitlements` `201 Created` response (`#/$defs/created`)."""
    errors: list[str] = []
    root = _check_exact_keys(payload, CREATED_KEYS, "created", errors)
    if root is None:
        return _sanitize_errors(errors)

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"created.schema_version: must be {SCHEMA_VERSION!r}, got {_safe_repr(root.get('schema_version'), path='created.schema_version')}"
        )
    if not _is_str_in(root.get("contract_status"), CONTRACT_STATUSES):
        errors.append(
            f"created.contract_status: must be one of {sorted(CONTRACT_STATUSES)}, got {_safe_repr(root.get('contract_status'), path='created.contract_status')}"
        )

    api_key = root.get("api_key")
    if not isinstance(api_key, str) or API_KEY_RE.fullmatch(api_key) is None:
        errors.append(
            f"created.api_key: invalid Alex VM API key format, got {_safe_repr(api_key, path='created.api_key')}"
        )

    if root.get("api_key_delivery") != "one_time_plaintext":
        errors.append(
            f"created.api_key_delivery: must be 'one_time_plaintext', got {_safe_repr(root.get('api_key_delivery'), path='created.api_key_delivery')}"
        )

    ent_errors, _ = validate_entitlement_record(
        root.get("entitlement"),
        path="created.entitlement",
        allowed_statuses=frozenset({"pending"}),
    )
    errors.extend(ent_errors)
    return _sanitize_errors(errors)


@_scrub_returned_errors
def validate_list_payload(payload: Any) -> list[str]:
    """Validate `GET /v1/alex/me/entitlements` `200 OK` live list response (`#/$defs/list`)."""
    errors: list[str] = []
    root = _check_exact_keys(payload, LIST_KEYS, "list", errors)
    if root is None:
        return errors

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"list.schema_version: must be {SCHEMA_VERSION!r}, got {_safe_repr(root.get('schema_version'))}"
        )
    if not _is_str_in(root.get("contract_status"), CONTRACT_STATUSES):
        errors.append(
            f"list.contract_status: must be one of {sorted(CONTRACT_STATUSES)}, got {_safe_repr(root.get('contract_status'))}"
        )

    generated_dt = _parse_utc_seconds_timestamp(
        root.get("generated_at_utc"), "list.generated_at_utc", errors
    )

    items = root.get("entitlements")
    if not isinstance(items, list):
        errors.append(
            f"list.entitlements: expected array, got {type(items).__name__} ({_safe_repr(items)})"
        )
        return errors

    if len(items) > MAX_LIVE_ENTITLEMENTS:
        errors.append(
            f"list.entitlements: length {len(items)} exceeds maxItems {MAX_LIVE_ENTITLEMENTS}"
        )

    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for idx, item in enumerate(items):
        item_errors, (ent_id, dev_id, vm_id) = validate_entitlement_record(
            item,
            path=f"list.entitlements[{idx}]",
            allowed_statuses=LIVE_ENTITLEMENT_STATUSES,
            generated_at=generated_dt,
        )
        errors.extend(item_errors)
        if ent_id is not None:
            if ent_id in seen_ids:
                errors.append(
                    f"list.entitlements[{idx}]: duplicate entitlement_id {_safe_repr(ent_id)}"
                )
            else:
                seen_ids.add(ent_id)
        if dev_id is not None and vm_id is not None:
            pair = (dev_id, vm_id)
            if pair in seen_pairs:
                errors.append(
                    f"list.entitlements[{idx}]: duplicate live (device_id, vm_id) pair ({dev_id}, {vm_id})"
                )
            else:
                seen_pairs.add(pair)

    return _sanitize_errors(errors)


@_scrub_returned_errors
def validate_create_document(payload: Any, create_schema: Any) -> list[str]:
    if not isinstance(create_schema, Mapping):
        return _sanitize_errors(
            [f"[schema] $: schema node must be an object, got {_safe_repr(create_schema)}"]
        )
    errors = [f"[schema] {e}" for e in validate_against_schema(payload, create_schema)]
    errors.extend(validate_create_payload(payload))
    return _sanitize_errors(errors)


@_scrub_returned_errors
def validate_created_document(payload: Any, entitlement_schema: Any) -> list[str]:
    if not isinstance(entitlement_schema, Mapping):
        return _sanitize_errors(
            [f"[schema] $: schema node must be an object, got {_safe_repr(entitlement_schema)}"]
        )
    errors = [f"[schema] {e}" for e in validate_against_schema(payload, entitlement_schema)]
    defs = entitlement_schema.get("$defs")
    if isinstance(defs, Mapping) and isinstance(defs.get("created"), Mapping):
        errors.extend(
            f"[schema:created] {e}"
            for e in validate_against_schema(
                payload, defs["created"], root_schema=entitlement_schema
            )
        )
    errors.extend(validate_created_payload(payload))
    return _sanitize_errors(errors)


@_scrub_returned_errors
def validate_list_document(payload: Any, entitlement_schema: Any) -> list[str]:
    if not isinstance(entitlement_schema, Mapping):
        return _sanitize_errors(
            [f"[schema] $: schema node must be an object, got {_safe_repr(entitlement_schema)}"]
        )
    errors = [f"[schema] {e}" for e in validate_against_schema(payload, entitlement_schema)]
    defs = entitlement_schema.get("$defs")
    if isinstance(defs, Mapping) and isinstance(defs.get("list"), Mapping):
        errors.extend(
            f"[schema:list] {e}"
            for e in validate_against_schema(
                payload, defs["list"], root_schema=entitlement_schema
            )
        )
    errors.extend(validate_list_payload(payload))
    return _sanitize_errors(errors)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--create-schema",
        type=Path,
        default=DEFAULT_CREATE_SCHEMA_PATH,
        help="Path to alex-entitlement-create-v1.schema.json",
    )
    ap.add_argument(
        "--entitlement-schema",
        type=Path,
        default=DEFAULT_ENTITLEMENT_SCHEMA_PATH,
        help="Path to alex-entitlement-v1.schema.json",
    )
    ap.add_argument(
        "--create-payload",
        type=Path,
        action="append",
        default=None,
        help="Create request payload JSON file(s) to validate",
    )
    ap.add_argument(
        "--created-payload",
        type=Path,
        action="append",
        default=None,
        help="Created response payload JSON file(s) to validate",
    )
    ap.add_argument(
        "--list-payload",
        type=Path,
        action="append",
        default=None,
        help="List response payload JSON file(s) to validate",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Validate both schemas and all entitlement fixture/payload files and exit non-zero on any violation",
    )
    args = ap.parse_args(argv)

    create_targets = args.create_payload if args.create_payload else [DEFAULT_CREATE_FIXTURE_PATH]
    created_targets = (
        args.created_payload if args.created_payload else [DEFAULT_CREATED_FIXTURE_PATH]
    )
    list_targets = args.list_payload if args.list_payload else [DEFAULT_LIST_FIXTURE_PATH]

    all_errors: list[str] = []

    try:
        create_schema_doc = load_strict_json(args.create_schema)
    except EntitlementContractError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    try:
        entitlement_schema_doc = load_strict_json(args.entitlement_schema)
    except EntitlementContractError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    for err in validate_create_schema_document(create_schema_doc):
        all_errors.append(f"{args.create_schema}: {err}")
    for err in validate_entitlement_schema_document(entitlement_schema_doc):
        all_errors.append(f"{args.entitlement_schema}: {err}")

    for path in create_targets:
        try:
            payload = load_strict_json(path)
        except EntitlementContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_create_document(payload, create_schema_doc):
            all_errors.append(f"{path}: {err}")

    for path in created_targets:
        try:
            payload = load_strict_json(path)
        except EntitlementContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_created_document(payload, entitlement_schema_doc):
            all_errors.append(f"{path}: {err}")

    for path in list_targets:
        try:
            payload = load_strict_json(path)
        except EntitlementContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_list_document(payload, entitlement_schema_doc):
            all_errors.append(f"{path}: {err}")

    if all_errors:
        print(
            f"FAILED alex.entitlement.v1 validation ({len(all_errors)} errors):",
            file=sys.stderr,
        )
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    total_payloads = len(create_targets) + len(created_targets) + len(list_targets)
    print(
        f"OK {args.create_schema.name}, {args.entitlement_schema.name}, and "
        f"{total_payloads} RFC-0019 entitlement payload(s) verified "
        f"(schema={SCHEMA_VERSION}, schema+invariants fail-closed passed)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
