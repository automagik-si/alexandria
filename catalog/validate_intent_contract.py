#!/usr/bin/env python3
"""Fail-closed validator for the RFC-0020 Safe Billing & Consent Mutation Protocol.

Evaluates request/response payloads against ALL THREE JSON Schema Draft 2020-12 files:
  - `catalog/schemas/alex-intent-create-v1.schema.json` (`POST /v1/alex/me/intents` request)
  - `catalog/schemas/alex-intent-v1.schema.json` (`GET /v1/alex/me/intents/{id}` read snapshot)
  - `catalog/schemas/alex-intent-confirm-v1.schema.json` (`POST /v1/alex/me/intents/{id}/confirm` request)
via a fail-closed stdlib recursive schema pre-validator + evaluator supporting `$defs`, `$ref`
(internal `#/$defs/*` with cycle & dangling-ref rejection), `oneOf`, `allOf`, `if`/`then`/`else`,
`type`, `const`, `enum`, `minLength`, `maxLength`, `pattern` (`re.ASCII`), `minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, `required`, `properties`, `additionalProperties`, `items`,
`minItems`, and `maxItems` — AND all RFC-0020 semantic & cryptographic invariants:
  - Strict JSON parsing: rejects duplicate object keys, `NaN`/`Infinity`, numeric tokens > 64 chars,
    out-of-range exponents, and non-canonical float/scientific integers (`1.0`, `1e2`) cleanly
  - Safe error rendering (`_safe_repr`) on every untrusted value so hostile huge ints (`10**4499`)
    or oversized Decimals never raise uncaught `ValueError`/`OverflowError`/`TypeError`
  - Broad secret redaction: redacts `sk-[A-Za-z0-9_-]+` tokens and any `confirmation_token` /
    `hmac` / `secret` / `api_key` path values as `<redacted-secret>` on every return path
  - RFC 8785 JCS canonicalization and exact `canonical_params_hash == SHA256(JCS(params))`
  - `review_text_contribution` create checks: exact `SHA256(UTF-8(text)) == text_sha256` and
    non-whitespace-only draft text (1..8192 chars); read snapshot strictly omits raw `text`
  - Risk-asymmetric `required_assurance` enforcement:
      * Protective (`session_one_click`): `change_monthly_cap` lowering (`target < current`),
        `pause_spending`, `revoke_commons_and_tombstone`
      * Spend-increasing / public-exposure (`step_up_webauthn_or_reauth`): `change_monthly_cap`
        raising (`target > current`), `resume_spending`, `review_text_contribution`
      * Equal cap (`target == current`) rejected fail-closed as `NO_CHANGE`
  - Intent TTL bound: `0 < expires_at_unix - issued_at_unix <= 120` seconds

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation, Overflow
from fractions import Fraction
from functools import wraps
import hashlib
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
    REPO_ROOT / "catalog" / "schemas" / "alex-intent-create-v1.schema.json"
)
DEFAULT_INTENT_SCHEMA_PATH = (
    REPO_ROOT / "catalog" / "schemas" / "alex-intent-v1.schema.json"
)
DEFAULT_CONFIRM_SCHEMA_PATH = (
    REPO_ROOT / "catalog" / "schemas" / "alex-intent-confirm-v1.schema.json"
)
DEFAULT_CREATE_FIXTURE_PATH = (
    REPO_ROOT / "catalog" / "fixtures" / "alex-intent-create-v1.sample.json"
)
DEFAULT_INTENT_FIXTURE_PATH = (
    REPO_ROOT / "catalog" / "fixtures" / "alex-intent-v1.sample.json"
)
DEFAULT_CONFIRM_FIXTURE_PATH = (
    REPO_ROOT / "catalog" / "fixtures" / "alex-intent-confirm-v1.sample.json"
)

SCHEMA_VERSION = "alex.intent.v1"
EXPECTED_JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

UUID_LOWER_RE = re.compile(
    r"\A[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z", re.ASCII
)
ACCOUNT_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z", re.ASCII)
PERIOD_ID_RE = re.compile(r"\A[0-9]{4}-[0-9]{2}\Z", re.ASCII)
CURRENCY_RE = re.compile(r"\A[A-Z]{3}\Z", re.ASCII)
HEX64_LOWER_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)
SOURCE_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", re.ASCII)
CONSENT_NOTICE_VERSION_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z", re.ASCII)
ALPHA_TLD_RE = re.compile(r"\A[A-Za-z]{2,63}\Z", re.ASCII)
HTTPS_URL_RE = re.compile(
    r"\Ahttps://(?:(?![Xx][Nn]--)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}(?:/[!-~]*)?\Z",
    re.ASCII,
)

CONTRACT_STATUSES = frozenset({"proposal_contract", "shadow_enforcement", "live_enforcement"})
VALID_ACTIONS = frozenset(
    {
        "change_monthly_cap",
        "pause_spending",
        "resume_spending",
        "revoke_commons_and_tombstone",
        "review_text_contribution",
    }
)
EMPTY_PARAM_ACTIONS = frozenset(
    {
        "pause_spending",
        "resume_spending",
        "revoke_commons_and_tombstone",
    }
)
ASSURANCE_LEVELS = frozenset({"session_one_click", "step_up_webauthn_or_reauth"})
INTENT_STATUSES = frozenset({"pending", "confirmed", "cancelled", "expired", "stale"})

CREATE_KEYS = frozenset({"schema_version", "action", "params"})
INTENT_KEYS = frozenset(
    {
        "schema_version",
        "contract_status",
        "intent_id",
        "account_id",
        "state_version",
        "period_id",
        "currency",
        "minor_unit_exponent",
        "current_cap_minor",
        "action",
        "params",
        "canonical_params_hash",
        "required_assurance",
        "issued_at_unix",
        "expires_at_unix",
        "status",
    }
)
CONFIRM_KEYS = frozenset(
    {
        "schema_version",
        "state_version",
        "canonical_params_hash",
        "confirmation_token",
    }
)
CAP_PARAM_KEYS = frozenset({"monthly_cap_minor"})
REVIEW_CREATE_PARAM_KEYS = frozenset(
    {"source_id", "text_sha256", "consent_notice_version", "text"}
)
REVIEW_SNAPSHOT_PARAM_KEYS = frozenset({"source_id", "text_sha256", "consent_notice_version"})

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
MAX_MINOR_UNIT_EXPONENT = 6
MAX_REVIEW_TEXT_LENGTH = 8192
MAX_INTENT_TTL_SECONDS = 120

MAX_JSON_NUMBER_CHARS = 64
MAX_JSON_EXPONENT = 100
MAX_INMEM_INT_BITS = 4096
MAX_DECIMAL_EXPONENT_FOR_FRACTION = 100
MAX_JCS_DEPTH = 64
FORBIDDEN_HOST_SUFFIXES = (".localhost", ".local", ".internal")


class IntentContractError(ValueError):
    """Raised when an RFC-0020 schema, payload, or JCS input violates any hard invariant."""


EMBEDDED_SECRET_RE = re.compile(r"sk-[A-Za-z0-9_-]+", re.IGNORECASE | re.ASCII)
SECRET_PATH_TOKENS = ("confirmation_token", "hmac", "secret", "api_key")


def _is_secret_path(path: str) -> bool:
    if not path:
        return False
    seg = path.rsplit(".", 1)[-1]
    if "[" in seg:
        seg = seg.rsplit("[", 1)[-1].rstrip("]")
    seg = seg.strip().strip("'\"").lower()
    return any(tok in seg for tok in SECRET_PATH_TOKENS)


def _is_secret_string(value: str) -> bool:
    return EMBEDDED_SECRET_RE.search(value) is not None


def _redact_secret_segment(segment: Any) -> str:
    if isinstance(segment, str):
        return "<redacted-secret>" if _is_secret_string(segment) else segment
    return _safe_repr(segment)


def _sanitize_text(text: str) -> str:
    return EMBEDDED_SECRET_RE.sub("<redacted-secret>", text)


def _sanitize_errors(errors: list[str]) -> list[str]:
    return [_sanitize_text(err) for err in errors]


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
    raise IntentContractError(
        f"Non-standard JSON numeric constant is forbidden: {_safe_repr(constant)}"
    )


def _no_duplicate_keys_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise IntentContractError(
                f"Duplicate JSON object key is forbidden: {_safe_repr(key)}"
            )
        obj[key] = value
    return obj


def _parse_strict_int(token: str) -> int:
    if len(token) > MAX_JSON_NUMBER_CHARS:
        raise IntentContractError(
            f"JSON integer token exceeds max length {MAX_JSON_NUMBER_CHARS} chars"
        )
    try:
        return int(token)
    except ValueError as exc:
        raise IntentContractError("Invalid JSON integer token") from exc


def _parse_strict_float(token: str) -> Decimal:
    if len(token) > MAX_JSON_NUMBER_CHARS:
        raise IntentContractError(
            f"JSON number token exceeds max length {MAX_JSON_NUMBER_CHARS} chars"
        )
    try:
        dec = Decimal(token)
    except (InvalidOperation, Overflow, ValueError) as exc:
        raise IntentContractError("Invalid JSON number token") from exc
    if not dec.is_finite():
        raise IntentContractError("Non-finite JSON number token is forbidden")
    if dec != 0 and abs(dec.adjusted()) > MAX_JSON_EXPONENT:
        raise IntentContractError(
            f"JSON number exponent exceeds safe bound +/-{MAX_JSON_EXPONENT}"
        )
    return dec


def loads_strict_json(raw: str, *, source: str = "<string>") -> Any:
    """Parse JSON fail-closed: reject duplicate keys, NaN/Infinity, huge/overflow numeric tokens."""
    safe_source = _sanitize_text(str(source))
    try:
        return json.loads(
            raw,
            parse_constant=_reject_json_constant,
            parse_float=_parse_strict_float,
            parse_int=_parse_strict_int,
            object_pairs_hook=_no_duplicate_keys_pairs_hook,
        )
    except json.JSONDecodeError as exc:
        raise IntentContractError(
            f"Invalid JSON in {safe_source}: {_sanitize_text(str(exc))}"
        ) from exc


def load_strict_json(path: Path) -> Any:
    safe_path = _sanitize_text(str(path))
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise IntentContractError(
            f"Failed to read JSON file {safe_path}: {_sanitize_text(str(exc))}"
        ) from exc
    return loads_strict_json(raw, source=safe_path)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _is_safe_int(value: Any) -> bool:
    return _is_strict_int(value) and value.bit_length() <= MAX_INMEM_INT_BITS


def _is_str_in(value: Any, allowed: frozenset[str]) -> bool:
    return isinstance(value, str) and value in allowed


def _has_lone_surrogate(value: str) -> bool:
    try:
        value.encode("utf-8")
        return False
    except UnicodeEncodeError:
        return True


def canonicalize_jcs(value: Any, *, _depth: int = 0) -> str:
    """Serialize JSON value using RFC 8785 JCS (UTF-16 code unit key sort, minimal escapes).

    Restricted to Alexandria's canonical integer/string/boolean/null/array/object wire profile
    so floats and huge out-of-range integers fail closed as `IntentContractError`.
    """
    if _depth > MAX_JCS_DEPTH:
        raise IntentContractError(f"JCS nesting depth exceeded {MAX_JCS_DEPTH}")
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        if value.bit_length() > MAX_INMEM_INT_BITS:
            raise IntentContractError(
                f"JCS integer exceeds safe bit-length limit ({MAX_INMEM_INT_BITS} bits)"
            )
        return str(value)
    if isinstance(value, str):
        if _has_lone_surrogate(value):
            raise IntentContractError("JCS string contains invalid lone UTF-16 surrogate")
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(canonicalize_jcs(item, _depth=_depth + 1) for item in value) + "]"
    if isinstance(value, Mapping):
        items: list[tuple[bytes, str, Any]] = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise IntentContractError(f"JCS object key must be string, got {type(k).__name__}")
            if _has_lone_surrogate(k):
                raise IntentContractError("JCS object key contains invalid lone UTF-16 surrogate")
            items.append((k.encode("utf-16-be"), k, v))
        items.sort(key=lambda entry: entry[0])
        rendered = ",".join(
            f"{json.dumps(k, ensure_ascii=False)}:{canonicalize_jcs(v, _depth=_depth + 1)}"
            for _, k, v in items
        )
        return "{" + rendered + "}"
    raise IntentContractError(f"Unsupported type for RFC 8785 JCS: {type(value).__name__}")


def compute_canonical_params_hash(params: Mapping[str, Any]) -> str:
    """Compute lowercase 64-hex `SHA256(JCS(authoritative_params))`."""
    if not isinstance(params, Mapping):
        raise IntentContractError("authoritative_params must be a JSON object")
    jcs_bytes = canonicalize_jcs(params).encode("utf-8")
    return hashlib.sha256(jcs_bytes).hexdigest()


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
    """Iterative type-aware JSON Schema equality (zero RecursionError at 550+ depth).

    Bools never equal numbers; numbers compare via exact Fraction; containers are walked
    iteratively on an explicit stack rather than Python's recursive `==`.
    """
    stack: list[tuple[Any, Any]] = [(a, b)]
    while stack:
        left, right = stack.pop()
        if isinstance(left, bool) or isinstance(right, bool):
            if type(left) is not type(right) or left != right:
                return False
            continue
        fa, ea = _to_schema_fraction(left)
        fb, eb = _to_schema_fraction(right)
        if ea is not None or eb is not None:
            return False
        if fa is not None and fb is not None:
            if fa != fb:
                return False
            continue
        if (fa is None) != (fb is None):
            return False
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            if len(left) != len(right) or set(left.keys()) != set(right.keys()):
                return False
            for key in left:
                stack.append((left[key], right[key]))
            continue
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                return False
            for lx, rx in zip(left, right):
                stack.append((lx, rx))
            continue
        if type(left) is not type(right) or left != right:
            return False
    return True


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
    ref: Any, root_schema: Any, *, force_redact: bool = False
) -> tuple[str | None, Mapping[str, Any] | None, str | None]:
    """Resolve an internal `#/$defs/<name>` reference fail-closed."""
    rendered_ref = _safe_repr(ref, force_redact=force_redact)
    if not isinstance(root_schema, Mapping):
        return None, None, f"root_schema must be an object to resolve $ref {rendered_ref}"
    if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
        return None, None, f"unsupported $ref {rendered_ref} (only '#/$defs/<name>' is permitted)"
    def_name = ref[len("#/$defs/") :]
    if not def_name or "/" in def_name or "~" in def_name:
        return None, None, f"malformed $ref {rendered_ref}"
    defs = root_schema.get("$defs")
    if not isinstance(defs, Mapping) or def_name not in defs:
        return None, None, f"dangling $ref {rendered_ref} (not found in root $defs)"
    target = defs[def_name]
    if not isinstance(target, Mapping):
        return None, None, f"$ref target {rendered_ref} must be a schema object"
    return def_name, target, None


def _validate_schema_structure(
    schema: Any,
    path: str = "$",
    root_schema: Any = None,
    active_refs: frozenset[str] = frozenset(),
    secret_context: bool = False,
) -> list[str]:
    """Undecorated recursive schema pre-validator (avoids per-frame decorator stack overhead)."""
    in_secret = secret_context or _is_secret_path(path)
    if not isinstance(schema, Mapping):
        return [
            f"{path}: schema node must be an object, got {_safe_repr(schema, path=path, force_redact=in_secret)}"
        ]

    if root_schema is None:
        root_schema = schema
    elif not isinstance(root_schema, Mapping):
        return [f"$: root_schema must be an object, got {_safe_repr(root_schema)}"]

    errors: list[str] = []
    unknown_kw = sorted(_safe_repr(k) for k in (set(schema.keys()) - SUPPORTED_SCHEMA_KEYWORDS))
    if unknown_kw:
        errors.append(f"{path}: unsupported JSON Schema keyword(s) {unknown_kw}")

    for str_kw in ("$schema", "$id", "title", "description", "format"):
        if str_kw in schema and not isinstance(schema[str_kw], str):
            errors.append(
                f"{path}.{str_kw}: must be a string, got {_safe_repr(schema[str_kw], path=path, force_redact=in_secret)}"
            )

    if "$defs" in schema:
        defs = schema["$defs"]
        if not isinstance(defs, Mapping):
            errors.append(
                f"{path}.$defs: must be an object, got {_safe_repr(defs, path=path, force_redact=in_secret)}"
            )
        else:
            for def_name, sub in defs.items():
                if not isinstance(def_name, str):
                    errors.append(
                        f"{path}.$defs: definition key must be a string, got {_safe_repr(def_name)}"
                    )
                    continue
                def_secret = in_secret or _is_secret_path(def_name)
                errors.extend(
                    _validate_schema_structure(
                        sub,
                        f"{path}.$defs.{_safe_repr(def_name)}",
                        root_schema,
                        active_refs,
                        secret_context=def_secret,
                    )
                )

    if "$ref" in schema:
        def_name, target, ref_err = _resolve_local_ref(
            schema["$ref"], root_schema, force_redact=in_secret
        )
        if ref_err is not None:
            errors.append(f"{path}.$ref: {_sanitize_text(ref_err)}")
        elif def_name is not None and target is not None:
            if def_name in active_refs:
                errors.append(
                    f"{path}.$ref: cyclic reference to {_safe_repr(schema['$ref'], path=path, force_redact=in_secret)}"
                )
            else:
                def_secret = in_secret or _is_secret_path(def_name)
                errors.extend(
                    _validate_schema_structure(
                        target,
                        f"{path}->$defs.{_redact_secret_segment(def_name)}",
                        root_schema,
                        active_refs | {def_name},
                        secret_context=def_secret,
                    )
                )

    if "type" in schema:
        raw_types = schema["type"]
        if isinstance(raw_types, str):
            if raw_types not in VALID_PRIMITIVE_TYPES:
                errors.append(
                    f"{path}.type: invalid type {_safe_repr(raw_types, path=path, force_redact=in_secret)}"
                )
        elif isinstance(raw_types, list) and raw_types:
            for idx, item in enumerate(raw_types):
                if not isinstance(item, str) or item not in VALID_PRIMITIVE_TYPES:
                    errors.append(
                        f"{path}.type[{idx}]: invalid type {_safe_repr(item, path=path, force_redact=in_secret)}"
                    )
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
                    f"{path}.{int_kw}: must be a bounded non-negative integer, got {_safe_repr(val, path=path, force_redact=in_secret)}"
                )

    for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if num_kw in schema:
            frac, err = _to_schema_fraction(schema[num_kw])
            if frac is None or err is not None:
                errors.append(
                    f"{path}.{num_kw}: invalid numeric bound {_safe_repr(schema[num_kw], path=path, force_redact=in_secret)}"
                )

    if "pattern" in schema:
        pat = schema["pattern"]
        if not isinstance(pat, str):
            errors.append(
                f"{path}.pattern: must be a string, got {_safe_repr(pat, path=path, force_redact=in_secret)}"
            )
        else:
            try:
                re.compile(pat, re.ASCII)
            except (re.error, ValueError, OverflowError) as exc:
                errors.append(
                    f"{path}.pattern: invalid regex {_safe_repr(pat, path=path, force_redact=in_secret)} ({_sanitize_text(str(exc))})"
                )

    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            errors.append(
                f"{path}.required: must be an array of strings, got {_safe_repr(req, path=path, force_redact=in_secret)}"
            )
        elif len(set(req)) != len(req):
            errors.append(
                f"{path}.required: duplicate required keys are forbidden ({_safe_repr(req, path=path, force_redact=in_secret)})"
            )

    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, Mapping):
            errors.append(
                f"{path}.properties: must be an object, got {_safe_repr(props, path=path, force_redact=in_secret)}"
            )
        else:
            for key, sub in props.items():
                if not isinstance(key, str):
                    errors.append(
                        f"{path}.properties: property key must be a string, got {_safe_repr(key)}"
                    )
                    continue
                key_secret = in_secret or _is_secret_path(key)
                errors.extend(
                    _validate_schema_structure(
                        sub,
                        f"{path}.properties.{_safe_repr(key)}",
                        root_schema,
                        active_refs,
                        secret_context=key_secret,
                    )
                )

    if "additionalProperties" in schema:
        addl = schema["additionalProperties"]
        if isinstance(addl, bool):
            pass
        elif isinstance(addl, Mapping):
            errors.extend(
                _validate_schema_structure(
                    addl,
                    f"{path}.additionalProperties",
                    root_schema,
                    active_refs,
                    secret_context=in_secret,
                )
            )
        else:
            errors.append(
                f"{path}.additionalProperties: must be a boolean or object, got {_safe_repr(addl, path=path, force_redact=in_secret)}"
            )

    if "items" in schema:
        errors.extend(
            _validate_schema_structure(
                schema["items"],
                f"{path}.items",
                root_schema,
                active_refs,
                secret_context=in_secret,
            )
        )

    for comb_kw in ("allOf", "oneOf"):
        if comb_kw in schema:
            comb = schema[comb_kw]
            if not isinstance(comb, list) or not comb:
                errors.append(
                    f"{path}.{comb_kw}: must be a non-empty array, got {_safe_repr(comb, path=path, force_redact=in_secret)}"
                )
            else:
                for idx, sub in enumerate(comb):
                    errors.extend(
                        _validate_schema_structure(
                            sub,
                            f"{path}.{comb_kw}[{idx}]",
                            root_schema,
                            active_refs,
                            secret_context=in_secret,
                        )
                    )

    for branch in ("if", "then", "else"):
        if branch in schema:
            errors.extend(
                _validate_schema_structure(
                    schema[branch],
                    f"{path}.{branch}",
                    root_schema,
                    active_refs,
                    secret_context=in_secret,
                )
            )

    return errors


@_scrub_returned_errors
def validate_schema_structure(
    schema: Any,
    path: str = "$",
    root_schema: Any = None,
    active_refs: frozenset[str] = frozenset(),
) -> list[str]:
    """Recursively pre-validate the entire schema tree before evaluating any payload."""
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
        def_name, target, ref_err = _resolve_local_ref(
            schema["$ref"], root_schema, force_redact=in_secret
        )
        if ref_err is not None or def_name is None or target is None:
            errors.append(f"{path}: {_sanitize_text(ref_err or 'invalid $ref')}")
        elif def_name in active_refs:
            errors.append(
                f"{path}: cyclic $ref {_safe_repr(schema['$ref'], path=path, force_redact=in_secret)}"
            )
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
                f"{path}: expected const {_safe_repr(schema['const'], force_redact=in_secret)}, got {_safe_repr(instance, path=path, force_redact=in_secret)}"
            )

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not any(
            _json_value_equal(instance, v) for v in enum_vals
        ):
            errors.append(
                f"{path}: value {_safe_repr(instance, path=path, force_redact=in_secret)} not in enum {_safe_repr(enum_vals, force_redact=in_secret)}"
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
    schema: Any,
    path: str = "$",
    *,
    root_schema: Mapping[str, Any] | None = None,
) -> list[str]:
    """Fail-closed stdlib JSON Schema Draft 2020-12 evaluator with recursive keyword pre-validation."""
    if not isinstance(schema, Mapping):
        return [f"{path}: schema node must be an object, got {_safe_repr(schema, path=path)}"]
    effective_root = root_schema if root_schema is not None else schema
    if not isinstance(effective_root, Mapping):
        return [f"$: root_schema must be an object, got {_safe_repr(effective_root)}"]
    path_is_secret = _is_secret_path(path)
    root_path = path if schema is effective_root else "$"
    struct_errors = _validate_schema_structure(
        effective_root,
        root_path,
        effective_root,
        secret_context=path_is_secret if schema is effective_root else False,
    )
    if struct_errors:
        return struct_errors
    if schema is not effective_root:
        sub_struct_errors = _validate_schema_structure(
            schema, path, effective_root, secret_context=path_is_secret
        )
        if sub_struct_errors:
            return sub_struct_errors
    return _eval_schema_node(
        instance, schema, path, effective_root, secret_context=path_is_secret
    )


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


def _validate_regex_str(
    value: Any, pattern: re.Pattern[str], desc: str, path: str, errors: list[str], *, force_redact: bool = False
) -> str | None:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        errors.append(
            f"{path}: must be {desc}, got {_safe_repr(value, path=path, force_redact=force_redact)}"
        )
        return None
    return value


def _validate_bounded_int(
    value: Any, lo: int, hi: int, path: str, errors: list[str]
) -> int | None:
    if not _is_safe_int(value) or not (lo <= value <= hi):
        errors.append(
            f"{path}: must be canonical integer in {lo}..{hi}, got {_safe_repr(value, path=path)}"
        )
        return None
    return value


def _validate_period_id(value: Any, path: str, errors: list[str]) -> str | None:
    if not isinstance(value, str) or PERIOD_ID_RE.fullmatch(value) is None:
        errors.append(f"{path}: must match YYYY-MM, got {_safe_repr(value, path=path)}")
        return None
    month = int(value[5:7])
    if not (1 <= month <= 12):
        errors.append(f"{path}: invalid calendar month in period_id {_safe_repr(value, path=path)}")
        return None
    return value


def _validate_common_schema_header(
    schema: Mapping[str, Any], expected_keys: frozenset[str], errors: list[str]
) -> Mapping[str, Any] | None:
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
    elif set(raw_required) != expected_keys:
        errors.append(
            f"root required keys mismatch: expected {sorted(expected_keys)}, got {_safe_repr(sorted(set(raw_required)))}"
        )

    props = schema.get("properties")
    if not isinstance(props, Mapping):
        errors.append("root schema missing 'properties' mapping")
        return None
    if set(props.keys()) != expected_keys:
        errors.append(
            f"root properties mismatch: expected {sorted(expected_keys)}, got {sorted(_safe_repr(k) for k in props.keys())}"
        )
    if _as_mapping(props.get("schema_version")).get("const") != SCHEMA_VERSION:
        errors.append(f"properties.schema_version must enforce const={SCHEMA_VERSION!r}")
    return props


def _is_exact_str_set(value: Any, expected: frozenset[str]) -> bool:
    return (
        isinstance(value, list)
        and all(isinstance(item, str) for item in value)
        and set(value) == expected
    )


def _check_int_schema_prop(
    prop: Any, label: str, lo: int, hi: int, errors: list[str]
) -> None:
    p = _as_mapping(prop)
    p_min = p.get("minimum")
    p_max = p.get("maximum")
    if not (
        p.get("type") == "integer"
        and _is_safe_int(p_min)
        and p_min == lo
        and _is_safe_int(p_max)
        and p_max == hi
    ):
        errors.append(f"{label} must enforce type='integer' and bounds {lo}..{hi}")


def _check_str_schema_prop(
    prop: Any,
    label: str,
    *,
    min_len: int,
    max_len: int,
    pattern: str | None = None,
    errors: list[str],
) -> None:
    p = _as_mapping(prop)
    p_min = p.get("minLength")
    p_max = p.get("maxLength")
    ok = (
        p.get("type") == "string"
        and _is_safe_int(p_min)
        and p_min == min_len
        and _is_safe_int(p_max)
        and p_max == max_len
        and (pattern is None or p.get("pattern") == pattern)
    )
    if not ok:
        pat_note = f" and pattern={pattern!r}" if pattern is not None else ""
        errors.append(f"{label} must enforce type='string', length {min_len}..{max_len}{pat_note}")


def _check_enum_str_prop(
    prop: Any, label: str, expected: frozenset[str], errors: list[str]
) -> None:
    p = _as_mapping(prop)
    if p.get("type") != "string" or not _is_exact_str_set(p.get("enum"), expected):
        errors.append(f"{label} must enforce type='string' and enum={sorted(expected)}")


def _schema_declares_property_key(node: Any, target_key: str) -> bool:
    """Iteratively check whether any nested `properties` mapping declares `target_key`."""
    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Mapping):
            props = cur.get("properties")
            if isinstance(props, Mapping) and target_key in props:
                return True
            for val in cur.values():
                if isinstance(val, (Mapping, list)):
                    stack.append(val)
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (Mapping, list)):
                    stack.append(item)
    return False


EXPECTED_CAP_IF_BRANCH: dict[str, Any] = {
    "required": ["action"],
    "properties": {"action": {"const": "change_monthly_cap"}},
}
EXPECTED_REVIEW_IF_BRANCH: dict[str, Any] = {
    "required": ["action"],
    "properties": {"action": {"const": "review_text_contribution"}},
}


def _check_action_discriminators(schema: Mapping[str, Any], label: str, errors: list[str]) -> None:
    if not _json_value_equal(schema.get("if"), EXPECTED_CAP_IF_BRANCH):
        errors.append(
            f"{label}: top-level 'if' discriminator must match change_monthly_cap action guard"
        )
    else_branch = _as_mapping(schema.get("else"))
    if not _json_value_equal(else_branch.get("if"), EXPECTED_REVIEW_IF_BRANCH):
        errors.append(
            f"{label}: 'else.if' discriminator must match review_text_contribution action guard"
        )


@_scrub_returned_errors
def validate_create_schema_document(schema: Any) -> list[str]:
    """Validate `alex-intent-create-v1.schema.json` structural and fail-closed guarantees."""
    errors = _validate_schema_structure(schema)
    if not isinstance(schema, Mapping):
        return errors

    props = _validate_common_schema_header(schema, CREATE_KEYS, errors)
    if props is None:
        return errors

    _check_enum_str_prop(props.get("action"), "properties.action", VALID_ACTIONS, errors)
    if _as_mapping(props.get("params")).get("type") != "object":
        errors.append("properties.params must enforce type='object'")

    if (
        not isinstance(schema.get("if"), Mapping)
        or not isinstance(schema.get("then"), Mapping)
        or not isinstance(schema.get("else"), Mapping)
    ):
        errors.append("create schema must define if/then/else per-action parameter rules")
    else:
        _check_action_discriminators(schema, "create schema", errors)
        cap_params = _as_mapping(_as_mapping(_as_mapping(schema["then"]).get("properties")).get("params"))
        cap_props = _as_mapping(cap_params.get("properties"))
        if cap_params.get("type") != "object" or cap_params.get("additionalProperties") is not False:
            errors.append("change_monthly_cap create params must set type='object' and additionalProperties=false")
        if not _is_exact_str_set(cap_params.get("required"), CAP_PARAM_KEYS) or set(cap_props.keys()) != CAP_PARAM_KEYS:
            errors.append("change_monthly_cap create params must define exact keys ['monthly_cap_minor']")
        _check_int_schema_prop(
            cap_props.get("monthly_cap_minor"),
            "change_monthly_cap.params.monthly_cap_minor",
            0,
            MAX_SAFE_INT,
            errors,
        )

        review_branch = _as_mapping(_as_mapping(schema["else"]).get("then"))
        review_params = _as_mapping(_as_mapping(review_branch.get("properties")).get("params"))
        review_props = _as_mapping(review_params.get("properties"))
        if review_params.get("type") != "object" or review_params.get("additionalProperties") is not False:
            errors.append("review_text_contribution create params must set type='object' and additionalProperties=false")
        if (
            not _is_exact_str_set(review_params.get("required"), REVIEW_CREATE_PARAM_KEYS)
            or set(review_props.keys()) != REVIEW_CREATE_PARAM_KEYS
        ):
            errors.append("review_text_contribution create params must define exact required/property keys")
        _check_str_schema_prop(
            review_props.get("source_id"),
            "review_text_contribution.params.source_id",
            min_len=1,
            max_len=128,
            pattern="^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$",
            errors=errors,
        )
        _check_str_schema_prop(
            review_props.get("text_sha256"),
            "review_text_contribution.params.text_sha256",
            min_len=64,
            max_len=64,
            pattern="^[0-9a-f]{64}$",
            errors=errors,
        )
        _check_str_schema_prop(
            review_props.get("consent_notice_version"),
            "review_text_contribution.params.consent_notice_version",
            min_len=1,
            max_len=64,
            pattern="^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
            errors=errors,
        )
        _check_str_schema_prop(
            review_props.get("text"),
            "review_text_contribution.params.text",
            min_len=1,
            max_len=MAX_REVIEW_TEXT_LENGTH,
            errors=errors,
        )

        empty_branch = _as_mapping(_as_mapping(schema["else"]).get("else"))
        empty_params = _as_mapping(_as_mapping(empty_branch.get("properties")).get("params"))
        if (
            empty_params.get("type") != "object"
            or empty_params.get("additionalProperties") is not False
            or _as_mapping(empty_params.get("properties"))
        ):
            errors.append("empty-param action create branch must enforce empty params object (additionalProperties=false)")

    return errors


@_scrub_returned_errors
def validate_intent_schema_document(schema: Any) -> list[str]:
    """Validate `alex-intent-v1.schema.json` structural and fail-closed guarantees."""
    errors = _validate_schema_structure(schema)
    if not isinstance(schema, Mapping):
        return errors

    props = _validate_common_schema_header(schema, INTENT_KEYS, errors)
    if props is None:
        return errors

    _check_enum_str_prop(props.get("contract_status"), "properties.contract_status", CONTRACT_STATUSES, errors)
    _check_str_schema_prop(
        props.get("intent_id"),
        "properties.intent_id",
        min_len=36,
        max_len=36,
        pattern="^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        errors=errors,
    )
    _check_str_schema_prop(
        props.get("account_id"),
        "properties.account_id",
        min_len=1,
        max_len=128,
        pattern="^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        errors=errors,
    )
    _check_int_schema_prop(props.get("state_version"), "properties.state_version", 0, MAX_SAFE_INT, errors)
    _check_str_schema_prop(
        props.get("period_id"),
        "properties.period_id",
        min_len=7,
        max_len=7,
        pattern="^[0-9]{4}-[0-9]{2}$",
        errors=errors,
    )
    _check_str_schema_prop(
        props.get("currency"),
        "properties.currency",
        min_len=3,
        max_len=3,
        pattern="^[A-Z]{3}$",
        errors=errors,
    )
    _check_int_schema_prop(
        props.get("minor_unit_exponent"),
        "properties.minor_unit_exponent",
        0,
        MAX_MINOR_UNIT_EXPONENT,
        errors,
    )
    _check_int_schema_prop(
        props.get("current_cap_minor"), "properties.current_cap_minor", 0, MAX_SAFE_INT, errors
    )
    _check_enum_str_prop(props.get("action"), "properties.action", VALID_ACTIONS, errors)
    if _as_mapping(props.get("params")).get("type") != "object":
        errors.append("properties.params must enforce type='object'")
    _check_str_schema_prop(
        props.get("canonical_params_hash"),
        "properties.canonical_params_hash",
        min_len=64,
        max_len=64,
        pattern="^[0-9a-f]{64}$",
        errors=errors,
    )
    _check_enum_str_prop(
        props.get("required_assurance"), "properties.required_assurance", ASSURANCE_LEVELS, errors
    )
    _check_int_schema_prop(props.get("issued_at_unix"), "properties.issued_at_unix", 0, MAX_SAFE_INT, errors)
    _check_int_schema_prop(props.get("expires_at_unix"), "properties.expires_at_unix", 0, MAX_SAFE_INT, errors)
    _check_enum_str_prop(props.get("status"), "properties.status", INTENT_STATUSES, errors)

    # Hard snapshot privacy lock: `alex-intent-v1` MUST NEVER declare raw `text` or `confirmation_token` anywhere
    if _schema_declares_property_key(schema, "text"):
        errors.append("alex-intent-v1 snapshot schema MUST NEVER declare a 'text' property on any branch")
    if _schema_declares_property_key(schema, "confirmation_token"):
        errors.append("alex-intent-v1 snapshot schema MUST NEVER declare 'confirmation_token'")

    if (
        not isinstance(schema.get("if"), Mapping)
        or not isinstance(schema.get("then"), Mapping)
        or not isinstance(schema.get("else"), Mapping)
    ):
        errors.append("intent schema must define if/then/else per-action parameter rules")
    else:
        _check_action_discriminators(schema, "intent schema", errors)
        cap_params = _as_mapping(_as_mapping(_as_mapping(schema["then"]).get("properties")).get("params"))
        cap_props = _as_mapping(cap_params.get("properties"))
        if cap_params.get("type") != "object" or cap_params.get("additionalProperties") is not False:
            errors.append("change_monthly_cap snapshot params must set type='object' and additionalProperties=false")
        if not _is_exact_str_set(cap_params.get("required"), CAP_PARAM_KEYS) or set(cap_props.keys()) != CAP_PARAM_KEYS:
            errors.append("change_monthly_cap snapshot params must define exact keys ['monthly_cap_minor']")
        _check_int_schema_prop(
            cap_props.get("monthly_cap_minor"),
            "change_monthly_cap.snapshot.params.monthly_cap_minor",
            0,
            MAX_SAFE_INT,
            errors,
        )

        review_branch = _as_mapping(_as_mapping(schema["else"]).get("then"))
        review_params = _as_mapping(_as_mapping(review_branch.get("properties")).get("params"))
        review_props = _as_mapping(review_params.get("properties"))
        if review_params.get("type") != "object" or review_params.get("additionalProperties") is not False:
            errors.append("review_text_contribution snapshot params must set type='object' and additionalProperties=false")
        if (
            not _is_exact_str_set(review_params.get("required"), REVIEW_SNAPSHOT_PARAM_KEYS)
            or set(review_props.keys()) != REVIEW_SNAPSHOT_PARAM_KEYS
        ):
            errors.append(
                "review_text_contribution snapshot params must define exact keys ['consent_notice_version', 'source_id', 'text_sha256']"
            )
        _check_str_schema_prop(
            review_props.get("source_id"),
            "review_text_contribution.snapshot.params.source_id",
            min_len=1,
            max_len=128,
            pattern="^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$",
            errors=errors,
        )
        _check_str_schema_prop(
            review_props.get("text_sha256"),
            "review_text_contribution.snapshot.params.text_sha256",
            min_len=64,
            max_len=64,
            pattern="^[0-9a-f]{64}$",
            errors=errors,
        )
        _check_str_schema_prop(
            review_props.get("consent_notice_version"),
            "review_text_contribution.snapshot.params.consent_notice_version",
            min_len=1,
            max_len=64,
            pattern="^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
            errors=errors,
        )

        empty_branch = _as_mapping(_as_mapping(schema["else"]).get("else"))
        empty_params = _as_mapping(_as_mapping(empty_branch.get("properties")).get("params"))
        if (
            empty_params.get("type") != "object"
            or empty_params.get("additionalProperties") is not False
            or _as_mapping(empty_params.get("properties"))
        ):
            errors.append("empty-param action snapshot branch must enforce empty params object (additionalProperties=false)")

    return errors


@_scrub_returned_errors
def validate_confirm_schema_document(schema: Any) -> list[str]:
    """Validate `alex-intent-confirm-v1.schema.json` structural and fail-closed guarantees."""
    errors = _validate_schema_structure(schema)
    if not isinstance(schema, Mapping):
        return errors

    props = _validate_common_schema_header(schema, CONFIRM_KEYS, errors)
    if props is None:
        return errors

    _check_int_schema_prop(props.get("state_version"), "properties.state_version", 0, MAX_SAFE_INT, errors)
    _check_str_schema_prop(
        props.get("canonical_params_hash"),
        "properties.canonical_params_hash",
        min_len=64,
        max_len=64,
        pattern="^[0-9a-f]{64}$",
        errors=errors,
    )
    _check_str_schema_prop(
        props.get("confirmation_token"),
        "properties.confirmation_token",
        min_len=64,
        max_len=64,
        pattern="^[0-9a-f]{64}$",
        errors=errors,
    )

    return errors


@_scrub_returned_errors
def validate_create_payload(payload: Any) -> list[str]:
    """Validate `POST /v1/alex/me/intents` request payload (`alex.intent.create.v1`)."""
    errors: list[str] = []
    root = _check_exact_keys(payload, CREATE_KEYS, "create", errors)
    if root is None:
        return errors

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"create.schema_version: must be {SCHEMA_VERSION!r}, got {_safe_repr(root.get('schema_version'))}"
        )

    action = root.get("action")
    if not _is_str_in(action, VALID_ACTIONS):
        errors.append(
            f"create.action: must be one of {sorted(VALID_ACTIONS)}, got {_safe_repr(action)}"
        )
        return errors

    params = root.get("params")
    if not isinstance(params, Mapping):
        errors.append(
            f"create.params: expected object, got {type(params).__name__} ({_safe_repr(params)})"
        )
        return errors

    if action == "change_monthly_cap":
        p = _check_exact_keys(params, CAP_PARAM_KEYS, "create.params", errors)
        if p is not None and "monthly_cap_minor" in p:
            _validate_bounded_int(
                p["monthly_cap_minor"], 0, MAX_SAFE_INT, "create.params.monthly_cap_minor", errors
            )
    elif action == "review_text_contribution":
        p = _check_exact_keys(params, REVIEW_CREATE_PARAM_KEYS, "create.params", errors)
        if p is not None:
            _validate_regex_str(
                p.get("source_id"), SOURCE_ID_RE, "valid source_id", "create.params.source_id", errors
            )
            text_sha256 = _validate_regex_str(
                p.get("text_sha256"),
                HEX64_LOWER_RE,
                "64-char lowercase hex SHA-256",
                "create.params.text_sha256",
                errors,
            )
            _validate_regex_str(
                p.get("consent_notice_version"),
                CONSENT_NOTICE_VERSION_RE,
                "valid consent_notice_version",
                "create.params.consent_notice_version",
                errors,
            )
            text = p.get("text")
            if not isinstance(text, str):
                errors.append(
                    f"create.params.text: must be string, got {type(text).__name__} ({_safe_repr(text)})"
                )
            else:
                if not (1 <= len(text) <= MAX_REVIEW_TEXT_LENGTH):
                    errors.append(
                        f"create.params.text: length {len(text)} out of bounds 1..{MAX_REVIEW_TEXT_LENGTH}"
                    )
                elif text.strip() == "":
                    errors.append("create.params.text: whitespace-only draft text is forbidden")
                elif _has_lone_surrogate(text):
                    errors.append("create.params.text: contains invalid lone UTF-16 surrogate")
                elif text_sha256 is not None:
                    actual_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if actual_sha256 != text_sha256:
                        errors.append(
                            f"create.params.text_sha256: mismatch (expected SHA256(UTF-8(text))={actual_sha256}, got {text_sha256})"
                        )
    elif action in EMPTY_PARAM_ACTIONS:
        _check_exact_keys(params, frozenset(), "create.params", errors)

    return errors


@_scrub_returned_errors
def validate_intent_payload(payload: Any) -> list[str]:
    """Validate `GET /v1/alex/me/intents/{id}` read snapshot (`alex.intent.v1`)."""
    errors: list[str] = []
    root = _check_exact_keys(payload, INTENT_KEYS, "intent", errors)
    if root is None:
        return errors

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"intent.schema_version: must be {SCHEMA_VERSION!r}, got {_safe_repr(root.get('schema_version'))}"
        )
    if not _is_str_in(root.get("contract_status"), CONTRACT_STATUSES):
        errors.append(
            f"intent.contract_status: must be one of {sorted(CONTRACT_STATUSES)}, got {_safe_repr(root.get('contract_status'))}"
        )

    _validate_regex_str(
        root.get("intent_id"), UUID_LOWER_RE, "canonical lowercase UUID", "intent.intent_id", errors
    )
    _validate_regex_str(
        root.get("account_id"), ACCOUNT_ID_RE, "valid account_id", "intent.account_id", errors
    )
    _validate_bounded_int(root.get("state_version"), 0, MAX_SAFE_INT, "intent.state_version", errors)
    _validate_period_id(root.get("period_id"), "intent.period_id", errors)
    _validate_regex_str(
        root.get("currency"), CURRENCY_RE, "3-letter uppercase ISO currency", "intent.currency", errors
    )
    _validate_bounded_int(
        root.get("minor_unit_exponent"),
        0,
        MAX_MINOR_UNIT_EXPONENT,
        "intent.minor_unit_exponent",
        errors,
    )
    current_cap = _validate_bounded_int(
        root.get("current_cap_minor"), 0, MAX_SAFE_INT, "intent.current_cap_minor", errors
    )

    issued_at = _validate_bounded_int(
        root.get("issued_at_unix"), 0, MAX_SAFE_INT, "intent.issued_at_unix", errors
    )
    expires_at = _validate_bounded_int(
        root.get("expires_at_unix"), 0, MAX_SAFE_INT, "intent.expires_at_unix", errors
    )
    if issued_at is not None and expires_at is not None:
        ttl = expires_at - issued_at
        if ttl <= 0:
            errors.append(
                f"intent: expires_at_unix ({expires_at}) must be strictly greater than issued_at_unix ({issued_at})"
            )
        elif ttl > MAX_INTENT_TTL_SECONDS:
            errors.append(
                f"intent: TTL expires_at_unix - issued_at_unix ({ttl}s) exceeds {MAX_INTENT_TTL_SECONDS}s maximum"
            )

    if not _is_str_in(root.get("status"), INTENT_STATUSES):
        errors.append(
            f"intent.status: must be one of {sorted(INTENT_STATUSES)}, got {_safe_repr(root.get('status'))}"
        )

    required_assurance = root.get("required_assurance")
    if not _is_str_in(required_assurance, ASSURANCE_LEVELS):
        errors.append(
            f"intent.required_assurance: must be one of {sorted(ASSURANCE_LEVELS)}, got {_safe_repr(required_assurance)}"
        )
        required_assurance = None

    action = root.get("action")
    if not _is_str_in(action, VALID_ACTIONS):
        errors.append(
            f"intent.action: must be one of {sorted(VALID_ACTIONS)}, got {_safe_repr(action)}"
        )
        action = None

    params = root.get("params")
    params_valid = False
    expected_assurance: str | None = None

    if not isinstance(params, Mapping):
        errors.append(
            f"intent.params: expected object, got {type(params).__name__} ({_safe_repr(params)})"
        )
    elif action == "change_monthly_cap":
        before = len(errors)
        p = _check_exact_keys(params, CAP_PARAM_KEYS, "intent.params", errors)
        if p is not None and "monthly_cap_minor" in p:
            target_cap = _validate_bounded_int(
                p["monthly_cap_minor"], 0, MAX_SAFE_INT, "intent.params.monthly_cap_minor", errors
            )
            if len(errors) == before:
                params_valid = True
            if target_cap is not None and current_cap is not None:
                if target_cap == current_cap:
                    errors.append(
                        f"intent: NO_CHANGE — change_monthly_cap target ({target_cap}) equals current_cap_minor ({current_cap})"
                    )
                elif target_cap < current_cap:
                    expected_assurance = "session_one_click"
                else:
                    expected_assurance = "step_up_webauthn_or_reauth"
    elif action == "review_text_contribution":
        before = len(errors)
        if "text" in params:
            errors.append(
                "intent.params: raw 'text' MUST be strictly omitted from GET/read intent snapshots"
            )
        p = _check_exact_keys(params, REVIEW_SNAPSHOT_PARAM_KEYS, "intent.params", errors)
        if p is not None:
            _validate_regex_str(
                p.get("source_id"), SOURCE_ID_RE, "valid source_id", "intent.params.source_id", errors
            )
            _validate_regex_str(
                p.get("text_sha256"),
                HEX64_LOWER_RE,
                "64-char lowercase hex SHA-256",
                "intent.params.text_sha256",
                errors,
            )
            _validate_regex_str(
                p.get("consent_notice_version"),
                CONSENT_NOTICE_VERSION_RE,
                "valid consent_notice_version",
                "intent.params.consent_notice_version",
                errors,
            )
            if len(errors) == before:
                params_valid = True
        expected_assurance = "step_up_webauthn_or_reauth"
    elif action in EMPTY_PARAM_ACTIONS:
        before = len(errors)
        _check_exact_keys(params, frozenset(), "intent.params", errors)
        if len(errors) == before:
            params_valid = True
        if action in ("pause_spending", "revoke_commons_and_tombstone"):
            expected_assurance = "session_one_click"
        elif action == "resume_spending":
            expected_assurance = "step_up_webauthn_or_reauth"

    if (
        expected_assurance is not None
        and required_assurance is not None
        and required_assurance != expected_assurance
    ):
        errors.append(
            f"intent.required_assurance: action {action!r} requires {expected_assurance!r}, got {required_assurance!r}"
        )

    cph = _validate_regex_str(
        root.get("canonical_params_hash"),
        HEX64_LOWER_RE,
        "64-char lowercase hex SHA-256",
        "intent.canonical_params_hash",
        errors,
    )
    if cph is not None and params_valid and isinstance(params, Mapping):
        try:
            expected_hash = compute_canonical_params_hash(params)
        except IntentContractError as exc:
            errors.append(f"intent.params: JCS canonicalization failed ({exc})")
        else:
            if cph != expected_hash:
                errors.append(
                    f"intent.canonical_params_hash: mismatch (expected SHA256(JCS(params))={expected_hash}, got {cph})"
                )

    return errors


@_scrub_returned_errors
def validate_confirm_payload(payload: Any) -> list[str]:
    """Validate `POST /v1/alex/me/intents/{id}/confirm` request payload (`alex.intent.confirm.v1`)."""
    errors: list[str] = []
    root = _check_exact_keys(payload, CONFIRM_KEYS, "confirm", errors)
    if root is None:
        return errors

    if root.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"confirm.schema_version: must be {SCHEMA_VERSION!r}, got {_safe_repr(root.get('schema_version'))}"
        )
    _validate_bounded_int(root.get("state_version"), 0, MAX_SAFE_INT, "confirm.state_version", errors)
    _validate_regex_str(
        root.get("canonical_params_hash"),
        HEX64_LOWER_RE,
        "64-char lowercase hex SHA-256",
        "confirm.canonical_params_hash",
        errors,
    )
    _validate_regex_str(
        root.get("confirmation_token"),
        HEX64_LOWER_RE,
        "64-char lowercase hex HMAC confirmation_token",
        "confirm.confirmation_token",
        errors,
        force_redact=True,
    )

    return errors


@_scrub_returned_errors
def validate_create_document(payload: Any, create_schema: Any) -> list[str]:
    if not isinstance(create_schema, Mapping):
        return [f"[schema] $: schema node must be an object, got {_safe_repr(create_schema)}"]
    errors = [f"[schema] {e}" for e in validate_against_schema(payload, create_schema)]
    errors.extend(validate_create_payload(payload))
    return errors


@_scrub_returned_errors
def validate_intent_document(payload: Any, intent_schema: Any) -> list[str]:
    if not isinstance(intent_schema, Mapping):
        return [f"[schema] $: schema node must be an object, got {_safe_repr(intent_schema)}"]
    errors = [f"[schema] {e}" for e in validate_against_schema(payload, intent_schema)]
    errors.extend(validate_intent_payload(payload))
    return errors


@_scrub_returned_errors
def validate_confirm_document(payload: Any, confirm_schema: Any) -> list[str]:
    if not isinstance(confirm_schema, Mapping):
        return [f"[schema] $: schema node must be an object, got {_safe_repr(confirm_schema)}"]
    errors = [f"[schema] {e}" for e in validate_against_schema(payload, confirm_schema)]
    errors.extend(validate_confirm_payload(payload))
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--create-schema",
        type=Path,
        default=DEFAULT_CREATE_SCHEMA_PATH,
        help="Path to alex-intent-create-v1.schema.json",
    )
    ap.add_argument(
        "--intent-schema",
        type=Path,
        default=DEFAULT_INTENT_SCHEMA_PATH,
        help="Path to alex-intent-v1.schema.json",
    )
    ap.add_argument(
        "--confirm-schema",
        type=Path,
        default=DEFAULT_CONFIRM_SCHEMA_PATH,
        help="Path to alex-intent-confirm-v1.schema.json",
    )
    ap.add_argument(
        "--create-payload",
        type=Path,
        action="append",
        default=None,
        help="Create request payload JSON file(s) to validate",
    )
    ap.add_argument(
        "--intent-payload",
        type=Path,
        action="append",
        default=None,
        help="Intent snapshot payload JSON file(s) to validate",
    )
    ap.add_argument(
        "--confirm-payload",
        type=Path,
        action="append",
        default=None,
        help="Confirm request payload JSON file(s) to validate",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Validate all three schemas and all intent fixture/payload files and exit non-zero on any violation",
    )
    args = ap.parse_args(argv)

    create_targets = args.create_payload if args.create_payload else [DEFAULT_CREATE_FIXTURE_PATH]
    intent_targets = args.intent_payload if args.intent_payload else [DEFAULT_INTENT_FIXTURE_PATH]
    confirm_targets = args.confirm_payload if args.confirm_payload else [DEFAULT_CONFIRM_FIXTURE_PATH]

    all_errors: list[str] = []

    try:
        create_schema_doc = load_strict_json(args.create_schema)
        intent_schema_doc = load_strict_json(args.intent_schema)
        confirm_schema_doc = load_strict_json(args.confirm_schema)
    except IntentContractError as exc:
        print(f"FAILED: {_sanitize_text(str(exc))}", file=sys.stderr)
        return 1

    for err in validate_create_schema_document(create_schema_doc):
        all_errors.append(f"{args.create_schema}: {err}")
    for err in validate_intent_schema_document(intent_schema_doc):
        all_errors.append(f"{args.intent_schema}: {err}")
    for err in validate_confirm_schema_document(confirm_schema_doc):
        all_errors.append(f"{args.confirm_schema}: {err}")

    for path in create_targets:
        try:
            payload = load_strict_json(path)
        except IntentContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_create_document(payload, create_schema_doc):
            all_errors.append(f"{path}: {err}")

    for path in intent_targets:
        try:
            payload = load_strict_json(path)
        except IntentContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_intent_document(payload, intent_schema_doc):
            all_errors.append(f"{path}: {err}")

    for path in confirm_targets:
        try:
            payload = load_strict_json(path)
        except IntentContractError as exc:
            all_errors.append(str(exc))
            continue
        for err in validate_confirm_document(payload, confirm_schema_doc):
            all_errors.append(f"{path}: {err}")

    if all_errors:
        sanitized = _sanitize_errors(all_errors)
        print(
            f"FAILED alex.intent.v1 validation ({len(sanitized)} errors):",
            file=sys.stderr,
        )
        for err in sanitized:
            print(f"  - {err}", file=sys.stderr)
        return 1

    total_payloads = len(create_targets) + len(intent_targets) + len(confirm_targets)
    print(
        _sanitize_text(
            f"OK {args.create_schema.name}, {args.intent_schema.name}, {args.confirm_schema.name}, and "
            f"{total_payloads} RFC-0020 intent payload(s) verified "
            f"(schema={SCHEMA_VERSION}, schema+JCS+invariants fail-closed passed)"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
