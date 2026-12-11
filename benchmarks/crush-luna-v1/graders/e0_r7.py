"""Deterministic E0 R7 anchor grader (1:1 parity with locked n=210 E0 suite, pure stdlib)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from .code import grade_polyglot_code
from .math_mcq import extract_numeric_answer, grade_aime25, grade_gpqa_diamond, strip_think_block

E0_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "weather_forecast": {
        "required": ["city", "days", "unit"],
        "types": {"city": "str", "days": "int", "unit": "str"},
        "enums": {"unit": ["celsius", "fahrenheit"]},
    },
    "sql_query": {
        "required": ["database", "table", "limit", "read_only"],
        "types": {"database": "str", "table": "str", "limit": "int", "read_only": "bool"},
    },
    "github_search_issues": {
        "required": ["repo", "state", "labels", "per_page"],
        "types": {"repo": "str", "state": "str", "labels": "list_str", "per_page": "int"},
        "enums": {"state": ["open", "closed", "all"]},
    },
    "k8s_scale_deployment": {
        "required": ["namespace", "deployment", "replicas", "dry_run"],
        "types": {"namespace": "str", "deployment": "str", "replicas": "int", "dry_run": "bool"},
    },
    "currency_convert": {
        "required": ["amount", "from_currency", "to_currency"],
        "types": {"amount": "number", "from_currency": "str", "to_currency": "str"},
        "enums": {
            "from_currency": ["USD", "EUR", "BRL", "GBP", "JPY"],
            "to_currency": ["USD", "EUR", "BRL", "GBP", "JPY"],
        },
    },
    "calendar_create_event": {
        "required": ["title", "date", "duration_minutes", "attendees"],
        "types": {"title": "str", "date": "str", "duration_minutes": "int", "attendees": "list_str"},
    },
    "s3_presign_url": {
        "required": ["bucket", "key", "expires_seconds", "method"],
        "types": {"bucket": "str", "key": "str", "expires_seconds": "int", "method": "str"},
        "enums": {"method": ["GET", "PUT"]},
    },
    "metrics_query": {
        "required": ["metric", "window_minutes", "aggregation", "tags"],
        "types": {"metric": "str", "window_minutes": "int", "aggregation": "str", "tags": "list_str"},
        "enums": {"aggregation": ["avg", "p50", "p95", "p99", "max"]},
    },
}


def _extract_json_obj(text: str | None) -> Optional[Dict[str, Any]]:
    clean = strip_think_block(text).strip()
    if not clean:
        return None
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean).strip()
    try:
        obj = json.loads(clean)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*\}", clean, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _grade_e0_tool_json(response: str | None, gold: Dict[str, Any]) -> Dict[str, Any]:
    obj = _extract_json_obj(response)
    if obj is None:
        return {"passed": False, "reason": "invalid_json", "extracted": None}
    tool_name = str(gold.get("tool") or "")
    if obj.get("tool") != tool_name:
        return {"passed": False, "reason": "tool_name_mismatch", "extracted": obj}
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return {"passed": False, "reason": "missing_arguments_dict", "extracted": obj}
    schema = E0_TOOL_SCHEMAS.get(tool_name)
    if schema is None:
        return {"passed": False, "reason": f"unknown_tool_schema:{tool_name}", "extracted": obj}
    if set(args.keys()) != set(schema["required"]):
        return {"passed": False, "reason": "argument_keys_mismatch", "extracted": obj}
    for k, expected_t in schema["types"].items():
        v = args[k]
        if expected_t == "str" and not isinstance(v, str):
            return {"passed": False, "reason": f"type_error:{k}", "extracted": obj}
        if expected_t == "int" and (not isinstance(v, int) or isinstance(v, bool)):
            return {"passed": False, "reason": f"type_error:{k}", "extracted": obj}
        if expected_t == "bool" and not isinstance(v, bool):
            return {"passed": False, "reason": f"type_error:{k}", "extracted": obj}
        if expected_t == "number" and (not isinstance(v, (int, float)) or isinstance(v, bool)):
            return {"passed": False, "reason": f"type_error:{k}", "extracted": obj}
        if expected_t == "list_str" and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            return {"passed": False, "reason": f"type_error:{k}", "extracted": obj}
    for k, allowed in schema.get("enums", {}).items():
        if args[k] not in allowed:
            return {"passed": False, "reason": f"enum_error:{k}", "extracted": obj}
    for k, gv in gold["arguments"].items():
        av = args[k]
        if isinstance(gv, float):
            if abs(float(av) - gv) > 1e-4:
                return {"passed": False, "reason": f"value_mismatch:{k}", "extracted": obj}
        elif isinstance(gv, list):
            if [str(x).lower() for x in av] != [str(x).lower() for x in gv]:
                return {"passed": False, "reason": f"value_mismatch:{k}", "extracted": obj}
        elif isinstance(gv, str):
            if av.strip().lower() != gv.strip().lower():
                return {"passed": False, "reason": f"value_mismatch:{k}", "extracted": obj}
        else:
            if av != gv:
                return {"passed": False, "reason": f"value_mismatch:{k}", "extracted": obj}
    return {"passed": True, "reason": "exact_match", "extracted": obj}


def grade_e0_r7_item(response: str | None, item: Dict[str, Any]) -> Dict[str, Any]:
    """Grade one item from the locked n=210 E0 R7 anchor battery."""
    ref = item.get("reference") if isinstance(item.get("reference"), dict) else item
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    pillar = str(meta.get("pillar") or ref.get("pillar") or item.get("pillar") or "").lower()

    if pillar == "aime25":
        gold = ref.get("gold") if "gold" in ref else item.get("gold")
        return grade_aime25(response, gold)

    if pillar == "gsm8k":
        gold = str(ref.get("gold") if "gold" in ref else item.get("gold", "")).replace(",", "").strip()
        got = extract_numeric_answer(response)
        if not got:
            return {"passed": False, "reason": "no_numeric_answer", "extracted": None}
        try:
            passed = abs(float(got) - float(gold)) < 1e-6
        except ValueError:
            passed = got == gold
        return {
            "passed": passed,
            "reason": "exact_match" if passed else f"mismatch:{got}!={gold}",
            "extracted": got,
        }

    if pillar in ("ptbr", "ptbr_mc"):
        gold = str(ref.get("gold") if "gold" in ref else item.get("gold", ""))
        valid = ref.get("valid_letters") or item.get("valid_letters") or ["A", "B", "C", "D"]
        return grade_gpqa_diamond(response, gold, valid_letters=valid)

    if pillar == "tool_json":
        gold = ref.get("gold") if "gold" in ref else item.get("gold")
        if not isinstance(gold, dict):
            return {"passed": False, "reason": "invalid_reference", "extracted": None}
        return _grade_e0_tool_json(response, gold)

    if pillar == "polyglot_code":
        task_spec = ref.get("task_spec") if isinstance(ref.get("task_spec"), dict) else item.get("task_spec", {})
        lang = str(task_spec.get("language") or meta.get("language") or item.get("language") or "")
        return grade_polyglot_code(response, lang, task_spec, timeout_s=20.0)

    return {"passed": False, "reason": f"unknown_e0_pillar:{pillar}", "extracted": None}
