"""Deterministic BFCL v3 function-calling grader (pure Python stdlib)."""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .math_mcq import strip_think_block


def _normalize_val(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [_normalize_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip(): _normalize_val(val) for k, val in v.items()}
    return v


def _value_matches_allowed(actual: Any, allowed_options: Any) -> bool:
    """BFCL `possible_answer` stores a list of acceptable values for each argument."""
    if not isinstance(allowed_options, list):
        allowed_options = [allowed_options]
    norm_actual = _normalize_val(actual)
    for opt in allowed_options:
        norm_opt = _normalize_val(opt)
        if isinstance(norm_actual, float) and isinstance(norm_opt, float):
            if abs(norm_actual - norm_opt) <= 1e-4:
                return True
        elif norm_actual == norm_opt:
            return True
    return False


def _parse_json_calls(clean: str) -> Optional[List[Tuple[str, Dict[str, Any]]]]:
    text = clean
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|python)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
    except Exception:
        # Try extracting first JSON array or object
        m = re.search(r"(\[.*\]|\{.*\})", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(1))
        except Exception:
            return None

    items = obj if isinstance(obj, list) else [obj]
    calls: List[Tuple[str, Dict[str, Any]]] = []
    for entry in items:
        if not isinstance(entry, dict):
            return None
        # Format A: {"name": "fn", "arguments": {...}} or {"tool": "fn", "arguments": {...}}
        if ("name" in entry or "tool" in entry) and isinstance(entry.get("arguments"), dict):
            fname = str(entry.get("name") or entry.get("tool"))
            calls.append((fname, dict(entry["arguments"])))
        # Format B: {"fn_name": {arg: val}} (BFCL ground-truth dict style)
        elif len(entry) == 1:
            fname, fargs = next(iter(entry.items()))
            if isinstance(fargs, dict):
                calls.append((str(fname), dict(fargs)))
            else:
                return None
        else:
            return None
    return calls


def _eval_ast_literal(node: ast.AST) -> Any:
    return ast.literal_eval(node)


def _parse_python_call_syntax(clean: str) -> Optional[List[Tuple[str, Dict[str, Any]]]]:
    """Parse BFCL bracketed Python call format: `[func_a(x=1, y='b'), func_b(z=True)]`."""
    text = clean
    if text.startswith("```"):
        text = re.sub(r"^```(?:python)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        m = re.search(r"\[[^\]]+\]", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            tree = ast.parse(m.group(0), mode="eval")
        except SyntaxError:
            return None

    body = tree.body
    nodes: List[ast.AST]
    if isinstance(body, ast.List):
        nodes = list(body.elts)
    elif isinstance(body, ast.Call):
        nodes = [body]
    else:
        return None

    calls: List[Tuple[str, Dict[str, Any]]] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            # Preserve dotted names like `math.sqrt`
            parts: List[str] = []
            cur: ast.AST = node.func
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                fname = ".".join(reversed(parts))
            else:
                return None
        else:
            return None
        args: Dict[str, Any] = {}
        if node.args:
            # BFCL expects keyword arguments
            return None
        for kw in node.keywords:
            if kw.arg is None:
                return None
            try:
                args[kw.arg] = _eval_ast_literal(kw.value)
            except Exception:
                return None
        calls.append((fname, args))
    return calls


def extract_bfcl_calls(response: str | None) -> List[Tuple[str, Dict[str, Any]]]:
    clean = strip_think_block(response).strip()
    if not clean:
        return []
    parsed = _parse_json_calls(clean)
    if parsed is not None:
        return parsed
    parsed_py = _parse_python_call_syntax(clean)
    if parsed_py is not None:
        return parsed_py
    return []


def _match_single_call(
    pred_name: str,
    pred_args: Dict[str, Any],
    gt_entry: Dict[str, Dict[str, Any]],
) -> bool:
    if len(gt_entry) != 1:
        return False
    gt_name, gt_params = next(iter(gt_entry.items()))
    if pred_name != gt_name:
        return False
    if not isinstance(gt_params, dict):
        return False

    # Every provided argument must be in gt_params and match one allowed value
    for k, v in pred_args.items():
        if k not in gt_params:
            return False
        if not _value_matches_allowed(v, gt_params[k]):
            return False

    # Every required parameter (where empty string "" is NOT an allowed optional omission) must be provided
    for k, allowed in gt_params.items():
        allowed_list = allowed if isinstance(allowed, list) else [allowed]
        is_optional = any(opt == "" or opt is None for opt in allowed_list)
        if k not in pred_args and not is_optional:
            return False
    return True


def grade_bfcl_v3(
    response: str | None,
    ground_truth_calls: Sequence[Dict[str, Dict[str, Any]]],
    category: str,
) -> Dict[str, Any]:
    """Grade a BFCL v3 response deterministically.

    - `irrelevance`: passes iff response is non-empty AND emits zero function calls.
    - `simple`, `multiple`, `parallel`, `parallel_multiple`: requires exact count match
      and 1-to-1 matching of predicted calls against BFCL `possible_answer` specs.
    """
    clean = strip_think_block(response).strip()
    if not clean:
        return {"passed": False, "reason": "empty_or_unclosed_think", "extracted": []}

    cat = (category or "").strip().lower()
    calls = extract_bfcl_calls(clean)

    if cat == "irrelevance":
        passed = len(calls) == 0
        return {
            "passed": passed,
            "reason": "abstained_correctly" if passed else "hallucinated_tool_call",
            "extracted": [{"name": n, "arguments": a} for n, a in calls],
        }

    if not ground_truth_calls:
        return {"passed": False, "reason": "missing_ground_truth", "extracted": []}
    if len(calls) != len(ground_truth_calls):
        return {
            "passed": False,
            "reason": f"call_count_mismatch:{len(calls)}!={len(ground_truth_calls)}",
            "extracted": [{"name": n, "arguments": a} for n, a in calls],
        }

    # Unordered 1-to-1 matching (handles parallel / parallel_multiple cleanly)
    used: set[int] = set()
    for gt_entry in ground_truth_calls:
        matched_idx: Optional[int] = None
        for idx, (pname, pargs) in enumerate(calls):
            if idx in used:
                continue
            if _match_single_call(pname, pargs, gt_entry):
                matched_idx = idx
                break
        if matched_idx is None:
            return {
                "passed": False,
                "reason": "call_spec_mismatch",
                "extracted": [{"name": n, "arguments": a} for n, a in calls],
            }
        used.add(matched_idx)

    return {
        "passed": True,
        "reason": "exact_call_match",
        "extracted": [{"name": n, "arguments": a} for n, a in calls],
    }
