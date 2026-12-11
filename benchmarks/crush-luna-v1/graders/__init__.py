"""Deterministic offline graders for Operation Crush Luna v1 (pure Python 3.12 stdlib)."""

from __future__ import annotations

from typing import Any, Dict

from .bfcl import grade_bfcl_v3
from .code import extract_code_block, grade_livecodebench, grade_polyglot_code
from .e0_r7 import grade_e0_r7_item
from .ifbench import grade_ifbench
from .math_mcq import grade_aime25, grade_gpqa_diamond, strip_think_block

__all__ = [
    "strip_think_block",
    "extract_code_block",
    "grade_aime25",
    "grade_gpqa_diamond",
    "grade_livecodebench",
    "grade_polyglot_code",
    "grade_ifbench",
    "grade_bfcl_v3",
    "grade_e0_r7_item",
    "grade_item",
]


def grade_item(item: Dict[str, Any], response: str | None) -> Dict[str, Any]:
    """Unified deterministic fail-closed grader dispatcher for all 7 Crush Luna v1 strata.

    Returns:
        {"passed": bool, "reason": str, "extracted": Any}
    """
    grader = str(item.get("grader") or item.get("stratum") or "").strip().lower()
    ref = item.get("reference")
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

    if response is None or not isinstance(response, str) or not response.strip():
        return {"passed": False, "reason": "empty_response", "extracted": None}

    if grader == "aime25":
        expected = ref.get("answer") if isinstance(ref, dict) else ref
        return grade_aime25(response, expected)

    if grader == "gpqa_diamond":
        if isinstance(ref, dict):
            expected = ref.get("answer_letter") or ref.get("gold") or ""
            valid = ref.get("valid_letters") or ("A", "B", "C", "D")
        else:
            expected = str(ref or "")
            valid = ("A", "B", "C", "D")
        return grade_gpqa_diamond(response, expected, valid_letters=valid)

    if grader == "livecodebench":
        if isinstance(ref, dict):
            cases = ref.get("test_cases") or []
            func_name = ref.get("func_name")
        else:
            cases = []
            func_name = None
        return grade_livecodebench(response, cases, func_name=func_name)

    if grader == "polyglot_code":
        lang = str(meta.get("language") or (ref.get("language") if isinstance(ref, dict) else "") or "")
        spec = ref if isinstance(ref, dict) else {}
        return grade_polyglot_code(response, lang, spec)

    if grader == "ifbench":
        if isinstance(ref, dict):
            ids = ref.get("instruction_id_list") or []
            kws = ref.get("kwargs_list") or ref.get("kwargs") or []
        else:
            ids, kws = [], []
        return grade_ifbench(response, ids, kws)

    if grader == "bfcl_v3":
        if isinstance(ref, dict):
            gt = ref.get("ground_truth") or []
            cat = str(ref.get("category") or meta.get("category") or "")
        else:
            gt, cat = [], ""
        return grade_bfcl_v3(response, gt, cat)

    if grader == "e0_r7_anchor":
        return grade_e0_r7_item(response, item)

    return {"passed": False, "reason": f"unknown_grader:{grader}", "extracted": None}
