"""Deterministic math & multiple-choice graders for Crush Luna v1 (pure stdlib)."""

from __future__ import annotations

import re
from typing import Any, Dict, Sequence

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_INT_RE = re.compile(r"-?\d+")
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_EXPLICIT_MCQ_RE = re.compile(
    r"(?:final\s+answer|answer|resposta|correct\s+answer)\s*(?:is)?\s*[:=\-]?\s*\**\(?([A-E])\)?\**",
    re.IGNORECASE,
)
_BOXED_LETTER_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-E])\)?\s*\}?\s*\}", re.IGNORECASE)


def strip_think_block(text: str | None) -> str:
    """Remove `<think>...</think>` reasoning prefix; fail-closed if unclosed `<think>` has no answer."""
    raw = text or ""
    if "</think>" in raw:
        return raw.split("</think>")[-1]
    if "<think>" in raw:
        # Truncated mid-thought with no closing tag -> empty visible answer (fail-closed)
        return ""
    return raw


def _extract_last_boxed(text: str) -> str:
    """Extract the last balanced `\\boxed{...}` content (supports simple nested braces)."""
    last = ""
    idx = 0
    needle = "\\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        depth = 0
        start = pos + len(needle)
        end = -1
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    end = i
                    break
                depth -= 1
        if end != -1:
            last = text[start:end].strip()
            idx = end + 1
        else:
            break
    return last


def grade_aime25(response: str | None, expected_int: int | str) -> Dict[str, Any]:
    """Grade an AIME25 integer response (0..999).

    Strips `<think>...</think>`, prefers the last `\\boxed{...}`, otherwise falls back
    to an explicit final integer answer. Exact integer match required.
    """
    clean = strip_think_block(response).strip()
    if not clean:
        return {"passed": False, "reason": "empty_or_unclosed_think", "extracted": None}

    try:
        gold = int(str(expected_int).strip())
    except ValueError:
        return {"passed": False, "reason": "invalid_reference", "extracted": None}

    boxed = _extract_last_boxed(clean)
    candidate_text = boxed if boxed else clean
    candidate_text = candidate_text.replace(",", "").strip()

    nums = _INT_RE.findall(candidate_text)
    if not nums:
        return {"passed": False, "reason": "no_integer_found", "extracted": None}

    extracted = int(nums[-1])
    if extracted < 0 or extracted > 999:
        return {
            "passed": False,
            "reason": "out_of_aime_range",
            "extracted": extracted,
        }
    passed = extracted == gold
    return {
        "passed": passed,
        "reason": "exact_match" if passed else f"mismatch:{extracted}!={gold}",
        "extracted": extracted,
    }


def grade_gpqa_diamond(
    response: str | None,
    expected_letter: str,
    valid_letters: Sequence[str] = ("A", "B", "C", "D"),
) -> Dict[str, Any]:
    """Grade a GPQA Diamond multiple-choice response (`A`-`D`).

    Strips `<think>...</think>`, extracts `\\boxed{X}`, explicit `Answer: X` / `Resposta: X`,
    or a standalone final letter on the last non-empty line. Exact match required.
    """
    clean = strip_think_block(response).strip()
    if not clean:
        return {"passed": False, "reason": "empty_or_unclosed_think", "extracted": None}

    valid = {str(v).strip().upper() for v in valid_letters}
    gold = str(expected_letter).strip().upper()
    if gold not in valid:
        return {"passed": False, "reason": "invalid_reference", "extracted": None}

    extracted: str | None = None
    boxed_matches = _BOXED_LETTER_RE.findall(clean)
    if boxed_matches:
        cand = boxed_matches[-1].upper()
        if cand in valid:
            extracted = cand

    if extracted is None:
        explicit = _EXPLICIT_MCQ_RE.findall(clean)
        if explicit:
            cand = explicit[-1].upper()
            if cand in valid:
                extracted = cand

    if extracted is None:
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if lines:
            tail = re.sub(r"^[\(\[\*\s]+|[\)\]\*\.\s]+$", "", lines[-1]).upper()
            if tail in valid:
                extracted = tail

    if extracted is None:
        return {"passed": False, "reason": "no_choice_extracted", "extracted": None}

    passed = extracted == gold
    return {
        "passed": passed,
        "reason": "exact_match" if passed else f"mismatch:{extracted}!={gold}",
        "extracted": extracted,
    }


def extract_numeric_answer(text: str | None) -> str:
    """Extract numeric answer for general arithmetic tasks (e.g., GSM8K)."""
    clean = strip_think_block(text).strip()
    if not clean:
        return ""
    boxed = _extract_last_boxed(clean)
    cand = boxed if boxed else clean
    cand = cand.replace(",", "").strip()
    nums = _NUM_RE.findall(cand)
    return nums[-1] if nums else ""
