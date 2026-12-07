#!/usr/bin/env python3
"""Deterministic, zero-LLM-judge Final-Answer Slop Scorer for Alex-Bench.

Mandate:
  "Every model final answer must be unsloped — humans don't deserve slop."

Design invariants:
  1. Pure Python 3.10+ stdlib (zero external dependencies) so `alexandria`,
     `inference-recipes`, and `alex-harness` (`summarize_tb4.py`) share the
     exact same deterministic math and lexicon (`final-answer-slop-spec.json`).
  2. Scored STRICTLY on final user-facing answers (post-`</think>`) — NEVER
     penalizes internal `<think>` reasoning traces.
  3. Excludes fenced code blocks and inline backtick code spans before prose
     counters run so coding/SWE benchmarks (e.g., Terminal-Bench 4) never get
     false positives from CLI flags (`--fast`), SQL comments (`--`), or shell
     comments (`###`).
  4. Privacy-scrubbed receipts (`to_alex_bench_receipt()`) contain strictly
     aggregate metrics and spec SHA-256 — never raw prompts or response text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SPEC_PATH = Path(__file__).resolve().parent / "final-answer-slop-spec.json"

_FENCED_CODE_RE = re.compile(r"(?ms)^[ \t]*(?:```|~~~)[^\n]*\n.*?(?:^[ \t]*(?:```|~~~)[ \t]*$|\Z)")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:['’-][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*")
_EM_DASH_RE = re.compile(r"—|(?<=\s)–(?=\s)|(?<=\s)--(?=\s)")
_HEADING_RE = re.compile(r"(?m)^[ \t]*#{2,6}\s+\S")
_BOLD_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:[-*+]|\d+\.)\s+\*\*[^*\n]{2,60}\*\*\s*(?:[:—–-]|$)")
_LEADING_DECOR_RE = re.compile(r'^[\s*_`>#"\'“”‘’•\-–—!¡¿\U0001F300-\U0001FAFF]+')

# Unexpected non-Latin script ranges for Latin-script (EN / PT-BR / etc.) final answers
_NON_LATIN_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\u0400-\u04ff]"
)
_LATIN_LANGUAGES = {"latin", "en", "en-us", "en-gb", "pt", "pt-br", "pt-pt", "es", "fr", "de", "it"}


def load_spec(spec_path: Path = SPEC_PATH) -> dict[str, Any]:
    return json.loads(spec_path.read_text(encoding="utf-8"))


def spec_sha256(spec_path: Path = SPEC_PATH) -> str:
    return hashlib.sha256(spec_path.read_bytes()).hexdigest()


def _code_span_ranges(text: str) -> list[tuple[int, int]]:
    """Return sorted character intervals covered by fenced code blocks or inline code spans."""
    ranges: list[tuple[int, int]] = [m.span() for m in _FENCED_CODE_RE.finditer(text)]
    for m in _INLINE_CODE_RE.finditer(text):
        s, e = m.span()
        if not any(fs <= s and e <= fe for fs, fe in ranges):
            ranges.append((s, e))
    ranges.sort()
    return ranges


def _inside_ranges(pos: int, ranges: list[tuple[int, int]]) -> bool:
    return any(s <= pos < e for s, e in ranges)


def strip_thinking_blocks(text: str, tags: Iterable[str] = ("think", "thought", "reasoning")) -> str:
    """Return strictly the user-facing final answer after removing thinking blocks.

    Ignores literal `<think>` / `</think>` mentions inside fenced code blocks or inline
    backticks so coding answers discussing reasoning tags are never truncated.
    """
    cleaned = text or ""
    for tag in tags:
        escaped = re.escape(tag)
        # 1. Remove complete <tag>...</tag> blocks whose opening tag is outside code spans
        code_ranges = _code_span_ranges(cleaned)
        complete_re = re.compile(rf"(?is)<{escaped}\b[^>]*>.*?</{escaped}\s*>")
        pieces: list[str] = []
        cursor = 0
        for m in complete_re.finditer(cleaned):
            if _inside_ranges(m.start(), code_ranges):
                continue
            pieces.append(cleaned[cursor : m.start()])
            cursor = m.end()
        if cursor:
            pieces.append(cleaned[cursor:])
            cleaned = "".join(pieces)

        # 2. Strip unclosed <tag>... outside code spans (e.g., truncated thinking stream)
        code_ranges = _code_span_ranges(cleaned)
        open_re = re.compile(rf"(?is)<{escaped}\b[^>]*>")
        for m in open_re.finditer(cleaned):
            if not _inside_ranges(m.start(), code_ranges):
                cleaned = cleaned[: m.start()]
                break

        # 3. If engine stripped opening <tag> and left leading "... </tag>", drop through the
        #    first non-code closing </tag> (preserving any later mentions in the final answer).
        code_ranges = _code_span_ranges(cleaned)
        close_re = re.compile(rf"(?is)</{escaped}\s*>")
        for m in close_re.finditer(cleaned):
            if not _inside_ranges(m.start(), code_ranges):
                cleaned = cleaned[m.end() :]
                break
    return cleaned.strip()


def extract_prose_text(final_answer: str, *, exclude_fenced: bool = True, exclude_inline: bool = True) -> str:
    """Remove fenced/inline code spans so prose slop counters never false-positive on code."""
    text = final_answer
    if exclude_fenced:
        text = _FENCED_CODE_RE.sub("\n", text)
    if exclude_inline:
        text = _INLINE_CODE_RE.sub(" ", text)
    return text.strip()


@dataclass(frozen=True)
class _CompiledSpec:
    spec: dict[str, Any]
    sha256: str
    tags: tuple[str, ...]
    opener_re: re.Pattern[str]
    reframe_res: tuple[re.Pattern[str], ...]
    slop_word_re: re.Pattern[str]
    slop_trigram_re: re.Pattern[str]


_COMPILED_CACHE: dict[tuple[Path, int, int], _CompiledSpec] = {}


def _compile_spec(spec_path: Path = SPEC_PATH) -> _CompiledSpec:
    resolved = spec_path.resolve()
    st = resolved.stat()
    cache_key = (resolved, st.st_mtime_ns, st.st_size)
    if cache_key in _COMPILED_CACHE:
        return _COMPILED_CACHE[cache_key]

    spec = load_spec(resolved)
    patterns = spec["patterns"]
    tags = tuple(spec["scope"]["strip_thinking_tags"])

    # Match sycophantic/filler opener prefixes at the very start of the final answer
    opener_alts = sorted((re.escape(p.lower()) for p in patterns["opener_slop_prefixes"]), key=len, reverse=True)
    opener_re = re.compile(rf"^(?:{'|'.join(opener_alts)})(?:\b|[!.,:—–\-\s]|$)", re.IGNORECASE)

    reframe_res = tuple(re.compile(rx, re.IGNORECASE) for rx in patterns["reframe_slop_regexes"])

    word_alts = sorted((re.escape(w.lower()) for w in patterns["slop_words"]), key=len, reverse=True)
    slop_word_re = re.compile(rf"(?<!\w)(?:{'|'.join(word_alts)})(?!\w)", re.IGNORECASE)

    # Use word-boundary lookarounds where the phrase starts/ends with a word char
    tri_parts: list[str] = []
    for raw_t in sorted(patterns["slop_trigrams"], key=len, reverse=True):
        esc = re.escape(raw_t.lower())
        prefix = r"(?<!\w)" if raw_t and raw_t[0].isalnum() else ""
        suffix = r"(?!\w)" if raw_t and raw_t[-1].isalnum() else ""
        tri_parts.append(f"{prefix}{esc}{suffix}")
    slop_trigram_re = re.compile(rf"(?:{'|'.join(tri_parts)})", re.IGNORECASE)

    compiled = _CompiledSpec(
        spec=spec,
        sha256=spec_sha256(resolved),
        tags=tags,
        opener_re=opener_re,
        reframe_res=reframe_res,
        slop_word_re=slop_word_re,
        slop_trigram_re=slop_trigram_re,
    )
    _COMPILED_CACHE[cache_key] = compiled
    return compiled


@dataclass(frozen=True)
class ResponseSlopScore:
    prose_words: int
    em_dash_count: int
    em_dashes_per_1k: float
    opener_slop: bool
    reframe_count: int
    reframe_slop_per_1k: float
    slop_word_count: int
    slop_trigram_count: int
    slop_words_and_trigrams_per_1k: float
    structural_slop: bool
    multilingual_leak_count: int
    slop_score: float
    clean_final_answer: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorpusSlopSummary:
    scorer_id: str
    spec_sha256: str
    responses_scored: int
    total_prose_words: int
    em_dash_total: int
    em_dashes_per_1k: float
    opener_slop_count: int
    opener_slop_rate: float
    reframe_slop_total: int
    reframe_slop_per_1k: float
    slop_words_total: int
    slop_trigrams_total: int
    slop_words_and_trigrams_per_1k: float
    structural_slop_count: int
    structural_slop_rate: float
    multilingual_leak_count: int
    multilingual_leak_responses: int
    multilingual_leak_rate: float
    clean_final_answers: int
    clean_final_answer_pct: float
    slop_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_composite_score(
    *,
    em_dashes_per_1k: float,
    opener_slop_rate: float,
    reframe_slop_per_1k: float,
    slop_words_and_trigrams_per_1k: float,
    structural_slop_rate: float,
    multilingual_leak_rate: float,
    weights: dict[str, float],
    max_score: float,
) -> float:
    raw = (
        float(weights["em_dashes_per_1k"]) * em_dashes_per_1k
        + float(weights["opener_slop_rate"]) * opener_slop_rate
        + float(weights["reframe_slop_per_1k"]) * reframe_slop_per_1k
        + float(weights["slop_words_and_trigrams_per_1k"]) * slop_words_and_trigrams_per_1k
        + float(weights["structural_slop_rate"]) * structural_slop_rate
        + float(weights["multilingual_leak_rate"]) * multilingual_leak_rate
    )
    return min(float(max_score), round(max(0.0, raw), 2))


def score_response(
    text: str,
    *,
    expected_language: str = "latin",
    allow_structured: bool = False,
    spec_path: Path = SPEC_PATH,
) -> ResponseSlopScore:
    """Deterministically score a single model response strictly on its final answer."""
    compiled = _compile_spec(spec_path)
    scope = compiled.spec["scope"]
    cfg = compiled.spec["scoring"]

    final_answer = strip_thinking_blocks(text, tags=compiled.tags)
    prose = extract_prose_text(
        final_answer,
        exclude_fenced=bool(scope["exclude_fenced_code_blocks_from_prose_metrics"]),
        exclude_inline=bool(scope["exclude_inline_code_spans_from_prose_metrics"]),
    )

    words = _WORD_RE.findall(prose)
    prose_words = len(words)
    denom_1k = max(prose_words, int(cfg["per_response_min_word_floor"])) / 1000.0

    # 1. Em-dashes in prose
    em_dash_count = len(_EM_DASH_RE.findall(prose))
    em_dashes_per_1k = round(em_dash_count / denom_1k, 2) if em_dash_count else 0.0

    # 2. Sycophantic / filler opener
    opener_probe = _LEADING_DECOR_RE.sub("", prose).strip()
    opener_slop = bool(opener_probe and compiled.opener_re.search(opener_probe))

    # 3. Contrastive reframe clichés ("not just X, it's Y") — merge overlapping matches to avoid double counting
    reframe_spans = sorted(
        (m.span() for rx in compiled.reframe_res for m in rx.finditer(prose)),
        key=lambda sp: (sp[0], -sp[1]),
    )
    merged_reframes: list[tuple[int, int]] = []
    for start, end in reframe_spans:
        if merged_reframes and start < merged_reframes[-1][1]:
            merged_reframes[-1] = (merged_reframes[-1][0], max(merged_reframes[-1][1], end))
        else:
            merged_reframes.append((start, end))
    reframe_count = len(merged_reframes)
    reframe_slop_per_1k = round(reframe_count / denom_1k, 2) if reframe_count else 0.0

    # 4. Slop words & trigrams (avoid double-counting a word already matched inside a trigram)
    trigram_spans: list[tuple[int, int]] = [m.span() for m in compiled.slop_trigram_re.finditer(prose)]
    slop_trigram_count = len(trigram_spans)
    slop_word_count = 0
    for m in compiled.slop_word_re.finditer(prose):
        ms, me = m.span()
        if any(ts <= ms and me <= te for ts, te in trigram_spans):
            continue
        slop_word_count += 1
    slop_wt_total = slop_word_count + slop_trigram_count
    slop_words_and_trigrams_per_1k = round(slop_wt_total / denom_1k, 2) if slop_wt_total else 0.0

    # 5. Structural slop (unsolicited ### heading inflation or bold-bullet soup on short replies)
    structural_slop = False
    if not allow_structured and 0 < prose_words <= int(cfg["short_reply_structural_max_words"]):
        headings = len(_HEADING_RE.findall(prose))
        bold_bullets = len(_BOLD_BULLET_RE.findall(prose))
        if headings >= int(cfg["structural_slop_min_headings"]) or bold_bullets >= int(
            cfg["structural_slop_min_bold_bullets"]
        ):
            structural_slop = True

    # 6. Multilingual script leaks (e.g., stray CJK/Cyrillic/Hangul inside EN or PT-BR prose)
    lang = (expected_language or "latin").strip().lower()
    multilingual_leak_count = len(_NON_LATIN_SCRIPT_RE.findall(prose)) if lang in _LATIN_LANGUAGES else 0

    score = _compute_composite_score(
        em_dashes_per_1k=em_dashes_per_1k,
        opener_slop_rate=1.0 if opener_slop else 0.0,
        reframe_slop_per_1k=reframe_slop_per_1k,
        slop_words_and_trigrams_per_1k=slop_words_and_trigrams_per_1k,
        structural_slop_rate=1.0 if structural_slop else 0.0,
        multilingual_leak_rate=1.0 if multilingual_leak_count > 0 else 0.0,
        weights=cfg["composite_weights"],
        max_score=float(cfg["max_score"]),
    )

    clean_rules = cfg["clean_final_answer_rules"]
    clean = (
        score <= float(clean_rules["max_per_response_slop_score"])
        and (not clean_rules["require_zero_opener_slop"] or not opener_slop)
        and (not clean_rules["require_zero_structural_slop"] or not structural_slop)
        and (not clean_rules["require_zero_multilingual_leaks"] or multilingual_leak_count == 0)
    )

    return ResponseSlopScore(
        prose_words=prose_words,
        em_dash_count=em_dash_count,
        em_dashes_per_1k=em_dashes_per_1k,
        opener_slop=opener_slop,
        reframe_count=reframe_count,
        reframe_slop_per_1k=reframe_slop_per_1k,
        slop_word_count=slop_word_count,
        slop_trigram_count=slop_trigram_count,
        slop_words_and_trigrams_per_1k=slop_words_and_trigrams_per_1k,
        structural_slop=structural_slop,
        multilingual_leak_count=multilingual_leak_count,
        slop_score=score,
        clean_final_answer=clean,
    )


def score_corpus(
    items: Iterable[str | dict[str, Any]],
    *,
    expected_language: str = "latin",
    allow_structured: bool = False,
    spec_path: Path = SPEC_PATH,
) -> CorpusSlopSummary:
    """Aggregate deterministic Final-Answer Slop metrics over a corpus of responses."""
    compiled = _compile_spec(spec_path)
    cfg = compiled.spec["scoring"]

    per_item: list[ResponseSlopScore] = []
    for item in items:
        if isinstance(item, dict):
            raw_text = str(
                item.get("final_answer")
                if item.get("final_answer") is not None
                else item.get("answer")
                if item.get("answer") is not None
                else item.get("content")
                if item.get("content") is not None
                else item.get("response")
                if item.get("response") is not None
                else item.get("text") or ""
            )
            item_lang = str(item.get("expected_language") or expected_language)
            item_struct = bool(item.get("allow_structured", allow_structured))
        else:
            raw_text = str(item)
            item_lang = expected_language
            item_struct = allow_structured
        per_item.append(
            score_response(
                raw_text,
                expected_language=item_lang,
                allow_structured=item_struct,
                spec_path=spec_path,
            )
        )

    n = len(per_item)
    if n == 0:
        return CorpusSlopSummary(
            scorer_id=compiled.spec["scorer_id"],
            spec_sha256=compiled.sha256,
            responses_scored=0,
            total_prose_words=0,
            em_dash_total=0,
            em_dashes_per_1k=0.0,
            opener_slop_count=0,
            opener_slop_rate=0.0,
            reframe_slop_total=0,
            reframe_slop_per_1k=0.0,
            slop_words_total=0,
            slop_trigrams_total=0,
            slop_words_and_trigrams_per_1k=0.0,
            structural_slop_count=0,
            structural_slop_rate=0.0,
            multilingual_leak_count=0,
            multilingual_leak_responses=0,
            multilingual_leak_rate=0.0,
            clean_final_answers=0,
            clean_final_answer_pct=0.0,
            slop_score=0.0,
        )

    total_words = sum(r.prose_words for r in per_item)
    words_k = (total_words / 1000.0) if total_words > 0 else 1.0

    em_dash_total = sum(r.em_dash_count for r in per_item)
    opener_count = sum(1 for r in per_item if r.opener_slop)
    reframe_total = sum(r.reframe_count for r in per_item)
    slop_words_total = sum(r.slop_word_count for r in per_item)
    slop_trigrams_total = sum(r.slop_trigram_count for r in per_item)
    structural_count = sum(1 for r in per_item if r.structural_slop)
    leak_chars = sum(r.multilingual_leak_count for r in per_item)
    leak_responses = sum(1 for r in per_item if r.multilingual_leak_count > 0)
    clean_count = sum(1 for r in per_item if r.clean_final_answer)

    em_per_1k = round(em_dash_total / words_k, 2) if total_words > 0 else 0.0
    opener_rate = round(opener_count / n, 4)
    reframe_per_1k = round(reframe_total / words_k, 2) if total_words > 0 else 0.0
    wt_per_1k = round((slop_words_total + slop_trigrams_total) / words_k, 2) if total_words > 0 else 0.0
    structural_rate = round(structural_count / n, 4)
    leak_rate = round(leak_responses / n, 4)
    clean_pct = round((clean_count / n) * 100.0, 2)

    composite = _compute_composite_score(
        em_dashes_per_1k=em_per_1k,
        opener_slop_rate=opener_rate,
        reframe_slop_per_1k=reframe_per_1k,
        slop_words_and_trigrams_per_1k=wt_per_1k,
        structural_slop_rate=structural_rate,
        multilingual_leak_rate=leak_rate,
        weights=cfg["composite_weights"],
        max_score=float(cfg["max_score"]),
    )

    return CorpusSlopSummary(
        scorer_id=compiled.spec["scorer_id"],
        spec_sha256=compiled.sha256,
        responses_scored=n,
        total_prose_words=total_words,
        em_dash_total=em_dash_total,
        em_dashes_per_1k=em_per_1k,
        opener_slop_count=opener_count,
        opener_slop_rate=opener_rate,
        reframe_slop_total=reframe_total,
        reframe_slop_per_1k=reframe_per_1k,
        slop_words_total=slop_words_total,
        slop_trigrams_total=slop_trigrams_total,
        slop_words_and_trigrams_per_1k=wt_per_1k,
        structural_slop_count=structural_count,
        structural_slop_rate=structural_rate,
        multilingual_leak_count=leak_chars,
        multilingual_leak_responses=leak_responses,
        multilingual_leak_rate=leak_rate,
        clean_final_answers=clean_count,
        clean_final_answer_pct=clean_pct,
        slop_score=composite,
    )


def to_alex_bench_receipt(
    summary: CorpusSlopSummary,
    *,
    suite: str,
    model: str,
    evaluated_at_utc: str | None = None,
) -> dict[str, Any]:
    """Build a privacy-scrubbed Final-Answer Slop receipt for alex-bench.json & D1."""
    ts = evaluated_at_utc or datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": "1.0",
        "scorer_id": summary.scorer_id,
        "spec_sha256": summary.spec_sha256,
        "evaluated_at_utc": ts,
        "suite": suite,
        "model": model,
        "responses_scored": summary.responses_scored,
        "total_prose_words": summary.total_prose_words,
        "metrics": {
            "em_dashes_per_1k": summary.em_dashes_per_1k,
            "opener_slop_rate": summary.opener_slop_rate,
            "reframe_slop_per_1k": summary.reframe_slop_per_1k,
            "slop_words_and_trigrams_per_1k": summary.slop_words_and_trigrams_per_1k,
            "structural_slop_rate": summary.structural_slop_rate,
            "multilingual_leak_count": summary.multilingual_leak_count,
            "clean_final_answer_pct": summary.clean_final_answer_pct,
            "slop_score": summary.slop_score,
        },
        "counts": {
            "em_dash_total": summary.em_dash_total,
            "opener_slop_count": summary.opener_slop_count,
            "reframe_slop_total": summary.reframe_slop_total,
            "slop_words_total": summary.slop_words_total,
            "slop_trigrams_total": summary.slop_trigrams_total,
            "structural_slop_count": summary.structural_slop_count,
            "multilingual_leak_responses": summary.multilingual_leak_responses,
            "clean_final_answers": summary.clean_final_answers,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, help="JSONL file of response objects (or '-' / omit for stdin)")
    ap.add_argument("--suite", default="unspecified", help="Benchmark suite label (e.g. terminal_bench_4, cold_prose)")
    ap.add_argument("--model", default="alex", help="Model label for the receipt")
    ap.add_argument("--expected-language", default="latin", help="Expected final-answer language (default: latin)")
    ap.add_argument("--allow-structured", action="store_true", help="Disable short-reply structural slop penalty")
    ap.add_argument("--spec", type=Path, default=SPEC_PATH, help="Path to final-answer-slop-spec.json")
    args = ap.parse_args(argv)

    if args.input and str(args.input) != "-":
        raw_lines = args.input.read_text(encoding="utf-8").splitlines()
    else:
        raw_lines = sys.stdin.read().splitlines()

    items: list[str | dict[str, Any]] = []
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("{"):
            items.append(json.loads(stripped))
        else:
            items.append(stripped)

    summary = score_corpus(
        items,
        expected_language=args.expected_language,
        allow_structured=args.allow_structured,
        spec_path=args.spec,
    )
    receipt = to_alex_bench_receipt(summary, suite=args.suite, model=args.model)
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
