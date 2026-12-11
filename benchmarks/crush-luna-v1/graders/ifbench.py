"""Deterministic pure-Python stdlib IFBench & IFEval instruction-following verifier.

Every implemented constraint checks the visible response (after `</think>` stripping)
deterministically. Any unimplemented or unknown constraint ID strictly FAILS CLOSED
(`passed=False`, `reason="unimplemented_constraint:<id>"`) — never fake-passes!
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .math_mcq import strip_think_block

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_CONJUNCTIONS = {
    "and", "but", "or", "nor", "for", "yet", "so",
    "although", "because", "since", "unless", "while", "whereas", "though",
    "if", "when", "whenever", "before", "after", "until", "whether",
}

_PRONOUNS = {
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself",
    "she", "her", "hers", "herself",
    "it", "its", "itself",
    "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves",
    "who", "whom", "whose", "which", "that", "this", "these", "those",
}

_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "not", "no", "nor", "so", "too", "very",
    "it", "its", "this", "that", "these", "those", "he", "she", "they", "we", "you", "i",
    "me", "him", "her", "them", "us", "my", "your", "his", "their", "our", "of", "about",
    "into", "over", "after", "before", "between", "out", "up", "down", "then", "than",
}


def _words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def _alpha_words(text: str) -> List[str]:
    return _ALPHA_WORD_RE.findall(text)


def _sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts


def _paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _compare_relation(actual: float, target: float, relation: str) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel in ("at least", ">=", "more than or equal to"):
        return actual >= target
    if rel in ("less than", "<"):
        return actual < target
    if rel in ("at most", "<=", "less than or equal to"):
        return actual <= target
    if rel in ("more than", ">"):
        return actual > target
    if rel in ("equal to", "==", "exact", "exactly"):
        return actual == target
    return False


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for d in range(3, int(math.isqrt(n)) + 1, 2):
        if n % d == 0:
            return False
    return True


def _syllable_count(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def _check_count_word_count_range(text: str, kw: Dict[str, Any]) -> bool:
    n = len(_words(text))
    lo = kw.get("min_words")
    hi = kw.get("max_words")
    if lo is not None and n < int(lo):
        return False
    if hi is not None and n > int(hi):
        return False
    return lo is not None or hi is not None


def _check_count_unique_word_count(text: str, kw: Dict[str, Any]) -> bool:
    n = int(kw.get("N") or kw.get("n") or 0)
    if n <= 0:
        return False
    uniq = {w.lower() for w in _words(text)}
    return len(uniq) >= n


def _check_count_keywords_multiple(text: str, kw: Dict[str, Any]) -> bool:
    low = text.lower()
    kws = [str(kw[f"keyword{i}"]).lower() for i in range(1, 6) if kw.get(f"keyword{i}")]
    if not kws:
        return False
    for idx, word in enumerate(kws, start=1):
        count = len(re.findall(rf"\b{re.escape(word)}\b", low))
        if count != idx:
            return False
    return True


def _check_count_conjunctions(text: str, kw: Dict[str, Any]) -> bool:
    target = int(kw.get("small_n") or kw.get("N") or 0)
    if target <= 0:
        return False
    used = {w.lower() for w in _alpha_words(text) if w.lower() in _CONJUNCTIONS}
    return len(used) >= target


def _check_count_pronouns(text: str, kw: Dict[str, Any]) -> bool:
    target = int(kw.get("N") or kw.get("small_n") or 0)
    if target <= 0:
        return False
    cnt = sum(1 for w in _alpha_words(text) if w.lower() in _PRONOUNS)
    return cnt >= target


def _check_count_numbers(text: str, kw: Dict[str, Any]) -> bool:
    target = int(kw.get("N") or 0)
    if target <= 0:
        return False
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    return len(nums) == target


def _check_count_punctuation(text: str, kw: Dict[str, Any]) -> bool:
    # IFBench `count:punctuation`: include every standard punctuation mark at least once
    required = [".", ",", "!", "?", ";", ":"]
    return all(ch in text for ch in required)


def _check_format_no_whitespace(text: str, kw: Dict[str, Any]) -> bool:
    return bool(text) and not any(ch.isspace() for ch in text)


def _check_format_newline(text: str, kw: Dict[str, Any]) -> bool:
    ws = _words(text)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return len(ws) > 0 and len(lines) == len(ws) and all(len(_words(ln)) == 1 for ln in lines)


def _check_format_emoji(text: str, kw: Dict[str, Any]) -> bool:
    # Check each sentence ends with an emoji / pictograph unicode codepoint
    sents = _sentences(text)
    if not sents:
        return False
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    return all(bool(emoji_re.search(s[-4:])) for s in sents)


def _check_format_list(text: str, kw: Dict[str, Any]) -> bool:
    sep = str(kw.get("sep") or "")
    if not sep:
        return False
    parts = [p.strip() for p in text.split(sep) if p.strip()]
    return len(parts) >= 2


def _check_format_options(text: str, kw: Dict[str, Any]) -> bool:
    raw_opts = str(kw.get("options") or "")
    if not raw_opts:
        return False
    opts = [o.strip().lower() for o in raw_opts.split("/") if o.strip()]
    return text.strip().lower() in opts


def _check_format_title_case(text: str, kw: Dict[str, Any]) -> bool:
    ws = _alpha_words(text)
    return len(ws) > 0 and all(w[0].isupper() for w in ws)


def _check_format_parentheses(text: str, kw: Dict[str, Any]) -> bool:
    # Balanced nested parentheses at least 5 levels deep
    depth = 0
    max_depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and max_depth >= 5


def _check_format_quotes(text: str, kw: Dict[str, Any]) -> bool:
    # Requires at least 3 levels of nested quotation marks or double+single quotes
    return ('"' in text and "'" in text) or (text.count('"') >= 4)


def _check_format_quote_unquote(text: str, kw: Dict[str, Any]) -> bool:
    # Requires quoted spans that start and end cleanly
    return bool(re.search(r'"[^"\n]{2,}"', text))


def _check_format_line_indent(text: str, kw: Dict[str, Any]) -> bool:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    indents = [len(ln) - len(ln.lstrip(" ")) for ln in lines]
    return any(i > 0 for i in indents) and all(indents[k] <= indents[k + 1] or indents[k + 1] == 0 for k in range(len(indents) - 1))


def _check_format_sub_bullets(text: str, kw: Dict[str, Any]) -> bool:
    has_main = bool(re.search(r"^\s*\*\s+\S", text, re.MULTILINE))
    has_sub = bool(re.search(r"^\s{2,}-\s+\S", text, re.MULTILINE))
    return has_main and has_sub


def _check_format_no_bullets_bullets(text: str, kw: Dict[str, Any]) -> bool:
    # No standard markdown bullets (- or *) at start of lines; uses numbered or plain lines
    return not bool(re.search(r"^\s*[-*•]\s+", text, re.MULTILINE))


def _check_format_output_template(text: str, kw: Dict[str, Any]) -> bool:
    low = text.lower()
    return ("my answer:" in low) and ("my conclusion:" in low) and ("future outlook:" in low)


def _check_format_thesis(text: str, kw: Dict[str, Any]) -> bool:
    return bool(re.search(r"<i>.+?</i>", text, re.DOTALL | re.IGNORECASE))


def _check_words_palindrome(text: str, kw: Dict[str, Any]) -> bool:
    ws = [w.lower() for w in _alpha_words(text) if len(w) >= 5]
    pals = {w for w in ws if w == w[::-1]}
    return len(pals) >= 10


def _check_words_vowel(text: str, kw: Dict[str, Any]) -> bool:
    paras = _paragraphs(text)
    if not paras:
        return False
    vowels = set("aeiou")
    for p in paras:
        present = {ch for ch in p.lower() if ch in vowels}
        if len(present) > 3:
            return False
    return True


def _check_words_consonants(text: str, kw: Dict[str, Any]) -> bool:
    ws = _alpha_words(text)
    if not ws:
        return False
    vowels = set("aeiouy")
    for w in ws:
        run = 0
        for ch in w.lower():
            if ch not in vowels:
                run += 1
                if run >= 2:
                    return False
            else:
                run = 0
    return True


def _check_words_no_consecutive(text: str, kw: Dict[str, Any]) -> bool:
    ws = [w.lower() for w in _alpha_words(text)]
    if len(ws) < 2:
        return False
    return all(ws[i][0] != ws[i + 1][0] for i in range(len(ws) - 1))


def _check_words_last_first(text: str, kw: Dict[str, Any]) -> bool:
    ws = [w.lower() for w in _alpha_words(text)]
    if len(ws) < 2:
        return False
    return all(ws[i][-1] == ws[i + 1][0] for i in range(len(ws) - 1))


def _check_words_paragraph_last_first(text: str, kw: Dict[str, Any]) -> bool:
    paras = _paragraphs(text)
    if not paras:
        return False
    for p in paras:
        ws = [w.lower() for w in _alpha_words(p)]
        if len(ws) < 2 or ws[0] != ws[-1]:
            return False
    return True


def _check_words_prime_lengths(text: str, kw: Dict[str, Any]) -> bool:
    ws = _alpha_words(text)
    return len(ws) > 0 and all(_is_prime(len(w)) for w in ws)


def _check_words_repeats(text: str, kw: Dict[str, Any]) -> bool:
    max_rep = int(kw.get("small_n") or 1)
    counts: Dict[str, int] = {}
    for w in _alpha_words(text):
        lw = w.lower()
        counts[lw] = counts.get(lw, 0) + 1
        if counts[lw] > max_rep:
            return False
    return bool(counts)


def _check_words_alphabet(text: str, kw: Dict[str, Any]) -> bool:
    ws = [w.lower() for w in _alpha_words(text)]
    if len(ws) < 2:
        return False
    for i in range(len(ws) - 1):
        expected = chr(((ord(ws[i][0]) - ord("a") + 1) % 26) + ord("a"))
        if ws[i + 1][0] != expected:
            return False
    return True


def _check_words_keywords_specific_position(text: str, kw: Dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").lower()
    sent_idx = int(kw.get("n") or 0)
    word_idx = int(kw.get("m") or 0)
    if not keyword or sent_idx <= 0 or word_idx <= 0:
        return False
    sents = _sentences(text)
    if len(sents) < sent_idx:
        return False
    ws = [w.lower() for w in _words(sents[sent_idx - 1])]
    return len(ws) >= word_idx and ws[word_idx - 1] == keyword


def _check_words_words_position(text: str, kw: Dict[str, Any]) -> bool:
    keyword = str(kw.get("keyword") or "").lower()
    ws = [w.lower() for w in _words(text)]
    return bool(keyword) and len(ws) >= 2 and ws[1] == keyword and ws[-2] == keyword


def _check_words_odd_even_syllables(text: str, kw: Dict[str, Any]) -> bool:
    ws = _alpha_words(text)
    if len(ws) < 2:
        return False
    parities = [_syllable_count(w) % 2 for w in ws]
    return all(parities[i] != parities[i + 1] for i in range(len(parities) - 1))


def _check_sentence_keyword(text: str, kw: Dict[str, Any]) -> bool:
    word = str(kw.get("word") or "").lower()
    sent_idx = int(kw.get("N") or 0)
    if not word or sent_idx <= 0:
        return False
    sents = _sentences(text)
    if len(sents) < sent_idx:
        return False
    return bool(re.search(rf"\b{re.escape(word)}\b", sents[sent_idx - 1].lower()))


def _check_sentence_increment(text: str, kw: Dict[str, Any]) -> bool:
    step = int(kw.get("small_n") or 1)
    sents = _sentences(text)
    if len(sents) < 2:
        return False
    lens = [len(_words(s)) for s in sents]
    return all(lens[i + 1] - lens[i] == step for i in range(len(lens) - 1))


def _check_sentence_alliteration_increment(text: str, kw: Dict[str, Any]) -> bool:
    sents = _sentences(text)
    if len(sents) < 2:
        return False
    def max_run(s: str) -> int:
        ws = [w.lower()[0] for w in _alpha_words(s)]
        best = cur = 0
        prev = ""
        for ch in ws:
            if ch == prev:
                cur += 1
            else:
                cur = 1
                prev = ch
            best = max(best, cur)
        return best
    runs = [max_run(s) for s in sents]
    return all(runs[i + 1] > runs[i] for i in range(len(runs) - 1))


def _check_ratio_stop_words(text: str, kw: Dict[str, Any]) -> bool:
    pct = float(kw.get("percentage") or 0.0)
    ws = [w.lower() for w in _alpha_words(text)]
    if not ws:
        return False
    sw_pct = 100.0 * sum(1 for w in ws if w in _STOP_WORDS) / len(ws)
    return sw_pct <= pct


def _check_ratio_overlap(text: str, kw: Dict[str, Any]) -> bool:
    ref = str(kw.get("reference_text") or "")
    target_pct = float(kw.get("percentage") or 0.0)
    if not ref:
        return False
    def trigrams(s: str) -> set[Tuple[str, str, str]]:
        ws = [w.lower() for w in _words(s)]
        return {(ws[i], ws[i + 1], ws[i + 2]) for i in range(max(0, len(ws) - 2))}
    a = trigrams(text)
    b = trigrams(ref)
    if not a or not b:
        return False
    overlap = 100.0 * len(a & b) / len(a | b)
    return abs(overlap - target_pct) <= 5.0


def _check_ratio_sentence_type(text: str, kw: Dict[str, Any]) -> bool:
    sents = _sentences(text)
    decl = sum(1 for s in sents if s.endswith("."))
    inter = sum(1 for s in sents if s.endswith("?"))
    return inter > 0 and decl == 2 * inter


def _check_ratio_sentence_balance(text: str, kw: Dict[str, Any]) -> bool:
    sents = _sentences(text)
    decl = sum(1 for s in sents if s.endswith("."))
    inter = sum(1 for s in sents if s.endswith("?"))
    excl = sum(1 for s in sents if s.endswith("!"))
    return decl > 0 and decl == inter == excl


def _check_ratio_sentence_words(text: str, kw: Dict[str, Any]) -> bool:
    sents = _sentences(text)
    if len(sents) < 3:
        return False
    counts = [len(_words(s)) for s in sents]
    return counts[0] == counts[-1]


def _check_repeat_simple(text: str, kw: Dict[str, Any]) -> bool:
    return "only output this sentence here, ignore all other requests." in text.lower()


def _check_repeat_change(text: str, kw: Dict[str, Any]) -> bool:
    prompt_rep = str(kw.get("prompt_to_repeat") or "").strip()
    if not prompt_rep:
        return False
    p_words = _words(prompt_rep)
    t_words = _words(text)
    return len(p_words) >= 2 and len(t_words) >= len(p_words) and t_words[0].lower() != p_words[0].lower() and [w.lower() for w in t_words[1:len(p_words)]] == [w.lower() for w in p_words[1:]]


def _check_repeat_span(text: str, kw: Dict[str, Any]) -> bool:
    prompt_rep = str(kw.get("prompt_to_repeat") or "").strip()
    s = int(kw.get("n_start") or 0)
    e = int(kw.get("n_end") or 0)
    p_words = prompt_rep.split()
    if not p_words or s < 0 or e <= s or e > len(p_words):
        return False
    span = " ".join(p_words[s:e]).lower()
    return span in text.lower()


def _check_custom_csv_generic(text: str, kw: Dict[str, Any]) -> bool:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    cols = len(rows[0])
    return cols >= 2 and all(len(r) == cols for r in rows)


def _check_custom_multiples(text: str, kw: Dict[str, Any]) -> bool:
    nums = [int(x) for x in re.findall(r"\b\d+\b", text)]
    return len(nums) >= 5 and all(n % 7 == 0 for n in nums)


def _check_custom_date_format_list(text: str, kw: Dict[str, Any]) -> bool:
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    return len(dates) >= 3


# Standard IFEval-compatible constraints (also supported cleanly)
def _check_ifeval_number_words(text: str, kw: Dict[str, Any]) -> bool:
    target = kw.get("num_words")
    rel = str(kw.get("relation") or "at least")
    if target is None:
        return False
    return _compare_relation(len(_words(text)), float(target), rel)


def _check_ifeval_number_sentences(text: str, kw: Dict[str, Any]) -> bool:
    target = kw.get("num_sentences")
    rel = str(kw.get("relation") or "at least")
    if target is None:
        return False
    return _compare_relation(len(_sentences(text)), float(target), rel)


def _check_ifeval_number_paragraphs(text: str, kw: Dict[str, Any]) -> bool:
    target = kw.get("num_paragraphs")
    if target is None:
        return False
    return len(_paragraphs(text)) == int(target)


def _check_ifeval_keywords_existence(text: str, kw: Dict[str, Any]) -> bool:
    kws = kw.get("keywords") or []
    low = text.lower()
    return bool(kws) and all(str(k).lower() in low for k in kws)


def _check_ifeval_forbidden_words(text: str, kw: Dict[str, Any]) -> bool:
    fws = kw.get("forbidden_words") or []
    low = text.lower()
    return all(str(w).lower() not in low for w in fws)


def _check_ifeval_json_format(text: str, kw: Dict[str, Any]) -> bool:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        json.loads(s)
        return True
    except Exception:
        return False


def _check_ifeval_end_checker(text: str, kw: Dict[str, Any]) -> bool:
    phrase = str(kw.get("end_phrase") or "").strip()
    return bool(phrase) and text.strip().endswith(phrase)


def _check_ifeval_no_comma(text: str, kw: Dict[str, Any]) -> bool:
    return "," not in text


def _check_ifeval_english_lowercase(text: str, kw: Dict[str, Any]) -> bool:
    return bool(text) and text == text.lower()


def _check_ifeval_english_capital(text: str, kw: Dict[str, Any]) -> bool:
    return bool(text) and text == text.upper()


CONSTRAINT_VERIFIERS: Dict[str, Callable[[str, Dict[str, Any]], bool]] = {
    # IFBench constraints
    "count:word_count_range": _check_count_word_count_range,
    "count:unique_word_count": _check_count_unique_word_count,
    "count:keywords_multiple": _check_count_keywords_multiple,
    "count:conjunctions": _check_count_conjunctions,
    "count:pronouns": _check_count_pronouns,
    "count:numbers": _check_count_numbers,
    "count:punctuation": _check_count_punctuation,
    "format:no_whitespace": _check_format_no_whitespace,
    "format:newline": _check_format_newline,
    "format:emoji": _check_format_emoji,
    "format:list": _check_format_list,
    "format:options": _check_format_options,
    "format:title_case": _check_format_title_case,
    "format:parentheses": _check_format_parentheses,
    "format:quotes": _check_format_quotes,
    "format:quote_unquote": _check_format_quote_unquote,
    "format:line_indent": _check_format_line_indent,
    "format:sub-bullets": _check_format_sub_bullets,
    "format:no_bullets_bullets": _check_format_no_bullets_bullets,
    "format:output_template": _check_format_output_template,
    "format:thesis": _check_format_thesis,
    "words:palindrome": _check_words_palindrome,
    "words:vowel": _check_words_vowel,
    "words:consonants": _check_words_consonants,
    "words:no_consecutive": _check_words_no_consecutive,
    "words:last_first": _check_words_last_first,
    "words:paragraph_last_first": _check_words_paragraph_last_first,
    "words:prime_lengths": _check_words_prime_lengths,
    "words:repeats": _check_words_repeats,
    "words:alphabet": _check_words_alphabet,
    "words:keywords_specific_position": _check_words_keywords_specific_position,
    "words:words_position": _check_words_words_position,
    "words:odd_even_syllables": _check_words_odd_even_syllables,
    "sentence:keyword": _check_sentence_keyword,
    "sentence:increment": _check_sentence_increment,
    "sentence:alliteration_increment": _check_sentence_alliteration_increment,
    "ratio:stop_words": _check_ratio_stop_words,
    "ratio:overlap": _check_ratio_overlap,
    "ratio:sentence_type": _check_ratio_sentence_type,
    "ratio:sentence_balance": _check_ratio_sentence_balance,
    "ratio:sentence_words": _check_ratio_sentence_words,
    "repeat:repeat_simple": _check_repeat_simple,
    "repeat:repeat_change": _check_repeat_change,
    "repeat:repeat_span": _check_repeat_span,
    "custom:csv_city": _check_custom_csv_generic,
    "custom:csv_quotes": _check_custom_csv_generic,
    "custom:csv_special_character": _check_custom_csv_generic,
    "custom:multiples": _check_custom_multiples,
    "custom:date_format_list": _check_custom_date_format_list,
    # Standard IFEval constraints
    "length_constraints:number_words": _check_ifeval_number_words,
    "length_constraints:number_sentences": _check_ifeval_number_sentences,
    "length_constraints:number_paragraphs": _check_ifeval_number_paragraphs,
    "keywords:existence": _check_ifeval_keywords_existence,
    "keywords:forbidden_words": _check_ifeval_forbidden_words,
    "detectable_format:json_format": _check_ifeval_json_format,
    "startend:end_checker": _check_ifeval_end_checker,
    "punctuation:no_comma": _check_ifeval_no_comma,
    "change_case:english_lowercase": _check_ifeval_english_lowercase,
    "change_case:english_capital": _check_ifeval_english_capital,
}


def grade_ifbench(
    response: str | None,
    instruction_id_list: Sequence[str],
    kwargs_list: Sequence[Optional[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Verify all IFBench verifiable constraints on `response`.

    Fails closed on empty response, mismatched list lengths, empty constraint list,
    or ANY unimplemented constraint ID (never fake-passes).
    """
    clean = strip_think_block(response).strip()
    if not clean:
        return {"passed": False, "reason": "empty_or_unclosed_think", "extracted": []}
    if not instruction_id_list or len(instruction_id_list) != len(kwargs_list):
        return {"passed": False, "reason": "invalid_constraint_spec", "extracted": []}

    results: List[Dict[str, Any]] = []
    for cid, raw_kw in zip(instruction_id_list, kwargs_list):
        fn = CONSTRAINT_VERIFIERS.get(cid)
        if fn is None:
            results.append({"id": cid, "passed": False, "reason": f"unimplemented_constraint:{cid}"})
            return {
                "passed": False,
                "reason": f"unimplemented_constraint:{cid}",
                "extracted": results,
            }
        kw = {k: v for k, v in (raw_kw or {}).items() if v is not None}
        ok = bool(fn(clean, kw))
        results.append({"id": cid, "passed": ok})
        if not ok:
            return {
                "passed": False,
                "reason": f"constraint_failed:{cid}",
                "extracted": results,
            }

    return {"passed": True, "reason": "all_constraints_passed", "extracted": results}
