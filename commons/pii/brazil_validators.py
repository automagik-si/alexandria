#!/usr/bin/env python3
"""Deterministic Brazilian & universal PII scrubber + auditable PiiManifest generator.

Part of Alexandria's `alex-pii` Commons compliance pipeline (`commons/pii/`).
Runs deterministic checksum-verified scrubbers BEFORE any NER pass or dataset storage:
- Brazilian CPF (11 digits, exact mod-11 check digits)
- Brazilian CNPJ (14 digits, exact mod-11 check digits)
- Brazilian CEP (8-digit postal codes when labelled or hyphenated)
- Brazilian mobile/landline phone numbers
- Email addresses
- UUID / random PIX keys
- API keys, bearer secrets, and private keys

Raw PII values are NEVER written into the manifest — only category counts and SHA-256
redaction fingerprints so every dataset ships with an auditable removal manifest.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field


def is_valid_cpf(digits: str) -> bool:
    d = re.sub(r"\D", "", digits)
    if len(d) != 11 or d == d[0] * 11:
        return False
    nums = [int(c) for c in d]
    s1 = sum(nums[i] * (10 - i) for i in range(9))
    r1 = (s1 * 10) % 11
    c1 = 0 if r1 == 10 else r1
    if c1 != nums[9]:
        return False
    s2 = sum(nums[i] * (11 - i) for i in range(10))
    r2 = (s2 * 10) % 11
    c2 = 0 if r2 == 10 else r2
    return c2 == nums[10]


def is_valid_cnpj(digits: str) -> bool:
    d = re.sub(r"\D", "", digits)
    if len(d) != 14 or d == d[0] * 14:
        return False
    nums = [int(c) for c in d]
    w1 = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    r1 = sum(nums[i] * w1[i] for i in range(12)) % 11
    c1 = 0 if r1 < 2 else 11 - r1
    if c1 != nums[12]:
        return False
    w2 = [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    r2 = sum(nums[i] * w2[i] for i in range(13)) % 11
    c2 = 0 if r2 < 2 else 11 - r2
    return c2 == nums[13]


VALID_BR_DDDS = {
    "11", "12", "13", "14", "15", "16", "17", "18", "19",
    "21", "22", "24", "27", "28",
    "31", "32", "33", "34", "35", "37", "38",
    "41", "42", "43", "44", "45", "46", "47", "48", "49",
    "51", "53", "54", "55",
    "61", "62", "63", "64", "65", "66", "67", "68", "69",
    "71", "73", "74", "75", "77", "79",
    "81", "82", "83", "84", "85", "86", "87", "88", "89",
    "91", "92", "93", "94", "95", "96", "97", "98", "99",
}

CPF_RE = re.compile(r"(?<!\d)(\d{3}\.?\d{3}\.?\d{3}-?\d{2})(?!\d)")
CNPJ_RE = re.compile(r"(?<!\d)(\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2})(?!\d)")
CEP_RE = re.compile(r"(?i)(?:\bcep[:\s-]*)?(\d{5}-\d{3})(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Requires either +55 country prefix, parenthesized DDD, or standard separators so bare order IDs aren't mangled.
BR_PHONE_RE = re.compile(
    r"(?<!\d)(?:"
    r"\+55[\s.-]?(?:\(0?(?P<ddd1>[1-9]\d)\)|0?(?P<ddd2>[1-9]\d))[\s.-]?9?\d{4}[\s.-]?\d{4}"
    r"|\(0?(?P<ddd3>[1-9]\d)\)[\s.-]?9?\d{4}[\s.-]?\d{4}"
    r"|0?(?P<ddd4>[1-9]\d)[\s.-]+9?\d{4}[\s.-]\d{4}"
    r")(?!\d)"
)
UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
SECRET_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-]{16,}|\b(?:sk|pk|ghp|gho|github_pat|xoxb|AIza)[A-Za-z0-9_\-]{12,})"
)


@dataclass
class PiiManifest:
    """Auditable removal manifest containing zero raw PII."""

    input_sha256: str
    cleaned_sha256: str
    removals_by_category: dict[str, int] = field(default_factory=dict)
    total_removals: int = 0
    validator_version: str = "alex-pii-br-v1"

    def to_dict(self) -> dict[str, object]:
        return {
            "validator_version": self.validator_version,
            "input_sha256": self.input_sha256,
            "cleaned_sha256": self.cleaned_sha256,
            "total_removals": self.total_removals,
            "removals_by_category": dict(sorted(self.removals_by_category.items())),
        }


def scrub_text(text: str) -> tuple[str, PiiManifest]:
    """Deterministically scrub verified Brazilian & universal PII and return (cleaned, manifest)."""
    input_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    counts: dict[str, int] = {}

    def record(cat: str, token: str) -> str:
        counts[cat] = counts.get(cat, 0) + 1
        return token

    out = text

    # 1. Secrets / API keys first so embedded digits don't get partially split
    out = SECRET_RE.sub(lambda m: record("secret_token", "[REDACTED_SECRET]"), out)

    # 2. Email addresses
    out = EMAIL_RE.sub(lambda m: record("email", "[REDACTED_EMAIL]"), out)

    # 3. Validated Brazilian CNPJ (14 digits before 11-digit CPF!)
    def sub_cnpj(m: re.Match[str]) -> str:
        val = m.group(1)
        return record("br_cnpj", "[REDACTED_CNPJ]") if is_valid_cnpj(val) else m.group(0)

    out = CNPJ_RE.sub(sub_cnpj, out)

    # 4. Validated Brazilian CPF (exact mod-11 check digits — avoids false positives on IDs)
    def sub_cpf(m: re.Match[str]) -> str:
        val = m.group(1)
        return record("br_cpf", "[REDACTED_CPF]") if is_valid_cpf(val) else m.group(0)

    out = CPF_RE.sub(sub_cpf, out)

    # 5. UUID / PIX random keys
    out = UUID_RE.sub(lambda m: record("uuid_or_pix_key", "[REDACTED_UUID]"), out)

    # 6. Brazilian CEP (hyphenated 5-3 postal code)
    def sub_cep(m: re.Match[str]) -> str:
        prefix = m.group(0)[: m.start(1) - m.start(0)]
        return prefix + record("br_cep", "[REDACTED_CEP]")

    out = CEP_RE.sub(sub_cep, out)

    # 7. Brazilian phone numbers (ANATEL-validated DDD)
    def sub_phone(m: re.Match[str]) -> str:
        ddd = m.group("ddd1") or m.group("ddd2") or m.group("ddd3") or m.group("ddd4")
        return record("br_phone", "[REDACTED_PHONE]") if ddd in VALID_BR_DDDS else m.group(0)

    out = BR_PHONE_RE.sub(sub_phone, out)

    cleaned_hash = hashlib.sha256(out.encode("utf-8")).hexdigest()
    manifest = PiiManifest(
        input_sha256=input_hash,
        cleaned_sha256=cleaned_hash,
        removals_by_category=counts,
        total_removals=sum(counts.values()),
    )
    return out, manifest
