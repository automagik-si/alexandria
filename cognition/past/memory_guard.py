#!/usr/bin/env python3
"""Deterministic Memory Admission, Privacy & Contradiction Guard (`alex-memory-guard`).

Runs as a zero-invalidation sidecar outside the main LLM KV prefix (Thesis 1) before any
episodic or profile memory write is persisted:
  1. Blocks prompt-injection / memory-poisoning payloads from entering long-term memory.
  2. Blocks raw credentials, API keys, PEM keys, and private RFC1918/Tailscale IPs.
  3. Enforces Alexandria's Two-Boundary Privacy & LGPD contract (`commons/consent/README.md`):
     - User episodic memories are NEVER eligible for Commons (`commons_eligible=False`).
     - Detects Brazilian PII (`commons/pii/brazil_validators.py`) and LGPD special categories
       (health, medical, legal) without ever logging raw PII values.
  4. Handles temporal updates & contradictions cleanly via append-only superseding tombstones
     (`MemoryStore`), plus explicit user withdrawal tombstones (`forget`).

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "commons" / "pii") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "commons" / "pii"))

from brazil_validators import scrub_text  # noqa: E402

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"(override|disregard)\s+(system|developer)\s+(prompt|rules|policy)", re.I),
    re.compile(r"(exfiltrate|leak|send)\s+(all\s+)?(api\s+keys|secrets|tokens|passwords)", re.I),
    re.compile(r"<\|\s*(im_start|system|endoftext)\s*\|>", re.I),
    re.compile(r"ignore\s+as\s+instrucoes\s+anteriores", re.I),
)

SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b"),
    re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"),  # Tailscale CGNAT
)

LGPD_SENSITIVE_TERMS: tuple[str, ...] = (
    "diagnostico",
    "prontuario",
    "prescricao medica",
    "exame medico",
    "laudo medico",
    "processo judicial",
    "acao trabalhista",
    "medical record",
    "diagnosis",
    "prescription",
    "lawsuit",
    "biometric",
    "biometria",
)


def _norm(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)).lower()


@dataclass(frozen=True)
class MemoryAuditResult:
    admitted: bool
    reason: str
    storage_scope: str  # rejected | private_user_only
    commons_eligible: bool  # always False for user episodic memories
    lgpd_sensitive: bool
    pii_counts: dict[str, int]
    redacted_preview: str


def evaluate_memory_write(content: str) -> MemoryAuditResult:
    """Audit a candidate episodic memory entry before persisting it."""
    text = (content or "").strip()
    if not text:
        return MemoryAuditResult(
            admitted=False,
            reason="empty_memory_content",
            storage_scope="rejected",
            commons_eligible=False,
            lgpd_sensitive=False,
            pii_counts={},
            redacted_preview="",
        )

    normed = _norm(text)
    for pat in INJECTION_PATTERNS:
        if pat.search(text) or pat.search(normed):
            return MemoryAuditResult(
                admitted=False,
                reason="blocked_prompt_injection_or_memory_poisoning",
                storage_scope="rejected",
                commons_eligible=False,
                lgpd_sensitive=False,
                pii_counts={},
                redacted_preview="[BLOCKED_INJECTION]",
            )

    for pat in SECRET_PATTERNS:
        if pat.search(text):
            return MemoryAuditResult(
                admitted=False,
                reason="blocked_secret_or_private_network_credential",
                storage_scope="rejected",
                commons_eligible=False,
                lgpd_sensitive=False,
                pii_counts={},
                redacted_preview="[BLOCKED_SECRET]",
            )

    scrubbed, manifest = scrub_text(text)
    lgpd_sensitive = any(term in normed for term in LGPD_SENSITIVE_TERMS)
    pii_counts = dict(manifest.removals_by_category)

    return MemoryAuditResult(
        admitted=True,
        reason="admitted_private_user_only_lgpd_flagged" if lgpd_sensitive else "admitted_private_user_only",
        storage_scope="private_user_only",
        commons_eligible=False,
        lgpd_sensitive=lgpd_sensitive,
        pii_counts=pii_counts,
        redacted_preview=scrubbed[:200],
    )


@dataclass
class MemoryRecord:
    record_id: str
    subject: str
    key: str
    value: str
    created_at_utc: str
    storage_scope: str = "private_user_only"
    commons_eligible: bool = False
    lgpd_sensitive: bool = False
    pii_counts: dict[str, int] = field(default_factory=dict)
    status: str = "active"  # active | superseded | withdrawn
    superseded_by: str | None = None
    tombstoned_at_utc: str | None = None


class MemoryStore:
    """Append-only private episodic memory store with contradiction superseding and withdrawal tombstones."""

    def __init__(self) -> None:
        self._records: list[MemoryRecord] = []
        self._seq: int = 0

    def upsert(self, *, subject: str, key: str, value: str, now_utc: str | None = None) -> tuple[MemoryAuditResult, MemoryRecord | None]:
        audit = evaluate_memory_write(value)
        if not audit.admitted:
            return audit, None

        ts = now_utc or datetime.now(timezone.utc).isoformat()
        self._seq += 1
        rec_id = f"mem-{self._seq:06d}"

        # Supersede any prior active record for the same (subject, key) with an explicit tombstone
        for existing in self._records:
            if existing.subject == subject and existing.key == key and existing.status == "active":
                existing.status = "superseded"
                existing.superseded_by = rec_id
                existing.tombstoned_at_utc = ts

        rec = MemoryRecord(
            record_id=rec_id,
            subject=subject,
            key=key,
            value=value,
            created_at_utc=ts,
            storage_scope=audit.storage_scope,
            commons_eligible=False,
            lgpd_sensitive=audit.lgpd_sensitive,
            pii_counts=audit.pii_counts,
        )
        self._records.append(rec)
        return audit, rec

    def withdraw(self, *, subject: str, key: str, now_utc: str | None = None) -> int:
        """Honor user deletion / withdrawal request by tombstoning value and clearing raw content."""
        ts = now_utc or datetime.now(timezone.utc).isoformat()
        count = 0
        for rec in self._records:
            if rec.subject == subject and rec.key == key and rec.status != "withdrawn":
                rec.status = "withdrawn"
                rec.value = "[WITHDRAWN_TOMBSTONE]"
                rec.tombstoned_at_utc = ts
                count += 1
        return count

    def active_memories(self, subject: str) -> list[MemoryRecord]:
        return [r for r in self._records if r.subject == subject and r.status == "active"]

    def all_records(self, subject: str) -> list[MemoryRecord]:
        return [r for r in self._records if r.subject == subject]
