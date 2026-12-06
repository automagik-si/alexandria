#!/usr/bin/env python3
"""Deterministic bilingual (EN + PT-BR) sub-millisecond temporal anchor resolver (`alex-date`).

Runs as a zero-invalidation sidecar outside the main LLM KV cache (Thesis 1) so memory
retrieval and conversation turns resolve relative expressions ("ontem", "semana passada",
"há 3 dias", "próxima sexta", "last Monday", "25/12/2026") to exact ISO dates in <1 ms CPU
without flushing a single cached KV block.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

WEEKDAYS: dict[str, int] = {
    # English
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
    # Portuguese (accent-stripped)
    "segunda": 0, "segunda-feira": 0,
    "terca": 1, "terca-feira": 1,
    "quarta": 2, "quarta-feira": 2,
    "quinta": 3, "quinta-feira": 3,
    "sexta": 4, "sexta-feira": 4,
    "sabado": 5,
    "domingo": 6,
}

WEEKDAY_PATTERN = "|".join(sorted(WEEKDAYS.keys(), key=len, reverse=True))


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


@dataclass(frozen=True)
class TemporalAnchor:
    span: str
    kind: str  # date | range
    start_date: str
    end_date: str
    reference_date: str
    timezone: str


def _week_bounds(d: date) -> tuple[date, date]:
    start = d - timedelta(days=d.weekday())
    return start, start + timedelta(days=6)


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    if month == 12:
        nxt = date(year + 1, 1, 1)
    else:
        nxt = date(year, month + 1, 1)
    return start, nxt - timedelta(days=1)


def _prev_weekday(ref: date, target_wd: int) -> date:
    delta = (ref.weekday() - target_wd) % 7
    if delta == 0:
        delta = 7
    return ref - timedelta(days=delta)


def _next_weekday(ref: date, target_wd: int) -> date:
    delta = (target_wd - ref.weekday()) % 7
    if delta == 0:
        delta = 7
    return ref + timedelta(days=delta)


def resolve_temporal_anchors(
    text: str,
    *,
    reference: date | datetime | None = None,
    tz_name: str = "America/Sao_Paulo",
) -> list[TemporalAnchor]:
    """Extract and resolve EN + PT-BR relative and explicit date references deterministically."""
    if reference is None:
        ref_date = datetime.now(ZoneInfo(tz_name)).date()
    elif isinstance(reference, datetime):
        ref_date = reference.date()
    else:
        ref_date = reference

    norm = _strip_accents(text).lower()
    ref_iso = ref_date.isoformat()
    found: list[tuple[int, TemporalAnchor]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    def add(pos: int, span: str, start: date, end: date | None = None) -> None:
        e = end or start
        kind = "date" if start == e else "range"
        key = (span, start.isoformat(), e.isoformat())
        if key in seen_keys:
            return
        seen_keys.add(key)
        found.append(
            (
                pos,
                TemporalAnchor(
                    span=span,
                    kind=kind,
                    start_date=start.isoformat(),
                    end_date=e.isoformat(),
                    reference_date=ref_iso,
                    timezone=tz_name,
                ),
            )
        )

    # 1. Explicit ISO YYYY-MM-DD
    for m in re.finditer(r"\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b", norm):
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            add(m.start(), m.group(0), d)
        except ValueError:
            pass

    # 2. Brazilian DD/MM/YYYY
    for m in re.finditer(r"\b(0?[1-9]|[12]\d|3[01])/(0?[1-9]|1[0-2])/(20\d{2})\b", norm):
        try:
            d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            add(m.start(), m.group(0), d)
        except ValueError:
            pass

    # 3. Single-day relative anchors (EN + PT-BR)
    single_day_rules = [
        (r"\b(day before yesterday|anteontem)\b", -2),
        (r"\b(yesterday|ontem)\b", -1),
        (r"\b(today|hoje)\b", 0),
        (r"\b(tomorrow|amanha)\b", 1),
        (r"\b(day after tomorrow|depois de amanha)\b", 2),
    ]
    for pat, offset in single_day_rules:
        for m in re.finditer(pat, norm):
            add(m.start(), m.group(0), ref_date + timedelta(days=offset))

    # 4. Offset days/weeks (EN + PT-BR)
    for m in re.finditer(r"\b(\d{1,3})\s+(days?|dias?)\s+(ago|atras)\b", norm):
        n = int(m.group(1))
        add(m.start(), m.group(0), ref_date - timedelta(days=n))
    for m in re.finditer(r"\bha\s+(\d{1,3})\s+(dias?)\b", norm):
        n = int(m.group(1))
        add(m.start(), m.group(0), ref_date - timedelta(days=n))
    for m in re.finditer(r"\b(in|daqui a)\s+(\d{1,3})\s+(days?|dias?)\b", norm):
        n = int(m.group(2))
        add(m.start(), m.group(0), ref_date + timedelta(days=n))

    for m in re.finditer(r"\b(\d{1,2})\s+(weeks?|semanas?)\s+(ago|atras)\b", norm):
        n = int(m.group(1))
        add(m.start(), m.group(0), ref_date - timedelta(weeks=n))
    for m in re.finditer(r"\bha\s+(\d{1,2})\s+(semanas?)\b", norm):
        n = int(m.group(1))
        add(m.start(), m.group(0), ref_date - timedelta(weeks=n))
    for m in re.finditer(r"\b(in|daqui a)\s+(\d{1,2})\s+(weeks?|semanas?)\b", norm):
        n = int(m.group(2))
        add(m.start(), m.group(0), ref_date + timedelta(weeks=n))

    # 5. Relative weeks & months
    for m in re.finditer(r"\b(last week|semana passada)\b", norm):
        s, e = _week_bounds(ref_date - timedelta(weeks=1))
        add(m.start(), m.group(0), s, e)
    for m in re.finditer(r"\b(this week|esta semana|essa semana)\b", norm):
        s, e = _week_bounds(ref_date)
        add(m.start(), m.group(0), s, e)
    for m in re.finditer(r"\b(next week|proxima semana|semana que vem)\b", norm):
        s, e = _week_bounds(ref_date + timedelta(weeks=1))
        add(m.start(), m.group(0), s, e)

    for m in re.finditer(r"\b(last month|mes passado)\b", norm):
        y, mo = (ref_date.year - 1, 12) if ref_date.month == 1 else (ref_date.year, ref_date.month - 1)
        s, e = _month_bounds(y, mo)
        add(m.start(), m.group(0), s, e)
    for m in re.finditer(r"\b(this month|este mes|esse mes)\b", norm):
        s, e = _month_bounds(ref_date.year, ref_date.month)
        add(m.start(), m.group(0), s, e)
    for m in re.finditer(r"\b(next month|proximo mes|mes que vem)\b", norm):
        y, mo = (ref_date.year + 1, 1) if ref_date.month == 12 else (ref_date.year, ref_date.month + 1)
        s, e = _month_bounds(y, mo)
        add(m.start(), m.group(0), s, e)

    # 6. Relative weekdays (EN: "last Monday", "next Friday"; PT-BR: "terça passada", "próxima sexta", "sexta que vem")
    for m in re.finditer(rf"\b(last|passad[oa])\s+({WEEKDAY_PATTERN})\b", norm):
        add(m.start(), m.group(0), _prev_weekday(ref_date, WEEKDAYS[m.group(2)]))
    for m in re.finditer(rf"\b({WEEKDAY_PATTERN})\s+passad[oa]\b", norm):
        add(m.start(), m.group(0), _prev_weekday(ref_date, WEEKDAYS[m.group(1)]))
    for m in re.finditer(rf"\b(next|proxim[oa])\s+({WEEKDAY_PATTERN})\b", norm):
        add(m.start(), m.group(0), _next_weekday(ref_date, WEEKDAYS[m.group(2)]))
    for m in re.finditer(rf"\b({WEEKDAY_PATTERN})\s+(que vem|proxim[oa])\b", norm):
        add(m.start(), m.group(0), _next_weekday(ref_date, WEEKDAYS[m.group(1)]))

    found.sort(key=lambda pair: pair[0])
    return [item for _, item in found]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("text", help="Prompt text containing relative or explicit dates")
    ap.add_argument("--ref", default=None, help="Optional reference YYYY-MM-DD")
    ap.add_argument("--tz", default="America/Sao_Paulo")
    args = ap.parse_args()
    ref = date.fromisoformat(args.ref) if args.ref else None
    anchors = resolve_temporal_anchors(args.text, reference=ref, tz_name=args.tz)
    print(json.dumps([asdict(a) for a in anchors], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
