#!/usr/bin/env python3
"""Bilingual (PT-BR + EN) Streaming Voice Sentence Chunker & Turn Latency Budget (`cognition/voice/`).

Enables sub-500ms voice-to-voice responses over `alex-voice` (`enable_thinking=false`) by:
  1. Splitting streaming SSE tokens into natural speakable TTS chunks as soon as the first
     sentence or clause finishes — without breaking abbreviations (`Dr.`, `Sr.`, `Prof.`,
     `e.g.`, `etc.`), decimals (`3.14`, `R$ 10,50`), version strings (`v1.2`), or URLs.
  2. Modeling end-to-end voice turn latency (`compute_voice_turn_budget`) across `alex-turn`,
     `alex-stt`, network RTT + TLS (local PoP keep-alive vs cross-ocean cold TLS),
     `alex-voice` TTFT + first-clause generation, and TTS first-audio byte.

Zero external dependencies (pure Python 3.10+ stdlib).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "dr", "dra", "sr", "sra", "prof", "profa", "eng", "st", "mr", "mrs", "ms",
        "etc", "vs", "eg", "ie", "e.g", "i.e", "approx", "min", "max", "no", "fig",
    }
)

URL_RE = re.compile(r"https?://\S+$")


def _ends_with_abbreviation(prefix: str) -> bool:
    trimmed = prefix.rstrip()
    if not trimmed.endswith("."):
        return False
    without_dot = trimmed[:-1]
    token_match = re.search(r"([A-Za-zÀ-ÖØ-öø-ÿ.]+)$", without_dot)
    if not token_match:
        return False
    word = token_match.group(1).lower().strip(".")
    return word in ABBREVIATIONS


class SentenceStreamChunker:
    """Incrementally yields speakable TTS chunks from raw streaming LLM deltas."""

    def __init__(self, *, min_chunk_chars: int = 18, max_clause_chars: int = 110) -> None:
        self.min_chunk_chars = min_chunk_chars
        self.max_clause_chars = max_clause_chars
        self._buf: str = ""

    def push(self, delta: str) -> list[str]:
        """Ingest one SSE text delta and return zero or more completed speakable chunks."""
        if not delta:
            return []
        self._buf += delta
        emitted: list[str] = []

        while True:
            split_idx = self._find_split_point(self._buf)
            if split_idx is None:
                break
            chunk = self._buf[:split_idx].strip()
            self._buf = self._buf[split_idx:].lstrip()
            if chunk:
                emitted.append(chunk)
        return emitted

    def flush(self) -> list[str]:
        """Flush any trailing text at end-of-stream."""
        rem = self._buf.strip()
        self._buf = ""
        return [rem] if rem else []

    def _find_split_point(self, text: str) -> int | None:
        n = len(text)
        if n < self.min_chunk_chars:
            return None

        # 1. Hard sentence terminators followed by whitespace (so we know next token isn't decimal/domain!)
        for idx in range(self.min_chunk_chars - 1, n - 1):
            ch = text[idx]
            nxt = text[idx + 1]
            if ch in ".!?" and nxt.isspace():
                prefix = text[: idx + 1]
                if ch == ".":
                    if _ends_with_abbreviation(prefix):
                        continue
                    if URL_RE.search(prefix):
                        continue
                    # Don't split numbered list items like "1. "
                    if idx >= 1 and text[idx - 1].isdigit() and (idx == 1 or text[idx - 2].isspace()):
                        continue
                return idx + 1

        # 2. Soft clause break if sentence is running long (keeps TTS first-audio latency low!)
        if n >= self.max_clause_chars:
            for idx in range(self.max_clause_chars - 1, self.min_chunk_chars - 1, -1):
                ch = text[idx]
                if ch in ";:," and (idx + 1 < n and text[idx + 1].isspace()):
                    # Don't split decimal commas like "10,50" (already guarded by nxt.isspace())
                    return idx + 1
            # Fallback to last whitespace
            ws = text.rfind(" ", self.min_chunk_chars, self.max_clause_chars)
            if ws > 0:
                return ws

        return None


@dataclass(frozen=True)
class VoiceTurnBudget:
    turn_detect_ms: float
    stt_final_ms: float
    network_rtt_ms: float
    tls_handshake_ms: float
    llm_ttft_ms: float
    first_clause_gen_ms: float
    tts_first_audio_ms: float
    total_voice_to_voice_ms: float
    meets_sub_500ms_target: bool


def compute_voice_turn_budget(
    *,
    turn_detect_ms: float = 12.0,
    stt_final_ms: float = 80.0,
    network_rtt_ms: float = 25.0,
    tls_handshake_ms: float = 0.0,
    llm_ttft_ms: float = 110.0,
    first_clause_tokens: int = 12,
    llm_decode_tps: float = 140.0,
    tts_first_audio_ms: float = 95.0,
) -> VoiceTurnBudget:
    """Compute realistic voice-to-voice response latency until first audio byte reaches the user."""
    gen_ms = (first_clause_tokens / max(1.0, llm_decode_tps)) * 1000.0
    total = (
        turn_detect_ms
        + stt_final_ms
        + network_rtt_ms
        + tls_handshake_ms
        + llm_ttft_ms
        + gen_ms
        + tts_first_audio_ms
    )
    return VoiceTurnBudget(
        turn_detect_ms=round(turn_detect_ms, 1),
        stt_final_ms=round(stt_final_ms, 1),
        network_rtt_ms=round(network_rtt_ms, 1),
        tls_handshake_ms=round(tls_handshake_ms, 1),
        llm_ttft_ms=round(llm_ttft_ms, 1),
        first_clause_gen_ms=round(gen_ms, 1),
        tts_first_audio_ms=round(tts_first_audio_ms, 1),
        total_voice_to_voice_ms=round(total, 1),
        meets_sub_500ms_target=(total <= 500.0),
    )
