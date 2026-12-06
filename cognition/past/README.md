# Cognition — "Understanding the Past" Lane (`cognition/past/`)

Zero-invalidation sidecar primitives that run **outside** the main LLM KV prefix (preserving Thesis 1 `93–96%` Radix/KV cache hits) so conversational agents resolve dates deterministically and never poison or leak long-term user memory.

## Components
1. **[`alex_date.py`](alex_date.py)** — Deterministic bilingual (`EN` + `PT-BR`) sub-millisecond temporal anchor resolver (reference sidecar for `alex-date` / `hindsight-ai/hs-date-1`). Resolves `ontem`, `anteontem`, `semana passada`, `há N dias`, `próxima sexta`, `last Monday`, `in 2 weeks`, ISO `YYYY-MM-DD`, and Brazilian `DD/MM/YYYY` in `< 1 ms` on CPU.
2. **[`memory_guard.py`](memory_guard.py)** — Deterministic memory admission, LGPD/PII boundary, and contradiction guard (reference sidecar for `alex-memory-guard` / `yuu1ch13/momonga-memory-guard-small`). Blocks prompt injection, API keys, and private Tailscale IPs; marks all user memories `private_user_only` (`commons_eligible=False`); detects LGPD health/legal categories; supersedes conflicting facts with append-only tombstones; and wipes withdrawn values cleanly.

## Run Tests & CLI
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s cognition/past -v
PYTHONDONTWRITEBYTECODE=1 python3 cognition/past/alex_date.py "Ontem revisamos semana passada e próxima sexta" --ref 2026-12-05
```
