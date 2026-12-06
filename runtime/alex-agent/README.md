# Portable Alex Agent Runtime (`runtime/alex-agent/`)

**Everything needed to mount Alex as a live Open Intelligence coworker inside Akasha Automagik (DSH + `wa-alex` WhatsApp bridge) or any self-hosted OpenAI-compatible host.**

Zero external Python dependencies (pure Python 3.10+ stdlib).

## Files
- **[`alex-agent-spec.json`](alex-agent-spec.json)** — Canonical machine-readable agent contract: `model: "alex"` Thesis 1 routing, `wa-alex` ↔ `wa-jerry` delegation (`max_bot_hops: 1`), read-only vs `signature_required` WebAuthn tool boundaries, and Charter privacy/honesty invariants.
- **[`system-prompt.md`](system-prompt.md)** — Auditable bilingual (`pt-BR` / `en`) system prompt grounded in real open-weight attributions, Fair Economics, and strict two-boundary privacy.
- **[`alex_agent.py`](alex_agent.py)** — Executable tool dispatcher, OpenAI function-calling schema exporter, fail-closed WebAuthn proposal builder, Thesis 1 chat payload builder, and Brazilian/universal PII + secret log scrubber.
- **[`test_alex_agent.py`](test_alex_agent.py)** — Unit test suite enforcing every tool, privacy, bot-hop, and WebAuthn mutation boundary.

## Quick Verification
```bash
# Run unit tests
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s runtime/alex-agent -v

# Inspect OpenAI tools schema for Akasha Chief-of-Staff / DSH integration
PYTHONDONTWRITEBYTECODE=1 python3 runtime/alex-agent/alex_agent.py --show-tools

# Test a grounded read-only tool
PYTHONDONTWRITEBYTECODE=1 python3 runtime/alex-agent/alex_agent.py --tool lookup_model_card --args-json '{"model_id":"alex-free"}'

# Verify fleet mutation fails closed into WebAuthn signature_required proposal
PYTHONDONTWRITEBYTECODE=1 python3 runtime/alex-agent/alex_agent.py --tool propose_fleet_action --args-json '{"action":"change_credit_floor_usd","params":{"floorUsd":50},"rationale":"Cap overnight spend"}'
```

## Akasha Integration Contract (`automagik-si/akasha`)
- **Workspace DSH:** Mount `system-prompt.md` + `openai_tools_schema()` against `https://llm.automagik.si/v1` using the workspace's LiteLLM virtual key.
- **WhatsApp Bridge (`packages/coworker-bridge/`):** `wa-alex` delegates ops queries to `wa-jerry` with `max_bot_hops: 1`, and forwards every `signature_required` proposal to `/admin/api/chief-of-staff/chat` so the owner approves fleet changes exclusively via WebAuthn Passkey on `/ap/{id}`.
