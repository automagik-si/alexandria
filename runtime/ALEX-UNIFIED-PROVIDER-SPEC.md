# Automagik Alex — Unified Identity, Provider Plugin & Cyber Portal Contract

This document defines the canonical cross-repo contract shared by **Alexandria** (`automagik-si/alexandria`), **Automagik Cloud & ID** (`automagik`), **Akasha LLM Cloud** (`akasha`), and **Arca** (`arca`).

Machine-readable sources of truth:
- [alex-plugin-spec.json](alex-plugin-spec.json) — Single Automagik ID entitlement, `@automagik/alex-dsh` provider plugin, 12-model Alex family, and Provider Dashboard schema.
- [alex-cyber-playbooks.json](alex-cyber-playbooks.json) — 3-step Alex Cyber onboarding checklist, `cURL`/`Python`/`JavaScript` quickstart snippets (`store: false`), and 6 ready-to-run security playbooks across `omp`, `Claude Code`, `DSH`, and `Automagik`.

## 1. One Automagik ID, Immediate Universal Entitlement

Every **Arca Cloud** user, **Automagik Cloud** user, and **LLM Cloud** user (including platform owners) shares one OIDC identity issued by `https://id.automagik.si` (`sub`):

1. Signing in once immediately entitles the account to personal virtual API keys on `https://llm.automagik.si/v1` with per-account token metering, prompt-cache accounting, spend budgets, and credit balances.
2. CLI and harness logins (`/oidc/cli/device`) render their approval prompt inside `id.automagik.si` using the **Automagik Design System**, showing the authenticated user's verified display name and avatar, requesting client version, and device code.
3. No user (not even an owner) needs a separate provider registration or manual key handoff to start spending tokens across CLI (`alex code`, `alex cyber`), Automagik Cloud, or Arca.

## 2. `@automagik/alex-dsh` Provider Plugin (Native DSH Harness)

Both **Automagik Cloud** and **Arca** use the native **DSH** harness. The `automagik-alex` plugin (`apps/alex-dsh`, Cordis bundle):

- Registers provider `alex` (`https://llm.automagik.si/v1`, OpenAI-compatible, `requiresReasoningContentForToolCalls: true`) directly inside native **DSH Model Settings**.
- Exposes all **12 Alex models** (`alex`, `alex-free`, `alex-eco`, `alex-fast`, `alex-swarm`, `alex-voice`, `alex-vision`, `alex-cx`, `alex-code`, `alex-translate`, `alex-cyber-blue`, `alex-cyber-red`).
- Supports both **1-click Automagik ID SSO login** (auto-provisioning/syncing the user's personal virtual key) and direct **API Key** entry (`AUTOMAGIK_LLM_API_KEY`).
- Activates automatically in **Automagik Cloud**, **Arca Cloud**, and any **Self-Hosted Arca** instance linked to an Automagik Cloud account.

## 3. Provider Dashboard, Opt-In Logs & Alex Cyber

Available natively on `https://llm.automagik.si` and embedded directly inside **Arca**:

- **Overview (`24h | 7d | 14d | 30d`)**: Total tokens, Responses & Chat Completions, Prompt caching hit rate, Total requests, Monthly spend vs budget bar, Credit balance + **Add credits**.
- **Opt-In Logs & Inspector**: Filterable table (`Responses`, `Agents`, `Agents SDK`, `Realtime`, `Completions`, `Conversations`) with structured JSON / tool-call output previews and a detail inspector (`Created`, `ID`, `Model`, `Tokens`, `Tools`). Prompt/response bodies are **zero-retention by default** (opt-in per org/project) and strictly honor `"store": false`.
- **Alex Cyber**: 3-step onboarding card (`Verify ID/Org` → `Approve Alex Cyber Blue/Red` → `Enable for project`), copyable `cURL | Python | JavaScript` API quickstart (`"store": false`), and 6 security playbook cards with **`Copy prompt`** and 1-click launch in **`omp`**, **`Claude Code`**, **`DSH`**, and **`Automagik`** (backed by `alex cyber`).
