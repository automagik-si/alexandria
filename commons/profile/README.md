# Progressive Community Onboarding & User-Owned Living Profile

> *Ask as little as nothing to start. Earn trust slowly. Keep every human in full control of what Alex knows about them.*

This document defines how Alexandria and Automagik grow an open public community around **Alex** without creepy onboarding forms or hidden surveillance.

## The Three Stages

1. **Stage 0 — `minimal` (Zero Friction):**
   - A person signs up or signs in via **Automagik ID** (`https://id.automagik.si` — scopes `openid profile offline_access`; base claims `sub`, `name`, `picture`, **zero email required by design**) — no multi-page questionnaire, no credit card wall.
   - They immediately receive an Alex API token backed by work-conserving **`alex-free`** (`$0.00`) and are forwarded straight into their preferred coding harness (`omp`, `claude`, or `dsh`) via [`tools/alex-cli/`](../../tools/alex-cli/README.md).
2. **Stage 1 — `identity` (Gentle, Optional):**
   - Whenever they choose, they can add a display name, avatar (emoji or image URL), and preferred language (`alex profile set --name ... --avatar ... --lang pt-BR`). Never required to use Alex.
3. **Stage 2 — `living` (Natural Conversational Evolution):**
   - As people talk naturally with Alex via Automagik, they voluntarily share context over time (preferred stack, role, timezone, communication style).
   - Alex can gently propose and store those traits inside the user's **own private profile** (`~/.config/alex/profile.json` locally and, when synced, in the user's private **Akasha** product profile — **never** in the Arca compute kernel and **never** in auth tables), always recording *what* was learned, *when*, and *from where*.

## Hard Privacy & Control Invariants

- **Permanently Private (`commons_sharing: false`):** User profile traits follow the exact same hard boundary as Arca private pods and Brain — **`No; never shared`**. Profile data NEVER flows into Alexandria Commons datasets.
- **Full Transparency & Reversibility:** Every user can inspect (`alex profile show`), edit (`alex profile set`), delete any single trait (`alex profile forget --key ...`), wipe all learned traits (`alex profile clear`), or pause conversational learning at any time (`alex profile auto-learn off`).
- **Enforced in Code:** `tools/alex-cli/test_alex_cli.py` verifies `commons_sharing` stays `False` even if tampered with on disk, and `auto-learn off` blocks unconfirmed conversational writes.
