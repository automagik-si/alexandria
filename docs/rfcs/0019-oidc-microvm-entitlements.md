# RFC-0019: OIDC Session → Per-MicroVM Scoped Inference Entitlement Exchange

- **Status:** Proposed (Executable Schemas, Fixtures & Fail-Closed Validator Landed; OIDC Scopes, Arca Gateway Exchange, Host Tunnel Binding, tmpfs Injection & Anti-Abuse Scheduler Not Yet Live)
- **Date:** 2026-12-17
- **Scope:** Alexandria / Automagik ID / Arca Control Plane & Runtime / Automagik Desktop / Alex Agent (`POST|GET|DELETE /v1/alex/me/entitlements`, `POST /internal/v1/entitlements/{id}/renew`)
- **Executable Contracts:** [`catalog/schemas/alex-entitlement-create-v1.schema.json`](../../catalog/schemas/alex-entitlement-create-v1.schema.json) · [`catalog/schemas/alex-entitlement-v1.schema.json`](../../catalog/schemas/alex-entitlement-v1.schema.json) · [`catalog/fixtures/alex-entitlement-create-v1.sample.json`](../../catalog/fixtures/alex-entitlement-create-v1.sample.json) · [`catalog/fixtures/alex-entitlement-created-v1.sample.json`](../../catalog/fixtures/alex-entitlement-created-v1.sample.json) · [`catalog/fixtures/alex-entitlement-list-v1.sample.json`](../../catalog/fixtures/alex-entitlement-list-v1.sample.json) · [`catalog/validate_entitlement_contract.py`](../../catalog/validate_entitlement_contract.py)
- **Depends On:** [RFC-0018: Honest Plans, Unified Omni-Modal Access, Usage Contract, Safe Assistant & Self-Balancing Commons Dividend](0018-honest-plans-and-usage-contract.md)

> **Charter Honesty Notice:** Nothing in this RFC claims that `/v1/alex/me/entitlements`, `/internal/v1/entitlements/{id}/renew`, the `alex:entitlements:*` OIDC scopes, Arca host-managed tunnel binding (`binding_sha256`), memory-only `SCM_RIGHTS` → tmpfs secret injection, or Day-1 newcomer-bounded spare-capacity scheduling are running in production today. Every section below strictly separates **Live Evidence**, **Proposal (NOT implemented yet)**, and **Open Decisions**.

---

## 1. Live Evidence vs. Proposal

| Surface | Status | Grounded Reality in Repositories / Production |
| --- | --- | --- |
| Automagik ID OIDC/OAuth2 provider (`iss: https://id.automagik.si/api/auth`, `EdDSA` `at+jwt`, RFC 8707 resources, `automagik-desktop` client, `/api/auth/oauth2/userinfo` co-audience) | **Live Evidence** | `automagik-si/automagik`: `apps/id/clients.json`, `apps/id/src/oauth-resources.ts`, and `apps/id/test/cli-device-auth.test.ts` (`:87`) already issue `EdDSA`-signed `at+jwt` tokens with resource indicators and `https://id.automagik.si/api/auth/oauth2/userinfo` (`issuer + '/oauth2/userinfo'`) co-audience. **Current deny-list constraint:** `apps/id/test/cli-device-auth.test.ts:177-178` explicitly denies `automagik-desktop` gateway access today until `apps/id/src/oauth-resources.ts` links `automagik-desktop` with the new `alex:entitlements:read` / `alex:entitlements:write` scopes (**Proposal — NOT implemented yet**). |
| Arca Firecracker Alex template & `service_secret_set` disk persistence gap | **Live Evidence** | `automagik-si/arca`: `templates/alex.json` defines the Alex microVM template; `workload_handlers.rs` (`service_secret_set`) currently persists secrets to host disk storage, making it unsuitable for ephemeral per-VM inference keys. |
| `alex-agentd` tmpfs key resolution & in-process credential cache | **Live Evidence** | `automagik-si/alex`: `crates/alex-agentd/src/alex_llm.rs` already resolves `/run/arca-secrets/alex_api_key` from tmpfs and caches the loaded credential in-process (requiring a clean daemon restart on key rotation, with **zero `alex` binary changes**). |
| RFC-0018 orthogonal dimensions, hard privacy non-downgrade & `alex-free` decoupling | **Live Evidence** | Merged in `automagik-si/alexandria`: [RFC-0018](0018-honest-plans-and-usage-contract.md), [`alex-catalog.json`](../../alex-catalog.json) (`alex-free` decoupled from forced Commons consent, `modality: "multimodal_auto"`), and reference VTC scheduler [`runtime/free_access_scheduler.py`](../../runtime/free_access_scheduler.py). |
| `alex.entitlement.create.v1` & `alex.entitlement.v1` schemas, fixtures & fail-closed validator | **Proposal (Schema & Validator Landed in This PR)** | Draft 2020-12 JSON Schemas + stdlib fail-closed validator in [`catalog/validate_entitlement_contract.py`](../../catalog/validate_entitlement_contract.py); HTTP endpoints are **NOT implemented yet**. |
| `alex:entitlements:read` / `alex:entitlements:write` OIDC scopes & `/v1/alex/me/entitlements*` control plane | **Proposal (NOT implemented yet)** | Specified in Sections 3–4; pending rollout across `automagik-si/automagik` and `automagik-si/arca`. |
| Arca host-managed authenticated egress tunnel (`binding_sha256`), `SCM_RIGHTS` memory-only IPC & `0400` read-only `noswap` tmpfs injection | **Proposal (NOT implemented yet)** | Specified in Sections 3 and 6; pending implementation in `automagik-si/arca` and `automagik-si/automagik` Desktop native backend. |
| Day-1 `Private + spare_capacity ($0)` newcomer-bounded scheduler (`<=20%` contention cap) & daily Wh circuit breaker | **Proposal (NOT implemented yet)** | Specified in Section 5; requires live cluster benchmark calibration prior to production activation. |

---

## 2. Locked Architectural Decisions (`1A`, `2A`, `3A`)

1. **Decision `1A` — Per-MicroVM Scoped Virtual Key in `0400` Read-Only `noswap` tmpfs (Zero `alex` Binary Changes):**
   - Each microVM receives its own short-lived, scope-minimized virtual key (`^sk-alex-vm-[A-Za-z0-9_-]{43}$`) injected exclusively into `/run/arca-secrets/alex_api_key` on a `0400`, read-only, `noswap` guest tmpfs mount.
   - Because `automagik-si/alex` (`crates/alex-agentd/src/alex_llm.rs`) already resolves `/run/arca-secrets/alex_api_key`, this design requires **zero changes to the `alex` binary**.
2. **Decision `2A` — 1:1 Live Entitlement per MicroVM/Device with Optional Per-VM Spend Sub-Cap:**
   - Each `(account_id, device_id, vm_id)` tuple may hold **at most one live (`pending` or `active`) entitlement** at a time (including during 24h rotation via deterministic revoke-before-remint or clean VM-generation replacement), and each account is bounded to **`<= 10` live entitlements** concurrently (`maxItems: 10`).
   - An optional integer `vm_cap_minor` (`0..9007199254740991`, i.e., `0..2^53 - 1`, or `null`/omitted to inherit the account cap) constrains spend for that microVM and is enforced fail-closed at admission against `vm_cap_minor <= spending.monthly_cap_minor` (from [RFC-0018](0018-honest-plans-and-usage-contract.md)).
3. **Decision `3A` — Day-1 `Private + spare_capacity` (`$0`) Onboarding:**
   - Every newly authenticated Automagik ID user gets immediate Day-1 inference inside their isolated Arca microVM under `privacy_lane = "private"` and `scheduling = "spare_capacity"` at `$0` — with **zero credit card required** and **zero silent privacy downgrade** ever.

---

## 3. Security & Threat Model (Proposal)

### 3.1 Compromised Guest Assumption

Assume a prompt-injected or compromised tool executing inside a microVM **can read `/run/arca-secrets/alex_api_key`**. Security therefore NEVER relies on hiding the virtual key from the guest; containment relies on five layered server-side and host-side controls:

1. **Peppered HMAC-SHA-256 Server Storage Only:** The gateway NEVER stores plaintext `api_key` in any database, cache, audit log, or telemetry stream. Only `HMAC-SHA-256(server_pepper, api_key)` is persisted and compared in constant time (supporting multi-key pepper rotation).
2. **Strict `inference:invoke` Allowlist (Fail-Closed):** Virtual keys (`scope = "inference:invoke"`) are authorized **ONLY** for:
   - `POST /v1/chat/completions`
   - `GET /v1/models`
   All other routes — including `/v1/alex/me/*` (usage, billing, consent, entitlements), `/internal/*`, and all LiteLLM admin routes — **fail closed with HTTP `403 Forbidden`** when presented with a `sk-alex-vm-*` key.
3. **Arca Host-Managed Authenticated Egress Tunnel Binding (`binding_sha256`, RFC 8705 Principle):**
   - Every inference call originating from a microVM traverses an Arca host-managed authenticated egress tunnel to `https://llm.automagik.si`.
   - When minting an entitlement, Desktop submits the unpadded base64url SHA-256 thumbprint (`binding_sha256`, `^[A-Za-z0-9_-]{43}$`) of the Arca host tunnel credential.
   - On every inference request, the gateway verifies that the authenticated transport tunnel's thumbprint matches the entitlement's bound `binding_sha256` (applying the RFC 8705 sender-constrained token principle). An exfiltrated `sk-alex-vm-*` key replayed from an attacker's machine outside that bound tunnel fails closed (`401`/`403`).
4. **Separate Control-Plane Authentication (`/v1/alex/me/entitlements*`):**
   - Accepts **ONLY** Automagik ID OAuth2 JWT Access Tokens with header `typ == "at+jwt"` and `alg == "EdDSA"`, verified against Automagik ID JWKS.
   - Exact issuer check: `iss == "https://id.automagik.si/api/auth"`.
   - Audience check: `aud` MUST contain `"https://llm.automagik.si"`. Co-audience `"https://id.automagik.si/api/auth/oauth2/userinfo"` (`issuer + '/oauth2/userinfo'`, as emitted by Automagik ID per `apps/id/test/cli-device-auth.test.ts:87`) is explicitly permitted; any token lacking `"https://llm.automagik.si"` or carrying unexpected third-party audiences is rejected.
   - Client restriction (v1): `client_id == "automagik-desktop"`.
   - Dedicated least-privilege scopes:
     * `alex:entitlements:read` → `GET /v1/alex/me/entitlements`
     * `alex:entitlements:write` → `POST /v1/alex/me/entitlements`, `DELETE /v1/alex/me/entitlements/{id}`
     These scopes are **strictly isolated from billing, payment, and Commons consent scopes** so an entitlement control-plane session can never mutate spending caps, payment rails, or privacy consent.
5. **Short Sliding Leases, 24h Absolute Ceiling & Fast Revocation:** Defined in Section 4.

---

## 4. API Lifecycle, State Machine & One-Time-Secret Idempotency Paradox (Proposal)

### 4.1 Monotonic State Machine (Zero Heartbeat Resurrection)

```text
  POST /v1/alex/me/entitlements
               │
               ▼
          [ PENDING ] ──(60s deadline elapsed)──► [ EXPIRED ]
               │  │
     (first    │  └──(DELETE)───────────────────► [ REVOKED ]
      renew    │
      <= 60s)  ▼
          [ ACTIVE ]  ──(300s lease or 24h cap)─► [ EXPIRED ]
               │
               └────────(DELETE)────────────────► [ REVOKED ]
```

- **Strict monotonicity:** `REVOKED` and `EXPIRED` are terminal states. A late `POST /internal/v1/entitlements/{id}/renew` heartbeat MUST return `409 Conflict` / `410 Gone` and **can NEVER resurrect** a `REVOKED` or `EXPIRED` entitlement.
- **Canonical identifiers, timestamps & integer wire profile:** `entitlement_id`, `device_id`, and `vm_id` use canonical lowercase UUID strings (`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`) to eliminate case-aliasing on uniqueness checks. Alexandria's wire profile also requires **canonical JSON integers** on integer fields such as `vm_cap_minor` (rejecting fractional or scientific-notation encodings like `1.0` or `1e2` as intentional fail-closed hardening beyond JSON Schema Draft 2020-12's lenient mathematical-integer rule). Timestamps use strict whole-second UTC RFC 3339 (`^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$`) with real calendar validation and satisfy:
  - `created_at <= lease_expires_at <= key_expires_at`
  - `key_expires_at - created_at <= 86400s` (`24h` absolute lifetime)
  - `lease_expires_at - created_at <= 60s` while `status == "pending"`
  - For live items returned by `GET /v1/alex/me/entitlements` at `generated_at_utc`: `created_at <= generated_at_utc`, `key_expires_at > generated_at_utc`, `0 < (lease_expires_at - generated_at_utc) <= 60s` for `pending`, and `0 < (lease_expires_at - generated_at_utc) <= 300s` for `active`

### 4.2 Endpoints & One-Time-Secret Idempotency Resolution

1. **`POST /v1/alex/me/entitlements`** (`alex:entitlements:write`, `Cache-Control: no-store`):
   - **Headers:** `Authorization: Bearer <at+jwt>`, `Idempotency-Key: <UUIDv4>`.
   - **Body:** Validated strictly against [`alex-entitlement-create-v1.schema.json`](../../catalog/schemas/alex-entitlement-create-v1.schema.json) (`device_id`, `vm_id`, `binding_sha256`, optional `vm_cap_minor`).
   - **One-Time-Secret Idempotency Paradox:** Standard HTTP idempotency replays the original response body, but replaying a plaintext secret requires persisting it server-side — violating zero-plaintext storage. RFC-0019 resolves this explicitly:
     * **First request (unused `Idempotency-Key`):** Mints the virtual key, stores only `HMAC-SHA-256(pepper, api_key)`, sets `status = "pending"`, `lease_expires_at = created_at + 60s`, `key_expires_at = created_at + 24h`, and returns **`201 Created`** (`#/$defs/created` in [`alex-entitlement-v1.schema.json`](../../catalog/schemas/alex-entitlement-v1.schema.json)) containing plaintext `api_key` **EXACTLY ONCE** (`api_key_delivery: "one_time_plaintext"`).
     * **Identical retry (same `Idempotency-Key`, same account, identical canonical payload within `24h` retention):** Returns **`200 OK`** with **metadata-only** (`entitlement` object, **ZERO plaintext `api_key` replay**). If the Desktop client crashed or lost the `201` body before injecting into Arca, it deterministically calls `DELETE /v1/alex/me/entitlements/{entitlement_id}` and mints a replacement with a fresh `Idempotency-Key`.
     * **Conflicting retry (same `Idempotency-Key` with different request payload):** Fails closed with **`409 Conflict`**.
     * **Idempotency retention window:** `24h` (aligned with maximum key lifetime).
     * **Concurrency enforcement:** Rejects duplicate live `(account_id, device_id, vm_id)` (`409 Conflict`) and accounts already at `10` live entitlements (`429 Too Many Requests`).
2. **`GET /v1/alex/me/entitlements`** (`alex:entitlements:read`, `Cache-Control: no-store`):
   - Returns **`200 OK`** matching `#/$defs/list` in [`alex-entitlement-v1.schema.json`](../../catalog/schemas/alex-entitlement-v1.schema.json).
   - Contains **live, unexpired `pending` and `active` entitlements ONLY** (`maxItems: 10`, unique `entitlement_id`, unique `(device_id, vm_id)` within the authenticated account, `lease_expires_at > generated_at_utc`, `key_expires_at > generated_at_utc`). Never returns `api_key`, `revoked`, or `expired` records.
3. **`DELETE /v1/alex/me/entitlements/{id}`** (`alex:entitlements:write`):
   - Idempotently transitions the entitlement to `REVOKED` and returns **`204 No Content`**.
   - **Revocation propagation SLO:** **`<= 5s`** globally across all gateway instances, including immediate termination of **active streaming (`SSE`) inference responses** bound to that entitlement.
4. **`POST /internal/v1/entitlements/{id}/renew`** (Arca Host Transport-Authenticated Only):
   - Authenticated strictly by the Arca host egress tunnel identity matching `binding_sha256` (never callable via `sk-alex-vm-*` or user OIDC token).
   - First valid call within `60s` of `created_at` activates `PENDING -> ACTIVE` and extends `lease_expires_at = min(now + 300s, key_expires_at)`.
   - Arca host sends heartbeats every **`90s`** to maintain the **`300s`** sliding lease (tolerating two missed heartbeats before automatic `EXPIRED` cutoff).
   - **24h Absolute Rotation (Deterministic Revoke-Before-Remint):** `key_expires_at` is never extended past `created_at + 24h`. To preserve the strict 1:1 unique live `(account_id, device_id, vm_id)` invariant with zero overlap conflicts, rotation at a safe boundary before `key_expires_at` executes deterministically as **revoke-before-remint** (or clean VM-generation replacement under a fresh `vm_id`): Desktop/Arca calls `DELETE /v1/alex/me/entitlements/{old_id}` (releasing the unique live `(account_id, device_id, vm_id)` slot), mints a fresh entitlement via `POST /v1/alex/me/entitlements` with a new `Idempotency-Key`, atomically reinjects `/run/arca-secrets/alex_api_key` into `0400` read-only `noswap` tmpfs, and performs a **clean `alex-agentd` restart** so `crates/alex-agentd/src/alex_llm.rs` reloads the fresh credential from tmpfs without binary changes.

---

## 5. Day-1 `Private + spare_capacity ($0)` Anti-Abuse & Sybil Economics (Proposal)

Delivering `$0` Day-1 private inference with zero credit card requires structural Sybil resistance that never compromises privacy:

1. **Newcomer Contention Cap (`<= 20%`):** When GPU pools experience contention, aggregate `New` cohort throughput is hard-bounded to **`<= 20%`** of free spare capacity. Even 10,000 newly created Sybil accounts cannot starve `Established` or `Trusted` users; when GPUs are otherwise idle, scheduling remains work-conserving.
2. **Global Daily Sponsored Wh Circuit Breaker:** A hard global daily energy ceiling (measured/allocated Wh funded from the sponsored/Commons pool) protects operational solvency. When triggered, admission sheds `New` cohort traffic first and fails closed cleanly with `429` / `503` rather than running unbounded uncompensated power draw.
3. **Illustrative Trust Cohorts *(Non-Normative — Benchmark-Calibrated Before Production)*:**

| Cohort | Relative Weight | Max Concurrent Requests | Illustrative Daily Budget |
| --- | --- | --- | --- |
| `New` *(Day-1 `$0`, no card)* | `1` | `1` | `10 Wh` |
| `Established` | `3` | `2` | `50 Wh` |
| `Trusted` | `6` | `2` | `100 Wh` |

4. **Hierarchical Deficit / VTC Fairness:** Spare-capacity scheduling applies four-level hierarchical isolation:
   `account → device → /24 (IPv4) or /48 (IPv6) → ASN`
   preventing multi-account Sybil farms behind a single residential subnet, proxy pool, or cloud ASN from capturing disproportionate GPU slots.
5. **Zero Automatic Commons Downgrade Ever:** Exhausting a cohort budget, hitting the `<= 20%` newcomer contention cap, or tripping the daily Wh circuit breaker affects `scheduling` ONLY (queueing, `429`, or `paused`). It **NEVER** alters `privacy_lane` (`const: "private"` on every microVM entitlement).

---

## 6. Secret Hygiene & Teardown (Proposal)

```text
Automagik Desktop (native backend, never webview/renderer)
   │  authenticated local IPC (Unix socket + SCM_RIGHTS / memfd)
   ▼
Arca Host Process Memory (bypasses workload_handlers.rs service_secret_set disk store)
   │  Firecracker guest-agent memory channel
   ▼
Guest tmpfs (/run/arca-secrets/alex_api_key, mode 0400, read-only remount, noswap)
   │  higher-priority env overrides stripped
   ▼
Unmodified alex-agentd (crates/alex-agentd/src/alex_llm.rs)
```

- **Bypass `service_secret_set` disk storage:** Per-VM inference keys MUST NOT pass through `automagik-si/arca` `workload_handlers.rs` `service_secret_set`, which persists secrets to host disk.
- **Zero-leak surface exclusions:** Plaintext `sk-alex-vm-*` keys MUST be excluded from:
  - Desktop webview / renderer processes and preload bridges,
  - Process `argv` and environment variables,
  - Application logs, HTTP access logs, OpenTelemetry traces, and crash dumps,
  - Firecracker microVM memory/disk snapshots and guest swap (`noswap` tmpfs mount).
- **Strip higher-priority env overrides:** Before starting `alex-agentd`, Arca strips `ALEX_API_KEY`, `OPENAI_API_KEY`, and any higher-priority credential environment variables so `alex-agentd` deterministically loads `/run/arca-secrets/alex_api_key`.
- **Fail-closed launch & teardown:** Any failure to create the `noswap` tmpfs, set `0400` read-only permissions, or inject the key aborts microVM boot immediately and invokes `DELETE /v1/alex/me/entitlements/{id}`. On VM stop, crash, or user sign-out, Arca zeroizes host memory buffers, tears down the guest mount, and calls `DELETE` (backed by the `300s` lease expiry if the host loses connectivity).

---

## 7. Cross-Repo Rollout Order & 10 Non-Negotiable Release Gates

### 7.1 Six-Step Cross-Repo Rollout Order

| Step | Repository | Deliverable |
| --- | --- | --- |
| **1** | `automagik-si/alexandria` *(This PR)* | RFC-0019, `alex-entitlement-create-v1.schema.json`, `alex-entitlement-v1.schema.json`, fixtures, and fail-closed validator/tests. |
| **2** | `automagik-si/automagik` (ID) | Update `apps/id/src/oauth-resources.ts` (and corresponding `apps/id/test/cli-device-auth.test.ts:177-178` deny assertions) to link `automagik-desktop` with resource `https://llm.automagik.si` and register `alex:entitlements:read` / `alex:entitlements:write` scopes isolated from billing/consent scopes (preserving `https://id.automagik.si/api/auth/oauth2/userinfo` co-audience behavior). |
| **3** | `automagik-si/arca` (Gateway) | Implement `/v1/alex/me/entitlements*` and `/internal/v1/entitlements/{id}/renew`, peppered HMAC-SHA-256 store, strict `inference:invoke` allowlist, `binding_sha256` verification, `<= 5s` revocation fanout (incl. active streams), and newcomer-bounded scheduler + daily Wh breaker. |
| **4** | `automagik-si/arca` (Runtime) | Authenticated `SCM_RIGHTS` IPC, memory-only pipeline bypassing `service_secret_set`, Firecracker `0400` read-only `noswap` tmpfs injection, env override stripping, `90s` renewal loop, `24h` rotation + clean `alex-agentd` restart, fail-closed teardown. |
| **5** | `automagik-si/automagik` (Desktop) | Native-backend-only OIDC exchange, `Idempotency-Key` UUIDv4 lifecycle, revoke-and-remint recovery on lost `201`, `SCM_RIGHTS` handoff to Arca, and `DELETE` on VM stop/sign-out. |
| **6** | `automagik-si/alex` (Compat Tests) | End-to-end compatibility suite proving unmodified `alex-agentd` (`crates/alex-agentd/src/alex_llm.rs`) boots, invokes inference, fails cleanly on revocation/expiry, and reloads on `24h` daemon restart. |

### 7.2 Ten Non-Negotiable Release Gates

| Gate | Requirement | Verification Proof |
| --- | --- | --- |
| **RG-1** | Executable contract & regex parity | 100% pass on `catalog/validate_entitlement_contract.py --check`, Python `re.ASCII` vs Node.js `/u` parity, and `scripts/verify-all.py`. |
| **RG-2** | Control-plane JWT hardening | Automated tests reject non-`at+jwt`, non-`EdDSA`, wrong `iss`, missing `https://llm.automagik.si` `aud`, non-`automagik-desktop` `client_id`, and missing `alex:entitlements:*` scopes. |
| **RG-3** | Strict `inference:invoke` isolation | Compromised-guest test proves `sk-alex-vm-*` succeeds ONLY on `POST /v1/chat/completions` + `GET /v1/models` and returns `403` on `/v1/alex/me/*` and LiteLLM admin routes. |
| **RG-4** | Off-host tunnel binding (`binding_sha256`) | Replaying a valid exfiltrated `sk-alex-vm-*` outside the bound Arca host tunnel fails closed (`401`/`403`). |
| **RG-5** | One-time-secret idempotency | Duplicate `POST` with identical `Idempotency-Key` returns `200` metadata-only with zero plaintext replay; payload mismatch returns `409`; zero plaintext keys in DB/logs/traces. |
| **RG-6** | `<= 5s` revocation & stream cutoff | `DELETE /v1/alex/me/entitlements/{id}` cuts off new calls and in-flight SSE streams within `<= 5s`; subsequent `renew` calls fail closed (zero resurrection). |
| **RG-7** | Activation, lease & `24h` rotation | Unactivated `PENDING` expires at `60s`; unrenewed `ACTIVE` expires at `300s`; `24h` ceiling triggers deterministic revoke-before-remint (preserving unique live `(account_id, device_id, vm_id)`), tmpfs reinject, and clean `alex-agentd` restart with zero `alex` binary changes. |
| **RG-8** | Zero disk / snapshot / renderer leakage | Forensic scan finds zero `sk-alex-vm-*` bytes on host disk (`service_secret_set` bypassed), guest disk, VM snapshots, swap, env, `argv`, logs, traces, or Desktop renderer memory. |
| **RG-9** | Sybil & Wh circuit-breaker stress test | Simulated 10k-new-account flood is capped at `<= 20%` free capacity under contention with zero established-user starvation, working daily Wh circuit breaker, and zero `privacy_lane` downgrade. |
| **RG-10** | Zero-change `alex` & sub-cap enforcement | Unmodified `alex-agentd` passes live end-to-end compat tests; `vm_cap_minor > spending.monthly_cap_minor` is rejected fail-closed and concurrent bursts never overshoot either cap. |

---

## 8. Open Decisions

| ID | Open Decision | Target Step |
| --- | --- | --- |
| **OD-1** | Exact trust cohort promotion criteria (`New → Established → Trusted`) and live benchmark-calibrated weights, concurrency limits, and daily Wh budgets. | Step 3 |
| **OD-2** | Exact `binding_sha256` derivation input (Arca host mTLS leaf SPKI SHA-256 vs. per-VM sub-channel exported keying material) and host certificate rotation grace window. | Step 3 / 4 |
| **OD-3** | Future client allowlist expansion beyond `automagik-desktop` (e.g., headless `alex-cli` device-code hosts). | Post-v1 |
| **OD-4** | Global daily sponsored Wh circuit breaker threshold, reset cadence (UTC midnight vs. rolling 24h), and public transparency reporting in [`web/open-json/open.json`](../../web/open-json/open.json). | Step 3 |
| **OD-5** | Graceful drain window vs. immediate restart when the `24h` key rotation coincides with an active multi-step agent tool turn inside `alex-agentd`. | Step 4 / 6 |
| **OD-6** | Retention period and redaction policy for terminal (`revoked`/`expired`) entitlement audit rows (excluded from live `GET /v1/alex/me/entitlements`) under LGPD data minimization. | Step 3 |
