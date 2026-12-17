# RFC-0018: Honest Plans, Unified Omni-Modal Access, Usage Contract, Safe Assistant & Self-Balancing Commons Dividend

- **Status:** Proposed (Contract & Catalog Decoupling Landed; Runtime Billing/Payments/Assistant/Dividend/Carbon Retirements Not Yet Live)
- **Date:** 2026-12-17
- **Scope:** Alexandria / Alex Cloud (`alex-catalog.json`, `GET /v1/alex/me/usage`, Arca billing & consent control plane)
- **Executable Contract:** [`catalog/schemas/alex-usage-v1.schema.json`](../../catalog/schemas/alex-usage-v1.schema.json) · [`catalog/fixtures/alex-usage-v1.sample.json`](../../catalog/fixtures/alex-usage-v1.sample.json) · [`catalog/validate_usage_contract.py`](../../catalog/validate_usage_contract.py)

> **Charter Honesty Notice:** Nothing in this RFC claims that live billing, payment rails, `GET /v1/alex/me/usage`, Commons contributor dividends, or verified carbon retirements are running in production today. Sections below strictly separate **Live Evidence**, **Proposal**, and **Open Decisions**.

---

## 1. Live Evidence vs. Proposal

| Surface | Status | Grounded Reality in Repository / Production |
| --- | --- | --- |
| Public 27-role permissive catalog & integer `pico_usd_per_token` pricing generator | **Live Evidence** | [`alex-catalog.json`](../../alex-catalog.json) + [`tools/alex-roster/generate_litellm_pricing.py`](../../tools/alex-roster/generate_litellm_pricing.py) in `launch_at_cost` (`fair_margin_rate = 0.0`, `default_tax_rate = 0.0`, checkout taxes itemized). |
| Live OpenAI-compatible inference gateway & RadixAttention KV cache hygiene | **Live Evidence** | `https://llm.automagik.si/v1`, [`runtime/harness-serving-contract.json`](../../runtime/harness-serving-contract.json) (`X-Alex-Capabilities`, SGLang `#52703` inline PNG prefix cache `91.3–99.84%` hit, warmed 8K prefix `99.4%` hit). |
| Reference VTC spare-capacity scheduler, Brazilian PII scrubber, Commons distillation gate, and `/open.json` feed | **Live Evidence (Reference / Feed)** | [`runtime/free_access_scheduler.py`](../../runtime/free_access_scheduler.py), [`commons/pii/brazil_validators.py`](../../commons/pii/brazil_validators.py), [`commons/distill/distill_pipeline.py`](../../commons/distill/distill_pipeline.py), [`web/open-json/open.json`](../../web/open-json/open.json) (`user_datasets_published = 0`). |
| `alex-free` omni-modal & non-forced-Commons catalog decoupling | **Live Evidence (This PR)** | `alex-free` updated to `modality: "multimodal_auto"` and `consent_default: "private_or_opt_in_commons"` with fail-closed catalog invariant tests. |
| `GET /v1/alex/me/usage` executable contract (`alex.usage.v1`) | **Proposal (Schema & Validator Landed)** | JSON Schema Draft 2020-12 + fail-closed stdlib validator in [`catalog/validate_usage_contract.py`](../../catalog/validate_usage_contract.py); HTTP endpoint not yet deployed in Arca. |
| Capped metered billing, Stripe BR Pix / card rails, prepaid wallet & double-entry ledger | **Proposal** | Specified in Section 4; not yet implemented in production. |
| Self-balancing Commons Dividend & usefulness-weighted contributor credits | **Proposal** | Specified in Section 5; zero user Commons datasets published (`status: "None yet"`). |
| Safe Alex Billing & Consent Assistant (deterministic proposal + trusted-UI HMAC confirmation) | **Proposal** | Specified in Section 6; not yet implemented in production. |
| Verified 2× carbon removal retirements | **Proposal** | `carbon_credits.enabled = false`, `status = "proposal_until_first_public_receipt"`, `retired_tonnes_verified = 0.0`, `first_public_retirement_receipt_url = null`. |

---

## 2. Three Orthogonal Account Dimensions

Alex replaces entangled "Free vs. Pro vs. Enterprise" tiers with **three strictly orthogonal dimensions**:

1. **`scheduling`** (`paid_priority | spare_capacity | paused`)
   - `paid_priority`: Guaranteed priority admission on paid pools under user-controlled spending caps or prepaid balance.
   - `spare_capacity`: Work-conserving zero-waste execution (`alex-free`, `$0.00/token` to users, 100% of idle spare slots, VTC exponential-decay fairness, AIMD yield to `paid_priority`).
   - `paused`: Paid admission halted (e.g., user paused spend, monthly cap exhausted under pause policy, or payment settlement overdue).
2. **`privacy_lane`** (`private | commons_opt_in`)
   - `private`: Default for all users who do not affirmatively opt in. Prompts and completions are never routed to Commons queues or training pipelines.
   - `commons_opt_in`: Explicit, versioned, revocable opt-in to contribute text-reviewed interactions to the open CC BY 4.0 Commons after deterministic PII scrubbing and human review.
3. **`execution_boundary`** (`hosted_shared | arca_isolated_pod`)
   - `hosted_shared`: Multi-tenant Alex inference gateway pools.
   - `arca_isolated_pod`: Dedicated Arca private container boundary (`LocalPrivate` — containers, files, secrets, and local Brain/memory are architecturally isolated).

### Hard Privacy Non-Downgrade Invariants

- **Private users NEVER silently downgrade to `commons_opt_in` on cap hit, budget exhaustion, or payment failure.** When a `private` account hits `monthly_cap_minor` or experiences a failed settlement, `scheduling` transitions to `paused` (or, only if the user explicitly selected `yield_to_spare_capacity_keep_privacy_lane`, to `spare_capacity` while strictly preserving `privacy_lane == "private"` and `commons.lane_enabled == false`).
- **Privacy is never a paywall.** Decoupling `alex-free` (`scheduling = spare_capacity`) from forced Commons consent (`consent_default: "private_or_opt_in_commons"` in [`alex-catalog.json`](../../alex-catalog.json)) upholds the manifesto rule: *"Private lives are not the price of participation."*
- **Arca isolation is unconditional.** Any account/session with `execution_boundary == "arca_isolated_pod"` is locked to `privacy_lane == "private"` and `commons.lane_enabled == false` by type and contract.

---

## 3. Unified Omni-Modal Access Invariant (No Visionless Alex)

- **One Alex, always omni-modal:** Every user-facing Alex interface — including both `alex` and `alex-free` — MUST expose `modality: "multimodal_auto"` (`plan.modality_access == "multimodal_auto"` in `alex.usage.v1`). Users are never forced onto a degraded text-only model alias or paywalled tier to attach a screenshot, photo, PDF, or audio clip.
- **Preserving Warm KV Prefix Caches (Invariant 6 / Thesis 1):** Consistent with [`tools/alex-roster/ARCA-ROSTER-RUST-SPEC.md`](../../tools/alex-roster/ARCA-ROSTER-RUST-SPEC.md) (Invariant 6) and [`runtime/harness-serving-contract.json`](../../runtime/harness-serving-contract.json):
  - Outgoing turns carry `X-Alex-Capabilities` (`text`, `text,vision`, `text,audio`, `text,vision,audio`) so pure-text turns route to fast text/eco workers while multimodal turns deterministically reach vision/audio-capable pools.
  - Warm sessions (`ctx_tokens > sticky_threshold_tokens`, default `4096`) stay sticky on their warm RadixAttention KV prefix unless `expected_gain > prefill_recompute_penalty(ctx_tokens) + energy_penalty_wh`.
  - Multimodal prefixes preserve 248-bit SHA-256 `pad_values` per image span (SGLang `#52703`, live-verified `91.3–99.84%` KV hit across inline PNGs) and never mutate the immutable header `H_0`.
  - Sidecar primitives (`alex-date`, `alex-ocr-triage`, `alex-rerank`, `alex-memory-guard`, `alex-guard`, `alex-turn`) execute outside the main KV prefix with zero cache invalidation.

---

## 4. Capped Metered Billing & Honest Payment Economics (Proposal)

### Separating `monthly_cap` from `settlement_threshold`

- **`monthly_cap_minor`** is the hard user-configured spending ceiling for the billing period, enforced at request admission.
- **`settlement_threshold_minor`** is the minimum accrued balance before issuing an off-cycle card/Pix settlement charge, preventing fixed payment-rail fees from silently distorting small bills. Users with accrued spend below `settlement_threshold_minor` settle at month-end or via Pix/prepaid wallet without paying punitive fixed-fee percentages per tiny top-up.

### Brazil Payment Rail Math (Stripe BR Reference)

- **Pix:** `1.19%` variable fee, `R$0.00` fixed fee — economically clean even at very small settlement amounts.
- **Domestic Card:** `3.99% + R$0.39` per charge. Keeping the continuous pre-rounding fee strictly below `5.0%` requires:
  $$0.0399 \cdot X + 0.39 < 0.05 \cdot X \implies 0.0101 \cdot X > 0.39 \implies X > \frac{0.39}{0.0101} \approx \text{R\$}38.6139 \implies \text{R\$}38.62 \text{ (continuous pre-rounding)}$$
  Because payment processors round fees to whole centavos, charges just above `R$38.62` can still cross `5.0%` after rounding (for example, `R$38.73` incurs `round(1.9353) = R$1.94`, or `5.009%`, and `R$39.00` incurs `R$1.95`, or `5.000%`). **`R$39.01`** (`settlement_threshold_minor = 3901`, fee `R$1.95` = `4.9987%`) is the exact post-rounding minimum threshold guaranteeing strictly `< 5.0%` effective card fee for all charges at or above the threshold.
- **Checkout Transparency:** Published token list prices remain pure at-cost compute (`launch_at_cost`); applicable jurisdictional taxes and cross-border FX/card surcharges (subject to jurisdictional tax and FX validation prior to Phase 2 checkout activation; pre-existing placeholder IOF fields in `alex-catalog.json` remain tracked for a separate accountant-validated pricing PR) are itemized explicitly at checkout, never hidden in token prices.
- **Optional Prepaid Wallet:** Users may optionally pre-fund a `prepaid_balance_minor` wallet (ideal for Pix and strict zero-bill-shock budgets) alongside or instead of capped metered postpaid billing.

### Financial Ledger Invariants

1. **Integer-only money:** Internal token metering uses exact integer `pico_usd` (`1 USD = 10^12 pico_usd`, serialized as canonical decimal integer string `used_pico_usd` in JSON to prevent IEEE-754 float truncation); billing and settlement use exact integer currency minor units (`*_minor`).
2. **Pre-reservation at admission:** Before admitting a paid request, the ledger atomically reserves worst-case `prompt_tokens + max_tokens` into `reserved_inflight_minor` and enforces `used_minor + reserved_inflight_minor <= monthly_cap_minor`, truing up atomically on completion or abort so concurrent bursts cannot overshoot the user's cap.
3. **Idempotency:** Every reservation, settlement, refund, credit grant, and webhook handler requires a unique idempotency key with exactly-once ledger posting.
4. **Separated balances:** `prepaid_balance_minor`, accrued `used_minor`, `reserved_inflight_minor`, non-withdrawable `commons_credit_balance_minor`, and `disputed_hold_minor` are separate ledger accounts and are never commingled.
5. **BCB Pix MED 80-day reconciliation:** Settled Pix receipts remain tracked through the Banco Central do Brasil **Mecanismo Especial de Devolução (MED)** 80-day claim window; disputed or MED-exposed reserves are held in `disputed_hold_minor` / `buffer` before irreversible surplus release.

---

## 5. Self-Balancing Commons Dividend (Proposal)

### Why an Unfunded Permanent 50% Discount Breaks Past `8.70%` Adoption

Under steady-state Fair Economics (`fair_margin_cap = 15%` above compute cost `C = 1.00`: `0.10` infrastructure reserve + `0.05` Commons slice, full price `P = 1.15`):

- A user given a permanent **50% discount** pays `0.50 * 1.15 = 0.575`, which is `0.525` below the `1.10` required to cover compute (`1.00`) plus the infrastructure reserve (`0.10`).
- Each full-price unit (`1 - alpha`) contributes `+0.05` to the Commons funding slice, while each discounted unit (`alpha`) creates a `-0.525` deficit against `1.10`.
- Break-even requires:
  $$(1 - \alpha) \cdot 0.05 = \alpha \cdot 0.525 \implies 0.05 = 0.575 \cdot \alpha \implies \alpha = \frac{0.05}{0.575} = \frac{2}{23} \approx \mathbf{8.70\%}$$
- Past **`8.70%`** adoption, an unfunded permanent 50% discount is mathematically insolvent (and during `launch_at_cost`, where `fair_margin_rate = 0.0`, it is insolvent at any `alpha > 0%`).

### Self-Balancing Surplus Formula

To guarantee solvency at every adoption rate from `0%` to `100%`, Commons credits are funded **strictly from realized, settled surplus** after epoch close, using exact integer minor-unit floor rounding:

$$B = \max\!\left(0,\; \text{settled\_commons} - \text{committed\_costs} - \text{buffer}\right)$$

$$\text{credit}_i = \begin{cases} 0 & \text{if } B = 0 \text{ or } \sum_j q_j = 0 \\ \min\!\left(\left\lfloor \dfrac{S_i}{2} \right\rfloor,\; \left\lfloor \dfrac{B \cdot q_i}{\sum_j q_j} \right\rfloor\right) & \text{otherwise} \end{cases}$$

Where:
- `settled_commons`: realized settled revenue allocated to the Commons pool (net of refunds, chargebacks, and BCB Pix MED holds),
- `committed_costs`: direct Commons operating costs (`alex-free` marginal energy/carbon + scrubbing, human review, storage, and open training runs committed for the epoch),
- `buffer`: solvency and 80-day Pix MED dispute reserve buffer,
- `S_i`: contributor `i`'s settled eligible paid spend in the epoch (in integer currency minor units),
- `q_i`: contributor `i`'s **verified usefulness score** — **never raw token or prompt volume** (preventing Sybil/spam farming; empty, duplicate, heavily redacted, or rejected items receive `q_i = 0`).
- **Division-by-zero & rounding solvency guarantee:** If $\sum_j q_j = 0$ (no verified useful contributions in the epoch) or $B = 0$ (including the entire `launch_at_cost` phase), every contributor deterministically receives `credit_i = 0` (`dividend_status = "enrolled_zero_surplus"` when `B = 0`). Using integer floor rounding $\lfloor B \cdot q_i / \sum_j q_j \rfloor$ strictly guarantees $\sum_i \text{credit}_i \le B$ with zero over-distribution; any unallocated fractional minor units remain in the realized Commons pool and roll forward into the next epoch's surplus.

### Commons Launch Scope & Honest LGPD vs. CC BY 4.0 Semantics

- **Text-reviewed-only at launch (`commons.text_reviewed_only == true`):** Images, screenshots, PDFs, and audio are excluded from Commons ingestion at launch, even for `commons_opt_in` accounts, until dedicated multimodal PII redaction and human review gates are independently audited and separately opted in. LGPD Art. 11 sensitive domains (`health`, `legal`) remain excluded by default per [`commons/consent/README.md`](../../commons/consent/README.md).
- **Honest LGPD Arts. 8 & 18 vs. CC BY 4.0 Irrevocability:** Under Brazil's LGPD (Art. 8 §5 and Art. 18 IX), users may revoke consent at any time via a free, one-step flow. Before opting in, Alex discloses both lifecycle states honestly:
  1. **Staged / pre-publication:** Revocation immediately halts future collection and deletes/tombstones staged items prior to dataset publication.
  2. **Published CC BY 4.0 snapshots & open weights:** Once an anonymized, scrubbed dataset snapshot is released under CC BY 4.0 (or distilled into open weights), Alexandria **cannot recall third-party copies already mirrored worldwide**. Revocation writes a **cryptographic withdrawal tombstone** (`commons.tombstones_active`) that permanently excludes the record from all *future* Alexandria snapshots, controlled mirrors, and *future* training runs.

---

## 6. Safe Alex Billing & Consent Assistant (Proposal)

> **Core Invariant:** *"The LLM explains & proposes; the deterministic service calculates & executes."*

- **Zero LLM write authority:** The assistant may call read-only endpoints (`GET /v1/alex/me/usage`) to explain spend, caps, energy, and privacy lanes, and may draft structured action proposals. It holds **zero credentials or tools** capable of mutating billing, caps, payment methods, or consent (`assistant_capabilities.direct_mutation_permitted == false`).
- **Trusted-UI Single-Use HMAC Confirmation:**
  1. The LLM emits a non-executing structured proposal (e.g., `set_monthly_cap`, `toggle_commons_opt_in`, `pause_paid_scheduling`).
  2. The deterministic Billing/Consent Service recomputes exact integer amounts and policy effects, validates invariants, reads the current `account.state_version`, and mints a short-TTL, **single-use HMAC confirmation token** bound to `(account_id, action, canonical_params_hash, state_version, expires_at, nonce)`.
  3. The user reviews the deterministic summary and confirms explicitly on the **trusted UI** outside the chat stream.
  4. **No conversational `"yes"`** (`assistant_capabilities.conversational_yes_permitted == false`): replying "yes" in chat can never confirm or execute a mutation, eliminating prompt-injection and accidental-consent attacks.
  5. Execution verifies HMAC signature, single-use replay consumption, TTL, authenticated `account_id`, `canonical_params_hash`, and optimistic-concurrency `state_version` match.
- **Fail-closed `503`:** If the deterministic billing/consent authority, HMAC verifier, or ledger store is unavailable or inconsistent, mutation proposals and confirmations MUST fail closed with HTTP `503 Service Unavailable` (`assistant_capabilities.fail_closed_http_status == 503`).

---

## 7. GHG Protocol Claim Discipline

- **Separate operating emissions from target removals:** `sustainability` reports `energy_wh` explicitly split across `measured`, `allocated`, and `estimated` provenance (`abs(total - (measured + allocated + estimated)) <= 1e-6`), computes Scope 2 `operating_emissions_gco2e` from `Wh * PUE * grid_intensity`, and reports planned `target_removal_gco2e` in separate fields — never net-subtracted into operating emissions.
- **No carbon-negative claim before public receipt:** While `retirement_status == "target_only_no_retirement_receipt"`, the contract fail-closed enforces `retired_gco2e == 0`, `retirement_receipt_url == null`, and `cost_breakdown_minor.carbon_removal_minor == 0`. Only after a public, verifiable third-party retirement receipt URL (`https://...`) is published may `retirement_status` transition to `"verified_retirement_receipt_published"` with `retired_gco2e > 0`.

---

## 8. Six-Phase Release Gates (Phases 0–5)

| Phase | Deliverable | Mandatory Exit Gate |
| --- | --- | --- |
| **Phase 0 (This PR)** | RFC-0018, `alex.usage.v1` schema + fail-closed validator, `alex-free` omni-modal & privacy catalog decoupling | 100% pass on `scripts/verify-all.py`, `catalog/validate_usage_contract.py --check`, and catalog/model-cards/open-json freshness gates. |
| **Phase 1** | Read-only `GET /v1/alex/me/usage` in `shadow_metering` mode | Every response validates against `alex.usage.v1` with zero drift vs. LiteLLM/Arca integer `pico_usd` logs; `direct_mutation_permitted == false`. |
| **Phase 2** | Capped metered billing, Stripe BR Pix + card (`R$39.01` post-rounding `<5%` fee threshold), prepaid wallet, double-entry ledger | Concurrent-burst property tests prove zero `monthly_cap_minor` overshoot, idempotent webhook replay, separated balances, and 80-day Pix MED hold tracking. |
| **Phase 3** | Safe Billing & Consent Assistant with trusted-UI HMAC confirmation | Adversarial prompt-injection suite proves zero chat-only mutations, single-use replay rejection, `state_version` conflict rejection, and `503` fail-closed outage behavior. |
| **Phase 4** | Text-reviewed Commons ingestion & Self-Balancing Commons Dividend | Zero PII leaks on Brazilian + universal red-team corpus, working cryptographic withdrawal tombstones, published usefulness rubric, and solvency proof (`sum(credit_i) <= B`). |
| **Phase 5** | Verified durable carbon removal retirements | First public third-party retirement receipt URL published in `sustainability/receipts/` and `/open.json` before enabling `carbon_removal_minor > 0`. |

---

## 9. Open Decisions

| ID | Open Decision | Target Phase |
| --- | --- | --- |
| **OD-1** | Brazilian tax regime, cross-border FX/card surcharge rules, and automated NFS-e / NF-e issuance cadence for small monthly settlements vs. prepaid top-ups. | Phase 2 |
| **OD-2** | Minimum prepaid wallet top-up amounts for Pix vs. card rails (e.g., `R$5.00` Pix floor vs. `R$39.01` post-rounding card `<5%` fee threshold). | Phase 2 |
| **OD-3** | Exact BCB Pix MED reserve hold percentage and release schedule inside `buffer` during the 80-day claim window. | Phase 2 / 4 |
| **OD-4** | Public specification and audit rubric for verified usefulness scoring (`q_i`) and anti-Sybil governance in Commons Dividend epochs. | Phase 4 |
| **OD-5** | Independent red-team criteria and separate opt-in contract required before ever admitting non-text modalities into Commons. | Post-Phase 4 |
| **OD-6** | Selection of the first public, non-crypto durable carbon removal registry and retirement cadence (`sustainability/receipts/`). | Phase 5 |
